"""The privileged-teacher OPD term the SDPG arms and epistemically-gated environmental GRPO add to their base objective
(arXiv:2606.04036): the beta schedule, the teacher pass over ``[teacher_prompt ⧺ completion]`` rows, image inputs
included, and the per-token divergence read off the base loss's own student forward."""

import functools
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from halo.configs.distillation import SDPGArguments
from halo.configs.grpo_environmental import BetaDecayShape
from halo.trainers.distillation.divergences import projected_divergence, require_divergence, token_divergence
from halo.trainers.grpo.logprob_scoring import CompletionTerm, rows_forward_densely
from halo.trainers.head_projection import HeadProjector

# The left-padded ``[teacher_prompt]`` ids and mask of a batch's rows, the prefix the teacher reads the completion on.
TEACHER_PROMPT_ROWS = ("teacher_prompt_ids", "teacher_prompt_mask")


def beta_warmup_decay(
    step: int,
    total_steps: int,
    beta_base: float,
    warmup_steps: int,
    decay_steps: int,
    shape: BetaDecayShape = "linear",
) -> float:
    """``beta(k) = beta_base * min(1, k / T_warm) * d((T - k) / T_decay)``, ``d`` the clipped ramp (``linear``) or its
    half-cosine ``(1 - cos(pi x)) / 2`` (``cosine``); constant when ``warmup_steps=decay_steps=0``."""
    if beta_base == 0.0:
        return 0.0
    warm = 1.0 if warmup_steps <= 0 else min(1.0, step / warmup_steps)
    # An unset total (<=0) must not zero OPD for the whole run.
    decay_inactive = decay_steps <= 0 or total_steps <= 0
    decay = 1.0 if decay_inactive else min(1.0, max(0.0, (total_steps - step) / decay_steps))
    if shape == "cosine":
        decay = (1.0 - math.cos(math.pi * decay)) / 2.0
    return beta_base * warm * decay


@contextmanager
def privileged_teacher_pass(model: torch.nn.Module) -> Iterator[None]:
    """eval() as well as no_grad: train-mode dropout would perturb the teacher target."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        if was_training:
            model.train()


class OPDTermMixin:
    """Holds the :class:`SDPGArguments` tunables as ``self.sdpg``; the host trainer's ``self.state`` drives the
    schedule. The host provides the GRPO scorers (``_scoring_with_completion_term``, the chunked hidden-state forwards)
    and ``model_kwarg_keys``."""

    def _adopt_sdpg_arguments(self, kwargs: dict, *, exclude: frozenset[str] = frozenset()) -> None:
        self._adopt_opd_term(SDPGArguments.pop_from(kwargs, exclude=exclude))

    def _adopt_opd_term(self, sdpg: SDPGArguments) -> None:
        self.sdpg = sdpg
        self.sdpg_loss_fn = require_divergence(sdpg.sdpg_loss, jsd_beta=sdpg.sdpg_jsd_beta)

    def _opd_beta(self) -> float:
        return beta_warmup_decay(
            int(self.state.global_step),
            int(self.state.max_steps),
            self.sdpg.sdpg_beta_base,
            self.sdpg.sdpg_beta_warmup_steps,
            self.sdpg.sdpg_beta_decay_steps,
        )

    @staticmethod
    def _opd_metrics(opd_loss: torch.Tensor, beta: float) -> dict[str, torch.Tensor | float]:
        return {"opd_loss": opd_loss.detach(), "opd_beta": beta}

    def _loss_with_opd_term(
        self,
        model,
        inputs: dict[str, Any],
        gate: torch.Tensor,
        prefix: tuple[torch.Tensor, torch.Tensor],
        vision: dict[str, torch.Tensor],
        base_loss: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``base_loss()`` and the ``[B, C]`` divergence of the student from the no-grad teacher on ``prefix`` (left
        padded ``[teacher_prompt]`` ids and mask) ⧺ the completion, at the positions ``gate`` keeps. The base loss's
        forward hands the student's completion rows to the term, so the student runs forward and backward once. A
        teacher with image ``vision`` inputs forwards on full logits, as the student's image rows always do."""
        completion = (inputs["completion_ids"], inputs["completion_mask"])
        teacher_hidden = None
        if self._use_chunked_grpo_logprobs and not vision:
            unwrapped = self.accelerator.unwrap_model(model)
            # Resolved before privileged_teacher_pass switches model to eval, matching the student's mode-based bound.
            dense = rows_forward_densely(unwrapped, self._scoring_batch_size())
            with privileged_teacher_pass(model):
                teacher_hidden = self._chunked_forward_redirection(
                    model, unwrapped, self._teacher_hidden_states, unwrapped, *prefix, *completion, dense
                )
        term = CompletionTerm(gate, functools.partial(self._opd_scores, teacher_hidden))
        with self._scoring_with_completion_term(term):
            loss = base_loss()
        return loss, self._opd_token_divergence(model, prefix, completion, term, vision)

    def _opd_token_divergence(
        self, model, prefix, completion, term: CompletionTerm, vision: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """``[B, C]`` divergence of the student from the teacher: the chunked scorer's values, or the full-logits
        scorer's student logits against the teacher's."""
        completion_ids = completion[0]
        parts = term.per_token or term.logits
        if sum(part.size(0) for part in parts) != completion_ids.size(0) or any(
            part.size(1) != completion_ids.size(1) for part in parts
        ):
            raise RuntimeError(
                f"The OPD term reads the student's completion rows off the GRPO loss forward, which handed back "
                f"{[tuple(part.shape[:2]) for part in parts]} for a {tuple(completion_ids.shape)} completion batch: "
                f"TRL's _compute_loss no longer scores the policy through _get_per_token_logps_and_entropies, or an "
                f"override forwards around it. Keep the loss forward on that scorer, or set sdpg_beta_base: 0 to drop "
                f"the term."
            )
        if term.per_token:
            return torch.cat(term.per_token)
        with privileged_teacher_pass(model):
            teacher_logits = self._completion_logits(model, *prefix, *completion, **vision)
        rows = [part.size(0) for part in term.logits]
        return torch.cat(
            [
                token_divergence(self.sdpg_loss_fn, student, teacher, self.sdpg.sdpg_temperature)
                for student, teacher in zip(term.logits, teacher_logits.split(rows), strict=True)
            ]
        )

    def _opd_scores(
        self,
        teacher_hidden: torch.Tensor | None,
        head: HeadProjector,
        student: list[torch.Tensor],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """The divergence at ``positions`` of the ``[B, C]`` window, both sides projected through the head the GRPO
        sweep gathered: the student's with a gradient, from the head inputs its log-probs read, the teacher's without
        one and without the adapters' dropout, as its eval-mode pass runs."""
        if teacher_hidden is None:
            raise RuntimeError(
                "The chunked scorer asked the OPD term for a gated position, but the teacher ran on full logits because "
                "the batch carries image inputs: an image run's gated rows hold images, which route every rank's "
                "scoring forward to full logits. A gated row without its image reached the chunked path."
            )
        teacher = head.head_inputs(teacher_hidden.flatten(0, 1).index_select(0, positions), dropout=False)
        return projected_divergence(
            self.sdpg_loss_fn,
            head.project,
            student,
            head.project,
            teacher,
            self.sdpg.sdpg_temperature,
            vocab=head.width,
        )

    def _teacher_hidden_states(
        self, unwrapped_model, prefix_ids, prefix_mask, completion_ids, completion_mask, dense: bool
    ):
        """``[B, C, H]`` at the positions predicting the completion, run inside the redirected forward where FSDP2 has
        gathered the root parameters. The head is applied inside the GRPO loss forward, at the positions the gate
        keeps. Under ``dense``, each row trims its pads and forwards alone, matching the student's dense scorer."""
        input_ids = torch.cat([prefix_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prefix_mask, completion_mask], dim=1)
        completion_width = completion_ids.size(1)
        if not dense:
            return self._backbone_hidden_state(unwrapped_model, input_ids, attention_mask, completion_width)
        return self._dense_completion_hidden_state(unwrapped_model, input_ids, attention_mask, completion_width)

    def _completion_logits(self, model, prefix_ids, prefix_mask, completion_ids, completion_mask, **vision):
        """``[B, C, V]``. Where the forward takes ``logits_to_keep`` the prompt's rows are never built. The prefixes
        differ in length; aligning on the sequence end pairs these rows with the loss forward's. ``vision`` holds the
        rows' image inputs (pixels, grids and the M-RoPE token types of these very ids), passed to the forward as is."""
        keep = completion_ids.size(1) + 1
        input_ids = torch.cat([prefix_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prefix_mask, completion_mask], dim=1)
        trim = {"logits_to_keep": keep} if "logits_to_keep" in self.model_kwarg_keys else {}
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **trim, **vision).logits
        return logits[:, -keep:-1, :]
