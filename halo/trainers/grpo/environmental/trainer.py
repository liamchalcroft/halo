"""Async environmental GRPO trainer: multi-turn rollouts from Ray actors over vLLM or SGLang, weights synced
back over NCCL, with the epistemically-gated OPD term on the turns the environment hints. No CP (``logits_to_keep`` and
global log-prob sums)."""

import functools
from typing import Any

import torch
from trl import GRPOTrainer
from trl.extras.profiling import profiling_context

from halo.configs.distillation import SDPGArguments
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.data.vlm_render import encode_grid_image
from halo.diagnostics.phase_timers import Phase
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import TASK_IMAGES_KEY
from halo.environments.episodes.messages import task_prompt
from halo.environments.episodes.reasoning_effort import resolve_reasoning_effort, stable_reasoning_effort
from halo.environments.rollout_config import RANDOM_REASONING_EFFORT, resolve_rollout_stop_token_ids
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.context_window import is_bounded_length
from halo.models.introspection.module_tree import media_module_names
from halo.models.introspection.unwrapping import unwrap_framework_wrappers
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distillation.divergences import pooled_token_mean
from halo.trainers.distillation.opd_term import TEACHER_PROMPT_ROWS, OPDTermMixin, beta_warmup_decay
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_answerless_datasets,
    reject_inert_reasoning_terms,
    reject_negative_reward_terms_under_maxrl,
    reject_off_policy_mask_threshold,
    reject_open_ended_tool_turns,
    reject_straddling_eval_groups,
    reject_straddling_train_groups,
    reject_unread_grpo_knobs,
    reject_unresolved_forced_closes,
    reject_unsupported_image_settings,
    reject_unsupported_score_centering,
    reject_unverified_carried_reasoning,
    reject_vespo_loss,
    reject_whole_trajectory_render_of_rewritten_view,
)
from halo.trainers.grpo.environmental.loss.centered_scoring import ScoreCenteringMixin
from halo.trainers.grpo.environmental.loss.importance_sampling import ImportanceSamplingMixin
from halo.trainers.grpo.environmental.loss.loss_forward_weights import LossForwardImportanceMixin
from halo.trainers.grpo.environmental.packed_rounds import PackedMicrobatchMixin
from halo.trainers.grpo.environmental.reasoning import ReasoningBudgetMixin, reasoning_token_counts
from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin
from halo.trainers.grpo.environmental.routing_replay import RoutingReplayMixin
from halo.trainers.grpo.environmental.row_order import LengthOrderedRowsMixin
from halo.trainers.grpo.environmental.step_batch import (
    EPISTEMIC_GATE_KEY,
    EPISTEMIC_GATED_TOKENS_KEY,
    TEACHER_MM_TOKEN_TYPE_IDS_KEY,
    BatchBuildFence,
    StepBatchMixin,
)
from halo.trainers.grpo.environmental.tool_call_watch import ToolCallParserWatch, build_tool_call_watch
from halo.trainers.grpo.environmental.trajectory_tokenize import TrajectoryTokenizeMixin
from halo.trainers.grpo.grpo_rules import (
    reject_conflicting_maxrl,
    reject_inert_std_floor,
    reject_unbalanceable_token_mass,
)
from halo.trainers.grpo.logprob_scoring import (
    FULL_LOGITS_BYTES_PER_LOGIT,
    ChunkedGRPOLogprobsMixin,
    ProtectedTokenEntropyMixin,
    grid_image_rows,
)
from halo.trainers.grpo.on_policy import GenerationRoundMixin, OnPolicyGRPOInitMixin
from halo.trainers.grpo.phase_timing import PhaseTimedMixin
from halo.trainers.grpo.rollout.completions_logging import DecoupledCompletionsLogMixin, unbounded_completion_logs
from halo.trainers.grpo.row_span_stash import RowSpanStashMixin
from halo.trainers.metrics.token_metrics import effective_loss_mask
from halo.trainers.metrics.world_metrics import WorldMetrics

# The epistemic OPD term's mean divergence over the round's gated tokens, and its coefficient.
EPISTEMIC_OPD_KL_KEY = "epistemic/opd_kl"
EPISTEMIC_BETA_KEY = "epistemic/beta"


def _resolve_environment_spec(environment_config, environment_cls, environment_kwargs) -> tuple[Any, dict]:
    if environment_config is not None:
        return environment_config.environment_type, environment_config.to_env_config()
    if environment_cls is not None:
        if not (isinstance(environment_cls, type) and issubclass(environment_cls, EnvironmentBase)):
            raise TypeError(
                f"environment_cls must be a subclass of EnvironmentBase, got {environment_cls}. "
                "Ensure your environment class inherits from halo.environments.environment_base.EnvironmentBase."
            )
        return (environment_cls, environment_kwargs or {}), {}
    raise ValueError(
        "Either environment_config (EnvironmentConfig from YAML) or "
        "environment_cls (custom EnvironmentBase subclass) is required."
    )


def reject_unsupported_epistemic_term(async_config: AsyncRolloutConfig, parallelism_config) -> None:
    """The epistemic OPD term pairs each row's student logits with a teacher forward over the same row, one row per
    backbone call of the plain layout, on a model no axis but data parallelism splits (verified on FSDP2 alone)."""
    if async_config.epistemic_gate_mode == "off":
        return
    reasons = []
    if not async_config.train_on_sampled_tokens:
        reasons.append(
            "train_on_sampled_tokens: false (the hints are per assistant turn, which a whole-trajectory row "
            "does not separate)"
        )
    if async_config.packed_microbatch_tokens is not None:
        reasons.append("packed_microbatch_tokens (a packed slot pairs no teacher row with its student rows)")
    axes = {
        "expert_parallel_size": parallelism_config.ep_size,
        "tensor_parallel_size": parallelism_config.tp_size,
        "expert_tensor_parallel_size": parallelism_config.expert_tp_size,
        "context_parallel_size": parallelism_config.cp_size,
        "pipeline_parallel_size": parallelism_config.pp_size,
    }
    reasons += [f"{name}={size}" for name, size in axes.items() if size > 1]
    if reasons:
        raise ValueError(
            f"epistemic_gate_mode={async_config.epistemic_gate_mode!r} (the epistemic OPD term) is not supported with: "
            f"{'; '.join(reasons)}. Set epistemic_gate_mode: off, or train on plain FSDP2 data parallelism."
        )


def placeholder_reward_func(prompts, _completions, **_kwargs) -> list[float]:
    """``GRPOTrainer``'s required reward function; the environment's rewards go straight into the batch."""
    return [0.0] * len(prompts)


class DistributedAsyncEnvironmentalGRPOTrainer(
    OnPolicyGRPOInitMixin,
    OPDTermMixin,
    StepBatchMixin,
    PackedMicrobatchMixin,
    LengthOrderedRowsMixin,
    ImportanceSamplingMixin,
    ReasoningBudgetMixin,
    RoutingReplayMixin,
    AsyncRolloutMixin,
    RolloutMetricsMixin,
    TrajectoryTokenizeMixin,
    GenerationRoundMixin,
    LossForwardImportanceMixin,
    ScoreCenteringMixin,
    PhaseTimedMixin,
    ProtectedTokenEntropyMixin,
    ChunkedGRPOLogprobsMixin,
    RowSpanStashMixin,
    DecoupledCompletionsLogMixin,
    DistributedTrainerMixin,
    GRPOTrainer,
):
    """Its environment is given as ``environment_config`` or ``environment_cls`` + ``environment_kwargs``; an image run
    also takes the checkpoint's processor as ``vision_processor``, while ``processing_class`` stays the tokenizer."""

    # A text run's batches are built text-only; an image run's instance sets it.
    _SCORED_BATCHES_CARRY_IMAGES = False

    PP_REFUSAL = (
        "inherits online GRPO's cross-stage engine weight-sync and rollout-phase forward blockers, and "
        "adds Ray-driven multi-turn async rollouts whose generation lengths vary per turn — the "
        "pipeline freezes its boundary activation shape on the first step"
    )
    # Declared so a trainer built without __init__ still reads a value on the tokenize and arm paths.
    _rollout_backend: str | None = None
    _rollout_routing_replay = False
    _replay_row_spans = False
    _tool_call_watch: ToolCallParserWatch | None = None
    _vision_processor = None
    _epistemic_metrics: WorldMetrics | None = None

    def __init__(self, *args, **kwargs):
        self.async_config = kwargs.pop("async_config", None) or AsyncRolloutConfig()
        self._vision_processor = kwargs.pop("vision_processor", None)
        self._epistemic_gate_mode = self.async_config.epistemic_gate_mode
        if self._epistemic_gate_mode != "off":
            self._adopt_opd_term(
                SDPGArguments(sdpg_loss=self.async_config.sdpg_loss, sdpg_beta_base=self.async_config.sdpg_beta_base)
            )
            self._epistemic_metrics = WorldMetrics()
        self._SCORED_BATCHES_CARRY_IMAGES = self._vision_processor is not None
        self._use_chunked_grpo_logprobs = self.async_config.use_chunked_grpo_logprobs
        self._log_phase_times = self.async_config.log_phase_times
        _, kwargs = self._begin_on_policy_init(args, kwargs)
        self._environment_spec, self._env_config_dict = _resolve_environment_spec(
            kwargs.pop("environment_config", None),
            kwargs.pop("environment_cls", None),
            kwargs.pop("environment_kwargs", None),
        )
        # Read off the env instance, not the config dict: the class owns its defaults and validation.
        self._group_random_effort = self._rollout_env.reasoning_effort == RANDOM_REASONING_EFFORT
        reject_unverified_carried_reasoning(self._rollout_env, self.async_config.rollout_backend)
        if not self.async_config.rollout_thinking:
            self._rollout_env.reject_settings_without_thinking()
        reject_whole_trajectory_render_of_rewritten_view(self._rollout_env, self.async_config.train_on_sampled_tokens)
        kwargs.setdefault("reward_funcs", placeholder_reward_func)
        with self._supplying_kl_reference():
            super().__init__(*args, **kwargs)

        # TRL exposes no self.{pad,eos}_token_id, and a VLM processing_class nests the real tokenizer;
        # TRL's __init__ has already set a missing pad token to eos on it.
        self._tokenizer = resolve_tokenizer(self.processing_class)
        self.pad_token_id = self._tokenizer.pad_token_id
        self.eos_token_id = self._tokenizer.eos_token_id
        self._batch_errors = BatchBuildFence()
        # Fail at construction, not mid-training: the tokenize-time overflow check needs a real limit.
        self._context_limit()
        if self._vision_processor is not None:
            model = unwrap_framework_wrappers(self.model)
            reject_unsupported_image_settings(
                self._rollout_env,
                self.async_config,
                self.parallelism_config,
                tower_frozen=not any(
                    p.requires_grad
                    for name in media_module_names(model)
                    for p in model.get_submodule(name).parameters()
                ),
            )
        reject_unsupported_epistemic_term(self.async_config, self.parallelism_config)
        reject_straddling_train_groups(
            self.args.per_device_train_batch_size, self.args.steps_per_generation, self.num_generations
        )
        reject_straddling_eval_groups(self.args, self.async_config, self.num_generations_eval)
        # The rollout context IS the row minus ``prompt``: pruning would drop ``answer`` and the context fields.
        keep_all_dataset_columns(
            self.args,
            "Environmental GRPO requires remove_unused_columns=False (the rollout context is the row's "
            "non-prompt columns, which pruning would strip); forcing it off. Set it explicitly in your GRPOConfig.",
        )
        reject_answerless_datasets(self._rollout_env, self.train_dataset, self.eval_dataset)
        reject_inert_reasoning_terms(self.async_config, self._rollout_env, self._level_reasoning_terms)
        self._configure_rollout_state()
        self._configure_importance_sampling()
        reject_unread_grpo_knobs(self.args)
        self._init_async_state()
        self._finish_on_policy_init()
        self._configure_phase_timers()
        self._configure_row_span_stash()
        self._install_adapter_sync()
        # After _configure_distributed_modes (needs the EP layers); eager, so an unsupported setup fails now.
        self._routing_injector = self._build_routing_replay_injector(self.async_config.routing_replay)
        # After the model is placed: the deal reads its attention implementation.
        self._resolve_length_ordered_rows()
        self._configure_packed_microbatches()
        self._configure_score_centering()
        self._configure_loss_forward_weights()

    @classmethod
    def declared_row_length(cls, training_config, *sources) -> int | None:
        """``max_train_row_tokens``: a row over it leaves the batch. The turn and episode budgets bound only what the
        model samples, and the tool and observation tokens of a multi-turn row ride beside it."""
        return next(
            (
                int(cap)
                for source in sources
                if is_bounded_length(cap := getattr(source, "max_train_row_tokens", None))
            ),
            None,
        )

    def _configure_rollout_state(self) -> None:
        cfg = self.async_config
        if cfg.use_maxrl:
            # First, since a floor beside MaxRL would also trip the inert-floor check, with a less direct message.
            reject_conflicting_maxrl(self.args.scale_rewards, cfg.scale_rewards_std_floor)
            reject_negative_reward_terms_under_maxrl(cfg, price_on=self._reasoning_price_on)
        self._rollout_backend = cfg.rollout_backend
        self._rollout_weight_precision = cfg.rollout_weight_precision
        self._rollout_adapter_sync = cfg.rollout_adapter_sync
        self._rollout_stop_token_ids = resolve_rollout_stop_token_ids(self._tokenizer, cfg.rollout_stop_tokens)
        reject_open_ended_tool_turns(
            self._rollout_env, unwrap_framework_wrappers(self.model), self._tokenizer, self._rollout_stop_token_ids
        )
        self._reasoning_end_ids = self._resolve_reasoning_end_ids()
        self._forced_close_ids = self._resolve_forced_close_ids(self._reasoning_end_ids)
        reject_unresolved_forced_closes(
            self._any_episode_capped, self._reasoning_end_ids, cfg.rollout_backend, cfg.rollout_reasoning_end_token
        )
        self._rows_over_cap = 0
        self._logs = unbounded_completion_logs()
        self._world_metrics = WorldMetrics()
        reject_inert_std_floor(self.args.scale_rewards, cfg.scale_rewards_std_floor)
        reject_unsupported_score_centering(cfg)
        # Ahead of the balance gate, which refuses both beside it: here each is refused on its own.
        reject_off_policy_mask_threshold(self.args)
        reject_vespo_loss(self.args)
        if cfg.balance_token_mass:
            reject_unbalanceable_token_mass(self.args)
        self._arm_update_breaker()
        self._warned_once: set[str] = set()
        self._isr_mask_config = cfg.build_isr_mask_config()
        self._tool_call_watch = build_tool_call_watch(
            self._rollout_env, self._tokenizer, cfg.rollout_chat_template_kwargs or {}, cfg.tool_parser_watch_rounds
        )

    def train(self, *args, **kwargs):
        try:
            self._init_async_components()
            return super().train(*args, **kwargs)
        finally:
            self._cleanup_async_components()

    def training_step(self, model, inputs, num_items_in_batch=None):
        # Gated on the attempt stamp, not the synced one: the cadence gate declines most steps, and
        # re-entering the path on every microbatch of a declined step costs a collective and a barrier.
        if self.state.global_step > 0 and self.state.global_step != self._last_sync_attempt_step:
            self._last_sync_attempt_step = self.state.global_step
            self._sync_weights_to_engine_fenced()
        if self._routing_injector is None:
            loss = super().training_step(model, inputs, num_items_in_batch)
        else:
            try:
                loss = super().training_step(model, inputs, num_items_in_batch)
            finally:
                # Disarm only after backward (the reentrant-GC recompute reads the armed mask during it).
                self._routing_injector.disarm()
        # COLLECTIVE on a round's last micro-step, which every rank reaches together.
        if self._epistemic_metrics is not None and self._step % self.args.steps_per_generation == 0:
            self._epistemic_metrics.flush(self._metrics["train"])
        return loss

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        """The TP/ETP leader's batch on every group rank: ranks sample apart, and compute_loss expects
        DTensor-consistent inputs."""
        return self._with_row_spans(self._broadcast_tensors_from_tp_leader(self._collect_and_score_rollouts(inputs)))

    def _collect_and_score_rollouts(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        device = self.accelerator.device
        mode = "eval" if not self.model.training else "train"
        # Rows past the split's own are never rolled out: they enter the batch as inert padding.
        episodes = self.eval_split_rows(len(inputs))
        # One rollout per row: TRL's RepeatSampler already expanded each prompt num_generations times.
        expanded_prompts, expanded_contexts = self._extract_prompts_and_contexts(inputs[:episodes])
        # Before the rollout: an unusable prompt would cost a full round and fail first inside a Ray actor.
        self._batch_errors.reject()

        # A TP/ETP follower takes the leader's rollouts below, so it neither collects nor prefetches, but joins every
        # fence the leader joins.
        collects = not self._is_tp_follower()
        prefetches = collects and self._prefetch_enabled and mode == "train"

        with profiling_context(self, "rollout_acquire"), self._phase_timers.span(Phase.ROLLOUT, "host"):
            rollout_results = None
            if prefetches:
                rollout_results = self._acquire_prefetched_round()

            # A wedged prefetch is fenced before the synchronous fallback: peers that hit are already
            # waiting here, and a full fallback round can outlast DIST_NCCL_TIMEOUT_MINUTES.
            self._batch_errors.reject()
            if collects and rollout_results is None:
                rollout_results = self._loop.run_until_complete(
                    self._rollout_manager.collect_rollouts(expanded_prompts, expanded_contexts)
                )

        # Popped prefetch_depth steps later, that many steps stale (the IS ratio corrects it); a cold round
        # rolls out twice.
        if prefetches:
            self._submit_for_prefetch(expanded_prompts, expanded_contexts)

        # Every TP/ETP group rank tokenizes the leader's rollouts (a follower passes ``None``), or the in-forward
        # collectives deadlock.
        rollout_results = self._broadcast_object_from_tp_leader(rollout_results)
        if self._tool_call_watch is not None and self._tool_call_watch.armed:
            self._tool_call_watch.observe(rollout_results)
        # Counted once: the reasoning terms price these and the rollout metrics slice them.
        reasoning_tokens = [reasoning_token_counts(self._tokenizer, r.trajectory) for r in rollout_results]

        with profiling_context(self, "build_training_tensors"), self._phase_timers.span(Phase.BUILD, "host"):
            result = self._build_training_tensors(
                rollout_results, device, mode, len(inputs) - episodes, reasoning_tokens
            )
        self._log_rollout_metrics(rollout_results, mode, reasoning_tokens)
        return result

    def _extract_prompts_and_contexts(self, inputs: list[dict]) -> tuple[list[str], list[dict | None]]:
        """The task text for the environment, which builds the messages, and the other columns as rollout context; an
        unusable prompt is recorded for the caller's fence."""
        prompts = []
        contexts = []
        for inp in inputs:
            try:
                prompt_text = task_prompt(inp["prompt"])
            except ValueError as exc:
                self._batch_errors.record(f"Environmental GRPO row: {exc}")
                prompt_text = ""
            prompts.append(prompt_text)
            ctx = {k: v for k, v in inp.items() if k != "prompt"}
            if self._vision_processor is not None:
                self._stamp_task_image(ctx)
            contexts.append(ctx if ctx else None)
        if self._group_random_effort:
            self._stamp_group_efforts(prompts, contexts)
        return prompts, contexts

    def _stamp_task_image(self, ctx: dict) -> None:
        """The row's one image as the grid-sized PNG data URI the episode shows; any other count, or an image that does
        not decode, is recorded for the caller's fence."""
        images = ctx.get(TASK_IMAGES_KEY)
        images = list(images) if isinstance(images, (list, tuple)) else [] if images is None else [images]
        ctx[TASK_IMAGES_KEY] = ()
        if len(images) != 1:
            self._batch_errors.record(
                f"Environmental GRPO image row: {len(images)} images where an image run takes exactly one per row."
            )
            return
        try:
            ctx[TASK_IMAGES_KEY] = (encode_grid_image(images[0], self._vision_processor.image_processor),)
        except (OSError, ValueError) as exc:
            self._batch_errors.record(f"Environmental GRPO image row: the image does not decode ({exc}).")

    def _stamp_group_efforts(self, prompts: list[str], contexts: list[dict | None]) -> None:
        """One draw per generation group, since a per-episode draw would enter the advantage, which compares siblings
        under one conditioning. Evaluation draws a group's level from its problem."""
        group = (self.num_generations if self.model.training else self.num_generations_eval) or 1
        if len(contexts) % group != 0:
            self._batch_errors.record(
                f"rollout context count ({len(contexts)}) is not a multiple of the group size "
                f"({group}); group-level reasoning-effort draws require whole groups per rank. "
                f"In eval this means the eval round (eval_rollout_batch_size, else the eval batch) "
                f"does not divide by num_generations_eval."
            )
            return
        for start in range(0, len(contexts), group):
            level = (
                resolve_reasoning_effort(RANDOM_REASONING_EFFORT)
                if self.model.training
                else stable_reasoning_effort(prompts[start])
            )
            for i in range(start, start + group):
                ctx = contexts[i] or {}
                ctx["reasoning_effort"] = level
                contexts[i] = ctx

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """The routing mask stays armed through the backward, whose reentrant-GC recompute reads it;
        :meth:`training_step` disarms. A no-op slot of a packed window returns before arming, as the mask it would arm
        has no forward to consume it."""
        if self._is_noop_slot(model, inputs):
            return self._noop_loss()
        if self._routing_injector is not None and model.training and isinstance(inputs, dict):
            self._arm_loss_forward_replay(inputs)
        return super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )

    def _compute_loss(self, model, inputs):
        """A train micro-batch under ``epistemic_gate_mode`` adds ``beta(k)`` times the divergence of the student from
        the same policy reading each row's hint, summed over the trained tokens of the rows the hint gates and divided
        by the round's gated tokens; the teacher reads the student's pixels, with the token types of its own ids."""
        if self._epistemic_gate_mode == "off" or not model.training:
            return super()._compute_loss(model, inputs)
        if EPISTEMIC_GATE_KEY not in inputs:
            raise RuntimeError(
                f"epistemic_gate_mode={self._epistemic_gate_mode!r} but the micro-batch carries no {EPISTEMIC_GATE_KEY}, "
                f"so the step would train plain GRPO: an override of the batch build or its buffering dropped the "
                f"teacher rows. Keep them, or set epistemic_gate_mode: off."
            )
        gate = effective_loss_mask(inputs).float() * inputs[EPISTEMIC_GATE_KEY].unsqueeze(1).float()
        vision = {}
        if self._vision_processor is not None:
            # A micro-batch of imageless rows carries TRL's empty per-row pixel split, which no vision tower takes.
            images = {key: inputs.get(key) for key in ("num_images", "pixel_values", "image_grid_thw")}
            vision = grid_image_rows({k: v for k, v in images.items() if v is not None}, 0, gate.size(0))
            vision.pop("num_images", None)
            vision["mm_token_type_ids"] = inputs[TEACHER_MM_TOKEN_TYPE_IDS_KEY]
        ids_key, mask_key = TEACHER_PROMPT_ROWS
        loss, per_token = self._loss_with_opd_term(
            model,
            inputs,
            gate,
            (inputs[ids_key], inputs[mask_key]),
            vision,
            functools.partial(super()._compute_loss, model, inputs),
        )
        beta = self._opd_beta()
        self._epistemic_metrics.mean(EPISTEMIC_OPD_KL_KEY, pooled_token_mean(per_token, gate), gate.sum())
        self._metrics["train"][EPISTEMIC_BETA_KEY].append(beta)
        # Every gated token of the round weighs alike, whatever its row's length or the gated share: the sum over the
        # round's gated tokens, divided as TRL divides DAPO's (the gradient reduce averages over the ranks, and a round
        # spanning several optimizer steps shares its count among them; 1 at aligned accumulation).
        normalizer = (
            inputs[EPISTEMIC_GATED_TOKENS_KEY]
            / self.accelerator.num_processes
            * self.current_gradient_accumulation_steps
            / self.args.steps_per_generation
        )
        return loss + beta * (per_token * gate).sum() / normalizer

    def _opd_beta(self) -> float:
        """Constant at ``sdpg_beta_base``, then decaying to 0 over the last ``sdpg_beta_decay_fraction`` of the run."""
        cfg = self.async_config
        total = int(self.state.max_steps)
        return beta_warmup_decay(
            int(self.state.global_step),
            total,
            cfg.sdpg_beta_base,
            0,
            round(cfg.sdpg_beta_decay_fraction * total),
            shape=cfg.sdpg_beta_decay_shape,
        )

    @property
    def _full_logits_bytes_per_logit(self) -> int:
        """GRPO's plane and, under the epistemic term, the teacher's in the run's precision."""
        if self._epistemic_gate_mode == "off":
            return FULL_LOGITS_BYTES_PER_LOGIT
        return FULL_LOGITS_BYTES_PER_LOGIT + resolve_training_dtype(self.args).itemsize

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "eval" if not self.model.training else "train"
        # World reductions, gated on the config and the mode alone.
        if self._routing_injector is not None and mode == "train":
            flip = self._routing_injector.drain_flip_rate()
            if flip is not None:
                logs["routing/replay_flip_rate"] = flip
        logs.update(self.cumulative_rollout_metrics())
        if self._prefetch_enabled:
            logs.update(self.prefetch_metrics())
        super().log(logs, start_time)

    def _loss_logits_width(self) -> LogitsWidth:
        """A per-turn row completes within one turn's cap, a whole-trajectory row runs to the row cap; one logit past
        the completion is kept for the shift. Per turn this is no bound, as a trajectory that lost its ids falls back
        to one whole row."""
        cfg = self.async_config
        if cfg.train_on_sampled_tokens:
            return LogitsWidth(cfg.rollout_max_tokens + 1, "rollout_max_tokens")
        if cfg.max_train_row_tokens is not None:
            return LogitsWidth(cfg.max_train_row_tokens + 1, "max_train_row_tokens")
        context = self._context_limit()
        return LogitsWidth(context + 1, f"max_train_row_tokens (unset: the {context}-token context window)")

    def _eval_loader_batch_size(self) -> int:
        """``eval_rollout_batch_size`` sizes an eval round, one synchronous rollout as slow as its slowest
        episode; the loss forward still chunks by ``per_device_eval_batch_size``."""
        return self.async_config.eval_rollout_batch_size or super()._eval_loader_batch_size()
