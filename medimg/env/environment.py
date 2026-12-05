"""The ``brain_localiser`` environment: one 2D brain MRI slice on the first user turn, a sandboxed ``python`` tool over
the full-resolution slice whose executed reads are credited as inspections, and the reward
R = outcome_weight * O_cal + evidence_weight * E of :mod:`medimg.env.rewards`. Coverage, bilateral search, satisfaction
of search and per-turn credit (``info["turn_credit"]``) are logged, never rewarded; ``causal_credit`` scores
each search turn's Delta_t on the rollout server (:mod:`medimg.env.causal_credit`). Gold boxes stay in the host's
context, never in the sandbox, and the sandbox must confine its program unless the run opts out."""

import asyncio
import logging
import os
import time
import zlib
from typing import Any, Literal, get_args

import aiohttp
import numpy as np

from halo.config_validation import require_bool, require_finite
from halo.configs.grpo_environmental import EPISTEMIC_HINTS_KEY, TURN_ADVANTAGE_WEIGHTS_KEY
from halo.env import env_str
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
    TASK_IMAGES_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor, SandboxSession
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.modal_sandbox import require_modal
from halo.environments.sandbox.repl import format_sandbox_repl_output
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from medimg.credentials import CREDENTIAL_ENV_VARS
from medimg.env import epistemic, rewards, tools
from medimg.env.causal_credit import (
    REQUEST_TIMEOUT,
    WEIGHT_BOUNDS,
    Post,
    answer_target,
    causal_turn_weights,
    json_poster,
    sham_observation,
    turn_deltas,
    validate_causal_credit,
    verified_answer,
)
from medimg.env.confined_sandbox import ConfinedCellSandbox

logger = logging.getLogger(__name__)

# What the cell library needs in a Modal sandbox, pinned to the versions of Halo's lock.
SANDBOX_PACKAGES = ("numpy==2.4.6", "scipy==1.17.1")
# A numpy/scipy cell on the 480 x 480 slice peaks at ~120 MiB RSS and runs in ~0.3 s at 0.25 cores (Modal's floor is
# 0.125). Cells never compile, so the build limit sits at the run limit.
CELL_MEMORY_MB = 512
# A Modal sandbox running one cell at a time, as one environment actor or teacher thread does.
MODAL_CELL_SANDBOX = {
    "cpu": 0.25,
    "memory_mb": CELL_MEMORY_MB,
    "memory_limit_mb": CELL_MEMORY_MB,
    "compile_memory_limit_mb": CELL_MEMORY_MB,
}

LAST_TURN_NOTICE = "One turn left: reply now with your final JSON answer and no tool call."
# What the model reads of a cell that ran: its output (real), the output with every number the cell computed redrawn in
# its own format (sham), or WITHHELD_OBSERVATION (empty). The cell runs and is credited alike under all three.
ToolObservations = Literal["real", "sham", "empty"]
WITHHELD_OBSERVATION = "(output withheld)"

_FRAME_PROMPT = f"""You are a neuroradiologist reading a single 2D brain MRI slice for focal lesions. The image is \
{rewards.FRAME_SIZE} x {rewards.FRAME_SIZE} pixels; coordinates are pixels in that frame, origin at the top-left, x to \
the right (columns), y down (rows)."""
_ANSWER_PROMPT = f"""```json
{{"boxes": [{{"box": [x1, y1, x2, y2], "confidence": 0.9}}], "search_complete": true}}
```
List each lesion as a tight box with a confidence in [0, 1], at most {rewards.MAX_ANSWER_BOXES} boxes; give an empty \
list when the slice shows no lesion."""

SYSTEM_PROMPT = f"""{_FRAME_PROMPT}

The `python` tool runs a fresh Python process per call (nothing persists between calls) in which:
- `img` is the slice as a {rewards.FRAME_SIZE} x {rewards.FRAME_SIZE} float array in [0, 1], indexed img[y, x].
- `np` is a subset of numpy: array creation and reshaping, reductions, sorting, where/nonzero, percentile, histogram, \
elementwise math and np.linalg.norm. It is the only import (`import numpy` gives the same subset); numpy.random, other \
numpy submodules, files, the operating system, exiting early and names starting with an underscore are unavailable, and \
a call that tries them fails. `img` and the helper names cannot be reassigned or deleted.
- Helpers, with boxes as x1, y1, x2, y2 (x2 and y2 exclusive), each returning a small dict to print:
  crop_stats(x1, y1, x2, y2): intensity statistics of a box, with a z-score against the whole head.
  symmetry_diff(x1, y1, x2, y2): the box against its mirror across the estimated midline; with no arguments, the two \
halves against each other and the most asymmetric areas.
  threshold_regions(lo, hi, min_area=20, box=None): connected regions with intensity in [lo, hi].
  window(level, width, box=None): how intensities fall in a display window.
  intensity_profile(x1, y1, x2, y2, samples=16): intensities along a line.
  focal_anomalies(patch_size=24, top_k=6, box=None): up to top_k small spots (patch_size boxes) that stand out from \
the ring of tissue around them, strongest first, each with local_z (a robust z-score against that ring) and asymmetry \
(the same against its mirror across the midline; None where there is no mirror).
A region you read through `img[...]` or a helper's box counts as a region you examined when the call runs without \
error, whether its coordinates are written out or computed (in loops, functions or from earlier outputs): the first \
{tools.CREDITED_REGIONS_PER_CELL} regions a call reads count, later ones still run but are not counted. A read with no \
box covers no region, but symmetry_diff() with no arguments counts as comparing both sides.

Read as a radiologist: take in the whole slice, examine suspicious areas closely, compare with the opposite side, and \
keep searching after a first finding, since a slice may hold several lesions or none. Base every reported box on a \
region you examined, and report a slice as normal only after examining both sides of the brain.

When you are done, reply without a tool call and end with one JSON block:
{_ANSWER_PROMPT}"""

# The tool-free arm: the same frame, reading and answer, in one turn with no tool schema.
DIRECT_SYSTEM_PROMPT = f"""{_FRAME_PROMPT}

Read as a radiologist: take in the whole slice, look closely at suspicious areas, compare with the opposite side, and \
keep searching after a first finding, since a slice may hold several lesions or none. Report a slice as normal only \
after checking both sides of the brain.

Answer in this one reply, and end it with one JSON block:
{_ANSWER_PROMPT}"""


def build_modal_image() -> Any:
    """Debian slim Python 3.12 with ``SANDBOX_PACKAGES``: the image the modal backend's default lacks numpy for."""
    return require_modal().Image.debian_slim(python_version="3.12").pip_install(*SANDBOX_PACKAGES)


def build_cell_sandbox(backend: str | None, url: str | None, options: dict | None) -> SandboxExecutor:
    """The cells' sandbox. ``drop_privileges: true`` in ``options`` selects :class:`ConfinedCellSandbox`, the local
    backend with each session's cells as an unprivileged uid of their own, at :data:`CELL_MEMORY_MB` unless the run
    sets ``memory_limit_mb``; on ``modal`` the options are laid over :data:`MODAL_CELL_SANDBOX`, with the cell's image
    unless the run names one."""
    options = dict(options or {})
    resolved = (backend or env_str("HALO_SANDBOX_BACKEND") or "local").lower()
    drop_privileges = options.pop("drop_privileges", False)
    require_bool("sandbox_options", drop_privileges=drop_privileges)
    if drop_privileges:
        if resolved != "local" or url:
            raise ValueError(
                f"sandbox_options.drop_privileges confines the local backend's cells, but the backend is {resolved!r}"
                f"{' with a url' if url else ''}: set sandbox_backend: local, or drop drop_privileges."
            )
        return ConfinedCellSandbox(**{"memory_limit_mb": CELL_MEMORY_MB, **options})
    if resolved == "modal":
        if "image" not in options:
            options["image"] = build_modal_image()
        options = {**MODAL_CELL_SANDBOX, **options}
    return build_sandbox(backend=backend, url=url, **options)


class BrainLocaliserEnvironment(NativeToolUseEnvironment):
    """Graded against the row's gold boxes (``gold_field``, NOVA's [x, y, w, h] pixels), which must be listed in the
    run's ``context_fields``. The objective is ``outcome_weight * O_cal + evidence_weight * E``, O_cal being the outcome
    less ``calibration_weight`` times the answer's Brier score; ``evidence_weight: 0`` with ``outcome_weight: 1`` is the
    outcome-only arm. ``tools: false`` is the tool-free arm: no tool schema, no sandbox, :data:`DIRECT_SYSTEM_PROMPT`,
    the answer graded alike. ``tool_observations`` (:data:`ToolObservations`) replaces what the model reads of each
    cell it ran, a control for what the tool's output tells it. ``causal_credit: log`` scores Delta_t at settlement and
    logs it, ``train`` also writes the per-turn weights the trainer applies to positive advantages; y* is the episode's
    own answer, with ``causal_credit_target: gold`` the gold boxes (an ablation that puts labels into the scoring
    forward), with ``verified`` the answer's true positives alone (:func:`verified_answer`); ``own_shuffled`` scores
    the own answer and permutes Delta_t across the search turns before weighting them, a control for where the
    credit lands.
    ``evidence_hint_cases`` (:data:`epistemic.EvidenceHintCases`) narrows the OPD term's ``evidence`` hint, and
    ``sampled_hint_fraction`` shows that hint to the policy while it samples: the episodes of that share of the prompts,
    drawn by the slice so a prompt's group is hinted whole, read it after each tool output once the gate fires."""

    DEFAULT_MAX_TURNS = 8
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    TAKES_IMAGES = True

    def __init__(
        self,
        gold_field: str = "boxes",
        outcome_weight: float = 0.98,
        evidence_weight: float = 0.02,
        unexamined_negative_credit: float = 0.5,
        calibration_weight: float = rewards.CALIBRATION_WEIGHT,
        code_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        system_prompt: str | None = None,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict | None = None,
        allow_unisolated_sandbox: bool = False,
        tools: bool = True,
        causal_credit: str = "off",
        causal_credit_server_url: str | None = None,
        causal_credit_temperature: float = 0.1,
        causal_credit_target: str = "own",
        tool_observations: str = "real",
        evidence_hint_cases: str = "all",
        sampled_hint_fraction: float = 0.0,
        **kwargs,
    ):
        require_bool(type(self).__name__, allow_unisolated_sandbox=allow_unisolated_sandbox, tools=tools)
        if tool_observations not in get_args(ToolObservations):
            raise ValueError(
                f"tool_observations must be one of {get_args(ToolObservations)}, got {tool_observations!r}"
            )
        if tool_observations != "real" and not tools:
            raise ValueError(
                f"tool_observations: {tool_observations} replaces tool outputs, and tools: false has none."
            )
        if evidence_hint_cases not in get_args(epistemic.EvidenceHintCases):
            raise ValueError(
                f"evidence_hint_cases must be one of {get_args(epistemic.EvidenceHintCases)}, got "
                f"{evidence_hint_cases!r}"
            )
        require_finite(type(self).__name__, ge=0, le=1, sampled_hint_fraction=sampled_hint_fraction)
        if sampled_hint_fraction and not tools:
            raise ValueError("sampled_hint_fraction shows the hint after tool outputs, and tools: false has none.")
        validate_causal_credit(
            causal_credit, causal_credit_server_url, causal_credit_temperature, causal_credit_target, tools
        )
        require_finite(
            type(self).__name__,
            ge=0,
            le=1,
            outcome_weight=outcome_weight,
            evidence_weight=evidence_weight,
            unexamined_negative_credit=unexamined_negative_credit,
            calibration_weight=calibration_weight,
        )
        if outcome_weight + evidence_weight > 1:
            raise ValueError(
                f"outcome_weight + evidence_weight is {outcome_weight + evidence_weight}, above 1: the objective must "
                "stay in [0, 1]. Lower either weight."
            )
        require_finite(type(self).__name__, gt=0, code_timeout=code_timeout)
        if not tools:
            self.sandbox = None
            self._owns_sandbox = False
        else:
            self.sandbox = sandbox or build_cell_sandbox(sandbox_backend, sandbox_url, sandbox_options)
            self._owns_sandbox = sandbox is None
        # A confined cell cannot read another uid's environment or root's files, so credentials may stay.
        if tools and not self.sandbox.isolated and not isinstance(self.sandbox, ConfinedCellSandbox):
            if not allow_unisolated_sandbox:
                raise ValueError(
                    f"{type(self).__name__} runs model-written code, and the {type(self.sandbox).__name__} backend "
                    "does not confine it: it could read the trainer's files and the environment variables of its "
                    "processes. Use sandbox_backend: modal, bubblewrap without network, or local with "
                    "sandbox_options.drop_privileges: true as root; or set allow_unisolated_sandbox: true for a trusted "
                    "test run."
                )
            present = sorted(name for name in CREDENTIAL_ENV_VARS if os.environ.get(name))
            if present:
                raise ValueError(
                    f"{type(self).__name__}: allow_unisolated_sandbox is set but {', '.join(present)} is in this "
                    "process's environment, which unconfined model-written code could read. Use sandbox_backend: "
                    "modal or sandbox_options.drop_privileges: true, or run without those credentials."
                )
            logger.warning(
                "%s: allow_unisolated_sandbox is set, so model-written code runs on %s without confinement and can "
                "read this host's files and secrets. Never train this way with credentials in the environment.",
                type(self).__name__,
                type(self.sandbox).__name__,
            )
        registry = NativeToolRegistry()
        if tools:
            registry.register(
                NativeTool(
                    name="python",
                    description="Run Python against the slice `img` and the inspection helpers; print what you need.",
                    parameters=[ToolParameter("code", "string", "Python source to run")],
                    handler=self._answer_cell,
                )
            )
        default_prompt = SYSTEM_PROMPT if tools else DIRECT_SYSTEM_PROMPT
        super().__init__(tool_registry=registry, system_prompt=system_prompt or default_prompt, **kwargs)
        self.gold_field = gold_field
        self.outcome_weight = outcome_weight
        self.evidence_weight = evidence_weight
        self.unexamined_negative_credit = unexamined_negative_credit
        self.calibration_weight = calibration_weight
        self.code_timeout = code_timeout
        self.causal_credit = causal_credit
        self.causal_credit_server_url = causal_credit_server_url
        self.causal_credit_temperature = causal_credit_temperature
        self.causal_credit_target = causal_credit_target
        self.tool_observations = tool_observations
        self.evidence_hint_cases = evidence_hint_cases
        self.sampled_hint_fraction = sampled_hint_fraction
        self._slices: dict[int, tuple[np.ndarray, rewards.Anatomy, bool]] = {}
        self._sessions: dict[int, SandboxSession] = {}

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        for name, value in trajectory.info.get("localiser_metrics", {}).items():
            metrics[SOLVE_RATE_KEY if name == "solve_rate" else f"outcome/{name}"] = value
        for name, value in trajectory.info.get("epistemic_metrics", {}).items():
            metrics[f"epistemic/{name}"] = value
        return metrics

    async def settle_async(self, episode_ids: list[int]) -> None:
        """Logs the seconds each episode waited for its external reward terms and its causal credit as
        ``outcome/settle_seconds``."""
        start = time.monotonic()
        await super().settle_async(episode_ids)
        if self.causal_credit != "off":
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)) as session:
                post = json_poster(session, self.causal_credit_server_url)
                await asyncio.gather(*(self._credit_episode(post, t) for t in self._episodes(episode_ids)))
        seconds = time.monotonic() - start
        for trajectory in self._episodes(episode_ids):
            trajectory.info["localiser_metrics"]["settle_seconds"] = seconds

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
        if self._owns_sandbox:
            self.sandbox.close()
        super().close()

    async def _credit_episode(self, post: Post, trajectory: Trajectory) -> None:
        """An answered episode with a search turn gets ``info["causal_credit"]`` (Delta_t and the weights) and the
        ``causal_*`` metrics, and under ``train`` the weights as ``TURN_ADVANTAGE_WEIGHTS_KEY``. One the server fails
        to score keeps uniform credit and logs ``causal_scored`` 0, and so does one whose answer holds no true positive
        under ``causal_credit_target: verified``, which logs ``causal_verified_fallback`` 1."""
        info = trajectory.info
        if not info.get(COMPLETED_KEY) or len(info["turn_credit"]["tokens"]) < 2:
            return
        target = self._causal_target(trajectory)
        if self.causal_credit_target == "verified":
            info["localiser_metrics"]["causal_verified_fallback"] = float(target is None)
        if target is None:
            return
        turn_tokens = info["turn_credit"]["tokens"]
        messages = [m.to_dict(include_thinking=True) for m in self.observation_view(trajectory.messages)]
        level = {} if trajectory.reasoning_effort is None else {"reasoning_effort": trajectory.reasoning_effort}
        metrics = info["localiser_metrics"]
        try:
            deltas = await turn_deltas(post, messages, self.get_tools_schema(), target, level)
        except (aiohttp.ClientError, TimeoutError, RuntimeError, KeyError, ValueError) as e:
            logger.warning("causal_credit: the rollout server did not score an episode (%s: %s)", type(e).__name__, e)
            metrics["causal_scored"] = 0.0
            return
        credited = deltas
        if self.causal_credit_target == "own_shuffled":
            # Permuting Delta_t rather than the weights keeps the token-mass solve exact: the same scores, bounds and
            # mass as own, each turn's weight cut from its own observation.
            seed = zlib.crc32(f"{turn_tokens}\n{target}".encode())
            credited = np.random.default_rng(seed).permutation(deltas).tolist()
        weights = None
        if None not in turn_tokens:
            weights = causal_turn_weights(
                [*credited, None], turn_tokens, len(deltas), temperature=self.causal_credit_temperature
            )
            metrics["causal_weight_spread"] = max(weights) - min(weights)
            searched = np.asarray(weights[: len(deltas)])
            metrics["causal_weight_std"] = float(searched.std())
            metrics["causal_weight_clipped_frac"] = float(
                np.isclose(searched[:, None], WEIGHT_BOUNDS).any(axis=1).mean()
            )
            if self.causal_credit == "train":
                info[TURN_ADVANTAGE_WEIGHTS_KEY] = weights
        info["causal_credit"] = {"delta": deltas, "credited_delta": credited, "weights": weights}
        metrics.update(
            causal_scored=1.0, causal_delta_mean=float(np.mean(deltas)), causal_delta_std=float(np.std(deltas))
        )

    def _causal_target(self, trajectory: Trajectory) -> str | None:
        """y*, or None for an episode that gave no answer to score (under ``verified``, no true positive)."""
        if not trajectory.info.get(COMPLETED_KEY):
            return None
        if self.causal_credit_target == "gold":
            gold = rewards.xywh_to_xyxy(trajectory.info[CONTEXT_KEY][self.gold_field] or [])
            return answer_target(rewards.Answer(gold, np.ones(len(gold)), True))
        answer = rewards.parse_answer(trajectory.info.get("final_response", ""))
        if answer is not None and self.causal_credit_target == "verified":
            answer = verified_answer(answer, trajectory.info[CONTEXT_KEY][self.gold_field] or [])
        return None if answer is None else answer_target(answer)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        trajectory.info.update(
            {
                "inspections": [],
                "returned_regions": [],
                "errored_turns": [],
                "bilateral_global": False,
                "bilateral_global_turns": [],
                "guard_refusals": 0,
                "lost_logs": 0,
                "logged_regions": 0,
                "uncredited_reads": 0,
                "sampled_hint": self._draws_sampled_hint(trajectory),
                "sampled_hints": [],
            }
        )
        return trajectory

    def _draws_sampled_hint(self, trajectory: Trajectory) -> bool:
        """Whether the episode is one ``sampled_hint_fraction`` hints: drawn from the slice alone, so every episode of
        a prompt's group draws alike and a group's advantages compare episodes that read the same context."""
        if not self.sampled_hint_fraction:
            return False
        images = trajectory.info[CONTEXT_KEY].get(TASK_IMAGES_KEY) or ()
        return bool(images) and zlib.crc32(str(images[0]).encode()) < self.sampled_hint_fraction * 2**32

    def _slice_for(self, trajectory: Trajectory) -> tuple[np.ndarray, rewards.Anatomy, bool]:
        episode_id = trajectory.info["episode_id"]
        if episode_id not in self._slices:
            images = trajectory.info[CONTEXT_KEY].get(TASK_IMAGES_KEY) or ()
            if len(images) != 1:
                raise ValueError(
                    f"{type(self).__name__} grades one slice per episode and got {len(images)} task images: run it "
                    "as an image run (images_field) with one image per row."
                )
            image, resized = rewards.decode_slice(images[0], rewards.FRAME_SIZE)
            self._slices[episode_id] = (image, rewards.build_anatomy(image), resized)
        return self._slices[episode_id]

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        if episode_id not in self._sessions:
            image, anatomy, _ = self._slice_for(trajectory)
            session = self.sandbox.open_session()
            for name, text in tools.session_files(image, rewards.panel_frame(anatomy)).items():
                session.write_file(name, text)
            self._sessions[episode_id] = session
        return self._sessions[episode_id]

    def _release_episode(self, episode_id: int) -> None:
        self._slices.pop(episode_id, None)
        session = self._sessions.pop(episode_id, None)
        if session is not None:
            session.close()

    def _answer_cell(self, code: str) -> str:
        """The cell's observation, with a notice when the episode has one turn left: the model is never told the turn
        cap otherwise, and an episode that runs past it scores nothing."""
        observation = self._shown_observation(self._run_cell(code), code)
        hint = self._sampled_hint()
        if hint is not None:
            observation = f"{observation}\n\n{hint}"
        if self.active_trajectory().num_turns == self.max_turns - 1:
            observation = f"{observation}\n\n{LAST_TURN_NOTICE}"
        return observation

    def _sampled_hint(self) -> str | None:
        """For an episode :meth:`_draws_sampled_hint` drew, the ``evidence`` hint the next turn would train on were it
        the answer turn, recorded as ``[turn, hint]`` in ``info["sampled_hints"]``; else ``None``."""
        trajectory = self.active_trajectory()
        info = trajectory.info
        if not info["sampled_hint"]:
            return None
        turn = trajectory.num_turns - 1
        _, anatomy, _ = self._slice_for(trajectory)
        gold = rewards.xywh_to_xyxy(info[CONTEXT_KEY][self.gold_field] or [])
        turns = epistemic.turn_evidence(info, turn + 2)
        hint = epistemic.evidence_hints(gold, anatomy, turns, turn + 1, self.evidence_hint_cases)[turn + 1]
        if hint is not None:
            info["sampled_hints"].append([turn, hint])
        return hint

    def _shown_observation(self, observation: str, code: str) -> str:
        """What the model reads of a cell's ``observation`` under ``tool_observations``; the sham is seeded by the turn
        and the cell, as the causal-credit sham is."""
        if self.tool_observations == "sham":
            turn = self.active_trajectory().num_turns - 1
            return sham_observation(observation, code, zlib.crc32(f"{turn}\n{code}".encode()))
        if self.tool_observations == "empty":
            return WITHHELD_OBSERVATION
        return observation

    def _run_cell(self, code: str) -> str:
        """Credits the regions the run's log records, at most :data:`tools.CREDITED_REGIONS_PER_CELL`, and only when
        the cell exits 0 with a well-formed log: the log is written by the runner under a per-cell nonce the cell cannot
        read, from reads the cell cannot fake past the static guard. A cell that raises, times out or is refused credits
        none and its turn counts as redundant. The same log gives ``returned_regions``, the boxes threshold_regions and
        focal_anomalies returned ([turn, tool, x1, y1, x2, y2]), and ``bilateral_global_turns``, the turns that ran
        ``symmetry_diff()``. Diagnostics: ``logged_regions`` (boxed reads) and ``uncredited_reads`` (those past the
        cap). Sandbox faults raise by class, as every sandbox tool's do."""
        trajectory = self.active_trajectory()
        info = trajectory.info
        turn = trajectory.num_turns - 1
        refusal = tools.find_forbidden_construct(code)
        if refusal is not None:
            info["guard_refusals"] += 1
            info["errored_turns"].append(turn)
            raise ToolCallRefused(refusal)
        image, _, _ = self._slice_for(trajectory)
        nonce = tools.new_nonce()
        result = self._session_for(trajectory).run(
            tools.RUNNER, stdin=tools.cell_stdin(nonce, code), timeout=self.code_timeout, language="python"
        )
        failed_cell = result.returncode == tools.CELL_FAILED_EXIT and not (result.timed_out or result.error)
        if not result.ok and not failed_cell:
            observation = format_sandbox_repl_output(result, self.code_timeout)
            info["errored_turns"].append(turn)
            return observation
        logged = tools.parse_cell_output(result.stdout, nonce, image.shape)
        observation = logged.observation if logged is not None else result.stdout.strip() or tools.NO_OUTPUT
        if failed_cell:
            info["errored_turns"].append(turn)
            return observation
        if logged is None or not logged.ok:
            info["lost_logs"] += 1
            return observation
        info["logged_regions"] += logged.box_reads
        info["uncredited_reads"] += logged.box_reads - len(logged.regions)
        info["inspections"].extend([turn, tool, *box] for tool, box in logged.regions)
        info["returned_regions"].extend([turn, tool, *box] for tool, box in logged.returned)
        if logged.bilateral_global:
            info["bilateral_global"] = True
            info["bilateral_global_turns"].append(turn)
        return observation

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """Reads the row context stored at reset: ``context`` is the last turn's step context."""
        ctx = trajectory.info[CONTEXT_KEY]
        if self.gold_field not in ctx:
            raise ValueError(
                f"{type(self).__name__} grades against the row's {self.gold_field!r} column, which this episode's "
                f"context lacks: list it in the run's context_fields."
            )
        gold = rewards.xywh_to_xyxy(ctx[self.gold_field] or [])
        _, anatomy, resized = self._slice_for(trajectory)
        completed = bool(trajectory.info.get(COMPLETED_KEY))
        answer = rewards.parse_answer(trajectory.info.get("final_response", "")) if completed else None
        inspections = [
            rewards.Inspection(turn, tool, tuple(box)) for turn, tool, *box in trajectory.info["inspections"]
        ]
        score = rewards.score_episode(
            answer,
            gold,
            anatomy,
            inspections,
            trajectory.info["bilateral_global"],
            unexamined_negative_credit=self.unexamined_negative_credit,
            calibration_weight=self.calibration_weight,
        )
        assistant = [m for m in trajectory.messages if m.role == "assistant"]
        answer_turn = len(assistant) - 1 if completed else None
        credit = rewards.turn_credit(
            len(assistant),
            inspections,
            set(trajectory.info["errored_turns"]),
            gold,
            anatomy,
            answer_turn,
        )
        tokens = [None if m.token_ids is None else len(m.token_ids) for m in assistant]
        trajectory.info["turn_credit"] = {
            "u": credit,
            "tokens": tokens,
            "weights": None if None in tokens else rewards.token_weights(credit, tokens),
        }
        hints = epistemic.epistemic_hints(
            gold,
            anatomy,
            epistemic.turn_evidence(trajectory.info, len(assistant)),
            answer_turn,
            self.evidence_hint_cases,
        )
        trajectory.info[EPISTEMIC_HINTS_KEY] = hints
        trajectory.info["epistemic_metrics"] = epistemic.hint_shares(hints["evidence"])
        if self.sampled_hint_fraction:
            shown: list[str | None] = [None] * len(assistant)
            for turn, hint in trajectory.info["sampled_hints"]:
                shown[turn] = hint
            trajectory.info["epistemic_metrics"].update(
                {
                    "sampled_hint_episode": float(trajectory.info["sampled_hint"]),
                    "sampled_hint_shown": float(bool(trajectory.info["sampled_hints"])),
                    **{
                        name.replace("gated_", "sampled_hint_"): share
                        for name, share in epistemic.hint_shares(shown).items()
                    },
                }
            )
        # A focal_anomalies call is seen through the candidates it returned; one that found none goes uncounted.
        anomaly_turns = {turn for turn, tool, *_ in trajectory.info["returned_regions"] if tool == "focal_anomalies"}
        trajectory.info["localiser_metrics"] = {
            **score.metrics,
            **{
                key: float(trajectory.info[key])
                for key in ("guard_refusals", "lost_logs", "logged_regions", "uncredited_reads")
            },
            "image_resized": float(resized),
            "mask_fallback": float(anatomy.mask_fallback),
            "turn_credit_mean": float(np.mean(credit)) if credit else 0.0,
            "turn_credit_max": float(np.max(credit)) if credit else 0.0,
            "redundant_turn_fraction": float(np.mean(np.asarray(credit) < 1)) if credit else 0.0,
            "focal_anomalies_used": float(bool(anomaly_turns)),
            "focal_anomalies_turn_frac": len(anomaly_turns) / max(len(assistant), 1),
        }
        layout = "multipanel" if anatomy.multipanel else "asymmetric" if anatomy.asymmetric else "symmetric"
        trajectory.info.setdefault(EPISODE_SLICES_KEY, {})["layout"] = layout
        return EpisodeGrade(self.outcome_weight * score.outcome + self.evidence_weight * score.evidence)


register_environment("brain_localiser", lambda config: BrainLocaliserEnvironment(**config), override=True)
