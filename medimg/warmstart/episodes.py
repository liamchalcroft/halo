"""One teacher episode under the student's exact protocol: the ``brain_localiser`` environment built from the student's
GRPO config (system prompt, tool, turn cap and grading), stepped turn by turn as Halo's rollout loop steps it, and the
finished trajectory as one raw record. The teacher reads the environment's observations only; the gold boxes stay in the
row context. Cells run in a network-blocked Modal Sandbox holding no secret, never in the process holding the API key."""

import base64
import logging
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import modal
import yaml

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_ERROR_KEY, TASK_IMAGES_KEY
from halo.environments.episodes.messages import EnvStep
from halo.environments.registry import build_environment
from halo.environments.rollouts.episode_loop import TurnGeneration, describe_exception, step_context_from_generation
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from medimg.env.environment import MODAL_CELL_SANDBOX  # importing registers brain_localiser
from medimg.warmstart.teacher import Attempt, BudgetExhausted, Teacher, TeacherRequestError, TeacherTurn, redact

logger = logging.getLogger(__name__)

# Trajectory info the record keeps; the row context (the image bytes and gold boxes) is left out.
RECORDED_INFO = (
    "errored_turns",
    "guard_refusals",
    "inspections",
    "bilateral_global",
    "localiser_metrics",
    "turn_credit",
    TOTAL_TOOL_CALLS_KEY,
)


@dataclass(frozen=True)
class StudentProtocol:
    """What the student runs under, read from its GRPO config: the environment config, the output budgets and the
    chat template (a path under the checkout) its turns render with."""

    environment: EnvironmentConfig
    max_turn_tokens: int
    max_think_tokens: int
    max_episode_tokens: int
    images_field: str
    gold_field: str
    chat_template: str


def load_protocol(config_path: Path) -> StudentProtocol:
    config = yaml.safe_load(config_path.read_text())
    environment = EnvironmentConfig(
        environment_type=config["environment_type"],
        max_turns=config.get("max_turns"),
        environment_kwargs=config.get("environment_kwargs") or {},
        rewards=config.get("rewards") or [{"source": "environment"}],
    )
    return StudentProtocol(
        environment=environment,
        max_turn_tokens=config["rollout_max_tokens"],
        max_think_tokens=config["rollout_max_thinking_tokens"],
        max_episode_tokens=config["rollout_max_episode_tokens"],
        images_field=config["images_field"],
        gold_field=environment.environment_kwargs.get("gold_field", "boxes"),
        chat_template=config["chat_template"],
    )


def build_isolated_environment(
    protocol: StudentProtocol, sandbox_image: modal.Image, app_name: str, **sandbox_options: Any
) -> EnvironmentBase:
    """The student's environment with its cells moved to the ``modal`` backend on ``sandbox_image``, which carries the
    student image's numpy and scipy so a cell prints what it prints in a student rollout. ``sandbox_options`` (the
    ``ModalSandbox`` keywords) override ``MODAL_CELL_SANDBOX``, one cell at a time. The environment keeps one sandbox
    for every episode it plays; each episode's cells run as a user of their own in a directory of their own. Raises
    unless the sandbox confines the cell."""
    config = protocol.environment.to_env_config()
    config.pop("allow_unisolated_sandbox", None)
    config["sandbox_backend"] = "modal"
    config["sandbox_options"] = {
        "image": sandbox_image,
        "app_name": app_name,
        **MODAL_CELL_SANDBOX,
        **sandbox_options,
    }
    env = build_environment(protocol.environment.environment_type, config)
    if not env.sandbox.isolated:
        raise RuntimeError(
            f"{type(env.sandbox).__name__} does not confine a cell; teacher cells need the modal backend"
        )
    return env


def image_data_uri(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _recorded_messages(trajectory_messages: list, image_path: str) -> list[dict[str, Any]]:
    """Each message as the student's render reads it, the image bytes replaced by the slice's path, plus the turn
    flags the filter reads."""
    out = []
    for message in trajectory_messages:
        record = replace(message, images=()).to_dict(include_thinking=True)
        if message.images:
            record["images"] = [image_path]
        for flag in ("truncated", "calls_rejected", "empty"):
            if getattr(message, flag):
                record[flag] = True
        if message.refused_call_ids:
            record["refused_call_ids"] = list(message.refused_call_ids)
        out.append(record)
    return out


def episode_record(
    row: dict, protocol: StudentProtocol, attempt: Attempt, teacher: Teacher, **fields: Any
) -> dict[str, Any]:
    """A raw record with every key the selection reads and the teacher's provenance (model, backend, what its
    reasoning is, the sampling sent); ``fields`` overrides the defaults of an episode that never produced anything (a
    crash before the first turn)."""
    return {
        "image": row[protocol.images_field],
        "case_id": row["case_id"],
        "attempt": attempt.index,
        "seed": attempt.seed,
        "temperature": attempt.temperature,
        "model": teacher.model,
        "backend": teacher.backend,
        "reasoning_kind": teacher.reasoning_kind,
        "sampling": teacher.sampling,
        "tools": [],
        "messages": [],
        "final_response": None,
        "completed": False,
        "truncated": False,
        "reward": 0.0,
        "info": {},
        "turns": [],
        "visible_tokens": 0,
        "cost_usd": 0.0,
        "seconds": 0.0,
        "error": None,
        "teacher_error": None,
        "crash": None,
        **fields,
    }


def _turn_record(turn: TeacherTurn) -> dict[str, Any]:
    return {
        "finish_reason": turn.finish_reason,
        "usage": turn.usage,
        "visible_tokens": turn.visible_tokens,
        "cost_usd": turn.cost_usd,
        "reasoning_chars": len(turn.reasoning),
        "request": turn.request,
        "response": turn.response,
    }


def with_reasoning(observation: list[dict[str, Any]], reasoning: list[str]) -> list[dict[str, Any]]:
    """``observation`` with each assistant message carrying the reasoning of the teacher turn that wrote it, in order.
    Raises when the counts differ, since a reasoning block would land on the wrong turn."""
    assistants = [i for i, message in enumerate(observation) if message["role"] == "assistant"]
    if len(assistants) != len(reasoning):
        raise RuntimeError(
            f"the observation holds {len(assistants)} assistant turns but the teacher wrote {len(reasoning)}; "
            "carrying reasoning needs one assistant message per teacher turn"
        )
    out = list(observation)
    for index, text in zip(assistants, reasoning, strict=True):
        if text:
            out[index] = {**out[index], "reasoning_content": text}
    return out


def play_teacher_episode(
    env: EnvironmentBase, protocol: StudentProtocol, teacher: Teacher, row: dict, attempt: Attempt
) -> dict[str, Any]:
    """The raw record of one episode: the conversation, per-turn request and response summaries and usage, and the
    environment's grade and metrics. Never raises for the episode's own faults: a refused or failed teacher request
    sets ``error`` and ``teacher_error`` (the API's status, code, parameter and the request's shape), the spend cap
    sets ``error``, and anything else that breaks the episode sets ``crash`` to its redacted traceback."""
    image = row[protocol.images_field]
    context = {TASK_IMAGES_KEY: (image_data_uri(image),), protocol.gold_field: row[protocol.gold_field]}
    episode_ids, steps = env.reset([row["prompt"]], [context])
    episode, step = episode_ids[0], steps[0]
    tools = env.get_tools_schema()
    started = time.monotonic()
    try:
        return _play(env, protocol, teacher, row, attempt, context, episode, step, tools, started)
    finally:
        env.cleanup([episode])


def _play(
    env: EnvironmentBase,
    protocol: StudentProtocol,
    teacher: Teacher,
    row: dict,
    attempt: Attempt,
    context: dict[str, Any],
    episode: int,
    step: EnvStep,
    tools: list[dict[str, Any]],
    started: float,
) -> dict[str, Any]:
    image = row[protocol.images_field]
    turns, reasoning, generated, error, teacher_error, crash = [], [], 0, None, None, None
    try:
        for _ in range(env.max_turns):
            if step.done or generated >= protocol.max_episode_tokens:
                break
            observation = (
                with_reasoning(step.observation, reasoning) if teacher.carries_reasoning else step.observation
            )
            try:
                turn = teacher.respond(observation, tools, attempt)
            except (BudgetExhausted, TeacherRequestError) as exc:
                error = describe_exception(exc)
                teacher_error = getattr(exc, "details", None)
                break
            turns.append(_turn_record(turn))
            reasoning.append(turn.reasoning)
            generated += turn.visible_tokens
            generation = TurnGeneration(
                text=turn.text,
                tool_calls=turn.tool_calls,
                reasoning=turn.reasoning,
                tokens=turn.visible_tokens,
                finish_reason=turn.finish_reason,
            )
            step_context = step_context_from_generation(
                context, generation, last_turn=generated >= protocol.max_episode_tokens
            )
            step = env.step([episode], [turn.text], [step_context])[0]
        trajectory = step.trajectory
        if not trajectory.done:
            if error is not None:
                trajectory.info[EPISODE_ERROR_KEY] = error
            trajectory = env.finalize_truncated([episode])[0].trajectory
    except Exception:  # an episode's fault is recorded, never fatal to the run
        crash = redact(traceback.format_exc(limit=12))
        logger.warning("episode %s attempt %d crashed:\n%s", row["case_id"], attempt.index, crash)
        trajectory = env.get_trajectories([episode])[0] or step.trajectory
    return episode_record(
        row,
        protocol,
        attempt,
        teacher,
        tools=tools,
        messages=_recorded_messages(trajectory.messages, image),
        final_response=trajectory.info.get("final_response") if trajectory.info.get(COMPLETED_KEY) else None,
        completed=bool(trajectory.info.get(COMPLETED_KEY)) and crash is None,
        truncated=trajectory.truncated,
        reward=trajectory.total_reward,
        info={key: trajectory.info[key] for key in RECORDED_INFO if key in trajectory.info},
        turns=turns,
        visible_tokens=generated,
        cost_usd=sum(t["cost_usd"] for t in turns),
        seconds=round(time.monotonic() - started, 2),
        error=error,
        teacher_error=teacher_error,
        crash=crash,
    )
