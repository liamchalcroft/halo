"""The brain_localiser environment through Halo's protocol. Needs the Halo image and Linux (the local sandbox backend):
``whitehalo shell -- python -m pytest medimg/tests/test_environment.py -q`` from the repository root."""

import base64
import io
import json
import sys

import numpy as np
import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")
if not sys.platform.startswith("linux"):
    pytest.skip("the local sandbox backend needs Linux", allow_module_level=True)

from PIL import Image

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY, TASK_IMAGES_KEY
from halo.environments.registry import build_environment
from medimg.env import environment, tools
from medimg.env.environment import BrainLocaliserEnvironment, decode_slice
from medimg.tests.brains import synthetic_brain

LESION = (150, 200, 180, 230)


def data_uri(image: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def row_context() -> dict:
    return {TASK_IMAGES_KEY: (data_uri(synthetic_brain(lesions=(LESION,))),), "boxes": [[150, 200, 30, 30]]}


def tool_turn(code: str, tokens: int = 7) -> dict:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "python", "arguments": json.dumps({"code": code})},
    }
    return {"tool_calls": [call], "token_ids": [0] * tokens}


def answer(boxes) -> str:
    payload = {"boxes": [{"box": list(b), "confidence": 0.8} for b in boxes], "search_complete": True}
    return f"```json\n{json.dumps(payload)}\n```"


@pytest.fixture
def env():
    config = EnvironmentConfig(environment_type="brain_localiser", environment_kwargs={"sandbox_backend": "local"})
    built = build_environment("brain_localiser", config.to_env_config())
    yield built
    built.close()


def run_episode(env, turns):
    ids, _ = env.reset(["Report any lesions on this slice."], [row_context()])
    step = None
    for action, context in turns:
        step = env.step(ids, [action], [context])[0]
    return ids[0], step


def test_registered_name_builds_the_image_environment(env):
    assert isinstance(env, BrainLocaliserEnvironment) and env.TAKES_IMAGES
    assert env.max_turns == BrainLocaliserEnvironment.DEFAULT_MAX_TURNS


def test_grounded_answer_earns_the_gated_outcome(env):
    episode, step = run_episode(
        env,
        [
            ("", tool_turn("print(crop_stats(140, 190, 190, 240))\nprint(img[200:230, 150:180].mean())")),
            (answer([LESION]), {"token_ids": [0] * 3}),
        ],
    )
    assert step.done
    info = step.trajectory.info
    assert info["inspections"] == [[0, "crop_stats", 140, 190, 190, 240], [0, "slice", 150, 200, 180, 230]]
    assert step.trajectory.total_reward == pytest.approx(1.0)
    assert info["turn_credit"]["u"] == [2.0, 1.0]
    assert info["turn_credit"]["weights"] == pytest.approx([2.0 * 10 / 17, 1.0 * 10 / 17])
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/grounded_fraction"] == 1.0
    assert metrics[SOLVE_RATE_KEY] == 1.0
    assert "reward/coverage" in metrics


def test_gold_boxes_never_reach_the_sandbox(env):
    episode, _ = run_episode(env, [("", tool_turn("print(1)"))])
    session = env._sessions[episode]
    assert {"frame.json", "radlib.py", "slice.b64"} <= set(session.list_files())
    assert set(json.loads(session.read_file("frame.json"))) == {"panels", "shape"}
    scan = "import os\nprint([f for f in os.listdir('.') if os.path.isfile(f) and '[150, 200, ' + '30, 30]' in open(f).read()])"
    assert session.run(scan, language="python").stdout.strip() == "[]"


def test_ungrounded_answer_keeps_no_credit_at_gamma_zero(env):
    _, step = run_episode(env, [(answer([LESION]), {})])
    metrics = env.rollout_metrics(step.trajectory)
    assert step.trajectory.total_reward == 0.0
    assert metrics["outcome/r_out"] == pytest.approx(1.0) and metrics["outcome/r_gated"] == 0.0


def test_refused_cell_is_an_errored_turn(env):
    _, step = run_episode(env, [("", tool_turn("import os")), (answer([]), {})])
    assert step.trajectory.messages[-2].content.startswith("Error: only")
    assert step.trajectory.info["turn_credit"]["u"] == [0.5, 1.0]
    assert env.rollout_metrics(step.trajectory)["outcome/guard_refusals"] == 1.0


def test_a_row_without_gold_boxes_is_refused(env):
    ids, _ = env.reset(["Report any lesions."], [{TASK_IMAGES_KEY: row_context()[TASK_IMAGES_KEY]}])
    with pytest.raises(ValueError, match="context_fields"):
        env.step(ids, [answer([])], [{}])


def test_decode_slice_resizes_to_the_display_frame():
    image, resized = decode_slice(data_uri(synthetic_brain(size=240)), 480)
    assert image.shape == (480, 480) and image.dtype == np.uint8 and resized
    assert decode_slice(data_uri(synthetic_brain()), 480)[1] is False


def test_forged_runtime_log_has_no_effect_on_the_reward(env, monkeypatch):
    forged = tools.CellOutcome("1", True, (("crop_stats", LESION), ("crop_stats", (140, 190, 190, 240))))
    monkeypatch.setattr(environment.tools, "parse_cell_output", lambda stdout, nonce: forged)
    _, step = run_episode(env, [("", tool_turn("print(1)")), (answer([LESION]), {})])
    assert step.trajectory.info["inspections"] == []
    assert step.trajectory.total_reward == 0.0
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/uncredited_reads"] == 2.0 and metrics["outcome/credited_unlogged"] == 0.0


def test_loop_tiling_earns_no_coverage(env):
    tiling = "for y in range(0, 480, 60):\n    for x in range(0, 480, 60):\n        crop_stats(x, y, x + 60, y + 60)"
    _, step = run_episode(env, [("", tool_turn(tiling)), (answer([]), {})])
    metrics = env.rollout_metrics(step.trajectory)
    assert step.trajectory.info["inspections"] == []
    assert metrics["outcome/coverage"] == 0.0 and metrics["reward/coverage"] == 0.0
    assert metrics["outcome/uncredited_reads"] == 64.0


def test_failing_cell_credits_nothing(env):
    _, step = run_episode(env, [("", tool_turn("crop_stats(140, 190, 190, 240)\n1 / 0")), (answer([LESION]), {})])
    assert step.trajectory.messages[-2].content.startswith("Error (line 2): ZeroDivisionError")
    assert step.trajectory.info["inspections"] == []
    assert step.trajectory.total_reward == 0.0
    assert step.trajectory.info["turn_credit"]["u"] == [0.5, 1.0]
