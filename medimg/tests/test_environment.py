"""The brain_localiser environment through Halo's protocol. Needs the Halo image and Linux (the local sandbox backend):
``whitehalo shell -- python -m pytest medimg/tests/test_environment.py -q`` from the repository root."""

import asyncio
import base64
import hashlib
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
from halo.environments.episodes.episode_scoring import EpisodeScoringMixin
from halo.environments.registry import build_environment
from medimg.env import environment, tools
from medimg.env.environment import BrainLocaliserEnvironment, decode_slice
from medimg.tests.brains import synthetic_brain

LESION = (150, 200, 180, 230)


def data_uri(image: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def row_context(lesion: bool = True) -> dict:
    image = synthetic_brain(lesions=(LESION,) if lesion else ())
    return {TASK_IMAGES_KEY: (data_uri(image),), "boxes": [[150, 200, 30, 30]] if lesion else []}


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


def build(**kwargs):
    options = {"sandbox_backend": "local", "allow_unisolated_sandbox": True, **kwargs}
    config = EnvironmentConfig(environment_type="brain_localiser", environment_kwargs=options)
    return build_environment("brain_localiser", config.to_env_config())


@pytest.fixture(autouse=True)
def _no_credentials(monkeypatch):
    for name in environment.CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def env():
    built = build()
    yield built
    built.close()


def run_episode(env, turns, lesion: bool = True):
    ids, _ = env.reset(["Report any lesions on this slice."], [row_context(lesion)])
    step = None
    for action, context in turns:
        step = env.step(ids, [action], [context])[0]
    return ids[0], step


def found_lesion_after(env, code: str):
    """An episode that runs ``code`` and then answers the lesion exactly (outcome 1)."""
    return run_episode(env, [("", tool_turn(code)), (answer([LESION]), {"token_ids": [0] * 3})])[1]


def test_registered_name_builds_the_image_environment(env):
    assert isinstance(env, BrainLocaliserEnvironment) and env.TAKES_IMAGES
    assert env.max_turns == BrainLocaliserEnvironment.DEFAULT_MAX_TURNS == 8


def test_executed_close_inspection_earns_outcome_and_evidence(env):
    step = found_lesion_after(env, "print(crop_stats(140, 190, 190, 240))\nprint(img[200:230, 150:180].mean())")
    info = step.trajectory.info
    assert info["inspections"] == [[0, "crop_stats", 140, 190, 190, 240], [0, "slice", 150, 200, 180, 230]]
    assert step.trajectory.total_reward == pytest.approx(1.0)
    assert info["turn_credit"]["u"] == [2.0, 1.0]
    assert info["turn_credit"]["weights"] == pytest.approx([2.0 * 10 / 17, 1.0 * 10 / 17])
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/r_out"] == 1.0 and metrics["outcome/r_evidence"] == 1.0
    assert metrics["outcome/turn_credit_mean"] == 1.5 and metrics["outcome/turn_credit_max"] == 2.0
    assert metrics[SOLVE_RATE_KEY] == 1.0


def test_answer_without_evidence_keeps_the_outcome_share(env):
    _, step = run_episode(env, [(answer([LESION]), {})])
    assert step.trajectory.total_reward == pytest.approx(0.98)


def test_outcome_only_arm_scores_the_outcome():
    arm_a = build(outcome_weight=1.0, evidence_weight=0.0)
    _, step = run_episode(arm_a, [(answer([LESION]), {})])
    assert step.trajectory.total_reward == pytest.approx(1.0)
    arm_a.close()


def test_the_tool_free_arm_offers_no_tool_builds_no_sandbox_and_grades_the_answer_alike():
    config = EnvironmentConfig(environment_type="brain_localiser", max_turns=1, environment_kwargs={"tools": False})
    direct = build_environment("brain_localiser", config.to_env_config())
    assert direct.get_tools_schema() == [] and direct.sandbox is None
    assert direct.system_prompt == environment.DIRECT_SYSTEM_PROMPT and "`python`" not in direct.system_prompt
    _, step = run_episode(direct, [(answer([LESION]), {})])
    assert step.done and step.trajectory.total_reward == pytest.approx(0.98)
    direct.close()


def test_the_tool_arm_prompt_is_the_one_the_localiser_was_trained_on():
    assert environment.SYSTEM_PROMPT.startswith(environment.DIRECT_SYSTEM_PROMPT.split("\n\n")[0])
    assert hashlib.sha256(environment.SYSTEM_PROMPT.encode()).hexdigest() == (
        "20ba1a945f7140a83f2b16509ad5f19949950916d7f607bcd9aae7343f124839"
    )


def test_weights_above_one_are_refused():
    with pytest.raises(ValueError, match="above 1"):
        build(outcome_weight=0.9, evidence_weight=0.2)


@pytest.mark.parametrize(
    "code",
    [
        "crop_stats(100, 150, 230, 280)",  # enlarged around the lesion
        "crop_stats(0, 0, 480, 480)",  # whole frame
        "if False:\n    crop_stats(150, 200, 180, 230)",  # dead code
        "crop_stats(150, 200, 180, 230)\n1 / 0",  # the cell fails
        "x = 150\ncrop_stats(x, 200, x + 30, 230)",  # computed bounds
    ],
)
def test_inspections_that_are_not_executed_close_looks_earn_no_evidence(env, code):
    step = found_lesion_after(env, code)
    assert step.trajectory.total_reward == pytest.approx(0.98)


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("import math", "Error: imports are limited to numpy"),
        ("crop_stats(150, 200, 180, 230)\nraise SystemExit(0)", "Error: the name 'SystemExit'"),
        ("img = np.random.rand(480, 480)\nimg[200:230, 150:180]", "Error: the cell rebinds img"),
        ("crop_stats = window\ncrop_stats(150, 200, 180, 230)", "Error: the cell rebinds crop_stats"),
    ],
)
def test_refused_cell_is_a_tool_error_that_earns_nothing(env, code, message):
    step = found_lesion_after(env, code)
    assert step.trajectory.messages[-2].content.startswith(message)
    assert step.trajectory.info["inspections"] == []
    assert step.trajectory.info["turn_credit"]["u"] == [0.5, 1.0]
    assert step.trajectory.total_reward == pytest.approx(0.98)
    assert env.rollout_metrics(step.trajectory)["outcome/guard_refusals"] == 1.0


def test_gold_boxes_never_reach_the_sandbox(env):
    episode, _ = run_episode(env, [("", tool_turn("print(1)"))])
    session = env._sessions[episode]
    assert {"frame.json", "radlib.py", "slice.b64"} <= set(session.list_files())
    assert set(json.loads(session.read_file("frame.json"))) == {"panels", "shape"}
    scan = "import os\nprint([f for f in os.listdir('.') if os.path.isfile(f) and '[150, 200, ' + '30, 30]' in open(f).read()])"
    assert session.run(scan, language="python").stdout.strip() == "[]"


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
    step = found_lesion_after(env, "print(1)")
    assert step.trajectory.info["inspections"] == []
    assert step.trajectory.total_reward == pytest.approx(0.98)
    assert env.rollout_metrics(step.trajectory)["outcome/uncredited_reads"] == 2.0


def test_runtime_log_can_only_withdraw_credit(env, monkeypatch):
    monkeypatch.setattr(environment.tools, "parse_cell_output", lambda stdout, nonce: tools.CellOutcome("", True, ()))
    step = found_lesion_after(env, "crop_stats(150, 200, 180, 230)")
    assert step.trajectory.info["inspections"] == []
    assert step.trajectory.total_reward == pytest.approx(0.98)
    assert env.rollout_metrics(step.trajectory)["outcome/credited_unlogged"] == 1.0


def test_coverage_and_turn_credit_do_not_change_the_reward(env):
    close = "crop_stats(150, 200, 180, 230)"
    searched = close + "\nsymmetry_diff()\ncrop_stats(250, 150, 380, 320)\ncrop_stats(100, 60, 230, 180)"
    narrow, wide = found_lesion_after(env, close), found_lesion_after(env, searched)
    narrow_metrics, wide_metrics = env.rollout_metrics(narrow.trajectory), env.rollout_metrics(wide.trajectory)
    assert wide_metrics["outcome/coverage"] > narrow_metrics["outcome/coverage"]
    assert narrow.trajectory.total_reward == wide.trajectory.total_reward == pytest.approx(1.0)


def test_loop_tiling_earns_no_coverage(env):
    tiling = "for y in range(0, 480, 60):\n    for x in range(0, 480, 60):\n        crop_stats(x, y, x + 60, y + 60)"
    step = found_lesion_after(env, tiling)
    metrics = env.rollout_metrics(step.trajectory)
    assert step.trajectory.info["inspections"] == []
    assert metrics["outcome/coverage"] == 0.0 and metrics["outcome/uncredited_reads"] == 64.0
    assert step.trajectory.total_reward == pytest.approx(0.98)


def test_negative_answer_pays_in_full_only_after_both_sides_are_examined(env):
    _, bare = run_episode(env, [(answer([]), {})], lesion=False)
    _, examined = run_episode(env, [("", tool_turn("symmetry_diff()")), (answer([]), {})], lesion=False)
    assert bare.trajectory.total_reward == pytest.approx(0.98 * 0.5)
    assert examined.trajectory.total_reward == pytest.approx(0.98)
    assert env.rollout_metrics(bare.trajectory)["outcome/empty_answer_examined"] == 0.0
    assert env.rollout_metrics(examined.trajectory)["outcome/empty_answer_examined"] == 1.0


def test_an_unconfined_sandbox_is_refused_unless_the_run_opts_in(caplog):
    with pytest.raises(ValueError, match="allow_unisolated_sandbox"):
        build(allow_unisolated_sandbox=False)
    with caplog.at_level("WARNING"):
        build().close()
    assert "without confinement" in caplog.text


@pytest.mark.parametrize("name", ["HF_TOKEN", "WHITECIRCLE_API_KEY", "MODAL_TOKEN_SECRET"])
def test_unisolated_sandbox_is_refused_when_a_credential_is_present(monkeypatch, name):
    monkeypatch.setenv(name, "x")
    with pytest.raises(ValueError, match=name):
        build()


@pytest.fixture
def factory_kwargs(monkeypatch):
    """``build_cell_sandbox`` returns the keywords it would build Halo's backend with."""
    monkeypatch.setattr(environment, "build_sandbox", lambda **kwargs: kwargs)


def test_modal_options_keep_a_named_image_and_pass_other_backends_through(monkeypatch, factory_kwargs):
    assert environment.build_cell_sandbox("local", None, {"cpu": 2}) == {"backend": "local", "url": None, "cpu": 2}
    assert environment.build_cell_sandbox("modal", None, {"image": "registry/tag"}) == {
        "backend": "modal",
        "url": None,
        **environment.MODAL_CELL_SANDBOX,
        "image": "registry/tag",
    }
    monkeypatch.setattr(environment, "build_modal_image", lambda: "built")
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "modal")
    assert environment.build_cell_sandbox(None, None, None) == {
        "backend": None,
        "url": None,
        **environment.MODAL_CELL_SANDBOX,
        "image": "built",
    }


def test_modal_cells_default_to_one_quarter_core_and_512_mib_and_a_run_overrides_them(factory_kwargs):
    resolved = environment.build_cell_sandbox("modal", None, {"image": "x", "cpu": 1.0, "memory_mb": 2048})
    assert resolved == {
        "backend": "modal",
        "url": None,
        "image": "x",
        "cpu": 1.0,
        "memory_mb": 2048,
        "memory_limit_mb": 512,
        "compile_memory_limit_mb": 512,
    }
    assert environment.build_cell_sandbox("modal", None, {"image": "x"})["cpu"] == 0.25


@pytest.mark.parametrize(("backend", "url"), [("modal", None), ("remote", "http://sandbox"), ("bubblewrap", None)])
def test_drop_privileges_is_refused_off_the_local_backend(backend, url):
    with pytest.raises(ValueError, match="drop_privileges"):
        environment.build_cell_sandbox(backend, url, {"drop_privileges": True})


def test_a_zero_turn_truncated_episode_grades_zero_with_finite_metrics(env):
    ids, _ = env.reset(["Report any lesions on this slice."], [row_context()])
    step = env.finalize_truncated(ids)[0]
    assert step.done and step.truncated
    assert step.trajectory.total_reward == 0.0
    assert step.trajectory.info["turn_credit"] == {"u": [], "tokens": [], "weights": []}
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/turn_credit_mean"] == metrics["outcome/turn_credit_max"] == 0.0
    assert all(np.isfinite(value) for value in metrics.values())


def test_only_the_turn_before_the_cap_carries_the_last_turn_notice(env):
    env.max_turns = 3
    cell = "print(crop_stats(140, 190, 190, 240))"
    ids, _ = env.reset(["Report any lesions on this slice."], [row_context(True)])
    first = env.step(ids, [""], [tool_turn(cell)])[0]
    assert environment.LAST_TURN_NOTICE not in first.trajectory.messages[-1].content
    second = env.step(ids, [""], [tool_turn(cell)])[0]
    assert second.trajectory.messages[-1].content.endswith(environment.LAST_TURN_NOTICE)
    assert not second.done


def test_settlement_time_is_logged_per_episode(env, monkeypatch):
    async def slow_settle(self, episode_ids):
        await asyncio.sleep(0.05)

    monkeypatch.setattr(EpisodeScoringMixin, "settle_async", slow_settle)
    episode_id, step = run_episode(
        env, [("", tool_turn("print(crop_stats(140, 190, 190, 240))")), (answer([LESION]), {})]
    )
    asyncio.run(env.settle_async([episode_id]))
    assert env.rollout_metrics(step.trajectory)["outcome/settle_seconds"] >= 0.05
