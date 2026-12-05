"""The brain_localiser environment through Halo's protocol. Needs the Halo image and Linux (the local sandbox backend):
``whitehalo shell -- python -m pytest medimg/tests/test_environment.py -q`` from the repository root."""

import asyncio
import base64
import hashlib
import io
import json
import re
import sys
import zlib
from typing import get_args

import numpy as np
import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")
if not sys.platform.startswith("linux"):
    pytest.skip("the local sandbox backend needs Linux", allow_module_level=True)

from PIL import Image

from halo.configs.grpo_environmental import EPISTEMIC_HINTS_KEY, TURN_ADVANTAGE_WEIGHTS_KEY, EnvironmentConfig
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY, TASK_IMAGES_KEY
from halo.environments.episodes.episode_scoring import EpisodeScoringMixin
from halo.environments.registry import build_environment
from medimg.env import environment, epistemic, rewards, tools
from medimg.env.causal_credit import answer_target, causal_turn_weights
from medimg.env.environment import BrainLocaliserEnvironment
from medimg.eval import eval_run
from medimg.tests.brains import synthetic_brain
from medimg.tests.test_causal_credit import FakeServer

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


def answer(boxes, confidence: float = 1.0) -> str:
    payload = {"boxes": [{"box": list(b), "confidence": confidence} for b in boxes], "search_complete": True}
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
        "35088bce3038d8c69a9256c0e6bc89cae1f219c794601eb66b8e7d6c0c6bf51c"
    )
    assert "focal_anomalies(patch_size=24, top_k=6, box=None)" in environment.SYSTEM_PROMPT
    assert "whether its coordinates are written out or computed" in environment.SYSTEM_PROMPT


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
        "try:\n    threshold_regions('a', 1.0, box=(150, 200, 180, 230))\nexcept Exception:\n    pass",  # never read
    ],
)
def test_inspections_that_are_not_executed_close_looks_earn_no_evidence(env, code):
    step = found_lesion_after(env, code)
    assert step.trajectory.total_reward == pytest.approx(0.98)


@pytest.mark.parametrize(
    "code",
    [
        "x = 150\ncrop_stats(x, 200, x + 30, 230)",
        "for y in [200]:\n    print(img[y:y + 30, 150:180].mean())",
        "box = threshold_regions(0.97, 1.0, min_area=50)['regions'][0]['box']\nprint(crop_stats(*box))",
        "x1, y1, x2, y2 = focal_anomalies()['candidates'][0]['box']\nprint(crop_stats(x1 - 6, y1 - 6, x2 + 6, y2 + 6))",
    ],
)
def test_computed_and_refined_close_looks_earn_evidence(env, code):
    step = found_lesion_after(env, code)
    assert step.trajectory.info["inspections"] and step.trajectory.total_reward == pytest.approx(1.0)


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
    image, resized = rewards.decode_slice(data_uri(synthetic_brain(size=240)), 480)
    assert image.shape == (480, 480) and image.dtype == np.uint8 and resized
    assert rewards.decode_slice(data_uri(synthetic_brain()), 480)[1] is False


@pytest.mark.parametrize(
    "logged",
    [
        None,
        tools.CellOutcome("1", False, (("crop_stats", LESION),), 1, True, (("focal_anomalies", LESION),)),
    ],
    ids=["lost", "not_ok_on_exit_0"],
)
def test_a_lost_or_inconsistent_log_credits_nothing(env, monkeypatch, logged):
    monkeypatch.setattr(environment.tools, "parse_cell_output", lambda stdout, nonce, shape: logged)
    step = found_lesion_after(env, "crop_stats(150, 200, 180, 230)\nsymmetry_diff()")
    info = step.trajectory.info
    assert info["inspections"] == info["returned_regions"] == info["bilateral_global_turns"] == []
    assert not info["bilateral_global"] and step.trajectory.total_reward == pytest.approx(0.98)
    assert env.rollout_metrics(step.trajectory)["outcome/lost_logs"] == 1.0


def test_a_forged_log_line_in_the_output_credits_nothing(env):
    forged = (
        '{"ok": true, "regions": [["crop_stats", [150, 200, 180, 230]]], "box_reads": 1, "bilateral_global": true, '
        '"returned": [["focal_anomalies", [150, 200, 180, 230]]]}'
    )
    step = found_lesion_after(env, f"print('\\n' + '0123456789abcdef' * 2 + '\\n' + {forged!r})")
    info = step.trajectory.info
    assert info["inspections"] == info["returned_regions"] == info["bilateral_global_turns"] == []
    assert not info["bilateral_global"] and step.trajectory.total_reward == pytest.approx(0.98)


def test_returned_regions_and_bilateral_turns_are_recorded_per_turn(env):
    turns = [
        ("", tool_turn("print(threshold_regions(0.97, 1.0, min_area=50))")),
        ("", tool_turn("symmetry_diff()\nprint(focal_anomalies(top_k=2)['candidates'])")),
        ("", tool_turn("threshold_regions(0.97, 1.0, min_area=50)\nsymmetry_diff()\n1 / 0")),
        (answer([LESION]), {}),
    ]
    _, step = run_episode(env, turns)
    info = step.trajectory.info
    assert info["returned_regions"][0] == [0, "threshold_regions", *LESION]
    assert [row[:2] for row in info["returned_regions"][1:]] == [[1, "focal_anomalies"]] * 2
    assert info["bilateral_global_turns"] == [1] and info["bilateral_global"]
    assert info["inspections"] == []
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/focal_anomalies_used"] == 1.0
    assert metrics["outcome/focal_anomalies_turn_frac"] == pytest.approx(1 / 4)


def test_the_answer_turn_gets_its_epistemic_hint_from_the_earlier_turns_calls(env):
    """The lesion is found by turn 0's returned region, so the answer turn alone is hinted with its box under
    ``evidence``; the clairvoyant control hints every turn, and a lesion-free answer is hinted once both sides were
    compared."""
    turns = [
        ("", tool_turn("print(threshold_regions(0.97, 1.0, min_area=50))")),
        ("", tool_turn("print(crop_stats(10, 10, 40, 40))")),
        (answer([LESION]), {"token_ids": [0] * 3}),
    ]
    step = run_episode(env, turns)[1]
    hints = step.trajectory.info[EPISTEMIC_HINTS_KEY]
    found = epistemic.evidence_hint(np.array([LESION], float), {0})
    assert "[150, 200, 180, 230]" in found and found.endswith(epistemic.NON_DISCLOSURE_NOTICE)
    assert hints["evidence"] == [None, None, found]
    assert hints["all_turns"] == [epistemic.clairvoyant_hint(np.array([LESION], float))] * 3
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["epistemic/gated_turns_complete_frac"] == pytest.approx(1 / 3)
    assert metrics["epistemic/gated_turns_partial_frac"] == 0.0
    assert metrics["outcome/focal_anomalies_used"] == metrics["outcome/focal_anomalies_turn_frac"] == 0.0
    negative = [("", tool_turn("symmetry_diff()")), (answer([]), {"token_ids": [0] * 3})]
    hints = run_episode(env, negative, lesion=False)[1].trajectory.info[EPISTEMIC_HINTS_KEY]
    assert hints["evidence"] == [None, f"{epistemic.EXAMINED_NEGATIVE_HINT} {epistemic.NON_DISCLOSURE_NOTICE}"]


def test_coverage_and_turn_credit_do_not_change_the_reward(env):
    close = "crop_stats(150, 200, 180, 230)"
    searched = close + "\nsymmetry_diff()\ncrop_stats(250, 150, 380, 320)\ncrop_stats(100, 60, 230, 180)"
    narrow, wide = found_lesion_after(env, close), found_lesion_after(env, searched)
    narrow_metrics, wide_metrics = env.rollout_metrics(narrow.trajectory), env.rollout_metrics(wide.trajectory)
    assert wide_metrics["outcome/coverage"] > narrow_metrics["outcome/coverage"]
    assert narrow.trajectory.total_reward == wide.trajectory.total_reward == pytest.approx(1.0)


def test_loop_tiling_earns_only_the_capped_regions(env):
    tiling = "for y in range(0, 480, 60):\n    for x in range(0, 480, 60):\n        crop_stats(x, y, x + 60, y + 60)"
    step = found_lesion_after(env, tiling)
    metrics = env.rollout_metrics(step.trajectory)
    assert step.trajectory.info["inspections"] == [[0, "crop_stats", x, 0, x + 60, 60] for x in range(0, 360, 60)]
    assert metrics["outcome/logged_regions"] == 64.0 and metrics["outcome/uncredited_reads"] == 58.0
    assert step.trajectory.total_reward == pytest.approx(0.98)


def test_the_answer_confidence_is_calibrated_against_its_match():
    calibrated, uncalibrated = build(), build(calibration_weight=0.0)
    turns = [(answer([LESION], confidence=0.5), {})]
    step = run_episode(calibrated, turns)[1]
    metrics = calibrated.rollout_metrics(step.trajectory)
    assert metrics["outcome/r_out"] == 1.0 and metrics["outcome/brier_score"] == pytest.approx(0.25)
    assert metrics["outcome/r_out_cal"] == pytest.approx(1.0 - 0.15 * 0.25)
    assert step.trajectory.total_reward == pytest.approx(0.98 * (1.0 - 0.15 * 0.25))
    assert run_episode(uncalibrated, turns)[1].trajectory.total_reward == pytest.approx(0.98)
    calibrated.close()
    uncalibrated.close()


def test_unexamined_negative_credit_reaches_the_score():
    stingy = build(unexamined_negative_credit=0.2)
    _, bare = run_episode(stingy, [(answer([]), {})], lesion=False)
    assert bare.trajectory.total_reward == pytest.approx(0.98 * 0.2)
    stingy.close()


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


def first_observation(tool_observations: str, code: str) -> tuple[str, list]:
    """What the model reads of ``code``'s cell under ``tool_observations``, and the inspections it credited."""
    built = build(tool_observations=tool_observations)
    ids, _ = built.reset(["Report any lesions on this slice."], [row_context(True)])
    trajectory = built.step(ids, [""], [tool_turn(code)])[0].trajectory
    built.close()
    return trajectory.messages[-1].content, trajectory.info["inspections"]


def test_sham_observations_redraw_the_cells_numbers_in_their_format_and_keep_the_codes_own_literals():
    code = "print(140)\nprint(crop_stats(140, 190, 190, 240))"
    real, real_reads = first_observation("real", code)
    sham, sham_reads = first_observation("sham", code)
    assert sham != real and re.sub(r"\d", "0", sham) == re.sub(r"\d", "0", real)
    assert real.startswith("140\n") and sham.startswith("140\n")
    assert sham == first_observation("sham", code)[0]
    assert sham_reads == real_reads == [[0, "crop_stats", 140, 190, 190, 240]]


def test_empty_observations_withhold_the_output_while_the_cell_still_runs_and_is_credited():
    observation, reads = first_observation("empty", "print(crop_stats(140, 190, 190, 240))")
    assert observation == environment.WITHHELD_OBSERVATION
    assert reads == [[0, "crop_stats", 140, 190, 190, 240]]


def test_a_withheld_observation_still_carries_the_last_turn_notice():
    built = build(tool_observations="empty")
    built.max_turns = 2
    ids, _ = built.reset(["Report any lesions on this slice."], [row_context(True)])
    step = built.step(ids, [""], [tool_turn("print(1)")])[0]
    assert (
        step.trajectory.messages[-1].content == f"{environment.WITHHELD_OBSERVATION}\n\n{environment.LAST_TURN_NOTICE}"
    )
    built.close()


def test_tool_observations_off_the_literal_or_without_tools_are_refused():
    with pytest.raises(ValueError, match="must be one of"):
        build(tool_observations="shuffled")
    with pytest.raises(ValueError, match="tools: false has none"):
        build(tools=False, tool_observations="sham")
    assert get_args(environment.ToolObservations) == eval_run.TOOL_OBSERVATIONS


def test_settlement_time_is_logged_per_episode(env, monkeypatch):
    async def slow_settle(self, episode_ids):
        await asyncio.sleep(0.05)

    monkeypatch.setattr(EpisodeScoringMixin, "settle_async", slow_settle)
    episode_id, step = run_episode(
        env, [("", tool_turn("print(crop_stats(140, 190, 190, 240))")), (answer([LESION]), {})]
    )
    asyncio.run(env.settle_async([episode_id]))
    assert env.rollout_metrics(step.trajectory)["outcome/settle_seconds"] >= 0.05


# causal_credit

CAUSAL_TURNS = [
    ("", tool_turn("print(crop_stats(140, 190, 190, 240))", tokens=40)),
    ("", tool_turn("print(focal_anomalies())", tokens=120)),
    (answer([LESION]), {"token_ids": [0] * 30}),
]


def digit_logprob(messages: list[dict]) -> float:
    """A fake answer log-prob that moves with the digits of the context's observations."""
    digits = sum(int(c) for m in messages if m["role"] == "tool" for c in m["content"] if c.isdigit())
    return -1.0 - (digits % 89) / 100


def credited(monkeypatch, server: FakeServer, turns=CAUSAL_TURNS, **kwargs):
    """One episode of ``turns`` settled with ``causal_credit`` scored against ``server``: its trajectory and metrics."""
    monkeypatch.setattr(environment, "json_poster", lambda session, url: server.post)
    env = build(causal_credit_server_url="http://fake:8000", **kwargs)
    episode_id, step = run_episode(env, turns)
    asyncio.run(env.settle_async([episode_id]))
    metrics = env.rollout_metrics(step.trajectory)
    env.close()
    return step.trajectory, metrics


def chat_requests(server: FakeServer) -> list[dict]:
    return [body for path, body in server.requests if path == "/v1/chat/completions"]


def test_causal_credit_off_makes_no_request_and_writes_nothing(env, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("causal_credit: off reached the server")

    monkeypatch.setattr(environment.aiohttp, "ClientSession", refuse)
    monkeypatch.setattr(environment, "json_poster", refuse)
    episode_id, step = run_episode(env, CAUSAL_TURNS)
    asyncio.run(env.settle_async([episode_id]))
    assert TURN_ADVANTAGE_WEIGHTS_KEY not in step.trajectory.info and "causal_credit" not in step.trajectory.info
    assert not [name for name in env.rollout_metrics(step.trajectory) if "causal" in name]


def test_causal_credit_train_writes_mass_conserving_weights_from_the_scored_gaps(monkeypatch):
    server = FakeServer(digit_logprob)
    trajectory, metrics = credited(monkeypatch, server, causal_credit="train", causal_credit_temperature=0.02)
    deltas = trajectory.info["causal_credit"]["delta"]
    weights = trajectory.info[TURN_ADVANTAGE_WEIGHTS_KEY]
    assert len(deltas) == 2 and deltas[0] != deltas[1]
    assert weights == causal_turn_weights([*deltas, None], [40, 120, 30], 2, temperature=0.02)
    assert 40 * weights[0] + 120 * weights[1] == pytest.approx(160) and weights[2] == 1.0
    assert metrics["outcome/causal_scored"] == 1.0
    assert metrics["outcome/causal_delta_mean"] == pytest.approx(np.mean(deltas))
    assert metrics["outcome/causal_delta_std"] == pytest.approx(np.std(deltas))
    requests = chat_requests(server)
    assert len(requests) == 4
    own = answer_target(rewards.parse_answer(answer([LESION])))
    assert all(body["messages"][-1]["content"] == own for body in requests)
    assert requests[0]["messages"][0] == {"role": "system", "content": environment.SYSTEM_PROMPT}
    assert requests[0]["tools"][0]["function"]["name"] == "python"


def test_causal_credit_log_scores_and_logs_but_leaves_training_alone(monkeypatch):
    trajectory, metrics = credited(monkeypatch, FakeServer(digit_logprob), causal_credit="log")
    assert TURN_ADVANTAGE_WEIGHTS_KEY not in trajectory.info
    assert len(trajectory.info["causal_credit"]["weights"]) == 3
    assert metrics["outcome/causal_scored"] == 1.0 and "outcome/causal_delta_std" in metrics


def test_a_server_failure_keeps_uniform_credit_and_logs_it_unscored(monkeypatch):
    trajectory, metrics = credited(monkeypatch, FakeServer(digit_logprob, fail=True), causal_credit="train")
    assert TURN_ADVANTAGE_WEIGHTS_KEY not in trajectory.info
    assert metrics["outcome/causal_scored"] == 0.0 and "outcome/causal_delta_mean" not in metrics


def test_the_gold_target_scores_the_gold_boxes_at_full_confidence(monkeypatch):
    server = FakeServer(digit_logprob)
    credited(monkeypatch, server, causal_credit="log", causal_credit_target="gold")
    gold = answer_target(rewards.Answer(np.array([LESION], float), np.ones(1), True))
    assert all(body["messages"][-1]["content"] == gold for body in chat_requests(server))


def test_an_episode_that_answers_without_searching_sends_nothing(monkeypatch):
    server = FakeServer(digit_logprob)
    trajectory, metrics = credited(monkeypatch, server, turns=CAUSAL_TURNS[-1:], causal_credit="train")
    assert server.requests == [] and TURN_ADVANTAGE_WEIGHTS_KEY not in trajectory.info
    assert "outcome/causal_scored" not in metrics


def test_causal_credit_without_a_server_url_is_refused():
    with pytest.raises(ValueError, match="needs causal_credit_server_url"):
        build(causal_credit="train")


def test_the_verified_target_scores_the_answers_true_positives_alone(monkeypatch):
    server = FakeServer(digit_logprob)
    turns = [*CAUSAL_TURNS[:2], (answer([(300, 300, 330, 330), LESION], confidence=0.7), {"token_ids": [0] * 30})]
    trajectory, metrics = credited(
        monkeypatch, server, turns=turns, causal_credit="train", causal_credit_target="verified"
    )
    verified = answer_target(rewards.Answer(np.array([LESION], float), np.array([0.7]), True))
    assert all(body["messages"][-1]["content"] == verified for body in chat_requests(server))
    assert len(trajectory.info[TURN_ADVANTAGE_WEIGHTS_KEY]) == 3
    assert metrics["outcome/causal_verified_fallback"] == 0.0


def test_a_verified_answer_without_a_true_positive_keeps_uniform_credit_and_says_so(monkeypatch):
    server = FakeServer(digit_logprob)
    turns = [*CAUSAL_TURNS[:2], (answer([(300, 300, 330, 330)]), {"token_ids": [0] * 30})]
    trajectory, metrics = credited(
        monkeypatch, server, turns=turns, causal_credit="train", causal_credit_target="verified"
    )
    assert server.requests == [] and TURN_ADVANTAGE_WEIGHTS_KEY not in trajectory.info
    assert metrics["outcome/causal_verified_fallback"] == 1.0 and "outcome/causal_scored" not in metrics


def test_shuffled_credit_weights_the_turns_by_a_permutation_of_their_own_gaps(monkeypatch):
    """Four search turns of distinct gaps and token counts: the weights are those of the permuted gaps, which differ
    from the unshuffled weights, and the token mass is conserved exactly as under own."""
    cells = ["print(crop_stats(140, 190, 190, 240))", "print(focal_anomalies())", "print(window(0.5, 0.2))"]
    cells.append("print(crop_stats(300, 300, 330, 330))")
    tokens = [40, 120, 60, 80]
    turns = [("", tool_turn(cell, tokens=n)) for cell, n in zip(cells, tokens, strict=True)]
    turns.append((answer([LESION]), {"token_ids": [0] * 30}))
    own, _ = credited(monkeypatch, FakeServer(digit_logprob), turns=turns, causal_credit="train")
    shuffled, metrics = credited(
        monkeypatch, FakeServer(digit_logprob), turns=turns, causal_credit="train", causal_credit_target="own_shuffled"
    )
    deltas, credited_deltas = shuffled.info["causal_credit"]["delta"], shuffled.info["causal_credit"]["credited_delta"]
    assert deltas == own.info["causal_credit"]["delta"] and len(set(deltas)) == 4
    assert sorted(credited_deltas) == sorted(deltas) and credited_deltas != deltas
    weights = shuffled.info[TURN_ADVANTAGE_WEIGHTS_KEY]
    assert weights == causal_turn_weights([*credited_deltas, None], [*tokens, 30], 4, temperature=0.1)
    assert weights != own.info[TURN_ADVANTAGE_WEIGHTS_KEY]
    assert sum(w * n for w, n in zip(weights, tokens, strict=False)) == pytest.approx(sum(tokens))
    assert metrics["outcome/causal_scored"] == 1.0
    assert metrics["outcome/causal_weight_std"] == pytest.approx(np.std(weights[:4]))
    at_bound = sum(min(abs(w - 0.5), abs(w - 1.5)) < 1e-9 for w in weights[:4]) / 4
    assert metrics["outcome/causal_weight_clipped_frac"] == pytest.approx(at_bound) and 0 < at_bound < 1


def sampled_hint_episode(fraction: float, turns, lesion: bool = True, **kwargs):
    env = build(sampled_hint_fraction=fraction, **kwargs)
    step = run_episode(env, turns, lesion)[1]
    env.close()
    return step


FOUND_TURNS = [
    ("", tool_turn("print(threshold_regions(0.97, 1.0, min_area=50))")),
    ("", tool_turn("print(crop_stats(10, 10, 40, 40))")),
    (answer([LESION]), {"token_ids": [0] * 3}),
]


def test_a_sampled_hint_follows_each_tool_output_once_the_evidence_gate_fires():
    step = sampled_hint_episode(1.0, FOUND_TURNS)
    found = epistemic.evidence_hint(np.array([LESION], float), {0})
    observations = [m.content for m in step.trajectory.messages if m.role == "tool"]
    assert len(observations) == 2 and all(o.endswith(f"\n\n{found}") for o in observations)
    assert step.trajectory.info["sampled_hints"] == [[0, found], [1, found]]
    assert step.trajectory.info[EPISTEMIC_HINTS_KEY]["evidence"] == [None, None, found]
    metrics = sampled_hint_episode(1.0, FOUND_TURNS).trajectory.info["epistemic_metrics"]
    assert metrics["sampled_hint_episode"] == metrics["sampled_hint_shown"] == 1.0
    assert metrics["sampled_hint_turns_complete_frac"] == pytest.approx(2 / 3)


def test_no_sampled_hint_before_the_gate_fires_or_off_the_drawn_share():
    unfound = [("", tool_turn("print(crop_stats(10, 10, 40, 40))")), (answer([LESION]), {"token_ids": [0] * 3})]
    step = sampled_hint_episode(1.0, unfound)
    assert not any(epistemic.NON_DISCLOSURE_NOTICE in m.content for m in step.trajectory.messages if m.role == "tool")
    assert step.trajectory.info["epistemic_metrics"]["sampled_hint_shown"] == 0.0
    off = sampled_hint_episode(0.0, FOUND_TURNS)
    assert not any(epistemic.NON_DISCLOSURE_NOTICE in m.content for m in off.trajectory.messages if m.role == "tool")
    assert "sampled_hint_episode" not in off.trajectory.info["epistemic_metrics"]


def test_the_sampled_hint_is_drawn_by_the_slice_so_a_group_is_hinted_whole():
    draw = zlib.crc32(row_context(True)[TASK_IMAGES_KEY][0].encode()) / 2**32
    for fraction, drawn in ((draw, False), (min(draw + 1e-6, 1.0), True)):
        for _ in range(2):
            assert sampled_hint_episode(fraction, FOUND_TURNS).trajectory.info["sampled_hint"] is drawn


def test_incomplete_evidence_cases_reach_the_trained_hint_and_the_sampled_one():
    step = sampled_hint_episode(1.0, FOUND_TURNS, evidence_hint_cases="incomplete")
    assert step.trajectory.info[EPISTEMIC_HINTS_KEY]["evidence"] == [None, None, None]
    assert step.trajectory.info["sampled_hints"] == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"evidence_hint_cases": "partial"}, "evidence_hint_cases must be one of"),
        ({"sampled_hint_fraction": 1.5}, "sampled_hint_fraction"),
        ({"sampled_hint_fraction": 0.5, "tools": False}, "tools: false has none"),
        ({"causal_credit_target": "shuffled"}, "causal_credit_target must be one of"),
    ],
)
def test_hint_and_credit_settings_off_their_range_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build(**kwargs)
