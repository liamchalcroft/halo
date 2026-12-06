import asyncio
import json
import re

import numpy as np
import pytest

from medimg.env import tools
from medimg.env.causal_credit import (
    WEIGHT_BOUNDS,
    answer_logprob_gap,
    answer_target,
    causal_turn_weights,
    counterfactual_contexts,
    row_advantages,
    sham_observation,
    turn_deltas,
    turn_token_logprobs,
    validate_causal_credit,
    verified_answer,
)
from medimg.env.rewards import Answer, parse_answer
from medimg.tests.brains import synthetic_brain
from medimg.tests.test_tools import helpers_for

LESION = (150, 200, 180, 230)
CODE = "print(crop_stats(100, 120, 140, 160))\nprint(focal_anomalies(patch_size=24, top_k=3))"
# Python and numpy prints: dict reprs, a float array with numpy's trailing points, an exponent, None, negatives, and
# digits inside names that are not numbers.
OBSERVATION = (
    "{'box': [100, 120, 140, 160], 'pixels': 1600, 'mean': 0.4321, 'z_vs_head': -1.2034, 'max': 0.98}\n"
    "{'patch_size': 24, 'candidates': [{'box': [212, 236, 236, 260], 'local_z': 3.4567, 'asymmetry': None}, "
    "{'box': [48, 300, 72, 324], 'local_z': -12.5, 'asymmetry': 0.0}]}\n"
    "[0.1234 0.5    1.     ] 1e-06 float32 x2 count=7"
)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?(?!\w)")


def numbers(text: str) -> list[str]:
    return NUMBER.findall(text)


def number_format(text: str) -> tuple:
    whole, _, rest = text.lstrip("-").partition(".")
    fraction = re.match(r"\d*", rest).group(0) if "." in text else None
    exponent = re.search(r"[eE][-+]?\d+$", text)
    has_fraction = bool(fraction)
    return (
        text.startswith("-"),
        len(whole),
        fraction is not None and len(fraction),
        exponent.group(0) if exponent else None,
        has_fraction and whole == "0",
    )


def skeleton(text: str) -> str:
    return re.sub(r"\d", "#", text)


# sham_observation


def test_sham_keeps_every_non_digit_character_and_the_length():
    sham = sham_observation(OBSERVATION, CODE, seed=0)
    assert len(sham) == len(OBSERVATION)
    assert skeleton(sham) == skeleton(OBSERVATION)
    assert "float32 x2" in sham and "None" in sham


def test_sham_redraws_each_number_in_its_own_format_and_keeps_the_code_literals():
    real, sham = numbers(OBSERVATION), numbers(sham_observation(OBSERVATION, CODE, seed=0))
    assert len(real) == len(sham)
    echoed = set(numbers(CODE))
    for r, s in zip(real, sham, strict=True):
        assert number_format(r) == number_format(s), (r, s)
        if r in echoed:
            assert s == r
    assert sham_observation(OBSERVATION, CODE, seed=0).startswith("{'box': [100, 120, 140, 160]")
    # Every slice value at this seed came out redrawn: none of the multi-digit ones survives.
    slice_values = [r for r in real if r not in echoed and len(r.replace("-", "").replace(".", "")) > 2]
    assert slice_values
    redrawn = {s for r, s in zip(real, sham, strict=True) if r in slice_values}
    assert not redrawn & set(slice_values)


def test_sham_depends_on_the_observation_only_through_its_format():
    other = (
        OBSERVATION.replace("0.4321", "0.9876")
        .replace("-1.2034", "-7.0001")
        .replace("3.4567", "1.0002")
        .replace("1600", "9999")
        .replace("212, 236", "401, 377")
    )
    assert other != OBSERVATION
    assert sham_observation(other, CODE, seed=3) == sham_observation(OBSERVATION, CODE, seed=3)


def test_sham_is_deterministic_in_its_seed():
    assert sham_observation(OBSERVATION, CODE, seed=11) == sham_observation(OBSERVATION, CODE, seed=11)
    assert sham_observation(OBSERVATION, CODE, seed=11) != sham_observation(OBSERVATION, CODE, seed=12)


@pytest.mark.parametrize("lesions", [(), (LESION,)])
def test_sham_of_real_helper_output_matches_its_format(lesions):
    helpers = helpers_for(synthetic_brain(lesions=lesions, noise=0.03))
    code = "print(crop_stats(150, 200, 180, 230))\nprint(symmetry_diff())\nprint(focal_anomalies())"
    observation = "\n".join(
        str(result)
        for result in (
            helpers["crop_stats"](150, 200, 180, 230),
            helpers["symmetry_diff"](),
            helpers["focal_anomalies"](),
        )
    )
    sham = sham_observation(observation, code, seed=5)
    assert skeleton(sham) == skeleton(observation)
    assert [number_format(n) for n in numbers(sham)] == [number_format(n) for n in numbers(observation)]
    assert sham != observation


def test_sham_of_an_output_without_numbers_is_unchanged():
    assert sham_observation(tools.NO_OUTPUT, "x = 1", seed=0) == tools.NO_OUTPUT


# causal_turn_weights


def search_mass(weights, tokens, answer_turn) -> float:
    return float(np.dot(weights[:answer_turn], tokens[:answer_turn]))


@pytest.mark.parametrize("seed", range(40))
def test_weights_conserve_token_mass_within_bounds_and_follow_delta(seed):
    rng = np.random.default_rng(seed)
    turns = int(rng.integers(3, 9))
    answer_turn = turns - 1
    tokens = rng.integers(0, 600, turns).tolist()
    tokens[0] = max(tokens[0], 1)
    deltas = rng.normal(0, 1, turns).tolist()
    weights = causal_turn_weights(deltas, tokens, answer_turn, temperature=float(rng.uniform(0.05, 2)))
    assert search_mass(weights, tokens, answer_turn) == pytest.approx(sum(tokens[:answer_turn]), rel=1e-12)
    assert all(WEIGHT_BOUNDS[0] <= w <= WEIGHT_BOUNDS[1] for w in weights)
    assert weights[answer_turn] == 1.0
    order = np.argsort(deltas[:answer_turn], kind="stable")
    assert np.all(np.diff(np.asarray(weights[:answer_turn])[order]) >= -1e-12)


def test_weights_hold_the_mass_when_one_turn_scores_far_below_the_others():
    # exp(-2000) underflows to 0: the solve must still lift the heavy turn to carry the mass.
    tokens, deltas = [900, 10, 50], [-1000.0, 1000.0, 0.0]
    weights = causal_turn_weights(deltas, tokens, 2, temperature=0.5)
    assert search_mass(weights, tokens, 2) == pytest.approx(910, rel=1e-12)
    assert weights[1] == WEIGHT_BOUNDS[1]
    assert WEIGHT_BOUNDS[0] < weights[0] < 1


def test_weights_saturate_at_both_bounds_when_the_mass_allows():
    tokens = [100, 100, 100, 100, 50]
    weights = causal_turn_weights([-50.0, -50.0, 50.0, 50.0, None], tokens, 4, temperature=1.0)
    assert weights == [0.5, 0.5, 1.5, 1.5, 1.0]


def test_equal_deltas_give_uniform_weights():
    assert causal_turn_weights([0.3, 0.3, 0.3, None], [120, 40, 300, 80], 3, temperature=0.1) == [1.0] * 4


def test_one_search_turn_keeps_weight_one():
    assert causal_turn_weights([2.5, None], [200, 60], 1, temperature=0.1) == [1.0, 1.0]


@pytest.mark.parametrize("answer_turn", [None, 0])
def test_no_search_turn_gives_uniform_weights(answer_turn):
    assert causal_turn_weights([None, None, None], [10, 20, 30], answer_turn, temperature=1.0) == [1.0] * 3


def test_search_turns_without_tokens_give_uniform_weights():
    assert causal_turn_weights([1.0, -1.0, None], [0, 0, 30], 2, temperature=1.0) == [1.0] * 3


def test_a_higher_temperature_moves_less_credit():
    tokens, deltas = [100, 100, 100, 40], [0.0, 0.2, 0.5, None]
    sharp = causal_turn_weights(deltas, tokens, 3, temperature=0.1)
    flat = causal_turn_weights(deltas, tokens, 3, temperature=10.0)
    assert np.ptp(flat[:3]) < np.ptp(sharp[:3])


# row_advantages


def test_positive_advantage_moves_credit_and_keeps_the_trained_mass():
    tokens = [100, 300, 50, 80]
    weights = causal_turn_weights([0.1, 0.9, -0.4, None], tokens, 3, temperature=2.0)
    rows = row_advantages(0.8, weights)
    assert rows == pytest.approx([0.8 * w for w in weights])
    assert len(set(rows[:3])) == 3
    assert float(np.dot(rows, tokens)) == pytest.approx(0.8 * sum(tokens), rel=1e-12)


@pytest.mark.parametrize("advantage", [0.0, -0.7])
def test_non_positive_advantage_is_uniform(advantage):
    weights = causal_turn_weights([0.1, 0.9, -0.4, None], [100, 300, 50, 80], 3, temperature=0.2)
    assert row_advantages(advantage, weights) == [advantage] * 4


# answer_target and answer_logprob_gap


def test_answer_target_round_trips_through_the_grader():
    answer = Answer(np.array([[150.0, 200.0, 180.0, 230.0], [10.5, 20.0, 40.0, 60.0]]), np.array([0.9, 0.35]), True)
    text = answer_target(answer)
    assert text.startswith("```json\n") and text.endswith("\n```")
    assert '"box": [150, 200, 180, 230]' in text and "10.5" in text
    parsed = parse_answer(text)
    np.testing.assert_array_equal(parsed.boxes, answer.boxes)
    np.testing.assert_array_equal(parsed.confidences, answer.confidences)
    assert parsed.search_complete


def test_answer_target_of_an_empty_answer():
    text = answer_target(Answer(np.zeros((0, 4)), np.zeros(0), True))
    assert text == '```json\n{"boxes": [], "search_complete": true}\n```'


def test_logprob_gap_is_the_gap_of_per_token_means():
    assert answer_logprob_gap([-0.1, -0.3], [-0.5, -0.7]) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="2 tokens after the real observation and 1"):
        answer_logprob_gap([-0.1, -0.3], [-0.5])


# turn_deltas, against a fake server

TAIL = [91, 92, 93]
TOOLS = [{"type": "function", "function": {"name": "python", "parameters": {}}}]


class FakeServer:
    """Answers ``/tokenize`` with :data:`TAIL` and the chat route with ``logprob(messages)`` on each of y*'s tokens,
    recording every request; ``fail`` makes the chat route raise."""

    def __init__(self, logprob, fail: bool = False):
        self.logprob, self.fail, self.requests = logprob, fail, []

    async def post(self, path: str, body: dict) -> dict:
        self.requests.append((path, body))
        if path == "/tokenize":
            return {"tokens": TAIL, "count": len(TAIL)}
        if self.fail:
            raise RuntimeError("http://fake/v1/chat/completions answered 503: overloaded")
        value = self.logprob(body["messages"][:-1])
        prefix = [None, {"7": {"logprob": -0.3, "rank": 1}}]
        return {"prompt_logprobs": prefix + [{str(t): {"logprob": value, "rank": 1}} for t in TAIL]}


def call_turn(code: str) -> dict:
    call = {"id": "c", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


EPISODE = [
    {"role": "system", "content": "Read the slice."},
    {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "data:x"}}, {"type": "text", "text": "Go"}],
    },
    call_turn("print(crop_stats(150, 200, 180, 230))"),
    {
        "role": "tool",
        "content": "{'box': [150, 200, 180, 230], 'mean': 0.4321}",
        "tool_call_id": "c",
        "name": "python",
    },
    call_turn("print(focal_anomalies())"),
    {"role": "tool", "content": "{'local_z': 3.4567, 'asymmetry': None}", "tool_call_id": "c", "name": "python"},
    {"role": "assistant", "content": "```json\n{}\n```"},
]
REAL = {EPISODE[3]["content"]: 0.3, EPISODE[5]["content"]: 0.1}


def real_observation_logprob(messages: list[dict]) -> float:
    """-1 plus 0.3 when the first real observation is in context and 0.1 for the second."""
    return -1.0 + sum(REAL.get(m["content"], 0.0) for m in messages if m["role"] == "tool")


def test_each_search_turn_scores_the_gap_its_own_observation_makes():
    server = FakeServer(real_observation_logprob)
    deltas = asyncio.run(turn_deltas(server.post, EPISODE, TOOLS, "y*", {"reasoning_effort": "low"}))
    assert deltas == pytest.approx([0.3, 0.1])
    chats = [body for path, body in server.requests if path == "/v1/chat/completions"]
    assert len(chats) == 4 and server.requests[0] == ("/tokenize", {"prompt": "y*", "add_special_tokens": False})
    for body in chats:
        assert body["messages"][-1] == {"role": "assistant", "content": "y*"}
        assert (body["prompt_logprobs"], body["max_tokens"], body["reasoning_effort"]) == (0, 1, "low")
        assert body["add_generation_prompt"] is False and body["continue_final_message"] is True
        assert body["tools"] == TOOLS


def test_token_logprobs_keep_each_token_per_turn_and_their_mean_gap_is_delta():
    class PerToken(FakeServer):
        async def post(self, path, body):
            reply = await super().post(path, body)
            if "prompt_logprobs" in reply:
                rows = reply["prompt_logprobs"][-len(TAIL) :]
                for k, row in enumerate(rows):
                    row[next(iter(row))]["logprob"] += 0.01 * k
            return reply

    tokens, real, sham = asyncio.run(
        turn_token_logprobs(PerToken(real_observation_logprob).post, EPISODE, TOOLS, "y*", {})
    )
    assert tokens == TAIL
    assert [len(r) for r in real] == [len(s) for s in sham] == [len(TAIL), len(TAIL)]
    assert real[0] == pytest.approx([-0.7, -0.69, -0.68]) and sham[0] == pytest.approx([-1.0, -0.99, -0.98])
    assert [answer_logprob_gap(r, s) for r, s in zip(real, sham, strict=True)] == pytest.approx(
        asyncio.run(turn_deltas(PerToken(real_observation_logprob).post, EPISODE, TOOLS, "y*", {}))
    )
    assert [np.mean(r) - np.mean(s) for r, s in zip(real, sham, strict=True)] == pytest.approx([0.3, 0.1])


def test_the_sham_replaces_only_turn_ts_observations_and_keeps_the_action_echo():
    (real0, sham0), (real1, sham1) = counterfactual_contexts(EPISODE)
    assert real0 == EPISODE[:4] and real1 == EPISODE[:6]
    assert sham0[:3] == EPISODE[:3] and sham1[:5] == EPISODE[:5]
    assert sham0[3]["content"].startswith("{'box': [150, 200, 180, 230], 'mean': 0.")
    assert sham0[3]["content"] != EPISODE[3]["content"]
    assert skeleton(sham1[5]["content"]) == skeleton(EPISODE[5]["content"])
    assert counterfactual_contexts(EPISODE) == counterfactual_contexts(EPISODE)


def test_an_episode_that_answered_first_has_no_search_turn_to_score():
    server = FakeServer(real_observation_logprob)
    assert asyncio.run(turn_deltas(server.post, [EPISODE[0], EPISODE[1], EPISODE[6]], None, "y*", {})) == []
    assert [path for path, _ in server.requests] == ["/tokenize"]


def test_a_prompt_that_does_not_end_on_y_stars_tokens_raises():
    class Shifted(FakeServer):
        async def post(self, path, body):
            reply = await super().post(path, body)
            if "prompt_logprobs" in reply:
                reply["prompt_logprobs"][-1] = {"5": {"logprob": -0.1}}
            return reply

    with pytest.raises(ValueError, match="not y\\*'s"):
        asyncio.run(turn_deltas(Shifted(real_observation_logprob).post, EPISODE, None, "y*", {}))


@pytest.mark.parametrize(
    "setting, match",
    [
        (("sometimes", None, 0.1, "own", True), "causal_credit must be one of"),
        (("log", None, 0.1, "own", True), "needs causal_credit_server_url"),
        (("train", "http://s", 0.0, "own", True), "finite and positive"),
        (("train", "http://s", 0.1, "label", True), "causal_credit_target"),
        (("train", "http://s", 0.1, "own", False), "tools: false"),
    ],
)
def test_malformed_causal_credit_settings_are_refused(setting, match):
    with pytest.raises(ValueError, match=match):
        validate_causal_credit(*setting)


def test_off_needs_no_server():
    validate_causal_credit("off", None, 0.1, "own", True)


# verified_answer

GOLD_XYWH = [[150, 200, 30, 30]]


def boxed(*boxes_and_confidences) -> Answer:
    boxes, confidences = zip(*boxes_and_confidences, strict=True)
    return Answer(np.array(boxes, float), np.array(confidences, float), True)


def test_the_verified_answer_keeps_only_the_true_positives_in_the_answers_order():
    false_box, true_box = (300, 300, 330, 330), (152, 202, 182, 232)
    kept = verified_answer(boxed((false_box, 0.9), (true_box, 0.4), ((10, 10, 20, 20), 0.2)), GOLD_XYWH)
    assert kept.boxes.tolist() == [list(true_box)] and kept.confidences.tolist() == [0.4] and kept.search_complete


def test_the_verified_answer_matches_as_the_scorer_does_greedily_by_confidence():
    """Both boxes clear IoU 0.30 on the one lesion; the scorer gives it to the more confident box, though the other
    overlaps it more, and the answer's order puts the less confident box first."""
    exact, loose = LESION, (155, 205, 190, 240)
    kept = verified_answer(boxed((exact, 0.3), (loose, 0.8)), GOLD_XYWH)
    assert kept.boxes.tolist() == [list(loose)] and kept.confidences.tolist() == [0.8]


def test_the_verified_answer_matches_at_the_scorers_iou_of_030():
    """Strips of the lesion's top: 10 of its 30 rows is IoU 1/3, 8 rows 0.27."""
    assert verified_answer(boxed(((150, 200, 180, 210), 0.9)), GOLD_XYWH) is not None
    assert verified_answer(boxed(((150, 200, 180, 208), 0.9)), GOLD_XYWH) is None


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        (boxed(((165, 215, 195, 245), 0.9)), GOLD_XYWH),
        (boxed((LESION, 0.9)), []),
        (Answer(np.zeros((0, 4)), np.zeros(0), True), GOLD_XYWH),
    ],
    ids=["off-target", "lesion-free", "empty"],
)
def test_an_answer_without_a_true_positive_has_no_verified_answer(answer, gold):
    assert verified_answer(answer, gold) is None
