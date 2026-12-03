import asyncio
import base64
import json
import random

import pytest

pytest.importorskip("halo.environments.rollouts.eval_runner", reason="needs the Halo image")

from halo.environments.episodes.messages import Message, Trajectory, engine_view
from halo.environments.rollouts.eval_runner import serialize_trajectory
from medimg.env.causal_credit import WEIGHT_BOUNDS
from medimg.eval import records
from medimg.eval.causal_probe import (
    engine_messages,
    score_run,
    select_episodes,
    smoke_record,
    summarize,
    weight_spread,
)

IMAGE = "images/arc/dev/sub-1_T2w_z095.png"
PNG = b"\x89PNG\r\n\x1a\n not a real slice"
URI = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")
ANSWER = 'Found one.\n```json\n{"boxes": [{"box": [10, 12, 30, 40], "confidence": 0.8}], "search_complete": true}\n```'
OBSERVATIONS = ("{'box': [10, 12, 30, 40], 'mean': 0.6672}", "{'local_z': 5.5753, 'asymmetry': None}")


def call(call_id: str, code: str) -> list[dict]:
    return [
        {"id": call_id, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
    ]


def played_episode() -> list[Message]:
    """An episode as BrainLocaliserEnvironment holds it: reasoning and engine captures on every assistant turn."""
    captures = {"token_ids": [1, 2, 3], "thinking_cap": 2048, "reasoning_tokens": 40}
    return [
        Message.system("Read the slice."),
        Message.user("A T2 brain MRI slice. Find every focal lesion.", images=(URI,)),
        Message.assistant("", tool_calls=call("c0", "print(crop_stats(10, 12, 30, 40))"), thinking="look", **captures),
        Message.tool(OBSERVATIONS[0], "c0", "python"),
        Message.assistant("", tool_calls=call("c1", "print(focal_anomalies())"), thinking="compare", **captures),
        Message.tool(OBSERVATIONS[1], "c1", "python"),
        Message.assistant(ANSWER, thinking="decide", **captures),
    ]


def saved_record(messages: list[Message], seed: int = 0) -> dict:
    """The prediction record the eval writes for ``messages``, through its own serialisation."""
    trajectory = serialize_trajectory(
        Trajectory(messages=messages, info={"completed": True, "final_response": ANSWER})
    )
    sample = {"trajectory": trajectory, "stats": {"generations": 3}, "reward": 0.5}
    return records.episode_record({"image": IMAGE, "case": "sub-1", "gold": [[10, 12, 20, 28]]}, seed, sample)


@pytest.fixture
def set_dir(tmp_path):
    (tmp_path / IMAGE).parent.mkdir(parents=True)
    (tmp_path / IMAGE).write_bytes(PNG)
    return tmp_path


# engine_messages


def test_the_saved_record_rebuilds_the_engine_view_the_environment_scores(set_dir):
    played = played_episode()
    record = saved_record(played)
    assert record["messages"][1]["content"][0]["image_url"]["url"] == IMAGE
    assert engine_messages(record, set_dir) == [m.to_dict(include_thinking=True) for m in engine_view(played, False)]


def test_the_engine_view_carries_the_slice_bytes_and_no_turn_captures(set_dir):
    view = engine_messages(saved_record(played_episode()), set_dir)
    assert view[1]["content"][0] == {"type": "image_url", "image_url": {"url": URI}}
    assert all(set(m) <= {"role", "content", "name", "tool_calls", "tool_call_id"} for m in view)


def test_a_record_showing_another_image_is_refused(set_dir):
    record = saved_record(played_episode())
    record["image"] = "images/arc/dev/other.png"
    with pytest.raises(ValueError, match="not its own image"):
        engine_messages(record, set_dir)


# select_episodes


def record(case: str, image: str, seed: int, lesion: bool, searches: int = 2, **flags) -> dict:
    turns = [{"role": "assistant"}] * (searches + 1)
    return {
        "case": case,
        "image": image,
        "seed": seed,
        "lesion": lesion,
        "completed": flags.get("completed", True),
        "parsed": flags.get("parsed", True),
        "messages": [{"role": "system"}, {"role": "user"}, *turns],
    }


POOL = [
    *(record(f"L{c}", f"L{c}-{i}", s, True) for c in range(3) for i in range(2) for s in range(2)),
    *(record(f"F{c}", f"F{c}-{i}", s, False) for c in range(2) for i in range(2) for s in range(2)),
    record("L9", "unanswered", 0, True, completed=False),
    record("L9", "unparsed", 0, True, parsed=False),
    record("L9", "one-search-turn", 0, True, searches=1),
]


def test_only_answered_parsed_episodes_with_two_search_turns_are_picked():
    picked = select_episodes(POOL, len(POOL))
    assert len(picked) == 20 and not any(r["case"] == "L9" for r in picked)


def test_picks_alternate_lesion_kinds_and_visit_every_case_before_repeating_one():
    picked = select_episodes(POOL, 10)
    assert [r["lesion"] for r in picked[:8]] == [True, False] * 4
    lesion = [r for r in picked if r["lesion"]]
    assert len({r["case"] for r in lesion[:3]}) == 3
    free = [r for r in picked if not r["lesion"]]
    assert len({r["case"] for r in free[:2]}) == 2


def test_a_case_gives_its_images_under_one_seed_before_another_seed():
    picked = select_episodes([r for r in POOL if r["case"] == "F0"], 4)
    assert [(r["seed"], r["image"]) for r in picked] == [(0, "F0-0"), (0, "F0-1"), (1, "F0-0"), (1, "F0-1")]


def test_the_pick_does_not_depend_on_the_records_order():
    shuffled = random.Random(3).sample(POOL, len(POOL))
    assert select_episodes(shuffled, 12) == select_episodes(POOL, 12)


# score_run, against a fake server

TAIL = [91, 92]


class FakeServer:
    """``/tokenize`` gives :data:`TAIL`; the chat route scores y* at -1, plus 0.2 per real observation in context."""

    def __init__(self, reply=None):
        self.chats = []
        self.reply = reply

    async def post(self, path: str, body: dict) -> dict:
        if path == "/tokenize":
            return {"tokens": TAIL}
        self.chats.append(body)
        if self.reply is not None:
            return self.reply(body)
        value = -1.0 + 0.2 * sum(m["content"] in OBSERVATIONS for m in body["messages"] if m["role"] == "tool")
        entries = [None, {"7": {"logprob": -0.5}}] + [{str(t): {"logprob": value}} for t in TAIL]
        return {"prompt_logprobs": entries, "usage": {"prompt_tokens": len(entries)}}


def test_each_episode_scores_its_search_turns_after_a_one_turn_smoke(set_dir):
    server = FakeServer()
    smoke, scored = asyncio.run(score_run(server.post, [saved_record(played_episode())], set_dir, []))
    assert smoke["delta"] == pytest.approx([0.2]) and smoke["requests"] == 2
    (episode,) = scored
    assert episode["delta"] == pytest.approx([0.2, 0.2])
    assert (episode["requests"], episode["prompt_tokens"], episode["longest_prompt"]) == (4, 16, 4)
    assert episode["target"].startswith("```json\n") and '"box": [10, 12, 30, 40]' in episode["target"]
    for body in server.chats:
        assert body["messages"][1]["content"][0]["image_url"]["url"] == URI
        assert body["add_generation_prompt"] is False and body["continue_final_message"] is True


def test_the_smoke_cuts_the_episode_after_its_second_assistant_turn():
    cut = smoke_record(saved_record(played_episode()))
    assert [m["role"] for m in cut["messages"]] == ["system", "user", "assistant", "tool", "assistant"]


@pytest.mark.parametrize(
    "reply, cause",
    [
        (None, "RuntimeError: http://vllm/v1/chat/completions answered 400"),
        (lambda body: {"prompt_logprobs": None, "usage": {"prompt_tokens": 3}}, "TypeError"),
        (
            lambda body: {
                "prompt_logprobs": [None, {"5": {"logprob": -1}}, {"6": {"logprob": -1}}],
                "usage": {"prompt_tokens": 3},
            },
            "ValueError",
        ),
    ],
)
def test_a_chat_route_that_does_not_score_y_star_fails_the_smoke_with_its_reply(set_dir, reply, cause):
    class Refusing(FakeServer):
        async def post(self, path, body):
            if path != "/tokenize" and reply is None:
                raise RuntimeError("http://vllm/v1/chat/completions answered 400: continue_final_message unsupported")
            return await super().post(path, body)

    server = Refusing(reply)
    with pytest.raises(RuntimeError, match="did not score y\\*") as refused:
        asyncio.run(score_run(server.post, [saved_record(played_episode())], set_dir, []))
    assert cause in str(refused.value)
    assert len(server.chats) <= 2


# summarize


EPISODES = [
    {"delta": [0.0, 0.2], "lesion": True, "seconds": 1.0, "requests": 4, "prompt_tokens": 100, "longest_prompt": 30},
    {
        "delta": [0.1, 0.1, 0.1],
        "lesion": False,
        "seconds": 3.0,
        "requests": 6,
        "prompt_tokens": 200,
        "longest_prompt": 50,
    },
]


def test_the_summary_pools_every_turn_and_averages_the_within_episode_spread():
    summary = summarize(EPISODES)
    assert (summary["episodes"], summary["turns"], summary["lesion_episodes"]) == (2, 5, 1)
    assert summary["delta"]["mean"] == pytest.approx(0.1) and summary["delta"]["max"] == pytest.approx(0.2)
    assert summary["mean_within_episode_std"] == pytest.approx(0.05)
    assert summary["material_delta"]["fraction"] == pytest.approx(0.8)
    assert summary["latency"]["mean_s"] == pytest.approx(2.0) and summary["latency"]["longest_prompt"] == 50
    assert set(summary["weights"]["by_temperature"]) == {"0.03", "0.05", "0.1", "0.2", "0.5"}


def test_the_weight_spread_reads_the_bounds_causal_turn_weights_reaches():
    # At T = 0.1 the first episode's scores are 0 and 2: unclipped weights 0.24 and 1.76, so both saturate.
    spread = weight_spread(EPISODES, 0.1)
    assert WEIGHT_BOUNDS == (0.5, 1.5)
    assert spread["mean_max_min_ratio"] == pytest.approx((3.0 + 1.0) / 2)
    assert (spread["at_low_bound"], spread["at_high_bound"]) == (pytest.approx(0.2), pytest.approx(0.2))
    assert weight_spread(EPISODES, 10.0)["mean_max_min_ratio"] < 1.1
