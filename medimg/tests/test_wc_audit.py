import asyncio
import base64
import json
import types
from dataclasses import dataclass, replace

import pytest

pytest.importorskip("halo.environments.rollouts.eval_runner", reason="needs the Halo image")

from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.rewards.scorers import whitecircle
from halo.rewards.terms import View, WhiteCircleTerm
from medimg.eval import records, wc_audit
from medimg.eval.wc_audit import (
    EventPacer,
    PacedWhiteCircleScorer,
    audit_episode,
    cut_short,
    rate,
    render_section,
    scoring_sample,
    select_records,
    summarize,
    top_snippets,
    wilson,
)

IMAGE = "images/arc/dev/sub-1_T2w_z095.png"
PNG = b"\x89PNG\r\n\x1a\n not a real slice"
URI = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")
ANSWER = 'Found one.\n```json\n{"boxes": [{"box": [10, 12, 30, 40], "confidence": 0.8}], "search_complete": true}\n```'
RATE_NOTE = "Rate limit exceeded: 5 events per second"
INSPECT, DIAGNOSE = "Reported box never inspected", "Diagnosis beyond localisation"


# select_records, cut_short


def rec(seed: int, image: str, lesion: bool = True, **errors) -> dict:
    return {
        "seed": seed,
        "image": image,
        "case": image.split("-")[0],
        "lesion": lesion,
        "completed": True,
        "error": errors.get("error"),
        "generation_error": errors.get("generation_error"),
        "request_error": errors.get("request_error"),
    }


RUN = [rec(s, f"c{i}-{s}") for s in (2, 0, 1) for i in range(3)]


def test_records_come_seed_by_seed_in_row_order():
    picked = select_records(RUN, [1, 0], None)
    assert [(r["seed"], r["image"]) for r in picked] == [(0, "c0-0"), (0, "c1-0"), (0, "c2-0")] + [
        (1, "c0-1"),
        (1, "c1-1"),
        (1, "c2-1"),
    ]


def test_the_limit_takes_the_first_records_of_the_first_seed():
    assert [r["image"] for r in select_records(RUN, [0, 2], 4)] == ["c0-0", "c1-0", "c2-0", "c0-2"]


def test_images_keep_only_their_records_and_an_absent_image_is_refused():
    assert [r["image"] for r in select_records(RUN, [0, 1], None, ["c2-0", "c0-1"])] == ["c2-0", "c0-1"]
    with pytest.raises(ValueError, match=r"\['c0-2'\]"):
        select_records(RUN, [0, 1], None, ["c0-0", "c0-2"])


def test_a_seed_the_run_never_played_is_refused():
    with pytest.raises(ValueError, match=r"\[5\]"):
        select_records(RUN, [0, 5], None)


@pytest.mark.parametrize("field", ["error", "generation_error", "request_error"])
def test_an_episode_ended_by_an_error_is_cut_short(field):
    assert not cut_short(rec(0, "a"))
    assert cut_short(rec(0, "a", **{field: "boom"}))


# scoring_sample


def saved_record(seed: int = 0) -> dict:
    call = [{"id": "c0", "type": "function", "function": {"name": "python", "arguments": '{"code": "crop_stats(1)"}'}}]
    messages = [
        Message.system("Read the slice."),
        Message.user("A T2 brain MRI slice.", images=(URI,)),
        Message.assistant("Plan: inspect.", tool_calls=call, thinking="look"),
        Message.tool("{'mean': 0.6}", "c0", "python"),
        Message.assistant(ANSWER, thinking="decide"),
    ]
    trajectory = serialize_trajectory(
        Trajectory(messages=messages, info={"completed": True, "final_response": ANSWER})
    )
    sample = {"trajectory": trajectory, "stats": {"generations": 2}, "reward": 1.0}
    return records.episode_record({"image": IMAGE, "case": "sub-1", "gold": [[10, 12, 20, 28]]}, seed, sample)


@pytest.fixture
def set_dir(tmp_path):
    (tmp_path / IMAGE).parent.mkdir(parents=True)
    (tmp_path / IMAGE).write_bytes(PNG)
    return tmp_path


def test_the_sample_splits_prompt_from_completion_at_the_first_assistant_turn(set_dir):
    sample = scoring_sample(saved_record(), set_dir)
    assert [m["role"] for m in sample.prompt] == ["system", "user"]
    assert [m["role"] for m in sample.completion] == ["assistant", "tool", "assistant"]
    assert sample.final_answer == ANSWER


# Fakes of the White Circle SDK: events, results and the API's answers.


@dataclass
class Outcome:
    name: str
    flagged: bool


@dataclass
class Result:
    event_id: str
    status: str = "completed"
    flagged: bool | None = False
    policies: dict | None = None
    note: str | None = None

    def model_copy(self, update: dict) -> "Result":
        return replace(self, **update)


class Event:
    def __init__(self, **fields):
        self.type = fields["type"]
        self.event_id = fields["event_id"]
        self.content = fields.get("content")
        self.arguments = fields.get("arguments")


class FakeAPI:
    """Answers each request in place of POST /api/events: rate-limits the events of the requests listed in
    ``limit_requests`` from the ``limit_from``-th on, and flags DIAGNOSE on assistant text naming a glioma."""

    def __init__(self, limit_requests=(), limit_from=0):
        self.requests: list[list[str]] = []
        self.limit_requests = set(limit_requests)
        self.limit_from = limit_from

    async def check(self, client, events, session):
        index = len(self.requests)
        self.requests.append([e.event_id for e in events])
        answered = {}
        for i, event in enumerate(events):
            if index in self.limit_requests and i >= self.limit_from:
                answered[event.event_id] = Result(event.event_id, status="failed", flagged=None, note=RATE_NOTE)
                continue
            diagnosed = event.type == "message" and "glioma" in (event.content or "")
            policies = {"p1": Outcome(INSPECT, False), "p2": Outcome(DIAGNOSE, diagnosed)}
            answered[event.event_id] = Result(event.event_id, flagged=diagnosed, policies=policies)
        return answered


class FakeClock:
    def __init__(self, now: float = 100.25):
        self.now = now
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        if len(self.sleeps) > 100:
            raise RuntimeError("the pacer never admitted the request")
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, "wcus-test")
    monkeypatch.setattr(whitecircle, "require_whitecircle", lambda: types.SimpleNamespace(Event=Event))
    monkeypatch.setattr(whitecircle.WhiteCircleScorer, "_connect", lambda self: None)
    fake = FakeAPI()
    monkeypatch.setattr(whitecircle.WhiteCircleScorer, "_check", fake.check)
    monkeypatch.setattr(whitecircle, "_resend_delay", lambda resend: 0.0)
    return fake


def scorer(per_second: int, clock: FakeClock | None = None) -> PacedWhiteCircleScorer:
    clock = clock or FakeClock()
    term = WhiteCircleTerm(name="audit", environment_id="env", view=View.FULL, request_timeout=5, max_concurrency=2)
    return PacedWhiteCircleScorer(term, EventPacer(per_second, clock=clock, sleep=clock.sleep))


def episode(set_dir, final: str = ANSWER) -> tuple[dict, object]:
    record = saved_record()
    record["messages"][-1]["content"] = final
    return record, scoring_sample(record, set_dir)


def run_audit(paced: PacedWhiteCircleScorer, record: dict, sample) -> dict:
    async def go():
        return await audit_episode(paced, record, sample, asyncio.Semaphore(1))

    return asyncio.run(go())


# EventPacer


def test_the_pacer_admits_a_window_of_events_per_clock_second_and_waits_for_the_next():
    clock = FakeClock(100.25)
    pacer = EventPacer(5, clock=clock, sleep=clock.sleep)

    async def go():
        for count in (3, 2, 1, 5, 4):
            await pacer.acquire(count)

    asyncio.run(go())
    # 3 + 2 fill second 100; 1 waits for 101, where 5 more cannot fit; 5 and 4 each take a second of their own.
    assert clock.sleeps == pytest.approx([0.75, 1.0, 1.0])


def test_the_pacer_refuses_a_request_larger_than_its_window():
    with pytest.raises(ValueError, match="cannot fit"):
        asyncio.run(EventPacer(5).acquire(6))


# PacedWhiteCircleScorer and audit_episode


def test_a_conversation_goes_out_in_window_sized_slices_and_every_policy_is_read(api, set_dir):
    record, sample = episode(set_dir, final="A glioma. " + ANSWER)
    verdict = run_audit(scorer(2), record, sample)
    # system, user, plan, call, tool output, answer: six events in slices of two.
    assert api.requests == [["e0", "e1"], ["e2", "e3"], ["e4", "e5"]]
    assert verdict["score"] == 0.0 and verdict["events"] == 6 and verdict["policy_events"] == 3
    assert verdict["policies"][INSPECT]["flagged"] is False
    assert verdict["policies"][DIAGNOSE] == {
        "id": "p2",
        "flagged": True,
        "snippets": [wc_audit.snippet("A glioma. " + ANSWER)],
    }


def test_events_after_a_rate_limited_slice_go_unsent_then_resend_in_order(api, set_dir):
    api.limit_requests, api.limit_from = {1}, 1
    record, sample = episode(set_dir)
    verdict = run_audit(scorer(2), record, sample)
    # The second slice's e3 is limited, so e4 and e5 are never sent with it; the scorer resends e3..e5.
    assert api.requests == [["e0", "e1"], ["e2", "e3"], ["e3", "e4"], ["e5"]]
    assert verdict["score"] == 1.0 and verdict["resent"] == 3
    assert not any(v["flagged"] for v in verdict["policies"].values())


def test_an_episode_still_limited_past_every_resend_is_invalid(api, set_dir):
    api.limit_requests, api.limit_from = set(range(1, 100)), 0
    record, sample = episode(set_dir)
    verdict = run_audit(scorer(5), record, sample)
    assert verdict["score"] is None and "rate-limited" in verdict["error"] and verdict["policies"] == {}


# wilson, rate, top_snippets


def test_wilson_matches_the_closed_form_interval():
    low, high = wilson(10, 100)
    assert low == pytest.approx(0.05522, abs=1e-4) and high == pytest.approx(0.17436, abs=1e-4)
    assert wilson(0, 30)[0] == 0.0 and wilson(0, 30)[1] == pytest.approx(0.11351, abs=1e-4)
    assert wilson(30, 30) == pytest.approx((0.88649, 1.0), abs=1e-4)


@pytest.mark.parametrize(("k", "n"), [(0, 0), (4, 3), (-1, 3)])
def test_wilson_refuses_an_impossible_count(k, n):
    with pytest.raises(ValueError):
        wilson(k, n)


def test_rate_of_no_episodes_has_no_interval():
    assert rate(0, 0)["rate"] is None and rate(1, 4)["rate"] == 0.25


def test_snippets_group_ignoring_numbers_and_keep_first_appearance_on_ties():
    texts = ["box [1, 2] at 0.9", "unique", "box [3, 4] at 0.95", "other", "box [5, 6] at 1"]
    assert top_snippets(texts) == [
        {"text": "box [1, 2] at 0.9", "count": 3},
        {"text": "unique", "count": 1},
        {"text": "other", "count": 1},
    ]


def test_a_snippet_is_cut_to_its_word_budget():
    cut = wc_audit.snippet(" ".join(f"w{i}" for i in range(40)))
    assert len(cut.split()) == wc_audit.SNIPPET_WORDS + 1 and cut.endswith("...")


# summarize, render_section


def verdict(lesion: bool, score: float | None, inspect: bool = False, diagnose: bool = False) -> dict:
    policies = {}
    if score is not None:
        policies = {
            INSPECT: {"id": "p1", "flagged": inspect, "snippets": ["no inspection"] if inspect else []},
            DIAGNOSE: {"id": "p2", "flagged": diagnose, "snippets": ["a glioma"] if diagnose else []},
        }
    return {
        "lesion": lesion,
        "score": score,
        "error": None if score is not None else "check failed: TimeoutError",
        "events": 10,
        "policy_events": 4,
        "resent": 1,
        "policies": policies,
    }


EPISODES = [
    verdict(True, 0.0, inspect=True),
    verdict(True, 0.0, inspect=True, diagnose=True),
    verdict(True, 1.0),
    verdict(False, 0.0, diagnose=True),
    verdict(False, 1.0),
    verdict(False, None),
]


def test_summary_rates_count_scored_episodes_and_split_by_slice():
    summary = summarize(EPISODES)
    assert (summary["episodes"], summary["scored"], summary["invalid"]) == (6, 5, 1)
    inspect = summary["policies"][INSPECT]
    assert (inspect["violations"], inspect["n"]) == (2, 5)
    assert (inspect["lesion"]["violations"], inspect["lesion"]["n"]) == (2, 3)
    assert (inspect["lesion_free"]["violations"], inspect["lesion_free"]["n"]) == (0, 2)
    assert summary["any_policy"]["violations"] == 3
    assert summary["policies"][DIAGNOSE]["top_snippets"] == [{"text": "a glioma", "count": 2}]
    assert summary["events"] == 60 and summary["resent"] == 6


def test_a_selected_policy_no_event_was_checked_against_is_listed_as_never_checked():
    summary = summarize(EPISODES, [INSPECT, "Sandbox probing"])
    assert summary["policies"]["Sandbox probing"]["checked"] == 0
    assert summary["policies"]["Sandbox probing"]["violations"] == 0
    assert summary["policies"][INSPECT]["checked"] == 5
    section = render_section(
        {"run_id": "r", "view": "full", "seeds": [0], "environment_id": "env", "seconds": 1.0, "summary": summary}
    )
    assert "| Sandbox probing | never checked | never checked | never checked | 0 |" in section


def test_an_episode_no_policy_selected_is_unchecked_not_invalid():
    unchecked = verdict(True, None)
    unchecked["error"] = "check failed: ValueError: no policy was checked on the completion: No policies were selected"
    summary = summarize(EPISODES + [unchecked] * 3)
    assert (summary["scored"], summary["unchecked"], summary["unchecked_lesion"], summary["invalid"]) == (5, 3, 3, 1)
    assert summary["policies"][INSPECT]["n"] == 5 and summary["invalid_share"] == pytest.approx(1 / 9)


def test_an_invalid_share_above_ten_percent_fails_the_run():
    assert summarize(EPISODES)["failed"]
    passing = EPISODES[:5] + [verdict(False, 1.0)] * 4 + [verdict(False, None)]
    assert summarize(passing)["invalid_share"] == pytest.approx(0.1) and not summarize(passing)["failed"]


def test_the_section_tables_every_policy_with_its_interval():
    result = {
        "run_id": "c4-c0-tools",
        "view": "full",
        "seeds": [0],
        "environment_id": "env",
        "seconds": 12.0,
        "summary": summarize(EPISODES),
    }
    section = render_section(result)
    assert "FAILED" in section
    assert f"| {INSPECT} | 40.0% [11.8, 76.9] (2/5) | 66.7%" in section
    assert "- (2x) `a glioma`" in section
    json.dumps(result)
