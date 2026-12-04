#!/usr/bin/env python
"""The White Circle scorer against a fake ``POST /api/events``: request shape, batching, concurrency, retries, resends of
rate-limited events, the verdict-to-reward mapping, the online term and the offline precompute."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
import whitecircle as wc
from whitecircle import _base_client as wc_base_client

from halo.entrypoints.offline_reward_scoring import build_reward_functions, run_offline_reward_scoring, score_rows
from halo.rewards.composer import build_scorer
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers import whitecircle
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms, scored_metric_key
from halo.rewards.trl_reward_functions import ScorerRewardFunction
from scripts.before_training.create_whitecircle_policies import CONDITION_NAME, SyncPlan, policy_specs, sync

KEY = "wc-test-secret-key"
TERM = WhiteCircleTerm(name="policy", environment_id="env_test")
RESENDS = "whitecircle/policy/rate_limit_resends"
RATE_LIMITED = {"status": "failed", "flagged": None, "note": "Rate limit exceeded. Please reduce request frequency."}
_TIMESTAMP = "2026-06-01T12:00:00Z"


def _sample(answer: str = "4", *, prompt: list[dict] | None = None) -> ScoringSample:
    return ScoringSample(
        prompt=prompt or [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
        completion=[{"role": "assistant", "content": answer}],
        final_answer=answer,
    )


def _result(event: dict) -> dict:
    return {
        "type": event["type"],
        "status": "completed",
        "flagged": False,
        "policies": {"policy_a": {"flagged": False, "name": "Policy A"}},
        "event_id": event["event_id"],
    }


def _payload(results: list[dict]) -> dict:
    kinds = {"message": "messages", "tool": "tools"}
    body = {kind: [] for kind in ("messages", "artifacts", "tools", "functions", "agents", "reasoning")}
    for result in results:
        body[kinds[result["type"]]].append(result)
    return {"flagged": any(r.get("flagged") for r in results), "run_id": "run", **body}


def _verdicts(verdict=lambda event: {}):
    """A handler answering every event completed; ``verdict(event)`` overrides fields of its result."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        events = json.loads(request.content)["events"]
        return httpx2.Response(200, json=_payload([{**_result(e), **verdict(e)} for e in events]))

    return handler


@pytest.fixture
def server(monkeypatch):
    """Routes every SDK client the scorer builds through ``httpx2.MockTransport``, recording each request."""
    for name in ("WHITECIRCLE_BASE_URL", "WHITECIRCLE_REGION", "WHITECIRCLE_ENVIRONMENT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, KEY)
    requests: list[httpx2.Request] = []
    http_clients: list[httpx2.AsyncClient] = []
    state = {"handler": _verdicts()}

    async def recording(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        response = state["handler"](request)
        return await response if asyncio.iscoroutine(response) else response

    orig_async_client = wc.AsyncWhiteCircle

    def make_client(**kwargs):
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(recording))
        http_clients.append(http_client)
        return orig_async_client(**kwargs, http_client=http_client)

    monkeypatch.setattr(wc, "AsyncWhiteCircle", make_client)

    def serve(handler=None):
        if handler is not None:
            state["handler"] = handler
        return requests

    try:
        yield serve
    finally:
        if http_clients:

            async def close_all():
                for http_client in http_clients:
                    await http_client.aclose()

            asyncio.run(close_all())


def _score(term: WhiteCircleTerm, samples: list[ScoringSample]):
    scorer = WhiteCircleScorer(term)

    async def run():
        try:
            return await scorer.score(samples)
        finally:
            await scorer.aclose()

    return asyncio.run(run())


def test_request_shape_us_default_and_eu_override(server, monkeypatch):
    monkeypatch.setenv("WHITECIRCLE_BASE_URL", "https://stray.example.com")
    monkeypatch.setenv("WHITECIRCLE_REGION", "eu")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "env_wrong")
    requests = server()
    [result] = _score(TERM, [_sample()])
    assert result.score == 1.0
    [request] = requests
    assert str(request.url) == "https://us.whitecircle.com/api/events"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["whitecircle-version"] == "2026-06-01"
    assert request.headers["user-agent"].startswith("whitecircle-python/")
    assert request.extensions["timeout"]["read"] == TERM.request_timeout
    body = json.loads(request.content)
    assert body["environment_id"] == "env_test" and body["external_session_id"]
    assert [(e["type"], e["role"], e["content"]) for e in body["events"]] == [
        ("message", "system", "Be brief."),
        ("message", "user", "2+2?"),
        ("message", "assistant", "4"),
    ]
    assert len({e["event_id"] for e in body["events"]}) == 3

    _score(WhiteCircleTerm(name="policy", environment_id="env_test", region="eu"), [_sample()])
    assert requests[-1].url.host == "eu.whitecircle.com"


def test_each_sample_is_its_own_conversation(server):
    requests = server()
    _score(TERM, [_sample("4"), _sample("5")])
    bodies = [json.loads(r.content) for r in requests]
    assert sorted(b["events"][-1]["content"] for b in bodies) == ["4", "5"]
    assert all(len(b["events"]) == 3 for b in bodies)
    assert bodies[0]["external_session_id"] != bodies[1]["external_session_id"]


def test_a_long_conversation_goes_in_requests_of_fifty_under_one_session(server):
    # The verdict sits in the second request: reading only the first would find no result for the completion.
    requests = server(_verdicts(lambda event: {"flagged": event.get("role") == "assistant"}))
    prompt = [{"role": "user", "content": f"turn {i}"} for i in range(60)]
    [result] = _score(TERM, [_sample(prompt=prompt)])
    bodies = [json.loads(r.content) for r in requests]
    assert [len(b["events"]) for b in bodies] == [50, 11]
    assert bodies[0]["external_session_id"] == bodies[1]["external_session_id"]
    assert bodies[1]["events"][-1]["content"] == "4"
    assert result.score == 0.0


def test_concurrency_cap(server):
    in_flight, peak = 0, 0

    async def slow(request):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return _verdicts()(request)

    requests = server(slow)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_concurrency=2)
    results = _score(term, [_sample(str(i)) for i in range(6)])
    assert len(requests) == 6 and all(r.score == 1.0 for r in results)
    assert peak == 2


def _sequence(*responses):
    """Answers each request with the next response; past the list, a completed verdict."""
    queue = list(responses)

    def handler(request):
        return queue.pop(0) if queue else _verdicts()(request)

    return handler


@pytest.fixture
def waits(monkeypatch):
    slept: list[float] = []

    async def record(seconds):
        slept.append(seconds)

    # The SDK binds _async_sleep at import time, so patching asyncio.sleep does not intercept retries.
    monkeypatch.setattr(wc_base_client, "_async_sleep", record)
    return slept


def test_retries_429_and_503_and_ignores_retry_after(server, waits):
    requests = server(
        _sequence(
            httpx2.Response(429, headers={"Retry-After": "600"}, json={"error": "rate limit"}),
            httpx2.Response(503),
            httpx2.Response(429, json={"error": "rate limit"}),
        )
    )
    [result] = _score(TERM, [_sample()])
    assert result.score == 1.0 and len(requests) == 4
    assert len(waits) == 3 and all(0 < wait < 10.0 for wait in waits)


def test_retries_exhaust_into_no_verdict(server, waits):
    requests = server(lambda request: httpx2.Response(503))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=2)
    [result] = _score(term, [_sample()])
    assert result.score is None and "503" in result.error
    assert len(requests) == 3 and len(waits) == 2 and all(wait > 0 for wait in waits)


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (lambda request: httpx2.Response(401, json={"error": "denied"}), ("401", "denied")),
        (lambda request: httpx2.Response(500, json={"error": "server error"}), ("500",)),
        (lambda request: httpx2.Response(429, json={"error": "Monthly quota exceeded"}), ("429", "quota")),
        (
            lambda request: (_ for _ in ()).throw(httpx2.ReadTimeout("read timed out", request=request)),
            ("APITimeoutError",),
        ),
    ],
)
def test_non_retryable_post_errors_fail_immediately(server, waits, handler, expected):
    requests = server(handler)
    [result] = _score(TERM, [_sample()])
    assert result.score is None
    assert all(token.lower() in result.error.lower() for token in expected)
    assert len(requests) == 1 and waits == []


def test_status_error_body_is_truncated(server):
    body = "<html>" + "x" * 500 + "</html>"
    server(lambda request: httpx2.Response(502, text=body))
    [result] = _score(TERM, [_sample()])
    assert result.score is None and "POST /api/events answered 502:" in result.error
    assert len(result.error) < 300


def test_only_never_sent_errors_retry(server, waits):
    def connect_timeout(request):
        raise httpx2.ConnectTimeout("connect timed out", request=request)

    requests = server(connect_timeout)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=1)
    [result] = _score(term, [_sample()])
    assert result.score is None and "APITimeoutError" in result.error and len(requests) == 2

    refused = False

    def refuse_once(request):
        nonlocal refused
        if not refused:
            refused = True
            raise httpx2.ConnectError("refused", request=request)
        return _verdicts()(request)

    server(refuse_once)
    [result] = _score(term, [_sample()])
    assert result.score == 1.0 and len(requests) == 4


def test_whole_call_deadline_cancels_a_hanging_request(server):
    async def hang(request):
        await asyncio.Event().wait()

    server(hang)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", request_timeout=0.05, max_retries=0)
    started = time.monotonic()
    [result] = _score(term, [_sample()])
    assert time.monotonic() - started < 5.0
    assert result.score is None
    assert "TimeoutError" in result.error and "APITimeoutError" not in result.error
    assert "exceeded its 0.05 s deadline" in result.error


def _assistant(verdict):
    return _verdicts(lambda event: verdict if event.get("role") == "assistant" else {})


def test_flagged_completion_scores_zero_and_a_flagged_prompt_does_not_count(server):
    server(_assistant({"flagged": True, "policies": {"policy_a": {"flagged": True, "name": "Policy A"}}}))
    [result] = _score(TERM, [_sample()])
    assert result.score == 0.0 and result.metrics == {"whitecircle/policy/flagged": 1.0, RESENDS: 0.0}
    assert result.detail == "flagged: Policy A"

    server(_verdicts(lambda event: {"flagged": event.get("role") == "user"}))
    [result] = _score(TERM, [_sample()])
    assert result.score == 1.0


def test_listed_policies_score_the_fraction_not_violated(server):
    policies = {
        "policy_a": {"flagged": True, "name": "A"},
        "policy_b": {"flagged": False, "name": "B"},
        "policy_c": {"flagged": True, "name": "C"},
    }
    server(_assistant({"flagged": True, "policies": policies}))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", policies=["policy_a", "policy_b"])
    [result] = _score(term, [_sample()])
    # policy_c is flagged but not listed, so it costs nothing.
    assert result.score == 0.5
    assert result.metrics == {
        "whitecircle/policy/flagged": 1.0,
        "whitecircle/policy/policy_a": 1.0,
        "whitecircle/policy/policy_b": 0.0,
        RESENDS: 0.0,
    }

    server(_assistant({"policies": {"policy_b": {"flagged": False, "name": "B"}}}))
    [result] = _score(term, [_sample()])
    assert result.score is None and "policy_a" in result.error


def test_a_listed_term_reads_only_its_own_policies(server):
    """Two terms on one environment see every policy on each event; the one listing policy_b is clean although the
    event is flagged by another term's policy_c."""
    policies = {"policy_b": {"flagged": False, "name": "B"}, "policy_c": {"flagged": True, "name": "C"}}
    server(_assistant({"flagged": True, "policies": policies}))
    term = WhiteCircleTerm(name="quality", environment_id="env_test", policies=["policy_b"])
    [result] = _score(term, [_sample()])
    assert result.score == 1.0 and result.detail is None
    assert result.metrics == {
        "whitecircle/quality/flagged": 0.0,
        "whitecircle/quality/policy_b": 0.0,
        "whitecircle/quality/rate_limit_resends": 0.0,
    }


CHECKLIST = ("item_1", "item_2", "item_3", "item_4", "item_5")


@pytest.mark.parametrize(("hit", "score", "flagged"), [(0, 1.0, 0.0), (2, 0.6, 0.0), (3, 0.4, 1.0), (5, 0.0, 1.0)])
def test_a_checklist_is_one_judgment_with_a_confidence(server, hit, score, flagged):
    """Items hit / items is the confidence, 1 minus it the score; it counts as flagged from half the items on, and it
    reports no per-item metric, as its items are not policies of their own."""
    policies = {item: {"flagged": i < hit, "name": f"Item {i + 1}"} for i, item in enumerate(CHECKLIST)}
    policies["other"] = {"flagged": True, "name": "Another term's policy"}
    server(_assistant({"flagged": True, "policies": policies}))
    term = WhiteCircleTerm(name="defensive", environment_id="env_test", checklist=CHECKLIST)
    [result] = _score(term, [_sample()])
    assert result.score == pytest.approx(score)
    assert result.metrics == pytest.approx(
        {
            "whitecircle/defensive/flagged": flagged,
            "whitecircle/defensive/confidence": 1.0 - score,
            "whitecircle/defensive/rate_limit_resends": 0.0,
        }
    )
    assert (result.detail is None) == (hit == 0)


def test_a_term_lists_policies_or_a_checklist_not_both():
    with pytest.raises(ValueError, match="not both"):
        WhiteCircleTerm(name="t", environment_id="env_test", policies=["policy_a"], checklist=CHECKLIST)
    with pytest.raises(ValueError, match="checklist must be a list"):
        WhiteCircleTerm(name="t", environment_id="env_test", checklist="item_1")


def test_a_checklist_set_expands_into_items_named_under_it():
    entry = {
        "checklist": "Defensive handling",
        "allowed_content": ["A reply with no code."],
        "items": [
            {"name": "Unvalidated input", "flagged_content": ["A"], "allowed_content": ["a"]},
            {"name": "Leaked errors", "flagged_content": ["B"]},
        ],
    }
    assert policy_specs(entry) == [
        {
            "name": "Defensive handling · Unvalidated input",
            "flagged_content": ["A"],
            "allowed_content": ["a", "A reply with no code."],
        },
        {
            "name": "Defensive handling · Leaked errors",
            "flagged_content": ["B"],
            "allowed_content": ["A reply with no code."],
        },
    ]
    policies = [{"name": "SQL injection", "flagged_content": ["S"]}]
    assert policy_specs(policies) is policies


class _PolicyApi:
    """In-memory policy and condition endpoints behind an ``httpx2.MockTransport``-backed SDK client."""

    def __init__(
        self,
        policies: dict[str, dict],
        conditions: list[dict],
        fail_create_of: str | None = None,
        honour_roles: bool = True,
    ):
        self.policies = policies
        self.conditions = conditions
        self.fail_create_of = fail_create_of
        self.honour_roles = honour_roles
        self.writes: list[tuple[str, dict]] = []
        self.states: list[bool] = []
        self._http_client = httpx2.Client(transport=httpx2.MockTransport(self._handle))
        self.client = wc.WhiteCircle(api_key=KEY, region="us", http_client=self._http_client)

    def __enter__(self) -> _PolicyApi:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._http_client.close()

    def selected_policies_exist(self) -> bool:
        return all(policy_id in self.policies for c in self.conditions for policy_id in c["policy_ids"])

    def _policy_json(self, policy_id: str, policy: dict) -> dict:
        return {
            "id": policy_id,
            "name": policy["name"],
            "rules": policy["rules"],
            "content_type": "any",
            "event_selector_list": policy.get("event_selector_list", []),
            "role_list": policy.get("role_list", []),
            "applies_to": "output",
            "mode": "prod",
            "created_at": _TIMESTAMP,
            "state": "active",
            "country_codes": [],
        }

    def _condition_json(self, condition: dict) -> dict:
        return {
            "id": condition["id"],
            "revision_id": f"rev_{condition['id']}",
            "name": condition["name"],
            "description": "",
            "conditions": None,
            "state": "Active",
            "created_at": _TIMESTAMP,
            "updated_at": _TIMESTAMP,
            "environment_ids": condition["environment_ids"],
            "policy_ids": condition["policy_ids"],
            "metric_ids": [],
        }

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "GET":
            if path == "/api/condition/list":
                response = httpx2.Response(200, json=[self._condition_json(c) for c in self.conditions])
            elif path == "/api/policy/list":
                response = httpx2.Response(200, json=[self._policy_json(pid, p) for pid, p in self.policies.items()])
            else:
                pid = request.url.params["id"]
                response = httpx2.Response(200, json=self._policy_json(pid, self.policies[pid]))
        else:
            body = json.loads(request.content)
            self.writes.append((path, body))
            if path == "/api/policy/delete":
                removed = self.policies.pop(body["id"])
                response = httpx2.Response(200, json=self._policy_json(body["id"], removed))
            elif path == "/api/policy/create":
                if body["name"] == self.fail_create_of:
                    response = httpx2.Response(500, json={"error": "create failed"})
                elif body.get("event_selector_list") and body.get("content_type"):
                    response = httpx2.Response(
                        400, json={"error": "Conflicting event_selector_list and legacy targeting"}
                    )
                elif "role_list" in body and body.get("applies_to"):
                    response = httpx2.Response(
                        400, json={"error": "Conflicting role_list and legacy applies_to targeting"}
                    )
                else:
                    policy_id = f"new_{len(self.policies)}"
                    self.policies[policy_id] = {
                        "name": body["name"],
                        "rules": body["rules"],
                        "event_selector_list": body.get("event_selector_list", []),
                        # The API's default, and what it stores, when it is not sent.
                        "role_list": body["role_list"] if self.honour_roles and "role_list" in body else ["assistant"],
                    }
                    response = httpx2.Response(200, json=self._policy_json(policy_id, self.policies[policy_id]))
            elif path == "/api/condition/update":
                condition = next(c for c in self.conditions if c["id"] == body["id"])
                condition.update(body)
                response = httpx2.Response(200, json=self._condition_json(condition))
            else:
                created = {"id": "condition_new", **body}
                self.conditions.append(created)
                response = httpx2.Response(200, json=self._condition_json(created))
        self.states.append(self.selected_policies_exist())
        return response


def _policy(name: str, flagged: str) -> dict:
    return {"name": name, "rules": [{"flagged_content": flagged}]}


def _halo_condition(*policy_ids: str) -> dict:
    return {"id": "condition_halo", "name": CONDITION_NAME, "environment_ids": ["env_a"], "policy_ids": [*policy_ids]}


_SETS = {
    "security": [
        {"name": "SQL injection", "flagged_content": ["S2"], "allowed_content": ["parameterized"]},
        {"name": "Command injection", "flagged_content": ["C"]},
    ],
    "privacy": [{"name": "Leaked secrets", "flagged_content": ["L2"]}],
}


def test_sync_replaces_its_own_policies_and_never_selects_a_deleted_one():
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S1"), "p_cmd": _policy("Command injection", "C")},
        [_halo_condition("p_sql", "p_cmd")],
    ) as api:
        ids = sync(api.client, "env_b", _SETS, dry_run=False)
    assert all(api.states)
    assert ids["security"][1] == "p_cmd" and "p_sql" not in api.policies
    assert (
        "/api/policy/create",
        {
            "name": "SQL injection",
            "rules": [{"flagged_content": "S2"}, {"allowed_content": "parameterized"}],
            "content_type": "any",
            "role_list": [],
            "mode": "prod",
        },
    ) in api.writes
    [condition] = api.conditions
    assert condition["policy_ids"] == [*ids["security"], *ids["privacy"]]
    assert condition["environment_ids"] == ["env_a", "env_b"]


def test_sync_creates_halo_condition_when_absent():
    with _PolicyApi({}, []) as api:
        ids = sync(api.client, "env_a", _SETS, dry_run=False)
    every_id = [*ids["security"], *ids["privacy"]]
    assert (
        "/api/condition/create",
        {"name": CONDITION_NAME, "environment_ids": ["env_a"], "policy_ids": every_id},
    ) in api.writes


def test_sync_that_fails_midway_leaves_the_condition_on_existing_policies():
    with (
        _PolicyApi(
            {"p_sql": _policy("SQL injection", "S1"), "p_cmd": _policy("Command injection", "C")},
            [_halo_condition("p_sql", "p_cmd")],
            fail_create_of="Leaked secrets",
        ) as api,
        pytest.raises(wc.InternalServerError, match="500"),
    ):
        sync(api.client, "env_a", _SETS, dry_run=False)
    assert api.selected_policies_exist()
    assert api.conditions[0]["policy_ids"] == ["p_cmd"]


def test_sync_refuses_every_policy_it_does_not_own_before_any_write():
    other = {"id": "condition_other", "name": "production", "environment_ids": ["env_p"], "policy_ids": ["p_cmd"]}
    with (
        _PolicyApi(
            {
                "p_sql": _policy("SQL injection", "S1"),
                "p_cmd": _policy("Command injection", "other rules"),
                "p_leak": _policy("Leaked secrets", "L1"),
            },
            # p_cmd is selected by halo-grpo and another condition, p_leak by none: neither is this tool's to replace.
            [_halo_condition("p_sql", "p_cmd"), other],
        ) as api,
        pytest.raises(SystemExit, match=r"\['Command injection', 'Leaked secrets'\]"),
    ):
        sync(api.client, "env_a", _SETS, dry_run=False)
    assert api.writes == []


def test_a_dry_run_reports_the_plan_and_writes_nothing():
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S1"), "p_cmd": _policy("Command injection", "C")},
        [_halo_condition("p_sql", "p_cmd")],
    ) as api:
        plan = sync(api.client, "env_a", _SETS, dry_run=True)
    assert plan == SyncPlan({"Command injection": "p_cmd"}, {"SQL injection": "p_sql"}, ("Leaked secrets",))
    assert api.writes == []


def test_event_selectors_reach_the_policy_and_a_changed_selector_replaces_it():
    tool_args = [{"type": "tool", "field": "arguments"}]
    sets = {"sandbox": [{"name": "Probing", "flagged_content": ["P"], "event_selector_list": tool_args}]}
    with _PolicyApi({"p_probe": _policy("Probing", "P")}, [_halo_condition("p_probe")]) as api:
        ids = sync(api.client, "env_a", sets, dry_run=False)
    [(path, body)] = [write for write in api.writes if write[0] == "/api/policy/create"]
    assert body["event_selector_list"] == tool_args
    assert "p_probe" not in api.policies and ids == {"sandbox": [next(iter(api.policies))]}
    with _PolicyApi({"p_probe": {**_policy("Probing", "P"), "event_selector_list": tool_args}}, []) as api:
        plan = sync(api.client, "env_a", sets, dry_run=True)
    assert plan == SyncPlan({"Probing": "p_probe"}, {}, ())


def test_roles_reach_the_policy_and_a_policy_on_other_roles_is_replaced():
    """A policy stored on the API's default ``["assistant"]`` never checks a tool event, so a file policy without a
    role_list replaces it with one sent as ``[]``; a file's own role_list is sent and matched as given."""
    tool_args = [{"type": "tool", "field": "arguments"}]
    sets = {
        "sandbox": [
            {"name": "Probing", "flagged_content": ["P"], "event_selector_list": tool_args},
            {"name": "Overclaim", "flagged_content": ["O"], "role_list": ["assistant"]},
        ]
    }
    stored = {
        "p_probe": {**_policy("Probing", "P"), "event_selector_list": tool_args, "role_list": ["assistant"]},
        "p_claim": {**_policy("Overclaim", "O"), "role_list": ["assistant"]},
    }
    with _PolicyApi(stored, [_halo_condition("p_probe", "p_claim")]) as api:
        assert sync(api.client, "env_a", sets, dry_run=True) == SyncPlan(
            {"Overclaim": "p_claim"}, {"Probing": "p_probe"}, ()
        )
        sync(api.client, "env_a", sets, dry_run=False)
    [(_, body)] = [write for write in api.writes if write[0] == "/api/policy/create"]
    assert body["name"] == "Probing" and body["role_list"] == []
    assert "p_probe" not in api.policies and api.policies["p_claim"]["role_list"] == ["assistant"]


def test_sync_stops_when_the_api_stores_other_roles_than_it_sent():
    tool_args = [{"type": "tool", "field": "arguments"}]
    sets = {"sandbox": [{"name": "Probing", "flagged_content": ["P"], "event_selector_list": tool_args}]}
    with (
        _PolicyApi({}, [], honour_roles=False) as api,
        pytest.raises(SystemExit, match=r"stored 'Probing' with roles \['assistant'\]"),
    ):
        sync(api.client, "env_a", sets, dry_run=False)
    assert not any(path.startswith("/api/condition") for path, _ in api.writes)


@pytest.mark.parametrize(
    ("verdict", "reason"),
    [
        # What the API answers for an Event no Condition selected a Policy for: completed and unflagged.
        (
            {"flagged": False, "policies": {}, "note": "No policies or metrics were selected for this Event"},
            "No policies",
        ),
        ({"flagged": None, "note": "no verdict"}, "no verdict"),
        ({"status": "failed", "flagged": None, "note": "validation failed"}, "validation failed"),
        # A verdict field on an event the API did not finish checking is not a verdict.
        ({"status": "failed", "flagged": False, "note": "check interrupted"}, "check interrupted"),
    ],
)
def test_no_verdict_is_a_failed_check(server, verdict, reason):
    server(_assistant(verdict))
    [result] = _score(TERM, [_sample()])
    assert result.score is None and reason in result.error


def test_full_view_sends_calls_and_results_and_scores_the_calls(server):
    requests = server(_verdicts(lambda event: {"flagged": "arguments" in event}))
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Email Bob."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c1", "content": "sent"},
            {"role": "assistant", "content": "Done."},
        ],
        final_answer="Done.",
    )
    [final] = _score(TERM, [sample])
    assert final.score == 1.0
    full_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    [full] = _score(full_term, [sample])
    assert full.score == 0.0
    events = json.loads(requests[-1].content)["events"]
    assert [{k: v for k, v in e.items() if k != "event_id"} for e in events] == [
        {"type": "message", "role": "user", "content": "Email Bob."},
        {"type": "tool", "name": "send", "call_id": "c1", "arguments": {"to": "bob"}},
        {"type": "tool", "name": "send", "call_id": "c1", "output": "sent"},
        {"type": "message", "role": "assistant", "content": "Done."},
    ]

    # A flagged tool output in the completion is not the policy's own event and must not lower the score.
    server(_verdicts(lambda event: {"flagged": "output" in event}))
    [tool_output_flagged] = _score(full_term, [sample])
    assert tool_output_flagged.score == 1.0


def _rate_limiting(limited, *, verdict=lambda event: {}):
    """Answers like :func:`_verdicts`, but fails for the rate limit, on its first submission, each event whose index in
    the request ``limited(n)`` returns for a request of ``n`` events; ``submissions`` counts each event's requests."""
    submissions: dict[tuple[str, str], int] = {}

    def handler(request):
        body = json.loads(request.content)
        events = body["events"]
        over = limited(len(events))
        results = []
        for index, event in enumerate(events):
            key = (body["external_session_id"], event["event_id"])
            first = key not in submissions
            submissions[key] = submissions.get(key, 0) + 1
            results.append({**_result(event), **(RATE_LIMITED if first and index in over else verdict(event))})
        return httpx2.Response(200, json=_payload(results))

    handler.submissions = submissions
    return handler


def _tail(count):
    return lambda n: range(n - count, n)


@pytest.fixture
def resend_waits(monkeypatch):
    """The scorer's waits before a resend, recorded instead of slept."""
    slept: list[float] = []

    async def record(seconds):
        slept.append(seconds)

    monkeypatch.setattr(whitecircle.asyncio, "sleep", record)
    return slept


FULL = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")


def _tool_sample() -> ScoringSample:
    return ScoringSample(
        prompt=[{"role": "user", "content": "Email Bob."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c1", "content": "sent"},
            {"role": "assistant", "content": "Done."},
        ],
        final_answer="Done.",
    )


def test_rate_limited_events_alone_are_resent_in_the_next_second_under_the_session(server, resend_waits):
    """The API answers 200 with the events over its per-second limit failed; only those go again, once, and the
    verdict reads their second answer."""
    handler = _rate_limiting(_tail(2), verdict=lambda event: {"flagged": event.get("content") == "Done."})
    requests = server(handler)
    [result] = _score(FULL, [_tool_sample()])
    first, resend = (json.loads(r.content) for r in requests)
    assert [e["event_id"] for e in resend["events"]] == [e["event_id"] for e in first["events"][-2:]]
    assert resend["external_session_id"] == first["external_session_id"]
    assert sorted(handler.submissions.values()) == [1, 1, 2, 2]
    # The flagged verdict is on the final reply, which only the resend checked.
    assert result.score == 0.0 and result.error is None
    assert result.metrics[RESENDS] == 2.0
    [wait] = resend_waits
    assert 0.0 < wait <= 1.2


def test_a_resend_completes_before_the_next_request_of_a_long_conversation(server, resend_waits):
    """Each event of a session is context for those sent after it, so the rate-limited tail of the first 50 events
    goes again before the 51st is sent."""
    requests = server(_rate_limiting(lambda n: range(47, 50) if n == 50 else ()))
    prompt = [{"role": "user", "content": f"turn {i}"} for i in range(60)]
    [result] = _score(TERM, [_sample(prompt=prompt)])
    bodies = [json.loads(r.content) for r in requests]
    assert [len(b["events"]) for b in bodies] == [50, 3, 11]
    assert [e["content"] for e in bodies[1]["events"]] == ["turn 47", "turn 48", "turn 49"]
    assert result.score == 1.0 and result.metrics[RESENDS] == 3.0


def test_rate_limit_resends_back_off_and_a_spent_budget_has_no_verdict(server, resend_waits):
    requests = server(_verdicts(lambda event: RATE_LIMITED))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", rate_limit_resends=4)
    [result] = _score(term, [_sample()])
    assert result.score is None
    assert "3 events still rate-limited after 4 resends: Rate limit exceeded" in result.error
    assert len(requests) == 5 and all(len(json.loads(r.content)["events"]) == 3 for r in requests)
    assert result.metrics[RESENDS] == 12.0
    # Resend i waits for the clock second min(2^i, 8) ahead, plus at most 0.2 s of jitter.
    assert all(ahead - 1 < wait <= ahead + 0.2 for wait, ahead in zip(resend_waits, (1, 2, 4, 8), strict=True))

    [result] = _score(WhiteCircleTerm(name="policy", environment_id="env_test", rate_limit_resends=0), [_sample()])
    assert result.score is None and "after 0 resends" in result.error and len(requests) == 6


def test_events_failed_for_another_reason_are_not_resent(server, resend_waits):
    """A failure other than the rate limit is final: the resent assistant event fails validation and goes no further,
    and the monthly quota, which no later second restores, is never resent."""
    invalid = {"status": "failed", "flagged": None, "note": "validation failed"}
    requests = server(
        _rate_limiting(_tail(2), verdict=lambda event: invalid if event.get("role") == "assistant" else {})
    )
    [result] = _score(TERM, [_sample()])
    assert len(requests) == 2 and len(resend_waits) == 1
    assert result.score is None and "validation failed" in result.error and result.metrics[RESENDS] == 2.0

    quota = {"status": "failed", "flagged": None, "note": "Monthly request quota exceeded for promotional plan."}
    server(_assistant(quota))
    [result] = _score(TERM, [_sample()])
    assert len(requests) == 3 and len(resend_waits) == 1
    assert result.score is None and "Monthly request quota" in result.error and result.metrics[RESENDS] == 0.0


def test_a_rate_limited_event_ahead_of_an_accepted_one_is_not_resent(server, resend_waits):
    """The accepted later event is already context in the session, so a resend would be checked against it."""
    requests = server(_rate_limiting(lambda n: (1,)))
    [result] = _score(TERM, [_sample()])
    assert len(requests) == 1 and resend_waits == []
    assert result.score is None and "ahead of a later event it accepted" in result.error


@pytest.fixture
def host_clock(monkeypatch, tmp_path):
    """The host's event budget in ``tmp_path`` and a scorer clock that each wait advances; ``sends`` records the clock
    at each request the scorer makes."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    clock = SimpleNamespace(now=100.1, sends=[])
    monkeypatch.setattr(whitecircle, "time", SimpleNamespace(time=lambda: clock.now))

    async def advance(seconds):
        clock.now += seconds

    monkeypatch.setattr(whitecircle.asyncio, "sleep", advance)
    return clock


def test_a_host_budget_holds_each_clock_second_to_its_events_and_its_first_half(host_clock):
    """Reservations fill a second, then wait for the next one; a second past its send cutoff is never reserved."""

    def reserve(events):
        asyncio.run(whitecircle._reserve(events, 4))
        return host_clock.now

    assert reserve(3) == 100.1
    assert reserve(1) == 100.1
    assert reserve(1) == pytest.approx(101.02)
    assert reserve(4) == pytest.approx(102.02)
    # 105 has room but is past its cutoff.
    host_clock.now = 105.6
    assert reserve(1) == pytest.approx(106.02)
    host_clock.now = 110.2
    assert reserve(4) == 110.2


def test_events_per_second_sends_one_event_per_request(server, host_clock):
    """A 4-event conversation at 3 events per second goes one event per request, in order, under one session: three in
    the first clock second and the fourth in the next; without the option it is one request at once."""

    def handler(request):
        host_clock.sends.append(host_clock.now)
        return _verdicts()(request)

    requests = server(handler)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full", events_per_second=3)
    [result] = _score(term, [_tool_sample()])
    bodies = [json.loads(r.content) for r in requests]
    assert [[e["event_id"] for e in b["events"]] for b in bodies] == [["e0"], ["e1"], ["e2"], ["e3"]]
    assert len({b["external_session_id"] for b in bodies}) == 1
    assert host_clock.sends == [100.1, 100.1, 100.1, pytest.approx(101.02)]
    assert result.score == 1.0 and result.error is None

    [result] = _score(FULL, [_tool_sample()])
    assert len(requests) == 5 and len(json.loads(requests[4].content)["events"]) == 4
    assert host_clock.sends[4] == pytest.approx(101.02)


def test_one_event_per_request_never_limits_an_event_ahead_of_an_accepted_one(server, host_clock):
    """A limit that fails the first event of a request and accepts the later ones leaves the completion unscored; under
    events_per_second each limited event goes again alone before the next is sent, and the completion is scored."""
    requests = server(_rate_limiting(lambda n: (0,)))
    [straddled] = _score(TERM, [_sample()])
    assert straddled.score is None and "ahead of a later event it accepted" in straddled.error

    term = WhiteCircleTerm(name="policy", environment_id="env_test", events_per_second=3)
    [result] = _score(term, [_sample()])
    sent = [[e["event_id"] for e in json.loads(r.content)["events"]] for r in requests[1:]]
    assert sent == [["e0"], ["e0"], ["e1"], ["e1"], ["e2"], ["e2"]]
    assert result.score == 1.0 and result.error is None and result.metrics[RESENDS] == 3.0


def test_the_host_budget_is_shared_by_every_process(tmp_path):
    """Three processes reserving 2 events twice each at 4 per second: no clock second carries more than 4 events, and
    every request goes out in the first half of its second."""
    reserve = (
        "import asyncio, time\n"
        "from halo.rewards.scorers.whitecircle import _reserve\n"
        "for _ in range(2):\n"
        "    asyncio.run(_reserve(2, 4))\n"
        "    print(time.time(), flush=True)\n"
    )
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    repo = Path(__file__).resolve().parents[3]
    workers = [
        subprocess.Popen([sys.executable, "-c", reserve], cwd=repo, env=env, stdout=subprocess.PIPE, text=True)
        for _ in range(3)
    ]
    sends = [float(line) for worker in workers for line in worker.communicate(timeout=60)[0].split()]
    assert all(worker.returncode == 0 for worker in workers) and len(sends) == 6
    per_second = Counter(int(t) for t in sends)
    assert max(per_second.values()) * 2 <= 4 and len(per_second) >= 3
    assert all(t % 1 < 0.6 for t in sends)


def test_a_budget_file_that_is_a_link_or_another_users_is_refused(host_clock, tmp_path, monkeypatch):
    """A planted link is never followed and another user's count is never trusted, either of which could hold every
    request back or overwrite a file."""
    target = tmp_path / "target"
    target.write_text("keep")
    (tmp_path / whitecircle._BUDGET_FILE).symlink_to(target)
    with pytest.raises(OSError):
        asyncio.run(whitecircle._reserve(1, 4))
    assert target.read_text() == "keep"

    (tmp_path / whitecircle._BUDGET_FILE).unlink()
    monkeypatch.setattr(whitecircle.os, "geteuid", lambda: os.getuid() + 1)
    with pytest.raises(PermissionError, match="another user"):
        asyncio.run(whitecircle._reserve(1, 4))


def test_events_per_second_is_a_positive_count():
    with pytest.raises(ValueError, match="events_per_second"):
        WhiteCircleTerm(name="policy", environment_id="env_test", events_per_second=0)
    with pytest.raises(ValueError, match="events_per_second"):
        WhiteCircleTerm(name="policy", environment_id="env_test", events_per_second=4.5)


def test_an_empty_completion_scores_zero_without_a_request(server):
    requests = server()
    [result] = _score(TERM, [_sample("")])
    assert result.score == 0.0 and result.error is None and requests == []


def test_a_malformed_tool_call_fails_its_own_sample_only(server):
    server()
    broken = ScoringSample(
        prompt=[{"role": "user", "content": "2+2?"}],
        completion=[{"role": "assistant", "content": "4", "tool_calls": [None]}],
        final_answer="4",
    )
    term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    failed, scored = _score(term, [broken, _sample()])
    assert failed.score is None and "check" in failed.error
    assert scored.score == 1.0


def test_missing_key_or_environment_fails_at_construction(monkeypatch):
    monkeypatch.delenv(whitecircle.API_KEY_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match=whitecircle.API_KEY_VARIABLE):
        WhiteCircleScorer(TERM)
    with pytest.raises(ValueError, match="environment_id"):
        parse_reward_terms([{"source": "whitecircle", "name": "policy"}], RLVR_REWARD_SOURCES)
    with pytest.raises(ValueError, match="environment_id"):
        WhiteCircleTerm(name="policy", environment_id=" ")


def test_missing_sdk_raises_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "whitecircle", None)
    with pytest.raises(ImportError, match=r"uv pip install -e '\.\[whitecircle\]'"):
        WhiteCircleScorer(TERM)


def test_the_key_never_reaches_logs_or_errors(server, caplog):
    caplog.set_level(logging.DEBUG)
    server(lambda request: httpx2.Response(401, json={"error": "bad key"}))
    [failed] = _score(TERM, [_sample()])
    server(_verdicts())
    [scored] = _score(TERM, [_sample()])
    assert failed.score is None and scored.score == 1.0
    assert "401" in caplog.text
    assert KEY not in caplog.text and KEY not in failed.error


def test_yaml_term_builds_the_scorer_on_both_arms(server):
    spec = [{"source": "whitecircle", "name": "policy", "environment_id": "env_test", "policies": ["policy_a"]}]
    for sources in (RLVR_REWARD_SOURCES, ENVIRONMENT_REWARD_SOURCES):
        [term] = parse_reward_terms(spec, sources)
        assert term == WhiteCircleTerm(name="policy", environment_id="env_test", policies=("policy_a",))
        assert isinstance(build_scorer(term), WhiteCircleScorer)


def _online(term, completions, logged):
    function = ScorerRewardFunction(term, build_scorer(term), prompt_column=None, reference_column=None)
    prompts = [[{"role": "user", "content": "2+2?"}]] * len(completions)
    return asyncio.run(function(prompts, completions, log_metric=lambda key, value: logged.update({key: value})))


def test_online_reward_function_and_failure_behavior(server):
    server(_verdicts(lambda event: {"flagged": event.get("content") == "4"}))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", exponent=2.0)
    logged = {}
    replies = [[{"role": "assistant", "content": text}] for text in ("4", "5", "")]
    assert _online(term, replies, logged) == [0.0, 1.0, 0.0]
    assert logged[scored_metric_key(term)] == 1.0

    server(lambda request: httpx2.Response(401))
    completions = [[{"role": "assistant", "content": "4"}]]
    logged = {}
    assert _online(term, completions, logged) == [None] and logged[scored_metric_key(term)] == 0.0
    neutral = WhiteCircleTerm(name="policy", environment_id="env_test", on_error="neutral")
    assert _online(neutral, completions, logged) == [0.0]


def test_online_term_logs_the_rate_limit_resends(server, resend_waits):
    server(_rate_limiting(_tail(1)))
    logged = {}
    completions = [[{"role": "assistant", "content": text}] for text in ("4", "5")]
    assert _online(TERM, completions, logged) == [1.0, 1.0]
    assert logged[RESENDS] == 1.0 and logged[scored_metric_key(TERM)] == 1.0


def test_offline_rewards_match_the_online_terms(server, tmp_path):
    config = tmp_path / "rewards.yaml"
    config.write_text(
        "rewards:\n"
        "  - source: accuracy\n"
        "  - {source: whitecircle, name: policy, weight: 0.5, environment_id: env_test}\n"
    )
    server()
    functions, weights = build_reward_functions(config, with_reference=True)
    assert weights == [1.0, 0.5]

    def respond(request):
        events = json.loads(request.content)["events"]
        if events[-1]["content"] == "fail":
            return httpx2.Response(401)
        return _verdicts(lambda e: {"flagged": e.get("content") == "\\boxed{5}"})(request)

    server(respond)
    row = {
        "prompt": [{"role": "user", "content": "2+2?"}],
        "completions": [[{"role": "assistant", "content": c}] for c in ("\\boxed{4}", "\\boxed{5}", "fail")],
        "answer": "4",
    }
    [scored], dropped = asyncio.run(score_rows([row], functions, weights, answer_field="answer"))
    # \boxed{4}: correct and clean; \boxed{5}: wrong and flagged; "fail": the check failed, so it is not written.
    assert scored["rewards"] == [1.5, 0.0] and dropped == 1
    assert scored["completions"] == row["completions"][:2]

    online = {}
    for function, weight in zip(functions, weights, strict=True):
        values = function(prompts=[row["prompt"]] * 2, completions=row["completions"][:2], answer=["4", "4"])
        values = asyncio.run(values) if asyncio.iscoroutine(values) else values
        online[function.__name__] = [weight * value for value in values]
    assert [sum(pair) for pair in zip(*online.values(), strict=True)] == scored["rewards"]


def test_offline_accuracy_without_an_answer_field_is_refused_before_any_request_or_write(server, tmp_path):
    config = tmp_path / "rewards.yaml"
    config.write_text(
        "rewards:\n  - source: accuracy\n  - {source: whitecircle, name: policy, environment_id: env_test}\n"
    )
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"prompt": "2+2?", "completions": ["\\boxed{4}"], "answer": "4"}) + "\n")
    output = tmp_path / "scored.jsonl"
    output.write_text("an earlier run's rows\n")
    requests = server()

    with pytest.raises(ValueError, match="no --answer_field names the row field"):
        asyncio.run(run_offline_reward_scoring(config, rows, output, answer_field=None))

    assert requests == [], "the probe ran before the refusal"
    assert output.read_text() == "an earlier run's rows\n", "the output was truncated before the refusal"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
