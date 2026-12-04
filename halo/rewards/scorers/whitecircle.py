"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import math
import os
import random
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_RATE_LIMIT_RESENDS = "rate_limit_resends"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0
# How the API notes an event it failed for the project's per-second event limit (answered 200, never checked).
_RATE_LIMIT_NOTE = "Rate limit exceeded"
# Longest backoff before a rate-limited resend, in clock seconds, and the jitter spreading the resends due on one.
_MAX_RESEND_DELAY_S = 8
_RESEND_JITTER_S = 0.2
# Under events_per_second, a request goes out only in [start + margin, start + cutoff) of a clock second, so it reaches
# the API inside the window it was counted in.
_SEND_MARGIN_S = 0.02
_SEND_CUTOFF_S = 0.5
_BUDGET_FILE = "halo-whitecircle-events"


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def _resend_delay(resend: int) -> float:
    """Seconds until ``min(2 ** resend, 8)`` clock seconds past the current one, plus jitter: the API counts events in
    clock-aligned one-second windows, so the first resend goes out in the next one."""
    now = time.time()
    return math.floor(now) + min(2**resend, _MAX_RESEND_DELAY_S) - now + random.uniform(0.0, _RESEND_JITTER_S)


async def _reserve(events: int, per_second: int) -> None:
    """Waits for the first clock second in which this host's White Circle requests have sent at most ``per_second -
    events`` events, and counts ``events`` in it. Every process on the host shares the count through a locked file, so
    the scorers of all ranks and actors keep to one budget; a second is never reserved past its send cutoff. Raises
    when another user owns the file, whose count could hold every request back."""
    path = os.path.join(tempfile.gettempdir(), _BUDGET_FILE)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as budget:
        if os.fstat(fd).st_uid != os.geteuid():
            raise PermissionError(f"the White Circle event budget {path} belongs to another user; remove it")
        fcntl.flock(budget, fcntl.LOCK_EX)
        budget.seek(0)
        window, used = map(int, budget.read().split() or (0, 0))
        now = time.time()
        start = math.floor(now) + (now % 1 >= _SEND_CUTOFF_S)
        if start > window:
            window, used = start, 0
        elif used + events > per_second:
            window, used = window + 1, 0
        budget.seek(0)
        budget.truncate()
        budget.write(f"{window} {used + events}")
    delay = window + _SEND_MARGIN_S - time.time()
    if delay > 0:
        await asyncio.sleep(delay)


def _is_rate_limited(result: EventResult | None) -> bool:
    return result is not None and result.status == "failed" and (result.note or "").startswith(_RATE_LIMIT_NOTE)


def _rate_limited(sent: Sequence[Event], answered: Mapping[str, EventResult]) -> list[Event]:
    """The events of ``sent`` the API failed for its rate limit, which a later request resends. Raises when one precedes
    an event of ``sent`` it did not: a later event of the session is context for every event sent after it, so the
    resend would be checked against a later turn of its conversation."""
    limited = [_is_rate_limited(answered.get(event.event_id)) for event in sent]
    first = limited.index(True) if True in limited else len(sent)
    if not all(limited[first:]):
        raise ValueError(
            f"the API rate-limited event {sent[first].event_id} ahead of a later event it accepted, so a resend would "
            "be checked against the later turns of its conversation; set events_per_second, which sends one event per "
            "request"
        )
    return list(sent[first:])


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events (over one under the term's ``events_per_second``) goes in consecutive requests
    under one ``external_session_id``, and the events the API failed for its per-second limit are resent under it
    before any later event. The key is read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK
    client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE), self._key(_RATE_LIMIT_RESENDS)
        return (
            self._key(_FLAGGED),
            *(self._key(policy) for policy in self.term.policies),
            self._key(_RATE_LIMIT_RESENDS),
        )

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        resent = 0
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            client = self._connect()
            per_second = self.term.events_per_second
            # A clock offset from the API's windows can split a request of several events across two, limiting an
            # early event ahead of an accepted later one; a lone event is limited or accepted whole.
            size = 1 if per_second else MAX_EVENTS_PER_REQUEST
            for start in range(0, len(events), size):
                pending = events[start : start + size]
                for resend in range(self.term.rate_limit_resends + 1):
                    if resend:
                        await asyncio.sleep(_resend_delay(resend - 1))
                        resent += len(pending)
                    if per_second:
                        await _reserve(len(pending), per_second)
                    answered = await self._check(client, pending, session)
                    results.update(answered)
                    pending = _rate_limited(pending, answered)
                    if not pending:
                        break
                else:
                    raise ValueError(
                        f"{len(pending)} events still rate-limited after {self.term.rate_limit_resends} resends: "
                        f"{results[pending[0].event_id].note}"
                    )
            verdict = self._verdict([results.get(event_id) for event_id in policy_ids])
            return dataclasses.replace(
                verdict, metrics={**verdict.metrics, self._key(_RATE_LIMIT_RESENDS): float(resent)}
            )
        except Exception as e:
            return ScoreResult(None, {self._key(_RATE_LIMIT_RESENDS): float(resent)}, error=self._failed("check", e))

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    async def _check(self, client: AsyncWhiteCircle, events: Sequence[Event], session: str) -> dict[str, EventResult]:
        """``{event_id: result}`` of one ``POST /api/events``; raises past its deadline across the SDK's retries, or on
        an error status."""
        wc = require_whitecircle()
        deadline = self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
        try:
            async with asyncio.timeout(deadline):
                batch = await client.events.check_many(events, external_session_id=session)
        except TimeoutError:
            raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
        except wc.APIStatusError as e:
            raise RuntimeError(f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}") from None
        return {result.event_id: result for result in batch.results}

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)
