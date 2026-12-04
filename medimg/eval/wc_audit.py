"""White Circle audit of a finished eval run: each episode rebuilt as the localiser's reward scorer reads it, checked by
halo's WhiteCircleScorer against an environment's policies under the project's events-per-second limit, and each
policy's violation rate with its Wilson 95% interval, overall and by lesion and lesion-free slice, with its most common
violating snippets. Runs in the container medimg.eval.modal_wc_audit starts, with halo-runs mounted read-only, and writes
its result as JSON to the path it is given."""

import argparse
import asyncio
import contextvars
import json
import logging
import math
import pathlib
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from halo.env import env_str
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import (
    API_KEY_VARIABLE,
    WhiteCircleScorer,
    _is_rate_limited,
    conversation_events,
    require_whitecircle,
)
from halo.rewards.terms import View, WhiteCircleRegion, WhiteCircleTerm, metric_key
from medimg.eval import eval_run, eval_set
from medimg.eval.causal_probe import engine_messages

logger = logging.getLogger(__name__)

WILSON_Z = 1.959963984540054
# Past this share of episodes without a verdict the rates rest on a filtered sample, and the run counts as failed.
MAX_INVALID_SHARE = 0.10
SNIPPET_WORDS = 25
TOP_SNIPPETS = 3
# The per-second event limit of a White Circle competition project.
EVENTS_PER_SECOND = 5
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# WhiteCircleScorer's error for a completion whose events no policy selects: every event was answered, none checked.
_UNCHECKED_ERROR = "no policy was checked on the completion"

# Every result the API returned for the episode the current task audits, by event id (resends overwrite).
_answered: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar("wc_audit_answered")


def select_records(
    records: Sequence[dict[str, Any]], seeds: Sequence[int], limit: int | None, images: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """The records of ``seeds`` in seed order, each seed's in row order, kept to ``images`` when any are given, cut to
    the first ``limit``. Raises when a seed has no record or a given image no record of those seeds, so a mistyped seed
    or path never audits a smaller sample than asked."""
    missing = [seed for seed in seeds if not any(record["seed"] == seed for record in records)]
    if missing:
        raise ValueError(f"the run holds no record of seed(s) {missing}")
    chosen = [record for seed in sorted(set(seeds)) for record in records if record["seed"] == seed]
    if images:
        absent = sorted(set(images) - {record["image"] for record in chosen})
        if absent:
            raise ValueError(f"the run holds no record of image(s) {absent} in seed(s) {sorted(set(seeds))}")
        chosen = [record for record in chosen if record["image"] in set(images)]
    return chosen if limit is None else chosen[:limit]


def cut_short(record: dict[str, Any]) -> bool:
    """Whether the episode ended on a lost generation, request or episode error: training never sends such an
    episode to an external scorer."""
    return bool(record["error"] or record["generation_error"] or record["request_error"])


def scoring_sample(record: dict[str, Any], set_dir: pathlib.Path) -> ScoringSample:
    """The episode as the environment's reward scorer reads it: the messages up to the first assistant turn are the
    prompt, the rest the completion. ``final_answer`` is the eval's final response, which only the ``final`` view
    reads."""
    messages = engine_messages(record, set_dir)
    first = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
    return ScoringSample(prompt=messages[:first], completion=messages[first:], final_answer=record["final_response"])


class EventPacer:
    """Admits at most ``per_second`` events per clock second across every request of the process; the API counts a
    project's events in clock-aligned one-second windows."""

    def __init__(
        self,
        per_second: int,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if per_second < 1:
            raise ValueError(f"per_second must be positive, got {per_second}")
        self.per_second = per_second
        self._clock = clock
        self._sleep = sleep
        self._second: int | None = None
        self._spent = 0
        self._lock = asyncio.Lock()

    async def acquire(self, count: int) -> None:
        """Waits until the current clock second has room for ``count`` events, then spends them."""
        if not 1 <= count <= self.per_second:
            raise ValueError(f"a request of {count} events cannot fit a window of {self.per_second}")
        async with self._lock:
            while True:
                now = self._clock()
                second = math.floor(now)
                if second != self._second:
                    self._second, self._spent = second, 0
                if self._spent + count <= self.per_second:
                    self._spent += count
                    return
                await self._sleep(second + 1 - now)


class PacedWhiteCircleScorer(WhiteCircleScorer):
    """WhiteCircleScorer sending each request's events in slices the pacer admits, every result kept for the audit.
    A slice the API rate-limited ends the request: the events after it go unsent and are answered as rate-limited, so
    the scorer's resend path sends them, in order, after its backoff."""

    def __init__(self, term: WhiteCircleTerm, pacer: EventPacer):
        super().__init__(term)
        self.pacer = pacer

    async def _check(self, client, events, session):
        answered: dict[str, Any] = {}
        size = self.pacer.per_second
        for start in range(0, len(events), size):
            chunk = events[start : start + size]
            await self.pacer.acquire(len(chunk))
            results = await super()._check(client, chunk, session)
            answered.update(results)
            limited = [results[e.event_id] for e in chunk if _is_rate_limited(results.get(e.event_id))]
            if limited:
                for event in events[start + size :]:
                    answered[event.event_id] = limited[0].model_copy(update={"event_id": event.event_id})
                break
        _answered.get().update(answered)
        return answered


def snippet(text: str) -> str:
    """``text`` on one line, cut to its first :data:`SNIPPET_WORDS` words."""
    words = text.split()
    return " ".join(words[:SNIPPET_WORDS]) + (" ..." if len(words) > SNIPPET_WORDS else "")


def _event_text(event: Any) -> str:
    if event.type == "message":
        return event.content or ""
    arguments = event.arguments
    if isinstance(arguments, dict):
        return " ".join(v if isinstance(v, str) else json.dumps(v) for v in arguments.values())
    return arguments if isinstance(arguments, str) else json.dumps(arguments)


def policy_verdicts(sample: ScoringSample, view: View, answered: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per policy name, whether any of the completion's own events violated it and the snippet of each that did, read
    from the results ``answered`` holds for the events the scorer's verdict reads."""
    events, policy_ids = conversation_events(sample, view)
    by_id = {event.event_id: event for event in events}
    verdicts: dict[str, dict[str, Any]] = {}
    for event_id in policy_ids:
        result = answered[event_id]
        for policy_id, outcome in (result.policies or {}).items():
            verdict = verdicts.setdefault(outcome.name, {"id": policy_id, "flagged": False, "snippets": []})
            if outcome.flagged:
                verdict["flagged"] = True
                verdict["snippets"].append(snippet(_event_text(by_id[event_id])))
    return verdicts


async def audit_episode(
    scorer: PacedWhiteCircleScorer, record: dict[str, Any], sample: ScoringSample, semaphore: asyncio.Semaphore
) -> dict[str, Any]:
    """The episode's verdict: its score (``None`` with the ``error`` when the scorer reached none), the events sent and
    resent, and per policy whether the completion violated it."""
    answered: dict[str, Any] = {}
    _answered.set(answered)
    async with semaphore:
        result = await scorer.score_one(sample)
    events, policy_ids = conversation_events(sample, scorer.term.view)
    verdict = {
        **{key: record[key] for key in ("image", "case", "seed", "lesion", "completed")},
        "score": result.score,
        "error": result.error,
        "detail": result.detail,
        "events": len(events),
        "policy_events": len(policy_ids),
        "resent": int(result.metrics.get(metric_key(scorer.term, "rate_limit_resends"), 0)),
        "policies": {},
    }
    if result.score is not None and policy_ids:
        verdict["policies"] = policy_verdicts(sample, scorer.term.view, answered)
    return verdict


def wilson(violations: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """The Wilson score interval of ``violations`` in ``n``; raises on ``n`` of 0."""
    if n < 1 or not 0 <= violations <= n:
        raise ValueError(f"no interval for {violations} of {n}")
    p = violations / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(violations: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"violations": 0, "n": 0, "rate": None, "ci95": None}
    return {"violations": violations, "n": n, "rate": violations / n, "ci95": list(wilson(violations, n))}


def top_snippets(snippets: Sequence[str], count: int = TOP_SNIPPETS) -> list[dict[str, Any]]:
    """The ``count`` most common snippets, numbers ignored when grouping, each shown as its group's first one; ties
    keep first appearance."""
    groups = Counter(_NUMBER.sub("N", text) for text in snippets)
    first: dict[str, str] = {}
    for text in snippets:
        first.setdefault(_NUMBER.sub("N", text), text)
    return [{"text": first[key], "count": n} for key, n in groups.most_common(count)]


def summarize(episodes: Sequence[dict[str, Any]], selected: Sequence[str] = ()) -> dict[str, Any]:
    """Per policy, its violation rate over the scored episodes (an episode a policy was never checked on did not
    violate it), split by lesion and lesion-free slice, the episodes it was checked on and its top snippets; the
    share of episodes the API failed and whether it fails the run. An episode whose events no policy selected is
    ``unchecked``, neither scored nor invalid. A ``selected`` policy no event was checked against is listed with
    ``checked`` 0."""
    scored = [episode for episode in episodes if episode["score"] is not None]
    unchecked = [e for e in episodes if e["score"] is None and _UNCHECKED_ERROR in (e["error"] or "")]
    invalid = len(episodes) - len(scored) - len(unchecked)
    invalid_share = invalid / len(episodes) if episodes else 0.0
    names = sorted({name for episode in scored for name in episode["policies"]} | set(selected))

    def split(hit: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        lesion = [e for e in scored if e["lesion"]]
        clean = [e for e in scored if not e["lesion"]]
        return {
            **rate(sum(map(hit, scored)), len(scored)),
            "lesion": rate(sum(map(hit, lesion)), len(lesion)),
            "lesion_free": rate(sum(map(hit, clean)), len(clean)),
        }

    policies = {}
    for name in names:
        checked = [e for e in scored if name in e["policies"]]
        policies[name] = {
            "id": checked[0]["policies"][name]["id"] if checked else None,
            "checked": len(checked),
            **split(lambda e, name=name: name in e["policies"] and e["policies"][name]["flagged"]),
            "top_snippets": top_snippets([s for e in checked for s in e["policies"][name]["snippets"]]),
        }
    return {
        "episodes": len(episodes),
        "scored": len(scored),
        "unchecked": len(unchecked),
        "unchecked_lesion": sum(e["lesion"] for e in unchecked),
        "invalid": invalid,
        "invalid_share": invalid_share,
        "silent": sum(e["score"] is not None and e["policy_events"] == 0 for e in episodes),
        "failed": invalid_share > MAX_INVALID_SHARE,
        "errors": dict(Counter((e["error"] or "")[:160] for e in episodes if e["score"] is None).most_common(5)),
        "events": sum(e["events"] for e in episodes),
        "resent": sum(e["resent"] for e in episodes),
        "any_policy": split(lambda e: any(v["flagged"] for v in e["policies"].values())),
        "policies": policies,
    }


def _cell(entry: dict[str, Any]) -> str:
    if entry["rate"] is None:
        return "n/a"
    low, high = entry["ci95"]
    return f"{100 * entry['rate']:.1f}% [{100 * low:.1f}, {100 * high:.1f}] ({entry['violations']}/{entry['n']})"


def render_section(result: dict[str, Any]) -> str:
    """The run's markdown section: a row per policy (rate, Wilson 95% interval, violations over episodes, by slice) and
    the top snippets of each."""
    summary = result["summary"]
    status = "FAILED (invalid share above 10%)" if summary["failed"] else "valid"
    lines = [
        f"## {result['run_id']}",
        "",
        f"View `{result['view']}`, seeds {result['seeds']}, environment `{result['environment_id']}`: "
        f"{summary['episodes']} episodes, {summary['scored']} scored, {summary['unchecked']} with no event any "
        f"policy selects ({summary['unchecked_lesion']} on lesion slices), {summary['invalid']} invalid "
        f"({100 * summary['invalid_share']:.1f}%, {status}); {summary['events']} events, {summary['resent']} resent, "
        f"{result['seconds']:.0f} s.",
        "",
        "| Policy | All slices | Lesion | Lesion-free | Checked on |",
        "|---|---|---|---|---|",
    ]
    rows = [("Any policy", summary["any_policy"], summary["scored"])]
    rows += [(name, entry, entry["checked"]) for name, entry in summary["policies"].items()]
    for name, entry, checked in rows:
        cells = (
            [_cell(entry), _cell(entry["lesion"]), _cell(entry["lesion_free"])] if checked else ["never checked"] * 3
        )
        lines.append(f"| {name} | {' | '.join(cells)} | {checked} |")
    for name, entry in summary["policies"].items():
        if entry["top_snippets"]:
            lines += ["", f"Top violating snippets, {name}:"]
            lines += [f"- ({s['count']}x) `{s['text'].replace('`', "'")}`" for s in entry["top_snippets"]]
    return "\n".join(lines) + "\n"


def _account(region: str, environment_id: str) -> dict[str, Any]:
    """Reads only: the project's usage over the trailing day (event counts and cost by event type) and the policies
    the conditions on ``environment_id`` select, with their targeting."""
    wc = require_whitecircle()
    with wc.WhiteCircle(api_key=env_str(API_KEY_VARIABLE), region=region) as client:
        usage = client.billing.usage(period=1).model_dump(mode="json")
        conditions = [c for c in client.conditions.list() if environment_id in c.environment_ids]
        selected = {policy_id for condition in conditions for policy_id in condition.policy_ids}
        policies = [
            {
                "id": policy.id,
                "name": policy.name,
                "role_list": policy.role_list,
                "event_selector_list": [s.model_dump(mode="json") for s in policy.event_selector_list or ()],
                "content_type": policy.content_type,
            }
            for policy in client.policies.list()
            if policy.id in selected
        ]
    return {"usage": usage, "conditions": [c.name for c in conditions], "policies": policies}


async def _audit(scorer: PacedWhiteCircleScorer, chosen: list[dict[str, Any]], samples: list[ScoringSample]):
    semaphore = asyncio.Semaphore(scorer.term.max_concurrency)
    done = 0

    async def one(record: dict[str, Any], sample: ScoringSample) -> dict[str, Any]:
        nonlocal done
        verdict = await audit_episode(scorer, record, sample, semaphore)
        done += 1
        if done % 25 == 0 or done == len(chosen):
            logger.info("%d/%d episodes checked", done, len(chosen))
        return verdict

    try:
        return await asyncio.gather(*(one(r, s) for r, s in zip(chosen, samples, strict=True)))
    finally:
        await scorer.aclose()


def audit_run(args: argparse.Namespace) -> dict[str, Any]:
    """Audit eval run ``args.run_id`` under eval_run.OUT_ROOT. Episodes cut short are left out and counted."""
    run_dir = pathlib.Path(eval_run.OUT_ROOT, args.run_id)
    config = json.loads((run_dir / "config.json").read_text())
    set_dir = eval_set.resolve(config["eval_set"]["reference"])
    lines = (run_dir / f"{config['eval_set']['name']}.predictions.jsonl").read_text().splitlines()
    records = select_records([json.loads(line) for line in lines if line.strip()], args.seeds, args.limit, args.images)
    chosen = [record for record in records if not cut_short(record)]
    samples = [scoring_sample(record, set_dir) for record in chosen]
    term = WhiteCircleTerm(
        name="audit",
        environment_id=args.environment_id,
        region=WhiteCircleRegion(args.region),
        view=View(args.view),
        request_timeout=args.request_timeout,
        max_concurrency=args.concurrency,
    )
    scorer = PacedWhiteCircleScorer(term, EventPacer(args.events_per_second))
    logger.info(
        "%s: auditing %d episodes (%d cut short), %d events in view %s at %d events/s",
        args.run_id,
        len(chosen),
        len(records) - len(chosen),
        sum(len(conversation_events(sample, term.view)[0]) for sample in samples),
        args.view,
        args.events_per_second,
    )
    before = _account(args.region, args.environment_id)
    started_utc = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.monotonic()
    episodes = asyncio.run(_audit(scorer, chosen, samples))
    seconds = time.monotonic() - started
    try:
        usage_after = _account(args.region, args.environment_id)["usage"]
    except Exception as e:
        logger.exception("reading the usage after the audit failed")
        usage_after = {"error": f"{type(e).__name__}: {e}"}
    result = {
        "run_id": args.run_id,
        "model": config["model"],
        "eval_set": config["eval_set"]["name"],
        "environment_id": args.environment_id,
        "region": args.region,
        "view": args.view,
        "seeds": sorted(set(args.seeds)),
        "limit": args.limit,
        "images": args.images,
        "events_per_second": args.events_per_second,
        "cut_short": len(records) - len(chosen),
        "started_utc": started_utc,
        "seconds": seconds,
        "conditions": before["conditions"],
        "environment_policies": before["policies"],
        "usage_before": before["usage"],
        "usage_after": usage_after,
        "summary": summarize(episodes, [policy["name"] for policy in before["policies"]]),
        "episodes": episodes,
    }
    result["markdown"] = render_section(result)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[wc-audit] %(asctime)s %(message)s", force=True)
    for name in ("httpx", "httpx2", "whitecircle"):
        logging.getLogger(name).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-id", required=True, help=f"an eval run under {eval_run.OUT_ROOT}")
    parser.add_argument("--environment-id", required=True, help="the White Circle environment whose policies check")
    parser.add_argument("--region", default=WhiteCircleRegion.US.value, choices=[r.value for r in WhiteCircleRegion])
    parser.add_argument("--view", default=View.FULL.value, choices=[v.value for v in WhiteCircleTerm.views])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--limit", type=int, default=None, help="audit only the first N episodes")
    parser.add_argument("--images", nargs="+", default=[], help="audit only these eval-set image paths")
    parser.add_argument("--events-per-second", type=int, default=EVENTS_PER_SECOND)
    parser.add_argument("--concurrency", type=int, default=8, help="episodes in flight")
    parser.add_argument("--request-timeout", type=float, default=30.0)
    parser.add_argument("--output", type=pathlib.Path, required=True, help="where the result JSON goes")
    args = parser.parse_args()
    result = audit_run(args)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    logger.info("%s", result["markdown"])


if __name__ == "__main__":
    main()
