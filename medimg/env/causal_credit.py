"""Causal turn credit: a format-matched sham of a tool observation, which keeps what the model reads as structure and
none of the slice's values, the answer y* both contexts score, and the per-turn weights the gap
Delta_t = log pi(y* | h, a_t, o_t) - log pi(y* | h, a_t, sham(o_t)) gives an episode's search turns, and the scoring
of both contexts through the rollout server's chat route."""

import asyncio
import contextlib
import json
import math
import re
import zlib
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, get_args

import aiohttp
import numpy as np

from medimg.env import rewards
from medimg.eval import nova_scorer

CausalCreditMode = Literal["off", "log", "train"]
# y* and how Delta_t reaches the turns: "own_shuffled" scores "own" and permutes Delta_t across the search turns.
CausalCreditTarget = Literal["own", "gold", "verified", "own_shuffled"]
WEIGHT_BOUNDS = (0.5, 1.5)
# Seconds per scoring request: a prefill of one context, queued behind the server's rollouts.
REQUEST_TIMEOUT = 120.0
# A number as Python and numpy print one; never the digits of a name (float32, x2). Groups: sign, integer part, the
# point, the fraction, the exponent.
_NUMBER = re.compile(r"(?<![\w.])(-?)(\d+)(?:(\.)(\d*))?([eE][-+]?\d+)?(?!\w)")
_DIGITS = "0123456789"


def _draw_digits(rng: np.random.Generator, count: int, leading_nonzero: bool) -> str:
    digits = [_DIGITS[d] for d in rng.integers(0, 10, count)]
    if leading_nonzero and count:
        digits[0] = _DIGITS[rng.integers(1, 10)]
    return "".join(digits)


def _resample(match: re.Match, rng: np.random.Generator) -> str:
    """Fresh digits in the matched number's format: its sign, integer digit count, point, fraction digit count and
    exponent, and for a number with a fraction whether its integer part is zero. The draw reads nothing else of the
    number, so equal formats give equal draws."""
    sign, whole, point, fraction, exponent = (group or "" for group in match.groups())
    if fraction and whole == "0":
        drawn = "0"
    elif fraction and len(whole) == 1:
        drawn = _DIGITS[rng.integers(1, 10)]
    else:
        drawn = _draw_digits(rng, len(whole), leading_nonzero=len(whole) > 1)
    return f"{sign}{drawn}{point}{_draw_digits(rng, len(fraction), leading_nonzero=False)}{exponent}"


def sham_observation(observation: str, code: str, seed: int) -> str:
    """``observation`` with every number redrawn in its own format (:func:`_resample`), except the literals of the
    turn's ``code``, which echo the action and tell nothing of the slice. Words, keys, punctuation, list lengths and
    None placements stay, so the sham has the real one's characters at every non-digit position and its length; what
    it still carries of the slice is that structure (how many regions a call listed, whether a box had a mirror) and
    each number's format (sign, digit count, whether it is below 1)."""
    echoed = {match.group(0) for match in _NUMBER.finditer(code)}
    rng = np.random.default_rng(seed)
    return _NUMBER.sub(lambda m: m.group(0) if m.group(0) in echoed else _resample(m, rng), observation)


def answer_target(answer: rewards.Answer) -> str:
    """y*: the episode's own parsed answer as the fenced block the system prompt asks for, integral coordinates as
    integers, so its formatting is the same for every turn it is scored after."""
    boxes = [
        {"box": [int(v) if float(v).is_integer() else float(v) for v in box], "confidence": float(confidence)}
        for box, confidence in zip(answer.boxes.tolist(), answer.confidences.tolist(), strict=True)
    ]
    return f"```json\n{json.dumps({'boxes': boxes, 'search_complete': answer.search_complete})}\n```"


def verified_answer(answer: rewards.Answer, gold_xywh: Sequence[Sequence[float]]) -> rewards.Answer | None:
    """``answer`` restricted to its true positives under the scorer's matching (:func:`nova_scorer.match_image`, greedy
    by confidence at IoU 0.30), in the answer's order; ``None`` when it has none. The y* of ``causal_credit_target:
    verified``: a turn earns credit only for moving the policy toward the boxes that are right."""
    predictions = [
        nova_scorer.Prediction(tuple(box), confidence)
        for box, confidence in zip(answer.boxes.tolist(), answer.confidences.tolist(), strict=True)
    ]
    # match_image ranks the predictions by this stable sort; its true_positive rows follow that rank.
    order = np.argsort(-answer.confidences, kind="stable")
    true_positive = np.zeros(len(predictions), bool)
    true_positive[order] = nova_scorer.match_image(predictions, gold_xywh).true_positive[:, 0]
    if not true_positive.any():
        return None
    return rewards.Answer(answer.boxes[true_positive], answer.confidences[true_positive], answer.search_complete)


def _bounded_mass_scale(scores: np.ndarray, n: np.ndarray, low: float, high: float) -> np.ndarray:
    """``clip(c exp(scores), low, high)`` with the c that makes its ``n``-weighted mean 1. The weighted sum f(c) is
    piecewise linear and non-decreasing in c, from ``low`` to ``high`` times the mass, so c is solved exactly on the
    segment between the two breakpoints that bracket the mass: no clip-then-renormalise loop, whose renormalising
    breaks the bounds. Solved in log c, so a score far below the others never underflows out of the solve."""
    mass = n.sum()

    def clipped(log_c: float) -> np.ndarray:
        with np.errstate(over="ignore"):
            return np.clip(np.exp(log_c + scores), low, high)

    breaks = np.unique(np.concatenate([math.log(low) - scores, math.log(high) - scores]))
    sums = np.array([(n * clipped(b)).sum() for b in breaks])
    k = int(np.searchsorted(sums, mass))
    if sums[k] == mass:
        return clipped(breaks[k])
    z = (breaks[k - 1] + breaks[k]) / 2 + scores
    at_low, at_high = z <= math.log(low), z >= math.log(high)
    free = ~(at_low | at_high)
    rest = mass - low * n[at_low].sum() - high * n[at_high].sum()
    with np.errstate(divide="ignore"):
        log_free_mass = np.logaddexp.reduce(np.log(n[free]) + scores[free])
    return clipped(math.log(rest) - log_free_mass)


def causal_turn_weights(
    deltas: Sequence[float | None],
    tokens: Sequence[int],
    answer_turn: int | None,
    *,
    temperature: float,
    bounds: tuple[float, float] = WEIGHT_BOUNDS,
) -> list[float]:
    """Per assistant turn, the weight its row's advantage takes when that advantage is positive (:func:`row_advantages`).
    The search turns, those before ``answer_turn``, take ``w_t = clip(c exp(Delta_t / temperature), *bounds)`` with c
    such that ``sum_t w_t n_t = sum_t n_t`` over them, ``n_t`` being ``tokens``; ``deltas`` holds each search turn's
    Delta_t (the mean per-token gap over y*'s tokens) and is read nowhere else. The answer turn and any turn after it
    take 1, and so does every turn when there is no answer, the search turns hold no tokens or their Delta_t are all
    equal. Monotone in Delta_t."""
    weights = np.ones(len(tokens))
    if answer_turn is None or answer_turn == 0:
        return weights.tolist()
    n = np.asarray(tokens[:answer_turn], float)
    if n.sum() == 0:
        return weights.tolist()
    scores = np.asarray(deltas[:answer_turn], float) / temperature
    if np.ptp(scores) == 0:
        return weights.tolist()
    weights[:answer_turn] = _bounded_mass_scale(scores, n, *bounds)
    return weights.tolist()


def row_advantages(advantage: float, weights: Sequence[float]) -> list[float]:
    """Each turn row's advantage: ``advantage * w_t`` when ``advantage > 0``, the episode's advantage unchanged on every
    row otherwise, so a failure is pushed down evenly and only a success's credit moves between turns."""
    if advantage > 0:
        return [advantage * w for w in weights]
    return [advantage] * len(weights)


def answer_logprob_gap(real: Sequence[float], sham: Sequence[float]) -> float:
    """Delta_t from y*'s per-token log-probs after the real and the sham observation: the gap of their means."""
    if len(real) != len(sham) or not real:
        raise ValueError(f"y* scored {len(real)} tokens after the real observation and {len(sham)} after the sham")
    return math.fsum(real) / len(real) - math.fsum(sham) / len(sham)


def validate_causal_credit(mode: str, server_url: str | None, temperature: float, target: str, tools: bool) -> None:
    """Raises on a malformed ``causal_credit`` setting."""
    if mode not in get_args(CausalCreditMode):
        raise ValueError(f"causal_credit must be one of {get_args(CausalCreditMode)}, got {mode!r}")
    if target not in get_args(CausalCreditTarget):
        raise ValueError(f"causal_credit_target must be one of {get_args(CausalCreditTarget)}, got {target!r}")
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"causal_credit_temperature must be finite and positive, got {temperature}")
    if mode == "off":
        return
    if not server_url:
        raise ValueError(
            f"causal_credit: {mode} scores each answer on the rollout server, so it needs causal_credit_server_url: "
            "set it to the run's rollout_server_url, or set causal_credit: off."
        )
    if not tools:
        raise ValueError(f"causal_credit: {mode} credits tool observations, and tools: false has none.")


Post = Callable[[str, dict], Awaitable[dict]]


def json_poster(session: aiohttp.ClientSession, server_url: str) -> Post:
    """``post(path, body)``: the server's JSON reply, raising on a status other than 200."""
    base = server_url.rstrip("/")

    async def post(path: str, body: dict) -> dict:
        async with session.post(f"{base}{path}", json=body) as response:
            if response.status != 200:
                raise RuntimeError(f"{base}{path} answered {response.status}: {(await response.text())[:500]}")
            return await response.json()

    return post


def _action_text(message: dict) -> str:
    """What the model wrote in a turn: its text and each call's arguments, parsed where they are JSON."""
    parts = [message["content"] if isinstance(message.get("content"), str) else ""]
    for call in message.get("tool_calls") or ():
        arguments = call["function"]["arguments"]
        if isinstance(arguments, str):
            with contextlib.suppress(json.JSONDecodeError):
                arguments = json.loads(arguments)
        parts.extend(map(str, arguments.values()) if isinstance(arguments, dict) else [str(arguments)])
    return "\n".join(parts)


def counterfactual_contexts(messages: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """Per search turn t (every assistant turn but the last, which answers), the engine-view context through turn t's
    observations, real and with each of them replaced by :func:`sham_observation`, seeded by t and the turn's action."""
    assistant = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    contexts = []
    for t, (start, end) in enumerate(zip(assistant, assistant[1:], strict=False)):
        action = _action_text(messages[start])
        seed = zlib.crc32(f"{t}\n{action}".encode())
        sham = [
            {**m, "content": sham_observation(m["content"], action, seed)}
            if m["role"] == "tool" and isinstance(m["content"], str)
            else m
            for m in messages[start + 1 : end]
        ]
        contexts.append((messages[:end], [*messages[: start + 1], *sham]))
    return contexts


def _tail_logprobs(entries: list[dict | None], tail: list[int]) -> list[float]:
    """The prompt log-probs of the last ``len(tail)`` tokens, which must be ``tail``. At ``prompt_logprobs: 0`` each
    entry holds only its own token, keyed by its id."""
    rows = entries[-len(tail) :]
    ids = [int(next(iter(row))) for row in rows]
    if ids != tail:
        raise ValueError(f"the scored prompt ends on tokens {ids}, not y*'s {tail}: the template moved y*'s boundary")
    return [float(next(iter(row.values()))["logprob"]) for row in rows]


async def turn_token_logprobs(
    post: Post, messages: list[dict], tools: list[dict] | None, target: str, request_fields: dict
) -> tuple[list[int], list[list[float]], list[list[float]]]:
    """y*'s token ids and, per search turn of a finished episode, the log-prob of each of y*'s tokens after the real
    and after the sham observations, ``messages`` being its engine view (system to answer) and ``target`` y*. Each
    context is scored with y* as a closing assistant turn through the chat route's ``prompt_logprobs``,
    ``request_fields`` (the episode's reasoning level) laid under the scoring fields."""
    tail = (await post("/tokenize", {"prompt": target, "add_special_tokens": False}))["tokens"]

    async def answer_logprobs(context: list[dict]) -> list[float]:
        body = {
            **request_fields,
            "messages": [*context, {"role": "assistant", "content": target}],
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 0,
            "add_generation_prompt": False,
            "continue_final_message": True,
        }
        if tools:
            body["tools"] = tools
        return _tail_logprobs((await post("/v1/chat/completions", body))["prompt_logprobs"], tail)

    pairs = counterfactual_contexts(messages)
    scored = await asyncio.gather(*(answer_logprobs(context) for pair in pairs for context in pair))
    return tail, scored[0::2], scored[1::2]


async def turn_deltas(
    post: Post, messages: list[dict], tools: list[dict] | None, target: str, request_fields: dict
) -> list[float]:
    """Delta_t per search turn of a finished episode: the gap of y*'s per-token means that
    :func:`turn_token_logprobs` scores."""
    _, real, sham = await turn_token_logprobs(post, messages, tools, target, request_fields)
    return [answer_logprob_gap(r, s) for r, s in zip(real, sham, strict=True)]


async def probe_turn_deltas(
    server_url: str, messages: list[dict], tools: list[dict] | None, target: str, request_fields: dict | None = None
) -> list[float]:
    """:func:`turn_deltas` against a live server, for a probe outside a run."""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)) as session:
        return await turn_deltas(json_poster(session, server_url), messages, tools, target, request_fields or {})
