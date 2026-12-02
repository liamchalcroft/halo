"""The teacher that plays the student's episodes: an OpenAI vision chat model behind a hard spend cap, or a scripted fake
for dry runs. A teacher reads only the conversation the environment shows the student, never the row's gold boxes, and
the API key never leaves the client (errors are redacted before they are logged or stored)."""

import json
import logging
import random
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Price:
    """USD per million tokens, standard tier. ``cache_write`` prices uncached input where the model bills writes above
    plain input, so the cap stays an upper bound."""

    input: float
    cached_input: float
    output: float
    cache_write: float | None = None


# developers.openai.com/api/docs/pricing, read 2026-12-02. Strongest first: the first one /v1/models lists is used.
PRICES = {
    "gpt-6.2-astra": Price(8.00, 0.40, 40.00, cache_write=10.00),
    "gpt-6-astra": Price(10.00, 1.00, 50.00),
    "gpt-6.2-sol": Price(2.00, 0.10, 10.00),
    "gpt-6.1-sol": Price(2.00, 0.10, 10.00),
    "gpt-5.5": Price(5.00, 0.50, 30.00),
    "gpt-5.4": Price(2.50, 0.25, 15.00),
}
MODEL_PREFERENCE = tuple(PRICES)
# A sampling parameter some reasoning models refuse: once a model refuses it, no later request to that model sends it,
# and its attempts differ only by the model's own sampling.
OPTIONAL_PARAMS = ("temperature",)
MAX_TRIES = 6
IMAGE_TOKENS_ESTIMATE = 1500
_UNSUPPORTED_PARAM = re.compile(r"unsupported parameter:\s*'?(\w+)", re.IGNORECASE)
_SECRET = re.compile(r"(Bearer\s+|sk-)[A-Za-z0-9_\-]{8,}|(?i:authorization)\s*[:=]\s*\S+")


# Per model, the optional parameters it has refused in this process.
unsupported_by_model: dict[str, set[str]] = {}
_unsupported_lock = threading.Lock()


class BudgetExhausted(RuntimeError):
    """The spend cap leaves no room for another request."""


class TeacherRequestError(RuntimeError):
    """A request the API refused or kept failing; ``details`` holds the request's shape (never its content or headers)
    and the API's status, error code, parameter and redacted message."""

    def __init__(self, message: str, details: dict[str, Any]):
        super().__init__(redact(message))
        self.details = details


def redact(text: str) -> str:
    """``text`` with API keys and Authorization headers masked."""
    return _SECRET.sub("[redacted]", text)


def find_unsupported_param(error: openai.BadRequestError) -> str | None:
    """The optional parameter ``error`` refuses as unsupported, read from its ``param`` or else its message, or None
    when it refuses something else."""
    message = str(error)
    param = error.param or next(iter(_UNSUPPORTED_PARAM.findall(message)), None)
    unsupported = (error.code or "").startswith("unsupported") or any(
        phrase in message.lower() for phrase in ("unsupported parameter", "not supported")
    )
    return param if param in OPTIONAL_PARAMS and unsupported else None


def resolve_model(available: Sequence[str], requested: str | None) -> str:
    """``requested`` when given, else the first of :data:`MODEL_PREFERENCE` the API lists. Raises when the chosen
    model is not listed or has no price, since the spend cap could not be enforced."""
    if requested is not None:
        if requested not in available:
            raise ValueError(f"model {requested!r} is not in this key's /v1/models list; pick one it lists")
        model = requested
    else:
        model = next((m for m in MODEL_PREFERENCE if m in available), None)
        if model is None:
            raise ValueError(f"none of {MODEL_PREFERENCE} is in this key's /v1/models list; pass --model")
    if model not in PRICES:
        raise ValueError(f"model {model!r} has no entry in PRICES, so the spend cap cannot be enforced; add its price")
    return model


def usage_cost(usage: dict[str, int], price: Price) -> float:
    cached = usage.get("cached_tokens", 0)
    uncached = usage["prompt_tokens"] - cached
    write = price.cache_write if price.cache_write is not None else price.input
    return (
        uncached * max(price.input, write) + cached * price.cached_input + usage["completion_tokens"] * price.output
    ) / 1e6


class SpendCap:
    """A thread-safe hard cap: a request reserves its worst-case cost before it is sent and settles to its billed cost
    after, so concurrent requests can never overshoot ``budget_usd``. A reservation that fits only once in-flight ones
    settle waits for them; one that cannot fit beside what is already spent ends the run."""

    def __init__(self, budget_usd: float):
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.exhausted = False
        self._settled = threading.Condition()

    def reserve(self, usd: float) -> None:
        with self._settled:
            while self.spent_usd + self.reserved_usd + usd > self.budget_usd:
                if self.exhausted or self.spent_usd + usd > self.budget_usd:
                    self.exhausted = True
                    raise BudgetExhausted(f"spent ${self.spent_usd:.2f} of ${self.budget_usd:.2f}")
                self._settled.wait()
            if self.exhausted:
                raise BudgetExhausted(f"spent ${self.spent_usd:.2f} of ${self.budget_usd:.2f}")
            self.reserved_usd += usd

    def settle(self, reserved: float, actual: float) -> None:
        with self._settled:
            self.reserved_usd -= reserved
            self.spent_usd += actual
            self._settled.notify_all()


@dataclass(frozen=True)
class Attempt:
    """One attempt's sampling settings: ``temperature`` is dropped where the model refuses it, and ``seed`` (which the
    Responses API does not take) only names the attempt and drives the fake teacher."""

    index: int
    seed: int
    temperature: float


@dataclass
class TeacherTurn:
    """``reasoning`` is the model's reasoning summary, not its raw reasoning. ``request`` and ``response`` describe the
    call for the record: parameters sent, status, refusal."""

    text: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    reasoning: str = ""
    request: dict[str, Any] = field(default_factory=dict)
    response: dict[str, Any] = field(default_factory=dict)

    @property
    def visible_tokens(self) -> int:
        """Output tokens the student would have to write: the completion less the model's hidden reasoning."""
        return self.usage.get("completion_tokens", 0) - self.usage.get("reasoning_tokens", 0)


class Teacher(Protocol):
    model: str

    def respond(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], attempt: Attempt) -> TeacherTurn:
        """The assistant turn after ``messages`` (the environment's observation, as the student reads it)."""


def _content_part(part: dict[str, Any]) -> dict[str, Any]:
    if part["type"] == "image_url":
        return {"type": "input_image", "image_url": part["image_url"]["url"], "detail": "high"}
    return {"type": "input_text", "text": part["text"]}


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The observation as Responses API input items, with the full history each turn and no earlier reasoning (the
    student's rollouts carry none either): a call becomes a ``function_call`` and its reply a
    ``function_call_output`` under the same call id, and images go at full detail."""
    items = []
    for message in messages:
        role, content = message["role"], message.get("content")
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": content})
            continue
        if isinstance(content, list):
            items.append({"role": role, "content": [_content_part(part) for part in content]})
        elif content or role != "assistant":
            items.append({"role": role, "content": content or ""})
        for call in message.get("tool_calls") or []:
            function = call["function"]
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": function["name"],
                    "arguments": function["arguments"],
                }
            )
    return items


def response_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The environment's chat-completions tool schemas in the Responses shape, unchanged and not strict."""
    return [{"type": "function", **tool["function"], "strict": False} for tool in tools]


def _estimate_prompt_tokens(items: list[dict[str, Any]]) -> int:
    images = sum(
        part.get("type") == "input_image"
        for item in items
        if isinstance(item.get("content"), list)
        for part in item["content"]
    )
    text = json.dumps(
        [item if not isinstance(item.get("content"), list) else {**item, "content": ""} for item in items],
        ensure_ascii=False,
    )
    return len(text) // 3 + IMAGE_TOKENS_ESTIMATE * images


def request_summary(params: dict[str, Any]) -> dict[str, Any]:
    """What a request sent, without its text or image bytes: every scalar parameter, the tool names, the input item
    kinds and each image's size and detail."""
    images = [
        {"bytes": len(part["image_url"].partition(",")[2]) * 3 // 4, "detail": part.get("detail")}
        for item in params["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if part.get("type") == "input_image"
    ]
    return {
        **{key: value for key, value in params.items() if key not in ("input", "tools")},
        "tools": [tool["name"] for tool in params["tools"]],
        "input": [item.get("role") or item["type"] for item in params["input"]],
        "images": images,
    }


def error_details(error: BaseException) -> dict[str, Any]:
    return {
        "error_class": type(error).__name__,
        "status_code": getattr(error, "status_code", None),
        "code": getattr(error, "code", None),
        "param": getattr(error, "param", None),
        "type": getattr(error, "type", None),
        "request_id": getattr(error, "request_id", None),
        "message": redact(str(error))[:2000],
    }


def _usage(raw: Any) -> dict[str, int]:
    """Responses usage under the names the cost and the record use."""
    input_details = getattr(raw, "input_tokens_details", None)
    output_details = getattr(raw, "output_tokens_details", None)
    return {
        "prompt_tokens": raw.input_tokens,
        "completion_tokens": raw.output_tokens,
        "cached_tokens": getattr(input_details, "cached_tokens", None) or 0,
        "reasoning_tokens": getattr(output_details, "reasoning_tokens", None) or 0,
    }


def _finish_reason(response: Any, calls: list) -> str:
    """The chat-completions finish reason the environment reads: ``length`` for an output cut at its cap."""
    if response.status == "incomplete":
        reason = getattr(response.incomplete_details, "reason", None)
        return "length" if reason == "max_output_tokens" else str(reason)
    return "tool_calls" if calls else "stop"


class OpenAITeacher:
    """The Responses API with function tools and reasoning summaries, stateless (``store`` off, the full history sent
    each turn). Transient failures (rate limits, timeouts, 5xx) retry with jittered exponential backoff; a refused
    ``temperature`` is dropped once for the run. ``reasoning_effort`` ``None`` sends no reasoning settings, ``"none"``
    turns reasoning off (and asks for no summary)."""

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        spend_cap: SpendCap,
        max_output_tokens: int,
        reasoning_effort: str | None,
    ):
        self.client = client
        self.model = model
        self.price = PRICES[model]
        self.spend_cap = spend_cap
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort

    def respond(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], attempt: Attempt) -> TeacherTurn:
        items = response_input(messages)
        reserve = (
            _estimate_prompt_tokens(items) * max(self.price.input, self.price.cache_write or 0.0)
            + self.max_output_tokens * self.price.output
        ) / 1e6
        self.spend_cap.reserve(reserve)
        cost = 0.0
        try:
            response, params = self._create(items, response_tools(tools), attempt)
            usage = _usage(response.usage)
            cost = usage_cost(usage, self.price)
        finally:
            self.spend_cap.settle(reserve, cost)
        calls, texts, refusals, summaries = [], [], [], []
        for item in response.output:
            if item.type == "function_call":
                calls.append(
                    {
                        "id": item.call_id,
                        "type": "function",
                        "function": {"name": item.name, "arguments": item.arguments},
                    }
                )
            elif item.type == "message":
                for part in item.content:
                    (texts if part.type == "output_text" else refusals).append(
                        getattr(part, "text", None) or getattr(part, "refusal", "")
                    )
            elif item.type == "reasoning":
                summaries.extend(part.text for part in item.summary or [])
        text, reasoning = "".join(texts), "\n\n".join(summaries)
        finish = _finish_reason(response, calls)
        described = {
            "id": response.id,
            "model": response.model,
            "status": response.status,
            "finish_reason": finish,
            "refusal": "".join(refusals) or None,
            "content_chars": len(text),
            "reasoning_summary_chars": len(reasoning),
            "tool_calls": len(calls),
        }
        if described["refusal"] or not (text or calls):
            logger.warning("teacher turn carries no content or call: %s, usage %s", described, usage)
        return TeacherTurn(text, calls, finish, usage, cost, reasoning, request_summary(params), described)

    def _params(self, items: list[dict[str, Any]], tools: list[dict[str, Any]], attempt: Attempt) -> dict[str, Any]:
        params = {
            "model": self.model,
            "input": items,
            "tools": tools,
            "tool_choice": "auto",
            "max_output_tokens": self.max_output_tokens,
            "store": False,
            "temperature": attempt.temperature,
        }
        if self.reasoning_effort is not None:
            params["reasoning"] = {"effort": self.reasoning_effort}
            if self.reasoning_effort != "none":
                params["reasoning"]["summary"] = "auto"
        return {key: value for key, value in params.items() if key not in self.dropped_params}

    @property
    def dropped_params(self) -> set[str]:
        """The optional parameters this model has refused, which no request to it sends any more."""
        with _unsupported_lock:
            return set(unsupported_by_model.get(self.model, ()))

    def _create(
        self, items: list[dict[str, Any]], tools: list[dict[str, Any]], attempt: Attempt
    ) -> tuple[Any, dict[str, Any]]:
        """The response and the parameters that produced it. Raises :class:`TeacherRequestError` on a refusal other
        than an optional sampling parameter, and once transient failures outlast ``MAX_TRIES``."""
        for tries in range(1, MAX_TRIES + 1):
            params = self._params(items, tools, attempt)
            try:
                return self.client.responses.create(**params), params
            except openai.BadRequestError as error:
                param = find_unsupported_param(error)
                if param is None or param not in params:
                    raise self._failure("teacher request refused", error, params, tries) from None
                with _unsupported_lock:
                    unsupported_by_model.setdefault(self.model, set()).add(param)
                logger.warning("%s refuses %r; sending without it from now on", self.model, param)
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as error:
                if tries == MAX_TRIES:
                    raise self._failure(f"teacher request failed {tries} times", error, params, tries) from None
                wait = min(60.0, 2.0**tries) * (0.5 + random.random())
                logger.warning("teacher request %d failed (%s); retrying in %.1fs", tries, redact(str(error)), wait)
                time.sleep(wait)
            except openai.APIError as error:
                raise self._failure("teacher request refused", error, params, tries) from None
        raise TeacherRequestError(
            f"teacher request still refused after dropping {sorted(self.dropped_params)}",
            {"request": request_summary(params), "dropped": sorted(self.dropped_params), "tries": MAX_TRIES},
        )

    def _failure(self, what: str, error: openai.APIError, params: dict[str, Any], tries: int) -> TeacherRequestError:
        details = {**error_details(error), "request": request_summary(params), "dropped": sorted(self.dropped_params)}
        details["tries"] = tries
        logger.warning("%s: %s", what, details)
        return TeacherRequestError(f"{what}: {details['error_class']} {details['message']}", details)


_REGION_BOX = re.compile(r"'box': \[(\d+), (\d+), (\d+), (\d+)\]")
_Z_SCORE = re.compile(r"'z_vs_head': (-?\d+(?:\.\d+)?)")


class FakeTeacher:
    """A scripted reader for dry runs: global symmetry and a bright-region threshold, a crop of the largest region,
    then a box on it when its z-score stands out (quoting that z-score), else an empty answer; each turn carries a
    one-line reasoning summary."""

    model = "fake-teacher"

    def respond(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], attempt: Attempt) -> TeacherTurn:
        turn = sum(m["role"] == "assistant" for m in messages)
        last_tool = next((m["content"] for m in reversed(messages) if m["role"] == "tool"), "")
        if turn == 0:
            code = f"print(symmetry_diff())\nprint(threshold_regions({0.6 + 0.1 * attempt.index:.1f}, 1.0))"
            return self._call(turn, code, "Compare the hemispheres and list the bright regions first.")
        if turn == 1:
            box = _REGION_BOX.search(last_tool)
            x1, y1, x2, y2 = (int(v) for v in box.groups()) if box else (200, 200, 280, 280)
            return self._call(turn, f"print(crop_stats({x1}, {y1}, {x2}, {y2}))", "Measure the largest region.")
        box, z = _REGION_BOX.search(last_tool), _Z_SCORE.search(last_tool)
        if box and z and float(z.group(1)) > 1.0:
            boxes = [{"box": [int(v) for v in box.groups()], "confidence": 0.6}]
            text = f"The region stands out from the head with z-score {z.group(1)}."
        else:
            boxes, text = [], "No region stands out from the rest of the head."
        answer = json.dumps({"boxes": boxes, "search_complete": True})
        usage = {"completion_tokens": len(text) // 4 + 40}
        return TeacherTurn(f"{text}\n```json\n{answer}\n```", [], "stop", usage, reasoning="Decide from the z-score.")

    @staticmethod
    def _call(turn: int, code: str, reasoning: str) -> TeacherTurn:
        call = {"id": f"call_{turn}", "type": "function"}
        call["function"] = {"name": "python", "arguments": json.dumps({"code": code})}
        return TeacherTurn("", [call], "tool_calls", {"completion_tokens": len(code) // 4 + 10}, reasoning=reasoning)
