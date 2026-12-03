"""The teacher that plays the student's episodes behind a hard spend cap: an OpenAI vision model (Responses API, reasoning
summaries), an open-weight thinking model on Nebius Token Factory or OpenRouter (Chat Completions, its raw reasoning),
or a scripted fake for dry runs. A teacher reads only the conversation the environment shows the student, never the row's
gold boxes, and the API key never leaves the client (errors are redacted before they are logged or stored)."""

import json
import logging
import math
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai

logger = logging.getLogger(__name__)

# Characters a reasoning token, to split a completion whose usage counts no reasoning tokens.
CHARS_PER_TOKEN = 4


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


@dataclass(frozen=True)
class OpenWeightModel:
    """An open-weight model behind Chat Completions: its price, the thinking-mode sampling its model card recommends
    (keys the Chat Completions API does not name go in ``extra_body``), the chat-template switches that turn its
    reasoning on, and the providers a router may serve it from (empty: the backend serves it itself)."""

    price: Price
    sampling: dict[str, float]
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    providers: tuple[str, ...] = ()


# Prices: the Token Factory catalogue, read 2026-12-02 (cached input billed as uncached, so the cap stays an upper
# bound). Sampling: each model's Hugging Face card, thinking mode (vision settings where the card gives them).
TOKEN_FACTORY_MODELS = {
    "Qwen/Qwen3.8-27B": OpenWeightModel(
        Price(0.45, 0.45, 3.00),
        {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
        {"enable_thinking": True},
    ),
    "moonshotai/Kimi-K3.1-Pro": OpenWeightModel(Price(2.00, 2.00, 10.00), {"temperature": 1.0, "top_p": 0.95}),
    "zai-org/GLM-5.3-Flash": OpenWeightModel(Price(0.15, 0.15, 0.50), {"temperature": 1.0, "top_p": 0.95}),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": OpenWeightModel(
        Price(0.30, 0.30, 1.20), {"temperature": 1.0, "top_p": 1.0}
    ),
    "nvidia/Nemotron-3.5-Super-VL": OpenWeightModel(Price(0.30, 0.30, 0.90), {"temperature": 0.6, "top_p": 0.95}),
}
# Prices: the cost cap's upper bound per model on OpenRouter, above what the pinned provider bills; a turn is charged
# the cost its response reports. Sampling: each model's Hugging Face card, thinking mode for general tasks, less the
# card's neutral min_p 0 and repetition_penalty 1, which the pinned provider does not take under require_parameters.
# The provider is Alibaba (Qwen's own Model Studio): of the endpoints OpenRouter listed on 2026-12-02, none lists bf16
# (the 397B's others are fp8 or unlabelled), and Alibaba is the 122B's only one.
OPENROUTER_MODELS = {
    "qwen/qwen3.5-397b-a17b": OpenWeightModel(
        Price(0.50, 0.50, 3.60),
        {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        providers=("alibaba",),
    ),
    "qwen/qwen3.5-122b-a10b": OpenWeightModel(
        Price(0.26, 0.26, 2.08),
        {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
        providers=("alibaba",),
    ),
}
CHAT_SAMPLING_PARAMS = frozenset({"temperature", "top_p", "presence_penalty", "frequency_penalty"})
_THINK_BLOCK = re.compile(r"^\s*(?:<think>)?(.*?)</think>\s*", re.DOTALL)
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


def resolve_model(available: Sequence[str], requested: str | None, priced: Sequence[str] = MODEL_PREFERENCE) -> str:
    """``requested`` when given, else the first of ``priced`` (strongest first) the API lists. Raises when the chosen
    model is not listed or not in ``priced``, since the spend cap could not be enforced."""
    if requested is not None:
        if requested not in available:
            raise ValueError(f"model {requested!r} is not in this key's /v1/models list; pick one it lists")
        model = requested
    else:
        model = next((m for m in priced if m in available), None)
        if model is None:
            raise ValueError(f"none of {tuple(priced)} is in this key's /v1/models list; pass --model")
    if model not in priced:
        raise ValueError(f"model {model!r} has no price entry, so the spend cap cannot be enforced; add its price")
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
    settle waits for them; one that cannot fit beside what is already spent ends the run. ``spent_usd`` is what the run
    spent before this process, so the cap holds across restarts."""

    def __init__(self, budget_usd: float, spent_usd: float = 0.0):
        self.budget_usd = budget_usd
        self.spent_usd = spent_usd
        self.reserved_usd = 0.0
        self.exhausted = spent_usd >= budget_usd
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
    """``reasoning`` is what the teacher's ``reasoning_kind`` names: the model's reasoning summary or its raw reasoning.
    ``request`` and ``response`` describe the call for the record: parameters sent, status, refusal."""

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
    """``reasoning_kind`` is ``summary`` or ``raw``; ``carries_reasoning`` asks the episode loop to put each earlier
    turn's reasoning back on its assistant message, as the model's chat template renders it."""

    model: str
    backend: str
    reasoning_kind: str
    carries_reasoning: bool
    sampling: dict[str, float]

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


def _estimate_chat_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    images = sum(
        part.get("type") == "image_url"
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )
    text = json.dumps(
        [m if not isinstance(m.get("content"), list) else {**m, "content": ""} for m in messages], ensure_ascii=False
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


class ApiTeacherBase(ABC):
    """A teacher behind an HTTP API: a hard spend cap, and transient failures (rate limits, timeouts, 5xx) retried with
    jittered exponential backoff; a refused optional sampling parameter is dropped once for the run."""

    carries_reasoning = False

    def __init__(self, client: openai.OpenAI, model: str, price: Price, spend_cap: SpendCap, max_output_tokens: int):
        self.client = client
        self.model = model
        self.price = price
        self.spend_cap = spend_cap
        self.max_output_tokens = max_output_tokens

    @abstractmethod
    def _send(self, params: dict[str, Any]) -> Any:
        """The API's response to ``params``."""

    @abstractmethod
    def _summary(self, params: dict[str, Any]) -> dict[str, Any]:
        """What ``params`` sent, without text or image bytes."""

    @property
    def dropped_params(self) -> set[str]:
        """The optional parameters this model has refused, which no request to it sends any more."""
        with _unsupported_lock:
            return set(unsupported_by_model.get(self.model, ()))

    def _reserve(self, prompt_tokens: int) -> float:
        reserve = (
            prompt_tokens * max(self.price.input, self.price.cache_write or 0.0)
            + self.max_output_tokens * self.price.output
        ) / 1e6
        self.spend_cap.reserve(reserve)
        return reserve

    def _create(self, build: Callable[[], dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
        """The response and the parameters (``build()``, rebuilt after a refused parameter) that produced it. Raises
        :class:`TeacherRequestError` on a refusal other than an optional sampling parameter, and once transient
        failures outlast ``MAX_TRIES``."""
        for tries in range(1, MAX_TRIES + 1):
            params = {key: value for key, value in build().items() if key not in self.dropped_params}
            try:
                return self._send(params), params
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
            {"request": self._summary(params), "dropped": sorted(self.dropped_params), "tries": MAX_TRIES},
        )

    def _failure(self, what: str, error: openai.APIError, params: dict[str, Any], tries: int) -> TeacherRequestError:
        details = {**error_details(error), "request": self._summary(params), "dropped": sorted(self.dropped_params)}
        details["tries"] = tries
        logger.warning("%s: %s", what, details)
        return TeacherRequestError(f"{what}: {details['error_class']} {details['message']}", details)


class OpenAITeacher(ApiTeacherBase):
    """The Responses API with function tools and reasoning summaries, stateless (``store`` off, the full history sent
    each turn, no earlier reasoning). ``reasoning_effort`` ``None`` sends no reasoning settings, ``"none"`` turns
    reasoning off (and asks for no summary)."""

    backend = "openai"
    reasoning_kind = "summary"

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        spend_cap: SpendCap,
        max_output_tokens: int,
        reasoning_effort: str | None,
    ):
        super().__init__(client, model, PRICES[model], spend_cap, max_output_tokens)
        self.reasoning_effort = reasoning_effort
        self.sampling: dict[str, float] = {}

    def respond(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], attempt: Attempt) -> TeacherTurn:
        items = response_input(messages)
        reserve = self._reserve(_estimate_prompt_tokens(items))
        cost = 0.0
        try:
            response, params = self._create(lambda: self._params(items, response_tools(tools), attempt))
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
        return params

    def _send(self, params: dict[str, Any]) -> Any:
        return self.client.responses.create(**params)

    def _summary(self, params: dict[str, Any]) -> dict[str, Any]:
        return request_summary(params)


def chat_messages(messages: list[dict[str, Any]], carry_key: str) -> list[dict[str, Any]]:
    """The observation as Chat Completions messages: images stay data-URL ``image_url`` parts, and an assistant turn's
    reasoning goes back under ``carry_key``."""
    out = []
    for message in messages:
        sent = {key: value for key, value in message.items() if key not in ("thinking", "reasoning_content")}
        reasoning = message.get("reasoning_content") or message.get("thinking")
        if message["role"] == "assistant" and reasoning:
            sent[carry_key] = reasoning
        out.append(sent)
    return out


def _detail_text(details: list[dict[str, Any]]) -> str:
    """The raw reasoning in OpenRouter ``reasoning_details``: its ``reasoning.text`` blocks in order (a summary or an
    encrypted block is not raw reasoning)."""
    return "".join(block.get("text") or "" for block in details if block.get("type") == "reasoning.text")


def split_reasoning(message: Any, fields: Sequence[str]) -> tuple[str, str, str]:
    """(reasoning, visible text, where the reasoning was found) of a Chat Completions message: the first of its
    ``fields`` that holds any (``reasoning_details`` read as its raw text blocks), else a think block leading its
    content, else none."""
    found = {**(getattr(message, "model_extra", None) or {}), **message.model_dump()}
    content = message.content or ""
    for name in fields:
        value = _detail_text(found.get(name) or []) if name == "reasoning_details" else found.get(name)
        if value:
            return value, content, name
    block = _THINK_BLOCK.match(content)
    if block:
        return block.group(1).strip(), content[block.end() :], "think_tags"
    return "", content, "none"


def chat_request_summary(params: dict[str, Any], carry_key: str) -> dict[str, Any]:
    """What a Chat Completions request sent, without text or image bytes: every scalar parameter, the extra body, the
    tool names, the message roles, how many assistant turns carried reasoning back, and each image's size."""
    images = [
        {"bytes": len(part["image_url"]["url"].partition(",")[2]) * 3 // 4}
        for message in params["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]
    return {
        **{key: value for key, value in params.items() if key not in ("messages", "tools")},
        "tools": [tool["function"]["name"] for tool in params["tools"]],
        "messages": [message["role"] for message in params["messages"]],
        "reasoning_carried": sum(bool(message.get(carry_key)) for message in params["messages"]),
        "images": images,
    }


def _chat_usage(raw: Any, reasoning: str) -> dict[str, int]:
    """Chat usage under the names the cost and the record use. A response that returns reasoning text but counts no
    reasoning tokens is charged ``CHARS_PER_TOKEN`` characters a token, so visible tokens never include reasoning."""
    prompt_details = getattr(raw, "prompt_tokens_details", None)
    completion_details = getattr(raw, "completion_tokens_details", None)
    counted = getattr(completion_details, "reasoning_tokens", None) or (raw.model_extra or {}).get("reasoning_tokens")
    return {
        "prompt_tokens": raw.prompt_tokens,
        "completion_tokens": raw.completion_tokens,
        "cached_tokens": getattr(prompt_details, "cached_tokens", None) or 0,
        "reasoning_tokens": counted or min(raw.completion_tokens, math.ceil(len(reasoning) / CHARS_PER_TOKEN)),
    }


def _chat_cost(raw: Any, usage: dict[str, int], price: Price) -> float:
    """The cost the response reports (OpenRouter's ``usage.cost``), else the usage at ``price``."""
    reported = (getattr(raw, "model_extra", None) or {}).get("cost")
    return float(reported) if reported is not None else usage_cost(usage, price)


class ChatCompletionsTeacher(ApiTeacherBase):
    """An open-weight thinking model through Chat Completions: the slice as a base64 data URL, function tools, the
    model card's sampling, and the model's own raw reasoning captured verbatim and sent back on later turns. A backend
    names its endpoint, its key's environment variable, its priced models, where its responses put the reasoning and
    the assistant-message key that carries it back, and adds its own request fields in ``_backend_params``."""

    reasoning_kind = "raw"
    carries_reasoning = True
    base_url: str
    api_key_env: str
    models: dict[str, OpenWeightModel]
    reasoning_fields: tuple[str, ...]
    carry_key: str

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        spend_cap: SpendCap,
        max_output_tokens: int,
        reasoning_effort: str | None,
    ):
        spec = self.models[model]
        super().__init__(client, model, spec.price, spend_cap, max_output_tokens)
        self.spec = spec
        self.sampling = spec.sampling
        self.reasoning_effort = reasoning_effort

    def respond(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], attempt: Attempt) -> TeacherTurn:
        sent = chat_messages(messages, self.carry_key)
        reserve = self._reserve(_estimate_chat_prompt_tokens(sent))
        cost = 0.0
        started = time.monotonic()
        try:
            response, params = self._create(lambda: self._params(sent, tools))
            choice = response.choices[0]
            reasoning, text, source = split_reasoning(choice.message, self.reasoning_fields)
            usage = _chat_usage(response.usage, reasoning)
            cost = _chat_cost(response.usage, usage, self.price)
        finally:
            self.spend_cap.settle(reserve, cost)
        calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in choice.message.tool_calls or []
        ]
        finish = choice.finish_reason
        details = (getattr(choice.message, "model_extra", None) or {}).get("reasoning_details") or []
        described = {
            "id": response.id,
            "model": response.model,
            "provider": (getattr(response, "model_extra", None) or {}).get("provider"),
            "finish_reason": finish,
            "refusal": getattr(choice.message, "refusal", None),
            "content_chars": len(text),
            "reasoning_chars": len(reasoning),
            "reasoning_source": source,
            "reasoning_detail_types": sorted({block.get("type") for block in details}),
            "tool_calls": len(calls),
            "seconds": round(time.monotonic() - started, 2),
        }
        if not (text.strip() or calls):
            logger.warning("teacher turn carries no content or call: %s, usage %s", described, usage)
        return TeacherTurn(text, calls, finish, usage, cost, reasoning, self._summary(params), described)

    def _params(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        extra = {key: value for key, value in self.sampling.items() if key not in CHAT_SAMPLING_PARAMS}
        if self.spec.template_kwargs:
            extra["chat_template_kwargs"] = self.spec.template_kwargs
        params = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": self.max_output_tokens,
            **{key: value for key, value in self.sampling.items() if key in CHAT_SAMPLING_PARAMS},
        }
        extra |= self._backend_params()
        if extra:
            params["extra_body"] = extra
        return params

    @abstractmethod
    def _backend_params(self) -> dict[str, Any]:
        """The backend's own request-body fields, sent beside the shared ones."""

    def _send(self, params: dict[str, Any]) -> Any:
        return self.client.chat.completions.create(**params)

    def _summary(self, params: dict[str, Any]) -> dict[str, Any]:
        return chat_request_summary(params, self.carry_key)


class TokenFactoryTeacher(ChatCompletionsTeacher):
    """Nebius Token Factory. Reasoning comes back in ``reasoning_content`` (``reasoning`` on DeepSeek) and goes back as
    ``reasoning_content``, the key every Token Factory model's template renders. ``reasoning_effort`` ``None`` sends
    none, leaving the model's default."""

    backend = "tokenfactory"
    base_url = "https://api.tokenfactory.nebius.com/v1/"
    api_key_env = "NEBIUS_API_KEY"
    models = TOKEN_FACTORY_MODELS
    reasoning_fields = ("reasoning_content", "reasoning")
    carry_key = "reasoning_content"

    def _backend_params(self) -> dict[str, Any]:
        return {} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort}


class OpenRouterTeacher(ChatCompletionsTeacher):
    """OpenRouter, pinned to the model's listed providers with no fallback, only to an endpoint that takes every
    parameter sent and does not collect the data. Reasoning is asked for with the ``reasoning`` object (``effort`` when
    ``reasoning_effort`` is set, else on at the model's default), read from ``reasoning`` or else the text of
    ``reasoning_details``, and sent back as ``reasoning``; each turn records the provider that served it."""

    backend = "openrouter"
    base_url = "https://openrouter.ai/api/v1"
    api_key_env = "OPENROUTER_API_KEY"
    models = OPENROUTER_MODELS
    reasoning_fields = ("reasoning", "reasoning_details")
    carry_key = "reasoning"

    def _backend_params(self) -> dict[str, Any]:
        reasoning = {"effort": self.reasoning_effort} if self.reasoning_effort is not None else {"enabled": True}
        provider = {"require_parameters": True, "data_collection": "deny"}
        if self.spec.providers:
            provider |= {"only": list(self.spec.providers), "allow_fallbacks": False}
        return {"reasoning": reasoning, "provider": provider}


CHAT_TEACHERS = {teacher.backend: teacher for teacher in (TokenFactoryTeacher, OpenRouterTeacher)}


_REGION_BOX = re.compile(r"'box': \[(\d+), (\d+), (\d+), (\d+)\]")
_Z_SCORE = re.compile(r"'z_vs_head': (-?\d+(?:\.\d+)?)")


class FakeTeacher:
    """A scripted reader for dry runs: global symmetry and a bright-region threshold, a crop of the largest region,
    then a box on it when its z-score stands out (quoting that z-score), else an empty answer; each turn carries a
    one-line reasoning summary."""

    model = "fake-teacher"
    backend = "fake"
    reasoning_kind = "summary"
    carries_reasoning = False
    sampling: dict[str, float] = {}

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
