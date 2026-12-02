"""Kept trajectories as Halo SFT-VLM rows: the conversation under ``prompt`` in the OpenAI tool-call shape the Qwen3.5
vision template renders (the slice as an ``image`` part on the first user turn, call arguments as mappings) and the
tool schemas under ``tools``. An assistant turn's ``reasoning_content`` (its think block) is the teacher's reasoning
summary, its raw reasoning verbatim, or empty, as the row's metadata records. Row metadata (with the teacher's provenance)
goes to a separate file so no extra column reaches the trainer."""

import json
from typing import Any

THINK_CONTENT = {
    "summary": "the teacher's reasoning summary (OpenAI reasoning.summary), not its raw reasoning",
    "raw": "the teacher model's own raw reasoning (Chat Completions reasoning field), verbatim, not a summary",
    "empty": "empty: the template renders an empty think block",
}
THINK_MODES = tuple(THINK_CONTENT)


def sft_message(message: dict[str, Any], think: str) -> dict[str, Any]:
    if message["role"] == "user" and message.get("images"):
        parts = [{"type": "image", "image": path} for path in message["images"]]
        return {"role": "user", "content": [*parts, {"type": "text", "text": message["content"]}]}
    out = {"role": message["role"], "content": message["content"]}
    if message["role"] == "assistant":
        if think != "empty" and message.get("reasoning_content"):
            out["reasoning_content"] = message["reasoning_content"]
        if message.get("tool_calls"):
            out["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": json.loads(call["function"]["arguments"]),
                    },
                }
                for call in message["tool_calls"]
            ]
    if message["role"] == "tool":
        out.update(tool_call_id=message["tool_call_id"], name=message["name"])
    return out


def sft_row(record: dict[str, Any], think: str) -> dict[str, Any]:
    """``think`` is one of :data:`THINK_MODES`."""
    return {"prompt": [sft_message(m, think) for m in record["messages"]], "tools": record["tools"]}


def sft_meta(record: dict[str, Any], think: str) -> dict[str, Any]:
    """The row's provenance: run, image, stratum, the teacher (model, backend, sampling sent), what its think blocks
    hold, and its grade. Records written before the Token Factory backend carry no backend or sampling: OpenAI ones."""
    return {
        "run_id": record.get("run_id"),
        "image": record["image"],
        "case_id": record["case_id"],
        "stratum": record["stratum"],
        "attempt": record["attempt"],
        "model": record["model"],
        "backend": record.get("backend", "openai"),
        "think": THINK_CONTENT[think],
        "sampling": record["sampling"] if "sampling" in record else {"temperature": record["temperature"]},
        "outcome": record["info"]["localiser_metrics"]["r_out"],
        "reward": record["reward"],
    }
