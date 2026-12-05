"""An exploratory NOVA reference from a model a provider serves over Chat Completions (Nebius Token Factory): the
no-tools arm's system prompt (its contract sha256 checked), user turn, sampling, seeds and per-turn token cap, the
answer parsed and scored as medimg.eval.eval_run does. Not under the contract: the provider serves the model, so a
seed and the thinking budget hold only as far as it honours them, and the run is labelled so. Writes
``<out>/nova.predictions.jsonl`` and ``<out>/nova.metrics.json``; ``NEBIUS_API_KEY`` is read from the environment:

    python -m medimg.eval.api_eval --model nvidia/Nemotron-3.5-Super-VL --out <dir> [--limit N] [--seeds 0,1,2] \\
        [--max-usd 9]
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import pathlib
import time
from typing import Any

from openai import APIError, AsyncOpenAI

from medimg.env.environment import DIRECT_SYSTEM_PROMPT
from medimg.env.rewards import parse_answer
from medimg.eval import contract, eval_set, records
from medimg.warmstart.teacher import TOKEN_FACTORY_MODELS, TokenFactoryTeacher

logger = logging.getLogger(__name__)

NOVA_SET_DIR = "nova-eval-set"
REQUEST_TIMEOUT_S = 600.0


def request(model: str, row: dict[str, Any], seed: int, terms: dict[str, Any]) -> dict[str, Any]:
    """The Chat Completions body of ``row``'s episode at ``seed``: the messages the no-tools arm sends, the contract's
    sampling and per-turn token cap, and the penalties sent explicitly off."""
    sampling = terms["sampling"]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": eval_set.image_data_uri(row["path"])}},
                    {"type": "text", "text": row["prompt"]},
                ],
            },
        ],
        "max_tokens": terms["budgets"]["max_tokens"],
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "seed": seed,
        **records.PENALTIES_OFF,
        "extra_body": {
            "top_k": sampling["top_k"],
            "min_p": sampling["min_p"],
            "repetition_penalty": sampling["repetition_penalty"],
        },
    }


def record(row: dict[str, Any], seed: int, reply: dict[str, Any]) -> dict[str, Any]:
    """:func:`medimg.eval.records.episode_record`'s fields for one API reply (``content``, ``finish_reason``,
    ``completion_tokens``, ``error``): a one-turn episode, completed when the reply carries an answer."""
    content = reply.get("content")
    completed = bool(content) and reply.get("finish_reason") != "length"
    answer = parse_answer(content) if completed else None
    return {
        "image": row["image"],
        "case": row["case"],
        "seed": seed,
        "gold": row["gold"],
        "lesion": bool(row["gold"]),
        "completed": completed,
        "parsed": answer is not None,
        "predictions": []
        if answer is None
        else [
            {"box": [float(v) for v in box], "confidence": float(c)}
            for box, c in zip(answer.boxes, answer.confidences, strict=True)
        ],
        "turns": 1,
        "tool_calls": 0,
        "focal_anomalies_calls": 0,
        "failed_cells": 0,
        "guard_refusals": 0,
        "length_capped": reply.get("finish_reason") == "length",
        "completion_tokens": reply.get("completion_tokens", 0),
        "reasoning_chars": reply.get("reasoning_chars", 0),
        "reward": None,
        "error": None,
        "generation_error": None,
        "request_error": reply.get("error"),
        "final_response": content if completed else None,
    }


class Budget:
    """The provider spend so far at the model's catalogue price; :meth:`has_room` turns false once ``max_usd`` is
    spent, and episodes not yet sent end unanswered with that as their request error."""

    def __init__(self, model: str, max_usd: float):
        self.price = TOKEN_FACTORY_MODELS[model].price
        self.max_usd = max_usd
        self.spent = 0.0
        self.prompt_tokens = self.completion_tokens = 0

    def charge(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.spent += (prompt_tokens * self.price.input + completion_tokens * self.price.output) / 1e6

    def has_room(self) -> bool:
        return self.spent < self.max_usd


async def _ask(client: AsyncOpenAI, body: dict[str, Any], budget: Budget) -> dict[str, Any]:
    if not budget.has_room():
        return {"error": f"not sent: the ${budget.max_usd:.2f} spend cap was reached"}
    try:
        response = await client.chat.completions.create(**body)
    except APIError as error:
        return {"error": f"Error code: {getattr(error, 'status_code', 'none')} - {error.message}"}
    usage = response.usage
    budget.charge(usage.prompt_tokens, usage.completion_tokens)
    message = response.choices[0].message
    extra = getattr(message, "model_extra", None) or {}
    reasoning = next((extra[key] for key in TokenFactoryTeacher.reasoning_fields if extra.get(key)), "")
    return {
        "content": message.content or "",
        "finish_reason": response.choices[0].finish_reason,
        "completion_tokens": usage.completion_tokens,
        "prompt_tokens": usage.prompt_tokens,
        "reasoning_chars": len(reasoning),
    }


async def play(
    model: str, rows: list[dict[str, Any]], seeds: list[int], terms: dict[str, Any], budget: Budget, concurrency: int
) -> list[dict[str, Any]]:
    """Every (seed, row) episode, ``concurrency`` requests at once, in seed then row order."""
    client = AsyncOpenAI(
        base_url=TokenFactoryTeacher.base_url,
        api_key=os.environ[TokenFactoryTeacher.api_key_env],
        timeout=REQUEST_TIMEOUT_S,
        max_retries=3,
    )
    gate = asyncio.Semaphore(concurrency)
    done = 0

    async def one(seed: int, row: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        async with gate:
            reply = await _ask(client, request(model, row, seed, terms), budget)
        done += 1
        if done % 100 == 0:
            logger.info("%d episodes, $%.2f spent", done, budget.spent)
        return record(row, seed, reply)

    return list(await asyncio.gather(*(one(seed, row) for seed in seeds for row in rows)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[api-eval] %(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(TOKEN_FACTORY_MODELS))
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--limit", type=int, default=0, help="a seeded subset of NOVA's slices")
    parser.add_argument("--max-usd", type=float, required=True, help="stop once this much is spent")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    terms = contract.load()
    prompt_sha = hashlib.sha256(DIRECT_SYSTEM_PROMPT.encode()).hexdigest()
    if prompt_sha != terms["modes"]["no_tools"]["system_prompt_sha256"]:
        raise RuntimeError(f"the no-tools system prompt (sha256 {prompt_sha[:12]}) is not the contract's")
    args.out.mkdir(parents=True, exist_ok=True)
    nova = args.out / NOVA_SET_DIR
    if not nova.is_dir():
        eval_set.build_nova_hub(nova)
    meta, rows = eval_set.load(nova)
    rows = eval_set.subset(rows, args.limit)
    seeds = [int(s) for s in args.seeds.split(",")]
    budget = Budget(args.model, args.max_usd)
    started = time.monotonic()
    played = asyncio.run(play(args.model, rows, seeds, terms, budget, args.concurrency))
    wall = time.monotonic() - started
    sampling = {
        **{key: terms["sampling"][key] for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")},
        **records.PENALTIES_OFF,
        "max_tokens": terms["budgets"]["max_tokens"],
        "max_thinking_tokens": None,
        "max_turns": 1,
        "seed_per_request": True,
    }
    with (args.out / "nova.predictions.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in played)
    scoring = terms["scoring"]
    metrics = {
        "run_id": f"api-{args.model.split('/')[-1].lower()}-nova-no_tools",
        "model": args.model,
        "served_by": TokenFactoryTeacher.base_url,
        "mode": "no_tools",
        "eval_set": {**meta, "reference": "c-i-ber/Nova (build_nova_hub)", "split": "external", "limit": args.limit},
        "label": "exploratory: served by the provider's API, outside the contract's vLLM serving; the thinking budget "
        "is not enforced and seeds hold only as far as the provider honours them",
        "system_prompt_sha256": prompt_sha,
        "spend": {
            "usd_at_catalogue_price": round(budget.spent, 4),
            "prompt_tokens": budget.prompt_tokens,
            "completion_tokens": budget.completion_tokens,
        },
        "wall_s": round(wall),
        "episodes": records.episode_summary(played),
        **records.split_metrics(
            played, sampling, scoring["bootstrap_resamples"], scoring["confidence_level"], scoring["bootstrap_seed"]
        ),
    }
    (args.out / "nova.metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    m = metrics["metrics"]["map30"]
    logger.info(
        "%s: mAP30 %.4f [%.4f, %.4f], $%.2f, %s",
        args.model,
        m["value"],
        m["low"],
        m["high"],
        budget.spent,
        json.dumps(metrics["episodes"]),
    )


if __name__ == "__main__":
    main()
