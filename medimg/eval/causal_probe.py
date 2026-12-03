"""Delta_t of the localiser's causal credit (medimg.env.causal_credit) on finished eval episodes, to calibrate
``causal_credit_temperature``: per eval run, the model served as the eval served it, a spread of the run's answered
episodes with two or more search turns rebuilt as the engine read them, a one-turn smoke of the chat route's scoring
fields, then each search turn's Delta_t and the weights causal_turn_weights gives at each of :data:`TEMPERATURES`.
Runs as a Hugging Face job (medimg.eval.hf_causal_probe) and writes ``PROBE_ROOT/<run_id>.json``."""

import argparse
import asyncio
import itertools
import json
import logging
import pathlib
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import aiohttp
import numpy as np

from halo.environments.episodes.messages import Message
from medimg import hf_jobs, vllm_server
from medimg.env import rewards
from medimg.env.causal_credit import (
    REQUEST_TIMEOUT,
    WEIGHT_BOUNDS,
    Post,
    answer_target,
    causal_turn_weights,
    json_poster,
    turn_deltas,
)
from medimg.eval import contract, eval_run, eval_set

logger = logging.getLogger(__name__)

PROBE_ROOT = "/runs/probes/causal-delta"
TEMPERATURES = (0.03, 0.05, 0.1, 0.2, 0.5)
# A turn whose |Delta_t| exceeds this counts as one whose observation moved y*.
MATERIAL_DELTA = 0.05
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def search_turns(record: dict[str, Any]) -> int:
    """The assistant turns of a prediction record before its last, which answers."""
    return sum(m["role"] == "assistant" for m in record["messages"]) - 1


def select_episodes(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Up to ``count`` answered episodes whose answer parses and which ran two or more search turns, alternating lesion
    and lesion-free slices. Each kind is taken round-robin over its cases in a hashed order, so no case gives a second
    episode before every case gave one, and a case's episodes come seed by seed, image by image. Independent of the
    records' order."""
    eligible = [r for r in records if r["completed"] and r["parsed"] and search_turns(r) >= 2]
    strata = []
    for lesion in (True, False):
        by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in sorted((r for r in eligible if r["lesion"] == lesion), key=lambda r: (r["seed"], r["image"])):
            by_case[record["case"]].append(record)
        cases = sorted(by_case, key=lambda case: (zlib.crc32(case.encode()), case))
        rounds = itertools.zip_longest(*(by_case[case] for case in cases))
        strata.append([r for episode_round in rounds for r in episode_round if r is not None])
    interleaved = [r for pair in itertools.zip_longest(*strata) for r in pair if r is not None]
    return interleaved[:count]


def _user_message(message: dict[str, Any], image: str, set_dir: pathlib.Path) -> Message:
    """The user turn with the record's image id read back as the data URI the eval showed."""
    urls = [part["image_url"]["url"] for part in message["content"] if part["type"] == "image_url"]
    if urls != [image]:
        raise ValueError(f"the record's user turn shows {urls}, not its own image {image!r}")
    text = "".join(part["text"] for part in message["content"] if part["type"] == "text")
    return Message.user(text, images=(eval_set.image_data_uri(str(set_dir / image)),))


def engine_messages(record: dict[str, Any], set_dir: pathlib.Path) -> list[dict[str, Any]]:
    """The engine view of a prediction record's episode, as BrainLocaliserEnvironment's causal credit sends it: every
    message rendered by ``Message.to_dict(include_thinking=True)``, the image read from the eval set in ``set_dir``.
    The record keeps no reasoning and only the per-turn fields that render drops."""
    messages = [
        _user_message(m, record["image"], set_dir) if isinstance(m["content"], list) else Message.from_dict(m)
        for m in record["messages"]
    ]
    return [m.to_dict(include_thinking=True) for m in messages]


def smoke_record(record: dict[str, Any]) -> dict[str, Any]:
    """``record`` cut after its second assistant turn: one search turn, so scoring it sends one real and one sham
    request."""
    second = [i for i, m in enumerate(record["messages"]) if m["role"] == "assistant"][1]
    return {**record, "messages": record["messages"][: second + 1]}


def _metered(post: Post, prompt_tokens: list[int]) -> Post:
    """``post`` that appends each chat reply's prompt length to ``prompt_tokens``."""

    async def metered(path: str, body: dict) -> dict:
        reply = await post(path, body)
        if path == "/v1/chat/completions":
            prompt_tokens.append(reply["usage"]["prompt_tokens"])
        return reply

    return metered


async def score_episode(
    post: Post, record: dict[str, Any], set_dir: pathlib.Path, tools: list[dict]
) -> dict[str, Any]:
    """Delta_t per search turn of ``record`` against y*, its own parsed answer, with the prefill it cost."""
    target = answer_target(rewards.parse_answer(record["final_response"]))
    prompt_tokens: list[int] = []
    started = time.monotonic()
    deltas = await turn_deltas(_metered(post, prompt_tokens), engine_messages(record, set_dir), tools, target, {})
    return {
        **{key: record[key] for key in ("image", "case", "seed", "lesion", "gold", "predictions")},
        "target": target,
        "delta": deltas,
        "seconds": round(time.monotonic() - started, 3),
        "requests": len(prompt_tokens),
        "prompt_tokens": sum(prompt_tokens),
        "longest_prompt": max(prompt_tokens, default=0),
    }


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        **{f"p{q}": float(np.percentile(values, q)) for q in PERCENTILES},
    }


def weight_spread(episodes: list[dict[str, Any]], temperature: float) -> dict[str, float]:
    """What causal_turn_weights gives the episodes' search turns at ``temperature``, every turn at one token (the
    records keep no per-turn token counts): the mean and median per-episode max/min weight ratio and the fractions of
    search-turn weights at each bound."""
    ratios, weights = [], []
    for episode in episodes:
        n = len(episode["delta"])
        w = np.asarray(causal_turn_weights([*episode["delta"], None], [1] * (n + 1), n, temperature=temperature)[:n])
        ratios.append(w.max() / w.min())
        weights.extend(w)
    weights = np.asarray(weights)
    low, high = WEIGHT_BOUNDS
    return {
        "mean_max_min_ratio": float(np.mean(ratios)),
        "median_max_min_ratio": float(np.median(ratios)),
        "at_low_bound": float(np.mean(np.isclose(weights, low))),
        "at_high_bound": float(np.mean(np.isclose(weights, high))),
    }


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Delta_t over every scored turn, its spread within episodes, the weight spread per temperature and the prefill
    cost per episode."""
    deltas = np.asarray([d for episode in episodes for d in episode["delta"]])
    return {
        "episodes": len(episodes),
        "turns": int(deltas.size),
        "lesion_episodes": sum(episode["lesion"] for episode in episodes),
        "delta": _stats(deltas),
        "mean_within_episode_std": float(np.mean([np.std(episode["delta"]) for episode in episodes])),
        "material_delta": {"threshold": MATERIAL_DELTA, "fraction": float(np.mean(np.abs(deltas) > MATERIAL_DELTA))},
        "weights": {
            "token_mass": "one token per search turn",
            "bounds": list(WEIGHT_BOUNDS),
            "by_temperature": {str(t): weight_spread(episodes, t) for t in TEMPERATURES},
        },
        "latency": {
            "mean_s": float(np.mean([e["seconds"] for e in episodes])),
            "max_s": float(np.max([e["seconds"] for e in episodes])),
            "mean_requests": float(np.mean([e["requests"] for e in episodes])),
            "mean_prompt_tokens": float(np.mean([e["prompt_tokens"] for e in episodes])),
            "longest_prompt": int(np.max([e["longest_prompt"] for e in episodes])),
        },
    }


async def score_run(
    post: Post, chosen: list[dict[str, Any]], set_dir: pathlib.Path, tools: list[dict]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The smoke (the first episode's first search turn), then every episode in turn. Raises with the server's reply
    or the mismatch it caused when the chat route does not score y* in the smoke."""
    try:
        smoke = await score_episode(post, smoke_record(chosen[0]), set_dir, tools)
    except (aiohttp.ClientError, TimeoutError, RuntimeError, KeyError, TypeError, ValueError) as e:
        raise RuntimeError(
            "the chat route did not score y* with prompt_logprobs, add_generation_prompt: false and "
            f"continue_final_message: true ({type(e).__name__}: {e})"
        ) from e
    logger.info("smoke: the chat route scored one search turn, Delta %.4f", smoke["delta"][0])
    scored = []
    for i, record in enumerate(chosen):
        scored.append(await score_episode(post, record, set_dir, tools))
        logger.info(
            "episode %d/%d: %s", i + 1, len(chosen), json.dumps({k: scored[-1][k] for k in ("delta", "seconds")})
        )
    return smoke, scored


async def _score_on_server(
    chosen: list[dict[str, Any]], set_dir: pathlib.Path, tools: list[dict]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)) as session:
        return await score_run(json_poster(session, vllm_server.URL), chosen, set_dir, tools)


def probe(run_id: str, model: str, episodes: int, log: pathlib.Path) -> dict[str, Any]:
    """Score up to ``episodes`` of eval run ``run_id`` (fetched under eval_run.OUT_ROOT) on ``model``, the policy that
    played them, served as the eval serves it with its output in ``log``. Raises on a run of another model, an eval
    set that differs from the run's, or a run with no episode to score."""
    run_dir = pathlib.Path(eval_run.OUT_ROOT, run_id)
    config = json.loads((run_dir / "config.json").read_text())
    if config["model"] != model.partition("@")[0]:
        raise ValueError(f"{run_id} played {config['model']}, not {model}: Delta_t is the playing policy's")
    if config["environment"].get("reasoning_effort") is not None:
        raise ValueError(f"{run_id} ran at a reasoning level, which its records do not keep per episode")
    set_dir = eval_set.resolve(config["eval_set"]["reference"])
    meta, _ = eval_set.load(set_dir)
    if meta["rows_sha256"] != config["eval_set"]["rows_sha256"]:
        raise ValueError(f"{set_dir} is not the eval set {run_id} played ({config['eval_set']['rows_sha256']})")
    lines = (run_dir / f"{meta['name']}.predictions.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    eligible = select_episodes(records, len(records))
    chosen = eligible[:episodes]
    if not chosen:
        raise ValueError(f"{run_id} has no answered episode with two or more search turns")
    model_dir, _ = eval_run.resolve_model(model)
    server_cmd = vllm_server.serve_command(
        str(model_dir), eval_run.SERVED_NAME, contract.load()["budgets"]["max_model_len"]
    )
    if server_cmd != config["server_cmd"]:
        logger.warning(
            "the eval served %s with %s; this probe serves it with %s", run_id, config["server_cmd"], server_cmd
        )
    logger.info("%s: %d of %d records eligible, scoring %d", run_id, len(eligible), len(records), len(chosen))
    server = vllm_server.tee(server_cmd, log, "vllm", vllm_server.server_env(), cwd="/tmp")
    try:
        vllm_server.wait_health(vllm_server.URL, server, 1200)
        smoke, scored = asyncio.run(_score_on_server(chosen, set_dir, config["tools"]))
    finally:
        vllm_server.stop(server)
    return {
        "run_id": run_id,
        "model": model,
        "server_cmd": server_cmd,
        "eval_server_cmd": config["server_cmd"],
        "records": len(records),
        "eligible": len(eligible),
        "smoke": smoke,
        "summary": summarize(scored),
        "episodes": scored,
    }


def run_job() -> None:
    """Fetch every probe's eval run, eval set and model, then probe each run, uploading its record (an ``error`` in
    place of the results when it fails) and server log. Exits 1 when any probe failed."""
    spec = hf_jobs.start_job(None)
    with ThreadPoolExecutor(1) as pool:
        vllm_env = pool.submit(hf_jobs.install_vllm_env)
        references = set()
        for entry in spec["probes"]:
            run_dir = f"{eval_run.OUT_ROOT}/{entry['run_id']}"
            config = json.loads(hf_jobs.fetch(f"{run_dir}/config.json").read_text())
            hf_jobs.fetch(f"{run_dir}/{config['eval_set']['name']}.predictions.jsonl")
            references |= {config["eval_set"]["reference"], entry["model"]}
        for reference in sorted(references):
            if hf_jobs.on_volume(reference):
                logger.info("fetching %s", reference)
                hf_jobs.fetch(reference)
        vllm_env.result()
    out = pathlib.Path(PROBE_ROOT)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for entry in spec["probes"]:
        run_id = entry["run_id"]
        log = out / f"{run_id}.vllm.log"
        try:
            result = probe(run_id, entry["model"], spec["episodes"], log)
            logger.info("%s: %s", run_id, json.dumps(result["summary"], indent=1))
        except Exception as e:
            logger.exception("%s: the probe failed", run_id)
            result = {"run_id": run_id, "model": entry["model"], "error": f"{type(e).__name__}: {e}"}
            failed.append(run_id)
        path = out / f"{run_id}.json"
        path.write_text(json.dumps({**result, "commit": spec["commit"]}, indent=1) + "\n")
        hf_jobs.upload(str(path))
        if log.exists():
            hf_jobs.upload(str(log))
    if failed:
        logger.error("failed probes: %s", ", ".join(failed))
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    if not parser.parse_args().in_job:
        parser.error("this module runs inside the job medimg.eval.hf_causal_probe submits")
    run_job()


if __name__ == "__main__":
    main()
