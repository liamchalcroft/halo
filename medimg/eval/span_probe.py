"""Per-token Delta_t of the localiser's causal credit on chosen finished eval episodes (exploratory): for each search
turn, the log-prob of each token of y* (the episode's own parsed answer) after the real and the sham observation, with
y*'s token ids, so that Delta_t can be split offline over the spans of y*'s boxes. Runs as a Hugging Face job and
writes ``PROBE_ROOT/<run_id>.json`` on halo-runs; medimg.eval.hf_span_probe submits it."""

import argparse
import asyncio
import json
import logging
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import aiohttp

from medimg import hf_jobs, vllm_server
from medimg.env import rewards
from medimg.env.causal_credit import REQUEST_TIMEOUT, Post, answer_target, json_poster, turn_token_logprobs
from medimg.eval import contract, eval_run, eval_set
from medimg.eval.causal_probe import engine_messages

logger = logging.getLogger(__name__)

PROBE_ROOT = "/runs/probes/span-delta"


async def score_episodes(
    post: Post, records: list[dict[str, Any]], set_dir: pathlib.Path, tools: list[dict]
) -> list[dict[str, Any]]:
    """Each record's y* token ids and per-turn real and sham token log-probs, beside the fields the split needs."""
    scored = []
    for i, record in enumerate(records):
        target = answer_target(rewards.parse_answer(record["final_response"]))
        tokens, real, sham = await turn_token_logprobs(post, engine_messages(record, set_dir), tools, target, {})
        scored.append(
            {
                **{key: record[key] for key in ("image", "case", "seed", "lesion", "gold", "predictions")},
                "target": target,
                "tokens": tokens,
                "real": real,
                "sham": sham,
            }
        )
        logger.info("episode %d/%d: %d search turns", i + 1, len(records), len(real))
    return scored


async def _score_on_server(
    records: list[dict[str, Any]], set_dir: pathlib.Path, tools: list[dict]
) -> list[dict[str, Any]]:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)) as session:
        return await score_episodes(json_poster(session, vllm_server.URL), records, set_dir, tools)


def probe(run_id: str, model: str, keys: list[list], log: pathlib.Path) -> dict[str, Any]:
    """Score the episodes of eval run ``run_id`` that ``keys`` ([image, seed]) name on ``model``, the policy that
    played them, served as the eval serves it with its output in ``log``. Raises on a run of another model or a key
    the run does not hold."""
    run_dir = pathlib.Path(eval_run.OUT_ROOT, run_id)
    config = json.loads((run_dir / "config.json").read_text())
    if config["model"] != model.partition("@")[0]:
        raise ValueError(f"{run_id} played {config['model']}, not {model}: Delta_t is the playing policy's")
    set_dir = eval_set.resolve(config["eval_set"]["reference"])
    meta, _ = eval_set.load(set_dir)
    lines = (run_dir / f"{meta['name']}.predictions.jsonl").read_text().splitlines()
    by_key = {(r["image"], r["seed"]): r for r in (json.loads(line) for line in lines if line.strip())}
    missing = [key for key in keys if tuple(key) not in by_key]
    if missing:
        raise ValueError(f"{run_id} holds no episode {missing[:3]}")
    model_dir, _ = eval_run.resolve_model(model)
    server_cmd = vllm_server.serve_command(
        str(model_dir), eval_run.SERVED_NAME, contract.load()["budgets"]["max_model_len"]
    )
    server = vllm_server.tee(server_cmd, log, "vllm", vllm_server.server_env(), cwd="/tmp")
    try:
        vllm_server.wait_health(vllm_server.URL, server, 1200)
        episodes = asyncio.run(_score_on_server([by_key[tuple(k)] for k in keys], set_dir, config["tools"]))
    finally:
        vllm_server.stop(server)
    return {"run_id": run_id, "model": model, "server_cmd": server_cmd, "episodes": episodes}


def run_job() -> None:
    """Fetch every run's config, predictions, eval set and model, then probe each run, uploading its record (an
    ``error`` in place of the results when it fails) and server log. Exits 1 when any probe failed."""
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
                hf_jobs.fetch(reference)
        vllm_env.result()
    out = pathlib.Path(PROBE_ROOT)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for entry in spec["probes"]:
        run_id = entry["run_id"]
        log = out / f"{run_id}.vllm.log"
        try:
            result = probe(run_id, entry["model"], entry["keys"], log)
        except Exception as e:
            logger.exception("%s: the probe failed", run_id)
            result = {"run_id": run_id, "model": entry["model"], "error": f"{type(e).__name__}: {e}"}
            failed.append(run_id)
        path = out / f"{run_id}.json"
        path.write_text(json.dumps({**result, "commit": spec["commit"]}) + "\n")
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
        parser.error("this module runs inside the job medimg.eval.hf_span_probe submits")
    run_job()


if __name__ == "__main__":
    main()
