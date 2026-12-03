"""One sampling seed's pass of the localiser eval over an eval set, run in a process of its own against the shared vLLM
server: its own event loop, environment threads and cell sandbox (``local`` or ``bubblewrap`` on this host), and its
own count of the requests that timed out, retried or not."""

import asyncio
import base64
import hashlib
import json
import logging
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from typing import Any

import httpx
from openai import DefaultAsyncHttpxClient

from halo.entrypoints.eval_contract import TrainingContract
from halo.environments.episodes.episode_keys import TASK_IMAGES_KEY
from halo.environments.registry import build_environment
from halo.environments.rollouts.eval_runner import collect_results
from halo.inference.openai_client import build_openai_client
from medimg.env.environment import CELL_MEMORY_MB
from medimg.eval import records

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeedPass:
    """Everything one pass needs, picklable for a spawned process. ``rows`` are :mod:`medimg.eval.eval_set` rows,
    ``terms`` the frozen contract and ``mode`` one of its modes; ``sampler``, ``seed`` and ``max_turns`` are the run's
    (the contract's, unless the run is exploratory)."""

    model: str
    protocol: str
    terms: dict[str, Any]
    mode: str
    sandbox_backend: str
    max_turns: int
    sampler: dict[str, Any]
    server_url: str
    served_name: str
    concurrency: int
    seed: int
    rows: list[dict[str, Any]]


class _TimeoutCountingTransport(httpx.AsyncHTTPTransport):
    """Counts every request that timed out, including those the client then retried."""

    timeouts = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await super().handle_async_request(request)
        except httpx.TimeoutException:
            type(self).timeouts += 1
            raise


async def _collect(env, examples, client, rollout, concurrency: int) -> list[dict]:
    # The episode loop steps the environment on the loop's default executor: one thread per concurrent episode.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(concurrency))
    return await collect_results(
        env, examples, client, rollout=rollout, max_workers=concurrency, collect_trajectories=True
    )


def _image_data_uri(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(pathlib.Path(path).read_bytes()).decode("ascii")


def _build_environment(job: SeedPass, training: TrainingContract):
    config = training.env_config.to_env_config()
    config["max_turns"] = job.max_turns
    if job.mode == "no_tools":
        config["tools"] = False
    else:
        config["sandbox_backend"] = job.sandbox_backend
        config["sandbox_options"] = {"memory_limit_mb": CELL_MEMORY_MB}
        # The local backend confines nothing; the environment refuses it while any credential is in this process.
        config["allow_unisolated_sandbox"] = job.sandbox_backend == "local"
    env = build_environment(training.env_config.environment_type, config)
    prompt_sha = hashlib.sha256(env.system_prompt.encode()).hexdigest()
    if prompt_sha != job.terms["modes"][job.mode]["system_prompt_sha256"]:
        env.close()
        raise RuntimeError(f"the {job.mode} system prompt (sha256 {prompt_sha[:12]}) is not the contract's")
    return env


def _require_budgets(job: SeedPass, rollout) -> None:
    budgets = job.terms["budgets"]
    found = {
        "max_tokens": rollout.max_tokens,
        "max_thinking_tokens": rollout.max_thinking_tokens,
        "max_episode_tokens": rollout.max_episode_tokens,
        "request_timeout_s": rollout.request_timeout,
    }
    differ = {name: (value, budgets[name]) for name, value in found.items() if value != budgets[name]}
    if differ:
        raise RuntimeError(f"{job.protocol} sets budgets the contract does not (found, contract): {differ}")


def play_seed(job: SeedPass) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """The pass's contract (sampling, rollout and environment config, the same for every seed of a run), one
    prediction record per row in row order, and how many requests timed out. Every request carries the job's seed."""
    logging.basicConfig(level=logging.INFO, format=f"[seed {job.seed}] %(asctime)s %(message)s", force=True)
    for name in ("httpx", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # The eval runner lays this over every request body; this process plays one seed, so it is set once.
    os.environ["HALO_EVAL_EXTRA_BODY"] = records.seed_overlay(job.seed)
    training = TrainingContract.load(job.protocol)
    training = replace(training, model_config=replace(training.model_config, model_name_or_path=job.model))
    gold_field = training.env_config.environment_kwargs.get("gold_field", "boxes")
    env = _build_environment(job, training)
    try:
        rollout = replace(
            training.rollout_config(env), model_name=job.served_name, min_p=0.0, repetition_penalty=1.0, **job.sampler
        )
        _require_budgets(job, rollout)
        client = build_openai_client(base_url=f"{job.server_url}/v1", api_key_override="EMPTY").with_options(
            http_client=DefaultAsyncHttpxClient(transport=_TimeoutCountingTransport())
        )
        examples = [
            {
                "prompt": row["prompt"],
                "context": {
                    TASK_IMAGES_KEY: (_image_data_uri(row["path"]),),
                    gold_field: row["gold"],
                },
                "group": row["case"],
                "id": row["image"],
            }
            for row in job.rows
        ]
        logger.info("%d images, %s mode, %d concurrent episodes", len(examples), job.mode, job.concurrency)
        results = asyncio.run(_collect(env, examples, client, rollout, job.concurrency))
        sampling = {
            **{key: getattr(rollout, key) for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")},
            **records.PENALTIES_OFF,
            "max_tokens": rollout.max_tokens,
            "max_thinking_tokens": rollout.max_thinking_tokens,
            "max_episode_tokens": rollout.max_episode_tokens,
            "max_turns": env.max_turns,
            "request_timeout_s": rollout.request_timeout,
            "seed_per_request": True,
        }
        pass_contract = {
            "sampling": sampling,
            "rollout": json.loads(json.dumps(asdict(rollout), default=str)),
            "environment": json.loads(json.dumps(training.env_config.to_env_config(), default=str)),
            "system_prompt": env.system_prompt,
            "tools": env.get_tools_schema(),
        }
        pass_records = [
            records.episode_record(row, job.seed, result["samples"][0])
            for row, result in zip(job.rows, results, strict=True)
        ]
        return pass_contract, pass_records, _TimeoutCountingTransport.timeouts
    finally:
        env.close()
