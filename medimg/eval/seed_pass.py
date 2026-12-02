"""One sampling seed's pass of the localiser eval over a split, run in a process of its own against the shared vLLM
server: its own event loop, environment threads, Modal client and sandbox, so seeds do not queue behind one another's
environment work."""

import asyncio
import json
import logging
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from typing import Any

from halo.entrypoints.eval_contract import TrainingContract
from halo.environments.episodes.episode_keys import TASK_IMAGES_KEY
from halo.environments.rollouts.eval_runner import collect_results
from halo.environments.sandbox.limits import SANDBOX_DEFAULT_MEMORY_MB
from halo.inference.openai_client import build_openai_client
from medimg.env.environment import build_modal_image
from medimg.eval import records
from medimg.warmstart import episodes

logger = logging.getLogger(__name__)

SANDBOX_APP = "halo-eval-sandbox"
# A cell waits on the sandbox round trip far longer than it computes, so a pass's sandbox runs more cells than it has
# CPUs; each gets the default 1 GiB, and none compiles.
SANDBOX_CPU = 2.0
SANDBOX_CELLS = 16


@dataclass(frozen=True)
class SeedPass:
    """Everything one pass needs, picklable for a spawned process. ``rows`` are :mod:`medimg.eval.records` split rows
    and ``data_root`` the directory their image ids are relative to."""

    model: str
    training_config: str
    max_turns: int
    sampler: dict[str, Any]
    max_model_len: int
    server_url: str
    served_name: str
    concurrency: int
    seed: int
    rows: list[dict[str, Any]]
    data_root: str


async def _collect(env, examples, client, rollout, concurrency: int) -> list[dict]:
    # The episode loop steps the environment on the loop's default executor: one thread per concurrent episode.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(concurrency))
    return await collect_results(
        env, examples, client, rollout=rollout, max_workers=concurrency, collect_trajectories=True
    )


def play_seed(job: SeedPass) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The pass's contract (sampling, rollout and environment config, the same for every seed of a run) and one
    prediction record per row, in row order. Every request carries the job's seed."""
    logging.basicConfig(level=logging.INFO, format=f"[seed {job.seed}] %(asctime)s %(message)s", force=True)
    for name in ("httpx", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # The eval runner lays this over every request body; this process plays one seed, so it is set once.
    os.environ["HALO_EVAL_EXTRA_BODY"] = records.seed_overlay(job.seed)
    config_path = pathlib.Path(job.training_config)
    contract = TrainingContract.load(str(config_path))
    contract = replace(contract, model_config=replace(contract.model_config, model_name_or_path=job.model))
    protocol = episodes.load_protocol(config_path)
    protocol = replace(protocol, environment=replace(protocol.environment, max_turns=job.max_turns))
    env = episodes.build_isolated_environment(
        protocol,
        build_modal_image(),
        SANDBOX_APP,
        cpu=SANDBOX_CPU,
        max_concurrency=SANDBOX_CELLS,
        memory_mb=SANDBOX_CELLS * SANDBOX_DEFAULT_MEMORY_MB,
        compile_memory_limit_mb=SANDBOX_DEFAULT_MEMORY_MB,
    )
    try:
        rollout = replace(
            contract.rollout_config(env), model_name=job.served_name, min_p=0.0, repetition_penalty=1.0, **job.sampler
        )
        client = build_openai_client(base_url=f"{job.server_url}/v1", api_key_override="EMPTY")
        examples = [
            {
                "prompt": row["prompt"],
                "context": {
                    TASK_IMAGES_KEY: (episodes.image_data_uri(f"{job.data_root}/{row['image']}"),),
                    protocol.gold_field: row["gold"],
                },
                "group": row["case"],
                "id": row["image"],
            }
            for row in job.rows
        ]
        logger.info("%d images", len(examples))
        results = asyncio.run(_collect(env, examples, client, rollout, job.concurrency))
        sampling = {
            **{key: getattr(rollout, key) for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")},
            **records.PENALTIES_OFF,
            "max_tokens": rollout.max_tokens,
            "max_thinking_tokens": rollout.max_thinking_tokens,
            "max_episode_tokens": rollout.max_episode_tokens,
            "max_turns": env.max_turns,
            "max_model_len": job.max_model_len,
            "seed_per_request": True,
        }
        pass_contract = {
            "sampling": sampling,
            "rollout": json.loads(json.dumps(asdict(rollout), default=str)),
            "environment": json.loads(json.dumps(protocol.environment.to_env_config(), default=str)),
        }
        return pass_contract, [
            records.episode_record(row, job.seed, result["samples"][0])
            for row, result in zip(job.rows, results, strict=True)
        ]
    finally:
        env.close()
