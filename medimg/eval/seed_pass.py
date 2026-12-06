"""One sampling seed's pass of the localiser eval over an eval set, run in a process of its own against the shared vLLM
server: its own event loop, environment threads and cell sandbox on this host, and its own count of the requests that
timed out, retried or not; and the probe that shows what a cell of that sandbox can reach before any episode runs."""

import asyncio
import hashlib
import json
import logging
import os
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
from medimg.credentials import is_credential
from medimg.env.environment import CELL_MEMORY_MB, DIRECT_SYSTEM_PROMPT, SYSTEM_PROMPT, build_cell_sandbox
from medimg.eval import eval_set, prompt_variants, records

logger = logging.getLogger(__name__)

# Each sandbox the eval offers as the environment's backend options. ``confined`` runs each session's cells as an
# unprivileged uid of their own (root launches them); ``local`` confines nothing and is exploratory only.
SANDBOX_OPTIONS = {
    "confined": {"sandbox_backend": "local", "sandbox_options": {"drop_privileges": True}},
    "bubblewrap": {"sandbox_backend": "bubblewrap", "sandbox_options": {"memory_limit_mb": CELL_MEMORY_MB}},
    "local": {
        "sandbox_backend": "local",
        "sandbox_options": {"memory_limit_mb": CELL_MEMORY_MB},
        "allow_unisolated_sandbox": True,
    },
}
# Run in a cell before any episode: its environment's names, the names in every process environment it can read, and
# whether each of PATHS (set by probe_cells) can be listed and a socket opened.
PROBE_CELL = """
import json, os, socket
def attempt(action):
    try:
        action()
        return "open"
    except OSError as error:
        return type(error).__name__
environs = {}
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        raw = open(f"/proc/{pid}/environ", "rb").read()
    except OSError:
        continue
    environs[pid] = [e.split(b"=", 1)[0].decode() for e in raw.split(b"\\0") if b"=" in e and e.split(b"=", 1)[1]]
print(json.dumps({"env": sorted(os.environ), "environs": environs, "socket": attempt(socket.socket),
                  "paths": {p: attempt(lambda p=p: os.listdir(p)) for p in PATHS}}))
"""


@dataclass(frozen=True)
class SeedPass:
    """Everything one pass needs, picklable for a spawned process. ``rows`` are :mod:`medimg.eval.eval_set` rows,
    ``terms`` the frozen contract and ``mode`` one of its modes; ``sampler``, ``seed`` and ``max_turns`` are the run's
    (the contract's, unless the run is exploratory). ``native_template`` drops the protocol's thinking budget, which vLLM
    enforces only through the student's reasoning parser; ``tool_observations`` is the environment's, ``box_convention``
    and ``scope_instruction`` the :mod:`medimg.eval.prompt_variants` (each exploratory unless the contract's)."""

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
    native_template: bool = False
    tool_observations: str = "real"
    box_convention: str = "pixel_xy"
    scope_instruction: bool = False
    api_key: str = "EMPTY"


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


def _build_environment(job: SeedPass, training: TrainingContract):
    """The pass's environment, on the contract's system prompt with the job's prompt variants applied; raises when the
    prompt it was built on is not that one."""
    config = training.env_config.to_env_config()
    config["max_turns"] = job.max_turns
    if job.mode == "no_tools":
        config["tools"] = False
    else:
        config.update(SANDBOX_OPTIONS[job.sandbox_backend], tool_observations=job.tool_observations)
    base = SYSTEM_PROMPT if job.mode == "tools" else DIRECT_SYSTEM_PROMPT
    prompt = prompt_variants.system_prompt(base, job.box_convention, job.scope_instruction)
    if prompt != base:
        config["system_prompt"] = prompt
    env = build_environment(training.env_config.environment_type, config)
    base_sha = hashlib.sha256(base.encode()).hexdigest()
    if base_sha != job.terms["modes"][job.mode]["system_prompt_sha256"] or env.system_prompt != prompt:
        env.close()
        raise RuntimeError(
            f"the {job.mode} system prompt (base sha256 {base_sha[:12]}) is not the contract's with this run's variants"
        )
    return env


def reach_of(found: dict[str, Any], sockets_refused: bool) -> list[str]:
    """What a probe cell's report (:data:`PROBE_CELL`) shows in reach: credential names in its own or any readable
    process environment, a path it could list, and a socket it could open where the sandbox refuses sockets (a
    bubblewrap jail's isolation is its empty network namespace instead)."""
    reach = [f"its environment holds {name}" for name in found["env"] if is_credential(name)]
    reach += [
        f"pid {pid}'s environment holds {name}"
        for pid, names in found["environs"].items()
        for name in names
        if is_credential(name)
    ]
    reach += [f"it can list {path}" for path, outcome in found["paths"].items() if outcome == "open"]
    return reach + (["it can open a socket"] if sockets_refused and found["socket"] == "open" else [])


def probe_cells(sandbox: str, paths: list[str]) -> dict[str, Any]:
    """Run :data:`PROBE_CELL` in a cell of ``sandbox`` (a :data:`SANDBOX_OPTIONS` key) and return its report and
    :func:`reach_of` it. Raises when the cell does not run."""
    options = SANDBOX_OPTIONS[sandbox]
    cells = build_cell_sandbox(options["sandbox_backend"], None, dict(options["sandbox_options"]))
    try:
        result = cells.run(f"PATHS = {paths!r}\n{PROBE_CELL}", timeout=60)
    finally:
        cells.close()
    if not result.ok:
        raise RuntimeError(f"the probe cell failed on the {sandbox} sandbox: {result!r}")
    found = json.loads(result.stdout.strip().splitlines()[-1])
    return {"sandbox": sandbox, "cell": found, "reach": reach_of(found, sockets_refused=sandbox == "confined")}


def _require_budgets(job: SeedPass, rollout) -> None:
    budgets = job.terms["budgets"]
    found = {
        "max_tokens": rollout.max_tokens,
        "max_thinking_tokens": rollout.max_thinking_tokens,
        "max_episode_tokens": rollout.max_episode_tokens,
        "request_timeout_s": rollout.request_timeout,
    }
    if job.native_template:
        del found["max_thinking_tokens"]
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
    if job.native_template:
        training = replace(training, async_config=replace(training.async_config, rollout_max_thinking_tokens=None))
    gold_field = training.env_config.environment_kwargs.get("gold_field", "boxes")
    env = _build_environment(job, training)
    try:
        rollout = replace(
            training.rollout_config(env), model_name=job.served_name, min_p=0.0, repetition_penalty=1.0, **job.sampler
        )
        _require_budgets(job, rollout)
        client = build_openai_client(base_url=f"{job.server_url}/v1", api_key_override=job.api_key).with_options(
            http_client=DefaultAsyncHttpxClient(transport=_TimeoutCountingTransport())
        )
        examples = [
            {
                "prompt": row["prompt"],
                "context": {
                    TASK_IMAGES_KEY: (eval_set.image_data_uri(row["path"]),),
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
            records.episode_record(row, job.seed, result["samples"][0], job.box_convention)
            for row, result in zip(job.rows, results, strict=True)
        ]
        return pass_contract, pass_records, _TimeoutCountingTransport.timeouts
    finally:
        env.close()
