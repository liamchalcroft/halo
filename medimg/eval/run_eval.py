"""Modal app for the brain localiser's eval: the model served by vLLM on one GPU under the GRPO rollout server's flags
and chat template, one episode per image through Halo's training episode loop (the training config's rollout contract,
temperature 0 by default) in a network-blocked Modal Sandbox, scored with medimg.eval.nova_scorer.

    modal run medimg/eval/run_eval.py --model Qwen/Qwen3.5-4B --split brain_val --limit 300 --run-id <id>
    modal run medimg/eval/run_eval.py --model /runs/sft/<run>/merged --split nova --run-id <id>

--limit applies to every split named (0: all). Per split, halo-runs:/eval/<run-id>/ gets <split>.predictions.jsonl (one
record per image and attempt) and <split>.metrics.json; <splits>.config.json records the run and <splits>.vllm.log the
server.
brain_val is brain_v3b's held-out dev patients; NOVA is evaluation-only.
"""

import asyncio
import json
import logging
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import modal

from medimg.warmstart import modal_sft

logger = logging.getLogger("run_eval")

TRAINING_CONFIG = "examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-regate.yaml"
SERVER = "http://127.0.0.1:8000"
SERVED_NAME = "student"
SANDBOX_APP = "halo-eval-sandbox"
SANDBOX_CPU = 8
OUT = pathlib.Path(modal_sft.RUNS) / "eval"
MANIFESTS = {"brain_val": "/data/brain_v3b/manifest.jsonl", "nova": "/data/nova/manifest.jsonl"}

app = modal.App("halo-localiser-eval")

with modal_sft.image.imports():
    from halo.entrypoints.eval_contract import TrainingContract
    from halo.environments.episodes.episode_keys import TASK_IMAGES_KEY
    from halo.environments.rollouts.eval_runner import collect_results
    from halo.environments.sandbox.limits import SANDBOX_DEFAULT_COMPILE_MEMORY_MB
    from halo.inference.openai_client import build_openai_client
    from medimg.env.environment import build_modal_image
    from medimg.eval import records
    from medimg.warmstart import episodes


def _read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _image_path(image: str) -> str:
    return f"/data/{image}"


async def _collect(env, examples, client, rollout, attempts: int, concurrency: int) -> list[dict]:
    # The episode loop steps the environment on the loop's default executor: one thread per concurrent episode.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(concurrency))
    return await collect_results(
        env,
        examples,
        client,
        rollout=rollout,
        num_samples=attempts,
        max_workers=concurrency,
        collect_trajectories=True,
    )


@app.function(
    image=modal_sft.image,
    gpu="H100",
    cpu=8.0,
    memory=32 * 1024,
    volumes={"/cache": modal_sft.hf_cache, modal_sft.RUNS: modal_sft.runs, "/data": modal_sft.data},
    secrets=[modal.Secret.from_name("hf-token")],
    timeout=3 * 3600,
)
def evaluate(
    model: str,
    splits: list[str],
    limit: int,
    attempts: int,
    run_id: str,
    max_turns: int,
    temperature: float,
    concurrency: int,
    training_config: str,
    max_model_len: int,
    seed: int,
) -> dict:
    logging.basicConfig(level=logging.INFO, format="[eval] %(asctime)s %(message)s", force=True)
    for name in ("httpx", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)
    out = OUT / run_id
    out.mkdir(parents=True, exist_ok=True)
    stem = "+".join(splits)
    config_path = pathlib.Path("/workspace") / training_config
    contract = TrainingContract.load(str(config_path))
    contract = replace(contract, model_config=replace(contract.model_config, model_name_or_path=model))
    protocol = episodes.load_protocol(config_path)
    protocol = replace(protocol, environment=replace(protocol.environment, max_turns=max_turns))

    server_cmd = modal_sft.vllm_serve_command(model, SERVED_NAME, max_model_len)
    logger.info("server: %s", server_cmd)
    server = modal_sft.tee(server_cmd, out / f"{stem}.vllm.log", "vllm", modal_sft.server_env(), cwd="/tmp")
    env = None
    summary: dict = {"run_id": run_id, "model": model, "splits": {}}
    try:
        modal_sft.wait_health(SERVER, server, 1200)
        env = episodes.build_isolated_environment(
            protocol,
            build_modal_image(),
            SANDBOX_APP,
            cpu=float(SANDBOX_CPU),
            memory_mb=SANDBOX_CPU * SANDBOX_DEFAULT_COMPILE_MEMORY_MB,
        )
        rollout = replace(contract.rollout_config(env), model_name=SERVED_NAME, temperature=temperature)
        client = build_openai_client(base_url=f"{SERVER}/v1", api_key_override="EMPTY")
        (out / f"{stem}.config.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "splits": splits,
                    "limit": limit,
                    "attempts": attempts,
                    "seed": seed,
                    "concurrency": concurrency,
                    "training_config": training_config,
                    "max_turns": env.max_turns,
                    "max_model_len": max_model_len,
                    "server_cmd": server_cmd,
                    "rollout": asdict(rollout),
                    "environment": protocol.environment.to_env_config(),
                },
                indent=1,
                default=str,
            )
        )
        for split in splits:
            build_rows = records.brain_val_rows if split == "brain_val" else records.nova_rows
            rows = build_rows(_read_jsonl(MANIFESTS[split]), limit, seed)
            examples = [
                {
                    "prompt": row["prompt"],
                    "context": {
                        TASK_IMAGES_KEY: (episodes.image_data_uri(_image_path(row["image"])),),
                        protocol.gold_field: row["gold"],
                    },
                    "group": row["case"],
                    "id": row["image"],
                }
                for row in rows
            ]
            started = time.monotonic()
            logger.info("%s: %d images x %d attempts", split, len(rows), attempts)
            results = asyncio.run(_collect(env, examples, client, rollout, attempts, concurrency))
            split_records = [
                records.episode_record(row, attempt, sample)
                for row, result in zip(rows, results, strict=True)
                for attempt, sample in enumerate(result["samples"])
            ]
            with (out / f"{split}.predictions.jsonl").open("w") as f:
                f.writelines(json.dumps(record, default=float) + "\n" for record in split_records)
            metrics = records.split_metrics(split_records, seed=seed)
            metrics["wall_s"] = round(time.monotonic() - started)
            (out / f"{split}.metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
            modal_sft.runs.commit()
            summary["splits"][split] = {k: v for k, v in metrics.items() if k != "definitions"}
            logger.info("%s: %s", split, json.dumps(summary["splits"][split]))
    finally:
        if env is not None:
            env.close()
        modal_sft.stop(server)
        modal_sft.runs.commit()
    return summary


@app.local_entrypoint()
def main(
    model: str,
    run_id: str,
    split: str = "brain_val,nova",
    limit: int = 0,
    attempts: int = 1,
    max_turns: int = 8,
    temperature: float = 0.0,
    concurrency: int = 48,
    training_config: str = TRAINING_CONFIG,
    max_model_len: int = 16384,
    seed: int = 0,
    gpu: str = "H100",
    timeout_min: int = 180,
):
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    splits = [s.strip() for s in split.split(",") if s.strip()]
    unknown = sorted(set(splits) - set(MANIFESTS))
    if unknown or not splits:
        raise SystemExit(f"--split takes a comma list of {sorted(MANIFESTS)}, got {split!r}")
    if attempts < 1:
        raise SystemExit("--attempts must be at least 1")
    fn = evaluate.with_options(gpu=gpu, timeout=timeout_min * 60)
    summary = fn.remote(
        model,
        splits,
        limit,
        attempts,
        run_id,
        max_turns,
        temperature,
        concurrency,
        training_config,
        max_model_len,
        seed,
    )
    logger.info(json.dumps(summary, indent=1))
