"""Modal app for the brain localiser's eval: the model served by vLLM on one GPU under the GRPO rollout server's flags
and chat template, one episode per image and sampling seed through Halo's training episode loop (the training config's
rollout contract under this run's sampler) in a network-blocked Modal Sandbox, scored with medimg.eval.nova_scorer.

    modal run medimg/eval/run_eval.py --model /runs/sft/<run>/merged --split brain_val --limit 300 --run-id <id>
    modal run medimg/eval/run_eval.py --model Qwen/Qwen3.5-4B --split nova --run-id <id>
    modal run medimg/eval/run_eval.py --model <model> --split brain_val --limit 300 --temperature 0 --seeds 0 \
        --run-id <id>-greedy

The default sampler is the headline protocol, the Qwen3.5 card's thinking-mode setting for precise coding (temperature
0.6, top_p 0.95, top_k 20, no presence or repetition penalty) over seeds 0, 1 and 2; each seed is sent with every
request. --limit applies to every split named (0: all). Per split, halo-runs:/eval/<run-id>/ gets
<split>.predictions.jsonl (one record per image and seed) and <split>.metrics.json (the mean over seeds with
case-bootstrap intervals, and the sampling contract); <splits>.config.json records the run and <splits>.vllm.log the
server. brain_val is brain_v3b's held-out dev patients; NOVA is evaluation-only.
"""

import asyncio
import json
import logging
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import modal

from medimg.warmstart import modal_sft

logger = logging.getLogger("run_eval")

TRAINING_CONFIG = "examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-regate.yaml"
# The RL rollout server's context (medimg/rl/modal_grpo.py), so an episode overflows here exactly where it would there.
MAX_MODEL_LEN = 12288
# Off, and sent so the engine never fills them from the checkpoint's generation_config.json.
PENALTIES_OFF = {"presence_penalty": 0.0, "frequency_penalty": 0.0}
SERVER = "http://127.0.0.1:8000"
SERVED_NAME = "student"
SANDBOX_APP = "halo-eval-sandbox"
# A cell waits on the sandbox round trip far longer than it computes, so the sandbox runs more cells than it has
# CPUs; each gets the default 1 GiB, and none compiles.
SANDBOX_CPU = 8.0
SANDBOX_CELLS = 32
OUT = pathlib.Path(modal_sft.RUNS) / "eval"
MANIFESTS = {"brain_val": "/data/brain_v3b/manifest.jsonl", "nova": "/data/nova/manifest.jsonl"}

app = modal.App("halo-localiser-eval")

with modal_sft.image.imports():
    from halo.entrypoints.eval_contract import TrainingContract
    from halo.environments.episodes.episode_keys import TASK_IMAGES_KEY
    from halo.environments.rollouts.eval_runner import collect_results
    from halo.environments.sandbox.limits import SANDBOX_DEFAULT_MEMORY_MB
    from halo.inference.openai_client import build_openai_client
    from medimg.env.environment import build_modal_image
    from medimg.eval import records
    from medimg.warmstart import episodes


def _read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _image_path(image: str) -> str:
    return f"/data/{image}"


async def _collect(env, examples, client, rollout, concurrency: int) -> list[dict]:
    # The episode loop steps the environment on the loop's default executor: one thread per concurrent episode.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(concurrency))
    return await collect_results(
        env, examples, client, rollout=rollout, max_workers=concurrency, collect_trajectories=True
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
    run_id: str,
    max_turns: int,
    sampler: dict,
    seeds: list[int],
    concurrency: int,
    training_config: str,
    max_model_len: int,
    sample_seed: int,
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
            cpu=SANDBOX_CPU,
            max_concurrency=SANDBOX_CELLS,
            memory_mb=SANDBOX_CELLS * SANDBOX_DEFAULT_MEMORY_MB,
            compile_memory_limit_mb=SANDBOX_DEFAULT_MEMORY_MB,
        )
        rollout = replace(
            contract.rollout_config(env), model_name=SERVED_NAME, min_p=0.0, repetition_penalty=1.0, **sampler
        )
        sampling = {
            **{key: getattr(rollout, key) for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")},
            **PENALTIES_OFF,
            "max_tokens": rollout.max_tokens,
            "max_thinking_tokens": rollout.max_thinking_tokens,
            "max_episode_tokens": rollout.max_episode_tokens,
            "max_turns": env.max_turns,
            "max_model_len": max_model_len,
            "seed_per_request": True,
        }
        client = build_openai_client(base_url=f"{SERVER}/v1", api_key_override="EMPTY")
        (out / f"{stem}.config.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "splits": splits,
                    "limit": limit,
                    "seeds": seeds,
                    "sample_seed": sample_seed,
                    "sampling": sampling,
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
            rows = build_rows(_read_jsonl(MANIFESTS[split]), limit, sample_seed)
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
            split_records = []
            for seed in seeds:
                logger.info("%s: %d images, seed %d", split, len(rows), seed)
                # The eval runner lays this over every request body; it reads it when collect_results starts.
                os.environ["HALO_EVAL_EXTRA_BODY"] = json.dumps({"seed": seed, **PENALTIES_OFF})
                results = asyncio.run(_collect(env, examples, client, rollout, concurrency))
                split_records += [
                    records.episode_record(row, seed, result["samples"][0])
                    for row, result in zip(rows, results, strict=True)
                ]
            with (out / f"{split}.predictions.jsonl").open("w") as f:
                f.writelines(json.dumps(record, default=float) + "\n" for record in split_records)
            metrics = records.split_metrics(split_records, sampling)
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
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seeds: str = "0,1,2",
    max_turns: int = 8,
    concurrency: int = 64,
    training_config: str = TRAINING_CONFIG,
    max_model_len: int = MAX_MODEL_LEN,
    sample_seed: int = 0,
    gpu: str = "H100",
    timeout_min: int = 180,
):
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    splits = [s.strip() for s in split.split(",") if s.strip()]
    unknown = sorted(set(splits) - set(MANIFESTS))
    if unknown or not splits:
        raise SystemExit(f"--split takes a comma list of {sorted(MANIFESTS)}, got {split!r}")
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise SystemExit(f"--seeds takes a comma list of distinct integers, got {seeds!r}")
    fn = evaluate.with_options(gpu=gpu, timeout=timeout_min * 60)
    summary = fn.remote(
        model,
        splits,
        limit,
        run_id,
        max_turns,
        {"temperature": temperature, "top_p": top_p, "top_k": top_k},
        seed_list,
        concurrency,
        training_config,
        max_model_len,
        sample_seed,
    )
    logger.info(json.dumps(summary, indent=1))
