"""Modal app for the brain localiser's eval: the model served by vLLM on one GPU under the GRPO rollout server's flags
and chat template, one episode per image and sampling seed through Halo's training episode loop (the training config's
rollout contract under this run's sampler) in a network-blocked Modal Sandbox, scored with medimg.eval.nova_scorer.

    modal run medimg/eval/run_eval.py --model /runs/sft/<run>/merged --split brain_val --limit 300 --run-id <id>
    modal run medimg/eval/run_eval.py --model Qwen/Qwen3.5-4B --split nova --run-id <id>
    modal run medimg/eval/run_eval.py --model <model> --split brain_val --limit 300 --temperature 0 --seeds 0 \
        --run-id <id>-greedy

The default sampler is the headline protocol, the Qwen3.5 card's thinking-mode setting for precise coding (temperature
0.6, top_p 0.95, top_k 20, no presence or repetition penalty) over seeds 0, 1 and 2. Each seed plays in a process of
its own (medimg.eval.seed_pass) against the one server, and is sent with every request; --concurrency is per seed. --limit applies to every split named (0: all). Per split, halo-runs:/eval/<run-id>/ gets
<split>.predictions.jsonl (one record per image and seed) and <split>.metrics.json (the mean over seeds with
case-bootstrap intervals, and the sampling contract); <splits>.config.json records the run and <splits>.vllm.log the
server. brain_val is brain_v3b's held-out dev patients; NOVA is evaluation-only.
"""

import json
import logging
import multiprocessing
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor

import modal

from medimg.warmstart import modal_sft

logger = logging.getLogger("run_eval")

TRAINING_CONFIG = "examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-regate.yaml"
# The RL rollout server's context (medimg/rl/modal_grpo.py), so an episode overflows here exactly where it would there.
MAX_MODEL_LEN = 12288
SERVER = "http://127.0.0.1:8000"
SERVED_NAME = "student"
OUT = pathlib.Path(modal_sft.RUNS) / "eval"
MANIFESTS = {"brain_val": "/data/brain_v3b/manifest.jsonl", "nova": "/data/nova/manifest.jsonl"}

app = modal.App("halo-localiser-eval")

with modal_sft.image.imports():
    from medimg.eval import records, seed_pass


def _read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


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
    server_cmd = modal_sft.vllm_serve_command(model, SERVED_NAME, max_model_len)
    logger.info("server: %s", server_cmd)
    server = modal_sft.tee(server_cmd, out / f"{stem}.vllm.log", "vllm", modal_sft.server_env(), cwd="/tmp")
    summary: dict = {"run_id": run_id, "model": model, "splits": {}}
    # Spawned, not forked: the parent's Modal client and threads must not be copied into a pass.
    processes = multiprocessing.get_context("spawn")
    try:
        modal_sft.wait_health(SERVER, server, 1200)
        for split in splits:
            build_rows = records.brain_val_rows if split == "brain_val" else records.nova_rows
            rows = build_rows(_read_jsonl(MANIFESTS[split]), limit, sample_seed)
            jobs = [
                seed_pass.SeedPass(
                    model=model,
                    training_config=f"/workspace/{training_config}",
                    max_turns=max_turns,
                    sampler=sampler,
                    max_model_len=max_model_len,
                    server_url=SERVER,
                    served_name=SERVED_NAME,
                    concurrency=concurrency,
                    seed=seed,
                    rows=rows,
                    data_root="/data",
                )
                for seed in seeds
            ]
            started = time.monotonic()
            logger.info("%s: %d images, seeds %s, one process each", split, len(rows), seeds)
            with ProcessPoolExecutor(len(jobs), mp_context=processes) as pool:
                passes = [
                    (job.seed, *result) for job, result in zip(jobs, pool.map(seed_pass.play_seed, jobs), strict=True)
                ]
            contract, split_records = records.merge_seed_passes(passes)
            (out / f"{stem}.config.json").write_text(
                json.dumps(
                    {
                        "model": model,
                        "splits": splits,
                        "limit": limit,
                        "seeds": seeds,
                        "sample_seed": sample_seed,
                        "concurrency_per_seed": concurrency,
                        "training_config": training_config,
                        "server_cmd": server_cmd,
                        **contract,
                    },
                    indent=1,
                )
            )
            with (out / f"{split}.predictions.jsonl").open("w") as f:
                f.writelines(json.dumps(record, default=float) + "\n" for record in split_records)
            metrics = records.split_metrics(split_records, contract["sampling"])
            metrics["wall_s"] = round(time.monotonic() - started)
            (out / f"{split}.metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
            modal_sft.runs.commit()
            summary["splits"][split] = {k: v for k, v in metrics.items() if k != "definitions"}
            logger.info("%s: %s", split, json.dumps(summary["splits"][split]))
    finally:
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
    concurrency: int = 32,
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
