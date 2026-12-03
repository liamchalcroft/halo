"""One localiser eval run on a host that holds both stacks, the checkout at /workspace, the model and the splits' images
under /data, as the Modal (run_eval.py) and HF Jobs (hf_eval.py) launchers provide it: the model served by vLLM on one
GPU, one process per sampling seed (medimg.eval.seed_pass), and per split the predictions and metrics under
/runs/eval/<run-id>/. Standard library only at module level: the launching host imports it without a Halo environment."""

import json
import logging
import multiprocessing
import pathlib
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

from medimg import vllm_server

logger = logging.getLogger(__name__)

TRAINING_CONFIG = "examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-regate.yaml"
# The RL rollout server's context (medimg/rl/colocated.py), so an episode overflows here exactly where it would there.
MAX_MODEL_LEN = 16384
SERVED_NAME = "student"
OUT = pathlib.Path("/runs/eval")
DATA_ROOT = "/data"
MANIFESTS = {"brain_val": f"{DATA_ROOT}/brain_v3b/manifest.jsonl", "nova": f"{DATA_ROOT}/nova/manifest.jsonl"}
# Cell slots of a seed's sandbox and the cores they share: a cell waits on the sandbox round trip far longer than it
# computes (~0.3 s at 0.25 cores), so a few slots on half a core keep a seed's episodes off the queue.
SANDBOX_CELLS = 8
SANDBOX_CPU = 0.5


@dataclass(frozen=True)
class EvalRun:
    """Everything one run needs, JSON-serialisable for an HF job's spec. ``limit`` caps every split (0: all) on a
    seeded shuffle by ``sample_seed``."""

    model: str
    run_id: str
    splits: tuple[str, ...]
    limit: int
    seeds: tuple[int, ...]
    sampler: dict[str, float]
    max_turns: int
    concurrency: int
    training_config: str
    max_model_len: int
    sample_seed: int
    sandbox_cells: int
    sandbox_cpu: float

    @property
    def out(self) -> pathlib.Path:
        return OUT / self.run_id

    def to_spec(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> "EvalRun":
        return cls(**{**spec, "splits": tuple(spec["splits"]), "seeds": tuple(spec["seeds"])})


def build_run(
    *,
    model: str,
    run_id: str,
    split: str,
    seeds: str,
    temperature: float,
    top_p: float,
    top_k: int,
    **settings: Any,
) -> EvalRun:
    """An :class:`EvalRun` from a launcher's options: ``split`` and ``seeds`` as comma lists. Raises ``SystemExit`` on
    an unknown split or a seed list that is empty or repeats."""
    splits = tuple(s.strip() for s in split.split(",") if s.strip())
    unknown = sorted(set(splits) - set(MANIFESTS))
    if unknown or not splits:
        raise SystemExit(f"--split takes a comma list of {sorted(MANIFESTS)}, got {split!r}")
    seed_list = tuple(int(s) for s in seeds.split(",") if s.strip())
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise SystemExit(f"--seeds takes a comma list of distinct integers, got {seeds!r}")
    sampler = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
    return EvalRun(model=model, run_id=run_id, splits=splits, seeds=seed_list, sampler=sampler, **settings)


def split_rows(run: EvalRun) -> dict[str, list[dict[str, Any]]]:
    """Each split's rows (medimg.eval.records), with image ids relative to :data:`DATA_ROOT`."""
    from medimg.eval import records  # noqa: PLC0415  in the training image only

    rows = {}
    for split in run.splits:
        with open(MANIFESTS[split]) as f:
            manifest = [json.loads(line) for line in f if line.strip()]
        build_rows = records.brain_val_rows if split == "brain_val" else records.nova_rows
        rows[split] = build_rows(manifest, run.limit, run.sample_seed)
    return rows


def evaluate(run: EvalRun, rows: dict[str, list[dict[str, Any]]], commit: Callable[[], None]) -> dict[str, Any]:
    """Serve the model and play every split's ``rows`` once per seed, each seed in a spawned process of its own.
    Writes <split>.predictions.jsonl, <split>.metrics.json, <splits>.config.json and <splits>.vllm.log under
    ``run.out``, calling ``commit`` after each split. Returns the summary."""
    from medimg.eval import records, seed_pass  # noqa: PLC0415  in the training image only

    for name in ("httpx", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)
    run.out.mkdir(parents=True, exist_ok=True)
    stem = "+".join(run.splits)
    server_cmd = vllm_server.serve_command(run.model, SERVED_NAME, run.max_model_len)
    logger.info("server: %s", server_cmd)
    server = vllm_server.tee(server_cmd, run.out / f"{stem}.vllm.log", "vllm", vllm_server.server_env(), cwd="/tmp")
    summary: dict[str, Any] = {"run_id": run.run_id, "model": run.model, "splits": {}}
    # Spawned, not forked: the parent's Modal client and threads must not be copied into a pass.
    processes = multiprocessing.get_context("spawn")
    try:
        vllm_server.wait_health(vllm_server.URL, server, 1200)
        for split in run.splits:
            jobs = [
                seed_pass.SeedPass(
                    model=run.model,
                    training_config=f"/workspace/{run.training_config}",
                    max_turns=run.max_turns,
                    sampler=run.sampler,
                    max_model_len=run.max_model_len,
                    server_url=vllm_server.URL,
                    served_name=SERVED_NAME,
                    concurrency=run.concurrency,
                    seed=seed,
                    rows=rows[split],
                    data_root=DATA_ROOT,
                    sandbox_cells=run.sandbox_cells,
                    sandbox_cpu=run.sandbox_cpu,
                )
                for seed in run.seeds
            ]
            started = time.monotonic()
            logger.info("%s: %d images, seeds %s, one process each", split, len(rows[split]), run.seeds)
            with ProcessPoolExecutor(len(jobs), mp_context=processes) as pool:
                passes = [
                    (job.seed, *result) for job, result in zip(jobs, pool.map(seed_pass.play_seed, jobs), strict=True)
                ]
            contract, split_records = records.merge_seed_passes(passes)
            (run.out / f"{stem}.config.json").write_text(
                json.dumps(
                    {
                        "model": run.model,
                        "splits": list(run.splits),
                        "limit": run.limit,
                        "seeds": list(run.seeds),
                        "sample_seed": run.sample_seed,
                        "concurrency_per_seed": run.concurrency,
                        "training_config": run.training_config,
                        "sandbox": {"cells_per_seed": run.sandbox_cells, "cpu_per_seed": run.sandbox_cpu},
                        "server_cmd": server_cmd,
                        **contract,
                    },
                    indent=1,
                )
            )
            with (run.out / f"{split}.predictions.jsonl").open("w") as f:
                f.writelines(json.dumps(record, default=float) + "\n" for record in split_records)
            metrics = records.split_metrics(split_records, contract["sampling"])
            metrics["wall_s"] = round(time.monotonic() - started)
            (run.out / f"{split}.metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
            commit()
            summary["splits"][split] = {k: v for k, v in metrics.items() if k != "definitions"}
            logger.info("%s: %s", split, json.dumps(summary["splits"][split]))
    finally:
        vllm_server.stop(server)
        commit()
    return summary
