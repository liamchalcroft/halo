"""Modal app for the brain localiser's eval (medimg.eval.eval_run): the model served by vLLM on one GPU under the GRPO
rollout server's flags and chat template, one episode per image and sampling seed through Halo's training episode loop
(the training config's rollout contract under this run's sampler) in a network-blocked Modal Sandbox, scored with
medimg.eval.nova_scorer. medimg/eval/hf_eval.py runs the same on Hugging Face Jobs.

    modal run medimg/eval/run_eval.py --model /runs/sft/<run>/merged --split brain_val --limit 300 --run-id <id>
    modal run medimg/eval/run_eval.py --model Qwen/Qwen3.5-4B --split nova --run-id <id>
    modal run medimg/eval/run_eval.py --model <model> --split brain_val --limit 300 --temperature 0 --seeds 0 \
        --run-id <id>-greedy

The default sampler is the headline protocol, the Qwen3.5 card's thinking-mode setting for precise coding (temperature
0.6, top_p 0.95, top_k 20, no presence or repetition penalty) over seeds 0, 1 and 2. Each seed plays in a process of
its own (medimg.eval.seed_pass) against the one server, and is sent with every request; --concurrency is per seed, and
so are --sandbox-cells and --sandbox-cpu. --limit applies to every split named (0: all). Per split,
halo-runs:/eval/<run-id>/ gets <split>.predictions.jsonl (one record per image and seed) and <split>.metrics.json (the
mean over seeds with case-bootstrap intervals, and the sampling contract); <splits>.config.json records the run and
<splits>.vllm.log the server. brain_val is brain_v3b's held-out dev patients; NOVA is evaluation-only.
"""

import json
import logging

import modal

from medimg.eval import eval_run
from medimg.warmstart import modal_sft

logger = logging.getLogger("run_eval")

app = modal.App("halo-localiser-eval")


@app.function(
    image=modal_sft.image,
    gpu="H100",
    cpu=8.0,
    memory=32 * 1024,
    volumes={"/cache": modal_sft.hf_cache, modal_sft.RUNS: modal_sft.runs, eval_run.DATA_ROOT: modal_sft.data},
    secrets=[modal.Secret.from_name("hf-token")],
    timeout=3 * 3600,
)
def evaluate(run: eval_run.EvalRun) -> dict:
    logging.basicConfig(level=logging.INFO, format="[eval] %(asctime)s %(message)s", force=True)
    return eval_run.evaluate(run, eval_run.split_rows(run), modal_sft.runs.commit)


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
    training_config: str = eval_run.TRAINING_CONFIG,
    max_model_len: int = eval_run.MAX_MODEL_LEN,
    sample_seed: int = 0,
    sandbox_cells: int = eval_run.SANDBOX_CELLS,
    sandbox_cpu: float = eval_run.SANDBOX_CPU,
    gpu: str = "H100",
    timeout_min: int = 180,
):
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    run = eval_run.build_run(
        model=model,
        run_id=run_id,
        split=split,
        seeds=seeds,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        limit=limit,
        max_turns=max_turns,
        concurrency=concurrency,
        training_config=training_config,
        max_model_len=max_model_len,
        sample_seed=sample_seed,
        sandbox_cells=sandbox_cells,
        sandbox_cpu=sandbox_cpu,
    )
    summary = evaluate.with_options(gpu=gpu, timeout=timeout_min * 60).remote(run)
    logger.info(json.dumps(summary, indent=1))
