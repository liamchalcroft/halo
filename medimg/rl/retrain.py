"""Retrain the released brain localiser (liamchalcroft/brainloc-qwen3.5-4b) from Qwen/Qwen3.5-4B on one node, stage by
stage as the recorded runs trained it: the same configs, seeds, step counts, overrides and run names, with every input
from the public training set on the Hub instead of the Modal volumes. Run it as root in the Halo image, from the
checkout at /workspace, on a node with at least two GPUs (the last serves rollouts, the rest train):

    python3 -m medimg.rl.retrain [--stages sft,s1-off,s1-c0,s2-forged-wc] [--gpus 2] [--wandb] \\
        [--whitecircle-environment-id <id>]

Each stage writes /runs/<run name>/ (merged/ included), which is where the next stage's config reads its starting
weights, so a later stage alone runs from an earlier one already on this host. ``--stages s2-forged-wc`` alone starts
from the published stage-1 checkpoint (STAGE1) when the host has none. s2-forged-wc scores rollouts with
White Circle: it needs WHITECIRCLE_API_KEY and an environment holding the stage-2 policies, created by
``halo run create-whitecircle-policies --environment-id <id> --policies
examples/grpo/environmental/medimg/whitecircle-policies-stage2-trained.json``. The result is scored with
``python3 -m medimg.eval.reproduce --model /runs/stage2-forged-wc-s3-25-r2-qwen3.5-4b-brain-localiser/merged``.
"""

import argparse
import logging
import os
import pathlib
import subprocess
from dataclasses import dataclass

import yaml
from huggingface_hub import snapshot_download

from medimg import hf_jobs, vllm_server
from medimg.env.host_lockdown import lock_host_for_cells
from medimg.rl.colocated import TILELANG_INSTALL, VLLM_ARGS, WANDB_PROJECT, run_colocated
from medimg.warmstart import sft_run

logger = logging.getLogger(__name__)

# The training set as the reported runs read it: runs/ and data/ mirror the Modal volumes' /runs and /data.
REPO = pathlib.Path(__file__).resolve().parents[2]
TRAIN_SET = "liamchalcroft/brainloc-brain-v3b-train"
TRAIN_SET_REVISION = "f464e26f463c2a0b4fed825a8099fc271ea32abc"
STAGED = pathlib.Path("/tmp/brainloc-train-set")
LINKED = ("runs/datasets", "runs/warmstart", "data/brain_v3b", "data/forger")
CONFIGS = "examples/grpo/environmental/medimg"
WC_ENVIRONMENT = "ce82160c-ed1d-4681-bcee-b5468935e5a7"
# The merged C0@25 weights (stage 1, phase 2) the final stage starts from.
STAGE1 = "liamchalcroft/brainloc-qwen3.5-4b-stage1"
STAGE1_REVISION = "385e1c1c533e55e72b3a3a0597ff281d54e4e6a2"


@dataclass(frozen=True)
class Stage:
    """One recorded run: ``recorded`` is where it ran and its wall time there, for the manifest."""

    run_name: str
    seed: int
    recorded: str
    config: str = ""
    steps: int = 0
    overrides: str = ""


SFT = Stage(
    run_name="brainloc-sft-ws-tf-merged-1b-qwen3.5-4b",
    seed=42,  # the SFT config sets none: TRL's SFTConfig default
    recorded="HF Jobs h200 (1 GPU), 20 min",
    overrides="--gradient_accumulation_steps=8 --num_train_epochs=2",
)
STAGES = {
    "sft": SFT,
    "s1-off": Stage(
        run_name="egsdpg-lora-off-s1-40-qwen3.5-4b-brain-localiser",
        seed=1,
        recorded="HF Jobs rtx-pro-6000x2, 105 min",
        config=f"{CONFIGS}/qwen3.5-4b-brain-localiser-egsdpg-lora.yaml",
        steps=40,
        overrides="--seed=1 --epistemic_gate_mode=off --sdpg_beta_base=0.5",
    ),
    "s1-c0": Stage(
        run_name="causal-c0-s2-25-qwen3.5-4b-brain-localiser",
        seed=2,
        recorded="HF Jobs rtx-pro-6000x2, 62 min",
        config=f"{CONFIGS}/qwen3.5-4b-brain-localiser-off40-lora.yaml",
        steps=25,
    ),
    "s2-forged-wc": Stage(
        run_name="stage2-forged-wc-s3-25-r2-qwen3.5-4b-brain-localiser",
        seed=3,
        recorded="Modal H100:2, 40 min",
        config=f"{CONFIGS}/qwen3.5-4b-brain-localiser-stage2-forged-wc-lora.yaml",
        steps=25,
    ),
}
SFT_DATASET_ID = "ws-tf-merged-1"


def stage_inputs() -> None:
    """The training set from the Hub, linked where the configs and dataset rows name it (/runs/..., /data/...)."""
    snapshot_download(TRAIN_SET, repo_type="dataset", revision=TRAIN_SET_REVISION, local_dir=STAGED)
    for relative in LINKED:
        link = pathlib.Path("/", relative)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or not link.exists():
            link.unlink(missing_ok=True)
            link.symlink_to(STAGED / relative)


def stage_start(stage: Stage) -> None:
    """The published stage-1 weights at the path ``stage``'s config starts from, unless the host already has them."""
    start = pathlib.Path(yaml.safe_load((REPO / stage.config).read_text())["model_name_or_path"])
    if not (start / "config.json").is_file():
        snapshot_download(STAGE1, revision=STAGE1_REVISION, local_dir=start)


def with_environment(config: str, environment_id: str, out: pathlib.Path) -> str:
    """``config`` with its White Circle term pointed at ``environment_id``, written under ``out``; an absolute path."""
    cfg = yaml.safe_load((REPO / config).read_text())
    for reward in cfg["rewards"]:
        if reward.get("source") == "whitecircle":
            reward["environment_id"] = environment_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / pathlib.Path(config).name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(path)


def run_stage(name: str, gpus: int, wandb: bool, environment_id: str) -> None:
    stage = STAGES[name]
    logger.info("stage %s: %s, seed %d (recorded on %s)", name, stage.run_name, stage.seed, stage.recorded)
    if name == "sft":
        result = sft_run.run_sft(
            stage.run_name, SFT_DATASET_ID, 1, stage.overrides, wandb, serve_check=True, commit=lambda: None
        )
        failed = result.get("trainer_returncode") or result.get("merge_returncode")
    else:
        out = pathlib.Path("/runs", stage.run_name)
        config = stage.config
        if name == "s2-forged-wc" and environment_id != WC_ENVIRONMENT:
            config = with_environment(config, environment_id, pathlib.Path("/runs/retrain-configs"))
        result = run_colocated(
            out,
            model="",
            config=config,
            steps=stage.steps,
            gpus=gpus,
            entry="medimg.env.train",
            overrides=stage.overrides,
            vllm_args=VLLM_ARGS,
            max_model_len=16384,
            chat_template=vllm_server.CHAT_TEMPLATE,
            extra_env={"WANDB_PROJECT": WANDB_PROJECT, "WANDB_NAME": stage.run_name} if wandb else {},
            wandb=wandb,
        )
        failed = result.get("trainer_returncode") or result.get("merge_returncode", 1)
    if failed:
        raise SystemExit(f"stage {name} failed: see /runs/{stage.run_name}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[retrain] %(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stages", default=",".join(STAGES), help=f"some of {', '.join(STAGES)}, in order")
    parser.add_argument("--gpus", type=int, default=2, help="GPUs for the RL stages (the last serves rollouts)")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases (default: --report_to=none)")
    parser.add_argument(
        "--whitecircle-environment-id",
        default=WC_ENVIRONMENT,
        help="the White Circle environment holding the stage-2 policies (default: the recorded run's)",
    )
    args = parser.parse_args()
    names = [s for s in args.stages.split(",") if s]
    if unknown := [s for s in names if s not in STAGES]:
        parser.error(f"unknown stages {unknown}: pick from {list(STAGES)}")
    if names != [s for s in STAGES if s in names]:
        parser.error(f"stages run in the order {list(STAGES)}")
    if args.gpus < 2:
        parser.error("--gpus must be at least 2: the last GPU serves rollouts, the rest train")
    if "s2-forged-wc" in names and not os.environ.get("WHITECIRCLE_API_KEY"):
        raise SystemExit("s2-forged-wc scores rollouts with White Circle: set WHITECIRCLE_API_KEY")
    if pathlib.Path.cwd() != pathlib.Path("/workspace") or os.geteuid() != 0:
        raise SystemExit("run as root from the checkout at /workspace: tool cells run as uids root locks out")

    stage_inputs()
    if names[0] == "s2-forged-wc":
        stage_start(STAGES["s2-forged-wc"])
    if not pathlib.Path(vllm_server.VENV, "bin", "python").exists():
        hf_jobs.install_vllm_env()
    subprocess.run(["bash", "-c", TILELANG_INSTALL], check=True)
    lock_host_for_cells()
    for name in names:
        run_stage(name, args.gpus, args.wandb, args.whitecircle_environment_id)
    logger.info("done: /runs/%s/merged", STAGES[names[-1]].run_name)


if __name__ == "__main__":
    main()
