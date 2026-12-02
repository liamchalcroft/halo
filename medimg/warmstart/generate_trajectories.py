"""Modal app for the verified-trajectory warm start: teacher episodes on a stratified sample of brain_v3b train slices,
then deterministic selection and the SFT-VLM export, all under halo-runs:/warmstart/<run_id>/.

    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --images 128 --attempts 3 --budget-usd 40
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --dry-run --images 4 --attempts 2
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage select --min-outcome 0.6 --think empty
    modal run medimg/warmstart/generate_trajectories.py --run-id <top-up> --stage generate --images 60 --attempts 5 \
        --only-strata '*/s/*/*,*/*/multi/*,mslesseg/*/*/*' --exclude-images-from <earlier-run>
    modal run medimg/warmstart/generate_trajectories.py --run-id <merged> --stage select --from-runs <run>,<top-up>
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage generate --backend tokenfactory \
        --model zai-org/GLM-5.3-Flash --images 40 --attempts 1 --budget-usd 2 --reasoning-effort ''
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage generate --backend openrouter \
        --model qwen/qwen3.5-122b-a10b --images 40 --attempts 1 --budget-usd 1 --reasoning-effort ''
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage select --think raw
    modal run medimg/warmstart/generate_trajectories.py --stage test
"""

import json
import logging
import os
import subprocess
import threading
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

# The checkout's halo and medimg ahead of the image's installed Halo; the container imports this file from ROOT.
ROOT = Path("/root")
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else ROOT
# The student's training image, which the teacher loop runs on.
STUDENT_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
STUDENT_CONFIG = "examples/grpo/environmental/medimg/qwen3.5-2b-brain-localiser-gate.yaml"
DATASET = Path("/runs/datasets/brain_v3b_localiser_train.jsonl")
MANIFEST = Path("/data/brain_v3b/manifest.jsonl")
SLICES = "/data/brain_v3b/slices/"
OUT = Path("/runs/warmstart")
# The secret holding each backend's API key; only the generate function that calls the API mounts it.
SECRETS = {"openai": "openai-halo", "tokenfactory": "nebius-tokenfactory", "openrouter": "openrouter"}
SANDBOX_APP = "halo-warmstart-sandbox"
TEMPERATURES = (1.0, 0.7, 1.0, 0.7)
COMMIT_EVERY = 8
MAX_REPORTED_FAILURES = 5
STAGES = ("all", "generate", "select", "test")

app = modal.App("halo-warmstart")
data = modal.Volume.from_name("halo-brain-data")
runs = modal.Volume.from_name("halo-runs")
ignore = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.from_registry(STUDENT_IMAGE)
    .entrypoint([])
    # The image ships its own Halo checkout at /workspace, ahead of ROOT on the path.
    .run_commands("rm -rf /workspace && mkdir -p /workspace")
    .env({"PYTHONPATH": str(ROOT)})
    .add_local_dir(REPO / "halo", f"{ROOT}/halo", ignore=ignore)
    .add_local_dir(REPO / "medimg", f"{ROOT}/medimg", ignore=ignore)
    .add_local_file(REPO / STUDENT_CONFIG, f"{ROOT}/{STUDENT_CONFIG}")
)
# The cell sandbox: the student image's numpy and scipy on CPython 3.12 (that image itself ends a sandbox at start).
sandbox_image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.4.6", "scipy==1.17.1")
with image.imports():
    import openai

    from medimg.warmstart import episodes, export, sampling, selection
    from medimg.warmstart.teacher import (
        CHAT_TEACHERS,
        Attempt,
        FakeTeacher,
        OpenAITeacher,
        SpendCap,
        redact,
        resolve_model,
    )

worker = {"image": image, "volumes": {"/data": data, "/runs": runs}, "cpu": 4.0, "memory": 8192}


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        f.writelines(json.dumps(row, default=float) + "\n" for row in rows)


def _read_plan(run_id: str) -> dict:
    path = OUT / run_id / "plan.json"
    if not path.exists():
        raise FileNotFoundError(f"no plan.json for run {run_id!r} under {OUT}; check the run id")
    return json.loads(path.read_text())


def _split(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _training_rows() -> list[dict]:
    """The student's GRPO rows joined to their manifest rows, which carry the strata fields."""
    manifest = {SLICES + row["image"]: row for row in _read_jsonl(MANIFEST)}
    return [manifest[row["image"]] | row for row in _read_jsonl(DATASET)]


def _outcome(record: dict) -> str:
    if record["crash"]:
        return "crashed"
    if record["teacher_error"] or record["error"]:
        return "teacher_error"
    return "completed" if record["completed"] else "truncated"


def _failure_summary(record: dict) -> dict:
    """Why an episode did not complete, for the run summary: the error, the API's diagnostics, each turn's request and
    response shape, and the crash's last lines."""
    return {
        "case_id": record["case_id"],
        "attempt": record["attempt"],
        "error": record["error"],
        "teacher_error": record["teacher_error"],
        "turns": [{key: turn.get(key) for key in ("request", "response", "usage")} for turn in record["turns"]],
        "crash": record["crash"][-1500:] if record["crash"] else None,
    }


def _build_teacher(backend: str, dry_run: bool, model: str, budget_usd: float, max_output_tokens: int, effort: str):
    if dry_run:
        return FakeTeacher()
    if backend in CHAT_TEACHERS:
        chat = CHAT_TEACHERS[backend]
        client = openai.OpenAI(
            base_url=chat.base_url, api_key=os.environ[chat.api_key_env], max_retries=0, timeout=600.0
        )
        chosen = resolve_model([m.id for m in client.models.list()], model or None, tuple(chat.models))
        teacher = chat(client, chosen, SpendCap(budget_usd), max_output_tokens, effort or None)
    else:
        client = openai.OpenAI(max_retries=0, timeout=600.0)
        chosen = resolve_model([m.id for m in client.models.list()], model or None)
        teacher = OpenAITeacher(client, chosen, SpendCap(budget_usd), max_output_tokens, effort or None)
    logger.info("teacher %s on %s, budget $%.2f", chosen, backend, budget_usd)
    return teacher


@app.function(**worker, timeout=8 * 3600)
def generate(
    run_id: str,
    backend: str,
    dry_run: bool,
    images: int,
    attempts: int,
    model: str,
    budget_usd: float,
    concurrency: int,
    max_output_tokens: int,
    reasoning_effort: str,
    power: float,
    seed: int,
    max_episodes: int,
    only_strata: list[str],
    exclude_images_from: list[str],
    lesion_free_share: float,
) -> dict:
    """Teacher episodes, attempt by attempt over the sample, appended to raw.jsonl; episodes already there are skipped,
    so a stopped run resumes, and ``max_episodes`` (0: all) runs only the first ones still to do. The sample is drawn
    from the training rows whose stratum matches ``only_strata`` (shell patterns; none: all) and whose image no run in
    ``exclude_images_from`` sampled, lesion-free rows at ``lesion_free_share`` of it (negative: their share of the
    pool). A teacher with fixed sampling (its model card's) runs every attempt at that temperature. Stops starting
    episodes once the spend cap is reached. An episode that fails is
    written with its reason and never ends the run."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for name in ("medimg", __name__):
        logging.getLogger(name).setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    out = OUT / run_id
    out.mkdir(parents=True, exist_ok=True)
    protocol = episodes.load_protocol(ROOT / STUDENT_CONFIG)
    used = {entry["image"] for run in exclude_images_from for entry in _read_plan(run)["images"]}
    pool = [row for row in _training_rows() if row["image"] not in used and sampling.in_strata(row, only_strata)]
    if len(pool) < images:
        raise ValueError(f"only {len(pool)} training rows match {only_strata} outside {exclude_images_from}")
    share = lesion_free_share if lesion_free_share >= 0 else None
    sample = sampling.stratified_sample(pool, images, power=power, seed=seed, lesion_free_share=share)
    teacher = _build_teacher(backend, dry_run, model, budget_usd, max_output_tokens, reasoning_effort)
    plan = {
        "model": teacher.model,
        "backend": teacher.backend,
        "reasoning_kind": teacher.reasoning_kind,
        "sampling": teacher.sampling,
        "student_config": STUDENT_CONFIG,
        "params": {
            "images": images,
            "attempts": attempts,
            "budget_usd": budget_usd,
            "power": power,
            "seed": seed,
            "max_output_tokens": max_output_tokens,
            "reasoning_effort": reasoning_effort,
            "max_episodes": max_episodes,
            "only_strata": only_strata,
            "exclude_images_from": exclude_images_from,
            "lesion_free_share": lesion_free_share,
            "pool_rows": len(pool),
        },
        "sampled": dict(Counter(sampling.stratum_of(row) for row in sample)),
        "images": [{"image": row["image"], "stratum": sampling.stratum_of(row)} for row in sample],
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    raw_path = out / "raw.jsonl"
    done = {(r["image"], r["attempt"]) for r in _read_jsonl(raw_path)} if raw_path.exists() else set()
    fixed_temperature = teacher.sampling.get("temperature")
    tasks = [
        (
            row,
            Attempt(
                index,
                seed=seed * 1000 + index,
                temperature=fixed_temperature or TEMPERATURES[index % len(TEMPERATURES)],
            ),
        )
        for index in range(attempts)
        for row in sample
        if (row["image"], index) not in done
    ][: max_episodes or None]
    local, envs, envs_lock = threading.local(), [], threading.Lock()
    spend_cap = getattr(teacher, "spend_cap", None)

    def run(row: dict, attempt: Attempt) -> dict | None:
        if spend_cap is not None and spend_cap.exhausted:
            return None
        try:
            if not hasattr(local, "env"):
                local.env = episodes.build_isolated_environment(protocol, sandbox_image, SANDBOX_APP)
                with envs_lock:
                    envs.append(local.env)
            record = episodes.play_teacher_episode(local.env, protocol, teacher, row, attempt)
        except Exception:  # a fault outside the episode loop (environment build, reset, image read) is recorded too
            crash = redact(traceback.format_exc(limit=12))
            logger.warning(
                "episode %s attempt %d failed before its first turn:\n%s", row["case_id"], attempt.index, crash
            )
            record = episodes.episode_record(row, protocol, attempt, teacher, crash=crash)
        return record | {"stratum": sampling.stratum_of(row), "box_count": row["box_count"]}

    written, outcomes, failures = 0, Counter(), []
    try:
        with ThreadPoolExecutor(concurrency) as pool, raw_path.open("a") as raw:
            for future in as_completed([pool.submit(run, row, attempt) for row, attempt in tasks]):
                record = future.result()
                if record is None:
                    continue
                raw.write(json.dumps(record, default=float) + "\n")
                raw.flush()
                written += 1
                outcomes[_outcome(record)] += 1
                if _outcome(record) != "completed" and len(failures) < MAX_REPORTED_FAILURES:
                    failures.append(_failure_summary(record))
                logger.info(
                    "%d/%d %s attempt %d: %d turns, reward %.3f, $%.4f, %s%s",
                    written,
                    len(tasks),
                    record["case_id"],
                    record["attempt"],
                    len(record["turns"]),
                    record["reward"],
                    record["cost_usd"],
                    _outcome(record),
                    f" ({record['error']})" if record["error"] else "",
                )
                if written % COMMIT_EVERY == 0:
                    runs.commit()
    finally:
        for env in envs:
            env.close()
        runs.commit()
    return {
        "model": teacher.model,
        "backend": teacher.backend,
        "episodes_written": written,
        "episodes_planned": len(tasks),
        "spent_usd": round(spend_cap.spent_usd, 4) if spend_cap else 0.0,
        "budget_exhausted": bool(spend_cap and spend_cap.exhausted),
        "outcomes": dict(outcomes),
        "params_not_sent": sorted(getattr(teacher, "dropped_params", ())),
        "failures": failures,
    }


@app.function(**worker, timeout=1800)
def select(
    output_id: str,
    run_ids: list[str],
    min_outcome: float,
    negative_min_outcome: float,
    per_image_cap: int,
    stratum_cap_factor: float,
    think: str,
    lesion_free_fraction: float,
) -> dict:
    """Acceptance checks over the raw.jsonl of every run in ``run_ids``, per-stratum quotas over their accepted records
    together (each stratum's sampled count summed over the runs' plans), and lesion-free rows capped at
    ``lesion_free_fraction`` of the export. Writes sft.jsonl, sft_meta.jsonl (line-aligned), rejections.jsonl and
    stats.json under ``output_id``. ``think`` (one of ``export.THINK_MODES``) fills each assistant turn's think block with
    the teacher's reasoning (a summary or raw, which every record's teacher must have written) or leaves it empty."""
    runs.reload()
    out = OUT / output_id
    out.mkdir(parents=True, exist_ok=True)
    protocol = episodes.load_protocol(ROOT / STUDENT_CONFIG)
    criteria = selection.Criteria(
        max_turn_tokens=protocol.max_turn_tokens,
        max_think_tokens=protocol.max_think_tokens,
        max_episode_tokens=protocol.max_episode_tokens,
        min_outcome=min_outcome,
        negative_min_outcome=negative_min_outcome,
        count_think=think != "empty",
    )
    plans = {run: _read_plan(run) for run in run_ids}
    sampled = Counter()
    for plan in plans.values():
        sampled.update(plan["sampled"])
    records = [record | {"run_id": run} for run in run_ids for record in _read_jsonl(OUT / run / "raw.jsonl")]
    # Records written before the Token Factory backend are OpenAI ones, whose reasoning is a summary.
    kinds = {record.get("reasoning_kind", "summary") for record in records}
    if think != "empty" and kinds != {think}:
        raise ValueError(
            f"--think {think} writes {export.THINK_CONTENT[think]!r}, but these runs' teachers wrote {sorted(kinds)}; "
            "select each kind on its own or pass --think empty"
        )
    reasons = [selection.rejection_reasons(record, criteria) for record in records]
    accepted = [record for record, why in zip(records, reasons, strict=True) if not why]
    quota_kept = selection.apply_quotas(accepted, sampled, per_image_cap, stratum_cap_factor)
    kept = selection.cap_lesion_free(quota_kept, lesion_free_fraction)
    _write_jsonl(out / "sft.jsonl", [export.sft_row(record, think) for record in kept])
    _write_jsonl(out / "sft_meta.jsonl", [export.sft_meta(record, think) for record in kept])
    _write_jsonl(
        out / "rejections.jsonl",
        [
            {
                "run_id": r["run_id"],
                "image": r["image"],
                "attempt": r["attempt"],
                "stratum": r["stratum"],
                "reasons": why,
                "tool_contradictions": selection.tool_contradictions(r) if "tool_contradiction" in why else [],
            }
            for r, why in zip(records, reasons, strict=True)
            if why
        ],
    )
    stats = {
        "output_id": output_id,
        "runs": {
            run: {key: plan.get(key) for key in ("model", "backend", "reasoning_kind", "sampling", "params")}
            for run, plan in plans.items()
        },
        "criteria": asdict(criteria),
        "think_content": export.THINK_CONTENT[think],
        "per_image_cap": per_image_cap,
        "stratum_cap_factor": stratum_cap_factor,
        "lesion_free_fraction_cap": lesion_free_fraction,
        "lesion_free_dropped_by_cap": len(quota_kept) - len(kept),
        "kept_lesion_free_fraction": round(sum(not r["box_count"] for r in kept) / len(kept), 4) if kept else None,
        **selection.selection_stats(records, reasons, kept, dict(sampled)),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    runs.commit()
    return stats


@app.function(**worker, timeout=1800)
def test_in_image(paths: list[str]) -> int:
    """pytest over ``paths`` in the student's image, where Halo imports and Modal sandboxes can be created."""
    result = subprocess.run(["python", "-m", "pytest", "-q", "-rs", *paths], cwd=ROOT)
    return result.returncode


@app.local_entrypoint()
def main(
    run_id: str = "",
    stage: str = "all",
    backend: str = "openai",
    dry_run: bool = False,
    images: int = 128,
    attempts: int = 3,
    model: str = "",
    budget_usd: float = 40.0,
    concurrency: int = 8,
    max_output_tokens: int = 16000,
    reasoning_effort: str = "medium",
    power: float = 0.5,
    seed: int = 0,
    max_episodes: int = 0,
    min_outcome: float = 0.5,
    negative_min_outcome: float = 1.0,
    per_image_cap: int = 2,
    stratum_cap_factor: float = 1.5,
    think: str = "summary",
    only_strata: str = "",
    exclude_images_from: str = "",
    from_runs: str = "",
    lesion_free_fraction: float = 0.22,
    lesion_free_share: float = -1.0,
) -> None:
    if stage not in STAGES:
        raise SystemExit(f"--stage must be one of {STAGES}")
    if backend not in SECRETS:
        raise SystemExit(f"--backend must be one of {tuple(SECRETS)}")
    if think not in ("summary", "raw", "empty"):
        raise SystemExit(
            "--think must be summary (OpenAI reasoning summaries), raw (Token Factory or OpenRouter raw reasoning) "
            "or empty"
        )
    if not 0 <= lesion_free_fraction < 1:
        raise SystemExit("--lesion-free-fraction must be in [0, 1)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if stage == "test":
        code = test_in_image.remote(
            [
                "medimg/tests/test_warmstart.py",
                "medimg/tests/test_warmstart_isolation.py",
                "medimg/tests/test_environment.py",
                "medimg/tests/test_tools.py",
            ]
        )
        raise SystemExit(code)
    if not run_id:
        raise SystemExit("--run-id is required: outputs land under halo-runs:/warmstart/<run-id>/")
    if stage in ("all", "generate"):
        runner = generate if dry_run else generate.with_options(secrets=[modal.Secret.from_name(SECRETS[backend])])
        summary = runner.remote(
            run_id,
            backend,
            dry_run,
            images,
            attempts,
            model,
            budget_usd,
            concurrency,
            max_output_tokens,
            reasoning_effort,
            power,
            seed,
            max_episodes,
            _split(only_strata),
            _split(exclude_images_from),
            lesion_free_share,
        )
        logger.info(json.dumps(summary, indent=1, default=str))
    if stage in ("all", "select"):
        stats = select.remote(
            run_id,
            _split(from_runs) or [run_id],
            min_outcome,
            negative_min_outcome,
            per_image_cap,
            stratum_cap_factor,
            think,
            lesion_free_fraction,
        )
        logger.info(json.dumps({k: v for k, v in stats.items() if k != "strata"}, indent=1))
