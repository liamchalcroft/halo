"""The verified-trajectory warm start's stages on any host that holds Halo, the checkout, /runs and /data: teacher
episodes on a stratified sample of brain_v3b train slices (raw.jsonl), then deterministic selection and the SFT-VLM
export, under /runs/warmstart/<run_id>/. The teacher's cells run in Modal Sandboxes that hold no secret. The Modal
(generate_trajectories.py) and HF Jobs (hf_teacher.py) launchers provide the host and a ``commit`` that persists /runs."""

import json
import logging
import os
import threading
import traceback
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import openai
import yaml
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from medimg.env.environment import build_modal_image
from medimg.warmstart import episodes, export, sampling, selection
from medimg.warmstart.run_options import SFT_CONFIG, STUDENT_CONFIG
from medimg.warmstart.teacher import (
    CHAT_TEACHERS,
    Attempt,
    FakeTeacher,
    OpenAITeacher,
    SpendCap,
    redact,
    resolve_model,
)

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
DATASET = Path("/runs/datasets/brain_v3b_localiser_train.jsonl")
MANIFEST = Path("/data/brain_v3b/manifest.jsonl")
SLICES = "/data/brain_v3b/slices/"
OUT = Path("/runs/warmstart")
SANDBOX_APP = "halo-warmstart-sandbox"
TEMPERATURES = (1.0, 0.7, 1.0, 0.7)
COMMIT_EVERY = 8
MAX_REPORTED_FAILURES = 5
IN_IMAGE_TESTS = (
    "medimg/tests/test_warmstart.py",
    "medimg/tests/test_warmstart_generate.py",
    "medimg/tests/test_oracle.py",
    "medimg/tests/test_warmstart_isolation.py",
    "medimg/tests/test_environment.py",
    "medimg/tests/test_tools.py",
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        f.writelines(json.dumps(row, default=float) + "\n" for row in rows)


def _read_plan(run_id: str) -> dict:
    path = OUT / run_id / "plan.json"
    if not path.exists():
        raise FileNotFoundError(f"no plan.json for run {run_id!r} under {OUT}; check the run id")
    return json.loads(path.read_text())


def training_rows() -> list[dict]:
    """The student's GRPO rows joined to their manifest rows, which carry the strata fields. Raises when a row's
    manifest split is not ``train``: dev and test patients must never reach a demonstration."""
    manifest = {SLICES + row["image"]: row for row in read_jsonl(MANIFEST)}
    rows = [manifest[row["image"]] | row for row in read_jsonl(DATASET)]
    held_out = sorted({row["split"] for row in rows} - {"train"})
    if held_out:
        raise ValueError(f"{DATASET} holds {held_out} rows of {MANIFEST}; rebuild it from the train split only")
    return rows


def student_tokenizer(protocol: episodes.StudentProtocol) -> tuple[str, PreTrainedTokenizerBase]:
    """The SFT base model's name and tokenizer, carrying the student's chat template: what a demonstration's turns are
    measured with."""
    student = yaml.safe_load((REPO / SFT_CONFIG).read_text())["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(student)
    tokenizer.chat_template = (REPO / protocol.chat_template).read_text()
    return student, tokenizer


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


def _build_teacher(backend: str, dry_run: bool, model: str, spend_cap: SpendCap, max_output_tokens: int, effort: str):
    if dry_run:
        return FakeTeacher()
    if backend in CHAT_TEACHERS:
        chat = CHAT_TEACHERS[backend]
        client = openai.OpenAI(
            base_url=chat.base_url, api_key=os.environ[chat.api_key_env], max_retries=0, timeout=600.0
        )
        chosen = resolve_model([m.id for m in client.models.list()], model or None, tuple(chat.models))
        teacher = chat(client, chosen, spend_cap, max_output_tokens, effort or None)
    else:
        client = openai.OpenAI(max_retries=0, timeout=600.0)
        chosen = resolve_model([m.id for m in client.models.list()], model or None)
        teacher = OpenAITeacher(client, chosen, spend_cap, max_output_tokens, effort or None)
    logger.info(
        "teacher %s on %s, budget $%.2f, $%.2f already spent by this run",
        chosen,
        backend,
        spend_cap.budget_usd,
        spend_cap.spent_usd,
    )
    return teacher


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
    *,
    commit: Callable[[], None],
    fetch_images: Callable[[list[str]], object],
) -> dict:
    """Teacher episodes, attempt by attempt over the sample, appended to raw.jsonl; episodes already there are skipped,
    so a stopped run resumes, and ``max_episodes`` (0: all) runs only the first ones still to do. The sample is drawn
    from the training rows whose stratum matches ``only_strata`` (shell patterns; none: all) and whose image no run in
    ``exclude_images_from`` sampled, lesion-free rows at ``lesion_free_share`` of it (negative: their share of the
    pool). A teacher with fixed sampling (its model card's) runs every attempt at that temperature. ``fetch_images``
    gets the sample's image paths before any episode starts. Stops starting episodes once the spend cap, which counts
    the cost raw.jsonl already records, is reached. An episode that fails is written with its reason and never ends the
    run. ``commit`` persists /runs every ``COMMIT_EVERY`` episodes and at the end. Each thread keeps one sandbox for all
    the episodes it plays. Returns the run's totals, with this invocation's share under ``this_invocation``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for name in ("medimg", __name__):
        logging.getLogger(name).setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    out = OUT / run_id
    out.mkdir(parents=True, exist_ok=True)
    protocol = episodes.load_protocol(REPO / STUDENT_CONFIG)
    used = {entry["image"] for run in exclude_images_from for entry in _read_plan(run)["images"]}
    pool = [row for row in training_rows() if row["image"] not in used and sampling.in_strata(row, only_strata)]
    if len(pool) < images:
        raise ValueError(f"only {len(pool)} training rows match {only_strata} outside {exclude_images_from}")
    share = lesion_free_share if lesion_free_share >= 0 else None
    sample = sampling.stratified_sample(pool, images, power=power, seed=seed, lesion_free_share=share)
    fetch_images([row["image"] for row in sample])
    raw_path = out / "raw.jsonl"
    prior = read_jsonl(raw_path) if raw_path.exists() else []
    prior_spent = sum(record["cost_usd"] for record in prior)
    if prior:
        logger.info("resuming run %s: %d episodes on record, $%.2f spent", run_id, len(prior), prior_spent)
    spend_cap = SpendCap(budget_usd, spent_usd=prior_spent)
    teacher = _build_teacher(backend, dry_run, model, spend_cap, max_output_tokens, reasoning_effort)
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
    done = {(r["image"], r["attempt"]) for r in prior}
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
    sandbox_image = build_modal_image()

    def run(row: dict, attempt: Attempt) -> dict | None:
        if spend_cap.exhausted:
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

    written, outcomes, failures = 0, Counter(_outcome(record) for record in prior), []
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
                    commit()
    finally:
        for env in envs:
            env.close()
        commit()
    return {
        "model": teacher.model,
        "backend": teacher.backend,
        "episodes_written": len(prior) + written,
        "episodes_planned": images * attempts,
        "spent_usd": round(spend_cap.spent_usd, 4),
        "budget_exhausted": spend_cap.exhausted,
        "outcomes": dict(outcomes),
        "this_invocation": {
            "episodes_written": written,
            "episodes_planned": len(tasks),
            "spent_usd": round(spend_cap.spent_usd - prior_spent, 4),
        },
        "params_not_sent": sorted(getattr(teacher, "dropped_params", ())),
        "failures": failures,
    }


def select(
    output_id: str,
    run_ids: list[str],
    min_outcome: float,
    negative_min_outcome: float,
    per_image_cap: int,
    stratum_cap_factor: float,
    think: str,
    lesion_free_fraction: float,
    *,
    commit: Callable[[], None],
) -> dict:
    """Acceptance checks over the raw.jsonl of every run in ``run_ids``, per-stratum quotas over their accepted records
    together (each stratum's sampled count summed over the runs' plans), and lesion-free rows capped at
    ``lesion_free_fraction`` of the export. Writes sft.jsonl, sft_meta.jsonl (line-aligned), rejections.jsonl and
    stats.json under ``output_id``. ``think`` (one of ``export.THINK_MODES``) fills each assistant turn's think block with
    the teacher's reasoning (a summary or raw, which every record's teacher must have written) or leaves it empty; the
    output budgets are charged each turn of that export as the SFT base model's tokenizer counts it under the student's
    chat template."""
    out = OUT / output_id
    out.mkdir(parents=True, exist_ok=True)
    protocol = episodes.load_protocol(REPO / STUDENT_CONFIG)
    criteria = selection.Criteria(
        max_turn_tokens=protocol.max_turn_tokens,
        max_think_tokens=protocol.max_think_tokens,
        max_episode_tokens=protocol.max_episode_tokens,
        min_outcome=min_outcome,
        negative_min_outcome=negative_min_outcome,
    )
    student, tokenizer = student_tokenizer(protocol)
    plans = {run: _read_plan(run) for run in run_ids}
    sampled = Counter()
    for plan in plans.values():
        sampled.update(plan["sampled"])
    records = [record | {"run_id": run} for run in run_ids for record in read_jsonl(OUT / run / "raw.jsonl")]
    # Records written before the Token Factory backend are OpenAI ones, whose reasoning is a summary.
    kinds = {record.get("reasoning_kind", "summary") for record in records}
    if think != "empty" and kinds != {think}:
        raise ValueError(
            f"--think {think} writes {export.THINK_CONTENT[think]!r}, but these runs' teachers wrote {sorted(kinds)}; "
            "select each kind on its own or pass --think empty"
        )
    found = [selection.rejections(record, criteria, tokenizer, think) for record in records]
    reasons = [list(why) for why in found]
    accepted = [record for record, why in zip(records, reasons, strict=True) if not why]
    quota_kept = selection.apply_quotas(accepted, sampled, per_image_cap, stratum_cap_factor)
    kept = selection.cap_lesion_free(quota_kept, lesion_free_fraction)
    write_jsonl(out / "sft.jsonl", [export.sft_row(record, think) for record in kept])
    write_jsonl(out / "sft_meta.jsonl", [export.sft_meta(record, think) for record in kept])
    write_jsonl(
        out / "rejections.jsonl",
        [
            {
                "run_id": r["run_id"],
                "image": r["image"],
                "attempt": r["attempt"],
                "stratum": r["stratum"],
                "reasons": list(why),
                "details": {reason: detail for reason, detail in why.items() if detail is not None},
            }
            for r, why in zip(records, found, strict=True)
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
        "lengths_measured_with": {"tokenizer": student, "chat_template": protocol.chat_template},
        "think_content": export.THINK_CONTENT[think],
        "per_image_cap": per_image_cap,
        "stratum_cap_factor": stratum_cap_factor,
        "lesion_free_fraction_cap": lesion_free_fraction,
        "lesion_free_dropped_by_cap": len(quota_kept) - len(kept),
        "kept_lesion_free_fraction": round(sum(not r["box_count"] for r in kept) / len(kept), 4) if kept else None,
        **selection.selection_stats(records, reasons, kept, dict(sampled)),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    commit()
    return stats
