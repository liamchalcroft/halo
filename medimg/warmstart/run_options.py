"""The warm start's launch options, shared by its Modal (generate_trajectories.py) and HF Jobs (hf_teacher.py)
launchers: the stages, each teacher backend's API key variable, the checks on a request and the keyword arguments of
medimg.warmstart.stages.generate and select. Standard library only: the launching host has no Halo environment."""

from typing import Any

STAGES = ("all", "generate", "select", "test")
# The student's GRPO config, whose protocol the teacher plays under.
STUDENT_CONFIG = "examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-armB.yaml"
# The warm-start SFT's config, whose base model's tokenizer measures a demonstration's turns.
SFT_CONFIG = "medimg/warmstart/sft_qwen3.5-4b-lora.yaml"
# The environment variable each backend's client reads its key from (teacher.OpenAITeacher and CHAT_TEACHERS).
API_KEYS = {"openai": "OPENAI_API_KEY", "tokenfactory": "NEBIUS_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
THINK_MODES = ("summary", "raw", "empty")


def split_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def validate_options(*, stage: str, backend: str, think: str, lesion_free_fraction: float) -> None:
    """Raises ``SystemExit`` naming the option a request gets wrong."""
    if stage not in STAGES:
        raise SystemExit(f"--stage must be one of {STAGES}")
    if backend not in API_KEYS:
        raise SystemExit(f"--backend must be one of {tuple(API_KEYS)}")
    if think not in THINK_MODES:
        raise SystemExit(
            "--think must be summary (OpenAI reasoning summaries), raw (Token Factory or OpenRouter raw reasoning) "
            "or empty"
        )
    if not 0 <= lesion_free_fraction < 1:
        raise SystemExit("--lesion-free-fraction must be in [0, 1)")


def generate_params(
    *,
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
    only_strata: str,
    exclude_images_from: str,
    lesion_free_share: float,
) -> dict[str, Any]:
    """stages.generate's keyword arguments, the comma lists split."""
    return {
        "run_id": run_id,
        "backend": backend,
        "dry_run": dry_run,
        "images": images,
        "attempts": attempts,
        "model": model,
        "budget_usd": budget_usd,
        "concurrency": concurrency,
        "max_output_tokens": max_output_tokens,
        "reasoning_effort": reasoning_effort,
        "power": power,
        "seed": seed,
        "max_episodes": max_episodes,
        "only_strata": split_list(only_strata),
        "exclude_images_from": split_list(exclude_images_from),
        "lesion_free_share": lesion_free_share,
    }


def select_params(
    *,
    run_id: str,
    from_runs: str,
    min_outcome: float,
    negative_min_outcome: float,
    per_image_cap: int,
    stratum_cap_factor: float,
    think: str,
    lesion_free_fraction: float,
) -> dict[str, Any]:
    """stages.select's keyword arguments: the export lands under ``run_id``, selected from ``from_runs`` (a comma
    list; none: ``run_id`` alone)."""
    return {
        "output_id": run_id,
        "run_ids": split_list(from_runs) or [run_id],
        "min_outcome": min_outcome,
        "negative_min_outcome": negative_min_outcome,
        "per_image_cap": per_image_cap,
        "stratum_cap_factor": stratum_cap_factor,
        "think": think,
        "lesion_free_fraction": lesion_free_fraction,
    }
