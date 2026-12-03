"""The generate stage resumed from an existing raw.jsonl: its spend cap and its summary cover the whole run, not only
the invocation, with the teacher API, the sandboxes and the episode loop replaced by stand-ins."""

import json
from types import SimpleNamespace

import pytest

from medimg.warmstart.teacher import BudgetExhausted

stages = pytest.importorskip("medimg.warmstart.stages", reason="needs the Halo image")

EPISODE_USD = 1.0
BUDGET_USD = 12.0
IMAGES = 20


class BilledTeacher:
    """A chat backend whose every episode reserves and bills ``EPISODE_USD`` against the run's spend cap."""

    backend = "billed"
    base_url = "http://billed.invalid/v1"
    api_key_env = "BILLED_API_KEY"
    models = ("billed-1",)
    reasoning_kind = "summary"
    sampling: dict[str, float] = {}

    def __init__(self, client, model, spend_cap, max_output_tokens, effort):
        self.model = model
        self.spend_cap = spend_cap


def training_row(index: int) -> dict:
    return {
        "image": f"/data/big/{index}.png",
        "case_id": f"case{index}",
        "dataset": "big",
        "box_count": 1,
        "size_bin": "l",
        "skull_stripped": True,
        "patient_id": f"p{index}",
    }


def episode(row: dict, attempt: int, cost_usd: float, error: str | None = None) -> dict:
    return {
        "image": row["image"],
        "case_id": row["case_id"],
        "attempt": attempt,
        "turns": [],
        "reward": 0.0,
        "cost_usd": cost_usd,
        "crash": None,
        "teacher_error": None,
        "error": error,
        "completed": error is None,
    }


def play(env, protocol, teacher, row, attempt):
    try:
        teacher.spend_cap.reserve(EPISODE_USD)
    except BudgetExhausted as exc:
        return episode(row, attempt.index, 0.0, error=str(exc))
    teacher.spend_cap.settle(EPISODE_USD, EPISODE_USD)
    return episode(row, attempt.index, EPISODE_USD)


@pytest.mark.parametrize(("prior_episodes", "new_billed", "new_written"), [(10, 2, 3), (12, 0, 0)])
def test_a_resumed_run_counts_its_recorded_spend_against_the_cap(
    tmp_path, monkeypatch, prior_episodes, new_billed, new_written
):
    rows = [training_row(index) for index in range(IMAGES)]
    run_dir = tmp_path / "resumed"
    run_dir.mkdir()
    prior = [episode(row, 0, EPISODE_USD) for row in rows[:prior_episodes]]
    (run_dir / "raw.jsonl").write_text("".join(json.dumps(record) + "\n" for record in prior))
    models = SimpleNamespace(list=lambda: [SimpleNamespace(id="billed-1")])
    monkeypatch.setattr(stages, "OUT", tmp_path)
    monkeypatch.setattr(stages, "_training_rows", lambda: rows)
    monkeypatch.setattr(stages, "build_modal_image", lambda: None)
    monkeypatch.setattr(stages.openai, "OpenAI", lambda **_: SimpleNamespace(models=models))
    monkeypatch.setitem(stages.CHAT_TEACHERS, "billed", BilledTeacher)
    monkeypatch.setenv("BILLED_API_KEY", "sk-test")
    monkeypatch.setattr(stages.episodes, "load_protocol", lambda _: None)
    monkeypatch.setattr(stages.episodes, "build_isolated_environment", lambda *_: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(stages.episodes, "play_teacher_episode", play)

    summary = stages.generate(
        "resumed",
        "billed",
        dry_run=False,
        images=IMAGES,
        attempts=1,
        model="",
        budget_usd=BUDGET_USD,
        concurrency=1,
        max_output_tokens=1024,
        reasoning_effort="",
        power=0.5,
        seed=0,
        max_episodes=0,
        only_strata=[],
        exclude_images_from=[],
        lesion_free_share=-1.0,
        commit=lambda: None,
        fetch_images=lambda _: None,
    )

    records = [json.loads(line) for line in (run_dir / "raw.jsonl").read_text().splitlines()]
    assert sum(record["cost_usd"] for record in records) == pytest.approx(BUDGET_USD)
    assert len(records) == prior_episodes + new_written
    assert summary["episodes_written"] == prior_episodes + new_written
    assert summary["episodes_planned"] == IMAGES
    assert summary["spent_usd"] == pytest.approx(BUDGET_USD) and summary["budget_exhausted"]
    assert summary["outcomes"] == {
        "completed": prior_episodes + new_billed,
        **({"teacher_error": new_written - new_billed} if new_written > new_billed else {}),
    }
    assert summary["this_invocation"] == {
        "episodes_written": new_written,
        "episodes_planned": IMAGES - prior_episodes,
        "spent_usd": pytest.approx(new_billed * EPISODE_USD),
    }
