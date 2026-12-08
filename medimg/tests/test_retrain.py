import pathlib
import re

import pytest
import yaml

from medimg.rl import retrain
from medimg.warmstart import run_options, sft_run

REPO = pathlib.Path(__file__).resolve().parents[2]


def config(stage: retrain.Stage) -> dict:
    return yaml.safe_load((REPO / stage.config).read_text())


def merged(stage: retrain.Stage) -> str:
    return str((sft_run.SFT_RUNS if stage is retrain.SFT else pathlib.Path("/runs")) / stage.run_name / "merged")


def test_each_rl_stage_starts_from_the_stage_before_it():
    stages = list(retrain.STAGES.values())
    for before, stage in zip(stages, stages[1:], strict=False):
        assert config(stage)["model_name_or_path"] == merged(before), stage.run_name


def test_the_sft_stage_trains_the_base_model_on_the_staged_export():
    sft = yaml.safe_load((REPO / run_options.SFT_CONFIG).read_text())
    assert sft["model_name_or_path"] == "Qwen/Qwen3.5-4B" and "seed" not in sft
    assert str(sft_run.export_path(retrain.SFT_DATASET_ID)).startswith("/runs/warmstart/")


@pytest.mark.parametrize("name", [n for n in retrain.STAGES if n != "sft"])
def test_each_rl_stage_trains_on_its_recorded_seed(name):
    stage = retrain.STAGES[name]
    overridden = re.search(r"--seed=(\d+)", stage.overrides)
    assert (int(overridden.group(1)) if overridden else config(stage)["seed"]) == stage.seed


@pytest.mark.parametrize("name", [n for n in retrain.STAGES if n != "sft"])
def test_every_dataset_a_stage_reads_is_under_a_linked_directory(name):
    roots = tuple(f"/{relative}/" for relative in retrain.LINKED)
    assert all(path.startswith(roots) for path in config(retrain.STAGES[name])["dataset"])


def test_the_white_circle_environment_is_replaced_in_that_term_alone(tmp_path):
    stage = retrain.STAGES["s2-forged-wc"]
    original = config(stage)
    assert retrain.WC_ENVIRONMENT in {r.get("environment_id") for r in original["rewards"]}
    written = yaml.safe_load(pathlib.Path(retrain.with_environment(stage.config, "env-x", tmp_path)).read_text())
    assert [r.get("environment_id") for r in written["rewards"] if r["source"] == "whitecircle"] == ["env-x"]
    assert {k: v for k, v in written.items() if k != "rewards"} == {
        k: v for k, v in original.items() if k != "rewards"
    }


def test_the_final_stage_alone_starts_from_the_published_stage1_checkpoint(monkeypatch, tmp_path):
    fetched = []
    monkeypatch.setattr(
        retrain, "snapshot_download", lambda repo, revision, local_dir: fetched.append((repo, local_dir))
    )
    retrain.stage_start(retrain.STAGES["s2-forged-wc"])
    assert fetched == [(retrain.STAGE1, pathlib.Path(merged(retrain.STAGES["s1-c0"])))]
    assert re.fullmatch(r"[0-9a-f]{40}", retrain.STAGE1_REVISION)


# What run_colocated returns for a LoRA stage that trained and merged.
TRAINED_AND_MERGED = {"trainer_returncode": 0, "merged_from": "/runs/x/output/checkpoint-25", "merge_returncode": 0}


@pytest.mark.parametrize(
    ("result", "fails"),
    [
        (TRAINED_AND_MERGED, False),
        ({**TRAINED_AND_MERGED, "merge_returncode": 1}, True),
        ({"trainer_returncode": 1}, True),
        ({"trainer_returncode": 0}, True),
    ],
)
def test_an_rl_stage_fails_unless_it_trained_and_merged(monkeypatch, result, fails):
    monkeypatch.setattr(retrain, "run_colocated", lambda *args, **kwargs: dict(result))
    if fails:
        with pytest.raises(SystemExit):
            retrain.run_stage("s2-forged-wc", 2, False, retrain.WC_ENVIRONMENT)
    else:
        retrain.run_stage("s2-forged-wc", 2, False, retrain.WC_ENVIRONMENT)
