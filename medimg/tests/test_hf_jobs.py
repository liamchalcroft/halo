"""The HF Jobs launchers' host side, with no network and no Halo image: the `hf jobs run` command each builds, which
secrets reach a job and which values stay off its command line, and the in-job volume fetches.
``python -m pytest medimg/tests/test_hf_jobs.py -q`` from the repository root."""

import json
import subprocess
import sys

import pytest

from medimg import hf_jobs
from medimg.eval import eval_run, hf_eval
from medimg.rl.hf_jobs_grpo import _modal_secret_env
from medimg.warmstart import export, hf_sft, hf_teacher, run_options, sft_run
from medimg.warmstart.teacher import CHAT_TEACHERS

MODAL_TOKEN = {"MODAL_TOKEN_ID": "ak-token-id-value", "MODAL_TOKEN_SECRET": "as-token-secret-value"}


@pytest.fixture
def launched(monkeypatch):
    """Every command a launcher runs, with Modal's volumes empty and the Modal token from the environment."""
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 1 if cmd[:3] == ["modal", "volume", "ls"] else 0, "", "")

    def pack(dest):
        (dest / "src.tar.gz").write_bytes(b"")
        return dest / "src.tar.gz"

    monkeypatch.setattr(hf_jobs.subprocess, "run", run)
    monkeypatch.setattr(hf_jobs, "_pack_checkout", pack)
    for key, value in MODAL_TOKEN.items():
        monkeypatch.setenv(key, value)
    return calls


def hf_command(calls):
    (cmd, kwargs), *_ = [(cmd, kwargs) for cmd, kwargs in calls if cmd[: len(hf_jobs.HF_CLI)] == list(hf_jobs.HF_CLI)]
    return cmd, kwargs


def job_spec(cmd):
    env = dict(cmd[i + 1].split("=", 1) for i, flag in enumerate(cmd) if flag == "-e")
    return json.loads(env[hf_jobs.SPEC_ENV])


def secrets_of(cmd):
    return [cmd[i + 1] for i, flag in enumerate(cmd) if flag == "-s"]


def parse(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    module.main()


def test_a_dry_run_ships_nothing_and_names_secrets_without_their_values(launched, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-token-value")
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: path.startswith("/runs/sft/"))
    parse(hf_eval, ["--model", "/runs/sft/r/merged", "--run-id", "e1", "--split", "nova", "--dry-run"], monkeypatch)
    cmd, kwargs = hf_command(launched)
    assert cmd[cmd.index("jobs") + 2] == "--dry-run"
    assert not [c for c, _ in launched if c[:3] == ["modal", "volume", "put"]]
    assert secrets_of(cmd) == ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN"]
    flat = " ".join(cmd)
    assert all(value not in flat for value in (*MODAL_TOKEN.values(), "hf-token-value"))
    assert {k: kwargs["env"][k] for k in MODAL_TOKEN} == MODAL_TOKEN
    assert cmd[-1].endswith("exec python -m medimg.eval.hf_eval --in-job")
    assert cmd[cmd.index("--flavor") + 1] == "l4x1"


def test_the_eval_spec_round_trips_into_the_run_the_job_plays(launched, monkeypatch):
    parse(hf_eval, ["--model", "Qwen/Qwen3.5-4B", "--run-id", "e2", "--seeds", "0,1,2", "--dry-run"], monkeypatch)
    run = eval_run.EvalRun.from_spec(job_spec(hf_command(launched)[0]))
    assert run.splits == ("brain_val", "nova") and run.seeds == (0, 1, 2)
    assert run.sampler == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert (run.sandbox_cells, run.sandbox_cpu) == (eval_run.SANDBOX_CELLS, eval_run.SANDBOX_CPU)
    assert run.out == eval_run.OUT / "e2"


@pytest.mark.parametrize("seeds", ["", "0,0", "0,x"])
def test_eval_seed_lists_must_be_distinct_integers(seeds):
    with pytest.raises((SystemExit, ValueError)):
        eval_run.build_run(
            model="m", run_id="r", split="nova", seeds=seeds, temperature=0.6, top_p=0.95, top_k=20, limit=0
        )


def test_an_unknown_eval_split_is_refused():
    with pytest.raises(SystemExit, match="--split"):
        eval_run.build_run(model="m", run_id="r", split="nova,train", seeds="0", temperature=0, top_p=1, top_k=0)


def test_sft_runs_on_hopper_with_tilelang_and_one_gpu_per_rank(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: path.endswith("sft.jsonl"))
    parse(hf_sft, ["--dataset-id", "ws-2", "--smoke", "--no-wandb", "--dry-run"], monkeypatch)
    cmd, _ = hf_command(launched)
    spec = job_spec(cmd)
    assert spec["run_name"] == "brainloc-sftsmoke-ws-2-qwen3.5-4b" and spec["gpus"] == 1
    assert spec["overrides"].startswith(sft_run.SMOKE_OVERRIDES)
    assert "tilelang==" in cmd[-1] and cmd[cmd.index("--flavor") + 1] == "h200"
    with pytest.raises(SystemExit):
        parse(hf_sft, ["--dataset-id", "ws-2", "--flavor", "a100-large", "--dry-run"], monkeypatch)


def test_sft_refuses_an_export_halo_runs_lacks(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: False)
    with pytest.raises(SystemExit, match="warmstart/ws-9/sft.jsonl"):
        parse(hf_sft, ["--dataset-id", "ws-9", "--dry-run"], monkeypatch)


def test_the_teacher_job_gets_only_its_backends_key_and_no_hf_token(launched, monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-key-value")
    monkeypatch.setenv("HF_TOKEN", "hf-token-value")
    argv = ["--run-id", "tf-1", "--stage", "generate", "--backend", "tokenfactory", "--dry-run"]
    parse(hf_teacher, [*argv, "--model", "zai-org/GLM-5.3-Flash"], monkeypatch)
    cmd, kwargs = hf_command(launched)
    assert secrets_of(cmd) == ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "NEBIUS_API_KEY"]
    assert "nebius-key-value" not in " ".join(cmd) and kwargs["env"]["NEBIUS_API_KEY"] == "nebius-key-value"
    spec = job_spec(cmd)
    assert spec["stage"] == "generate" and "select" not in spec
    assert spec["generate"]["model"] == "zai-org/GLM-5.3-Flash" and spec["generate"]["dry_run"] is False
    assert "tilelang" not in cmd[-1] and cmd[cmd.index("--flavor") + 1] == "cpu-upgrade"


def test_a_fake_teacher_needs_no_key_and_a_real_one_refuses_to_launch_without_it(launched, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    parse(hf_teacher, ["--run-id", "f-1", "--stage", "all", "--fake-teacher", "--dry-run"], monkeypatch)
    assert secrets_of(hf_command(launched)[0]) == ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"]
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        parse(hf_teacher, ["--run-id", "f-2", "--stage", "generate", "--backend", "openrouter"], monkeypatch)


def test_selection_reads_from_runs_and_writes_under_the_run_id(launched, monkeypatch):
    argv = ["--run-id", "merged", "--stage", "select", "--from-runs", "a, b", "--think", "raw", "--dry-run"]
    parse(hf_teacher, argv, monkeypatch)
    spec = job_spec(hf_command(launched)[0])
    assert spec["select"]["output_id"] == "merged" and spec["select"]["run_ids"] == ["a", "b"]


def test_the_key_map_and_think_modes_match_the_teachers_and_the_export():
    keys = {"openai": "OPENAI_API_KEY", **{backend: chat.api_key_env for backend, chat in CHAT_TEACHERS.items()}}
    assert keys == run_options.API_KEYS
    assert run_options.THINK_MODES == export.THINK_MODES


def test_volume_paths_map_to_their_volumes_and_fetches_go_one_directory_at_a_time(monkeypatch, tmp_path):
    assert hf_jobs._volume_of("/runs/eval/x") == ("halo-runs", "/eval/x")
    assert hf_jobs._volume_of("/data/nova/a.png") == ("halo-brain-data", "/nova/a.png")
    with pytest.raises(ValueError):
        hf_jobs._volume_of("/tmp/x")
    fetched = []
    monkeypatch.setattr(hf_jobs, "fetch", fetched.append)
    images = ["/data/nova/images/1.png", "/data/nova/images/2.png", "/data/b/s/c1/3.png", "/runs/x.png"]
    assert hf_jobs.fetch_image_dirs(images) == 2
    assert fetched == ["/data/b/s/c1", "/data/nova/images"]


def test_a_rate_limited_volume_call_is_retried_and_any_other_failure_raises(monkeypatch):
    replies = [(1, "Rate limit exceeded"), (0, "")]
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        code, stderr = replies.pop(0) if replies else (1, "No such file")
        return subprocess.CompletedProcess(cmd, code, "", stderr)

    monkeypatch.setattr(hf_jobs.subprocess, "run", run)
    monkeypatch.setattr(hf_jobs.time, "sleep", lambda s: None)
    hf_jobs.upload("/runs/eval/x")
    assert calls == [["modal", "volume", "put", "--force", "halo-runs", "/runs/eval/x", "/eval/x"]] * 2
    with pytest.raises(subprocess.CalledProcessError):
        hf_jobs._modal_volume(["get", "--force", "halo-runs", "/eval/x", "/tmp"])
    assert len(calls) == 3


def test_an_export_rows_images_are_its_image_parts():
    row = {
        "prompt": [
            {"role": "system", "content": "s"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "/data/brain_v3b/slices/c/1.png"},
                    {"type": "text", "text": "t"},
                ],
            },
            {"role": "assistant", "content": "a"},
        ]
    }
    assert sft_run.row_images(row) == ["/data/brain_v3b/slices/c/1.png"]


def test_modal_secret_env_argument_maps_each_secret_to_its_variables():
    assert _modal_secret_env("") == {}
    assert _modal_secret_env("whitecircle-halo=WHITECIRCLE_API_KEY,a=X+Y") == {
        "whitecircle-halo": ["WHITECIRCLE_API_KEY"],
        "a": ["X", "Y"],
    }
    for bad in ("whitecircle-halo", "whitecircle-halo="):
        with pytest.raises(SystemExit, match="expected secret=VAR"):
            _modal_secret_env(bad)


def test_no_modal_secrets_reads_nothing():
    assert hf_jobs.modal_secret_env({}) == {}
