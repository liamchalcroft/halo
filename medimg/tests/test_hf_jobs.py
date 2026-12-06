"""The HF Jobs launchers' host side, with no network and no Halo image: the `hf jobs run` command each builds, which
secrets reach a job and which values stay off its command line, and the in-job volume fetches.
``python -m pytest medimg/tests/test_hf_jobs.py -q`` from the repository root."""

import json
import os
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


EVAL_RUNS = ["--run", "base", "Qwen/Qwen3.5-4B", "tools", "--run", "sft", "/runs/sft/r/merged", "no_tools"]
EVAL_SET = ["--eval-set", "/runs/eval-sets/dev"]


def test_an_eval_dry_run_ships_nothing_and_passes_the_job_no_hf_token(launched, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-token-value")
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/"))
    parse(hf_eval, [*EVAL_RUNS, *EVAL_SET, "--dry-run"], monkeypatch)
    cmd, kwargs = hf_command(launched)
    assert cmd[cmd.index("jobs") + 2] == "--dry-run"
    assert not [c for c, _ in launched if c[:3] == ["modal", "volume", "put"]]
    assert secrets_of(cmd) == ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"]
    flat = " ".join(cmd)
    assert all(value not in flat for value in (*MODAL_TOKEN.values(), "hf-token-value"))
    assert cmd[-1].endswith("exec python -m medimg.eval.hf_eval --in-job")
    assert cmd[cmd.index("--flavor") + 1] == "h200"
    spec = job_spec(cmd)
    assert [run["mode"] for run in spec["runs"]] == ["tools", "no_tools"] and spec["final"] is False
    assert spec["args"] == [f"--concurrency={eval_run.CONCURRENCY}", "--sandbox=confined"]


def test_each_eval_runs_the_frozen_eval_as_its_own_command_into_staging():
    spec = {"eval_set": "/runs/eval-sets/dev", "args": ["--sandbox=confined"]}
    argv = hf_eval._eval_argv(spec, {"run_id": "d", "model": "Qwen/Qwen3.5-4B", "mode": "no_tools"}, None)
    assert argv[1:3] == ["-m", "medimg.eval.eval_run"] and "--no-tools" in argv and argv[-1] == "--sandbox=confined"
    assert argv[argv.index("--out-root") + 1] == hf_eval.STAGING


def test_publish_copies_regular_files_only_and_never_follows_a_link(tmp_path):
    staging, dest, outside = tmp_path / "staging", tmp_path / "dest", tmp_path / "outside"
    (staging / "nested").mkdir(parents=True)
    outside.mkdir()
    (outside / "secret").write_text("root's file")
    (staging / "metrics.json").write_text("{}")
    (staging / "nested" / "predictions.jsonl").write_text("x")
    (staging / "link").symlink_to(outside / "secret")
    (staging / "dirlink").symlink_to(outside, target_is_directory=True)
    os.mkfifo(staging / "fifo")
    skipped = hf_eval.publish(staging, dest)
    assert sorted(skipped) == ["dirlink", "fifo", "link"]
    assert sorted(str(p.relative_to(dest)) for p in dest.rglob("*")) == [
        "metrics.json",
        "nested",
        "nested/predictions.jsonl",
    ]
    assert not any(p.is_symlink() for p in dest.rglob("*"))


@pytest.fixture
def final_play(tmp_path, monkeypatch):
    """hf_eval.play with the eval and the uploads recorded, and the run's root and staging under tmp_path."""
    monkeypatch.setattr(eval_run, "OUT_ROOT", str(tmp_path / "eval"))
    monkeypatch.setattr(hf_eval, "STAGING", str(tmp_path / "staging"))
    seen = {"uploads": [], "argv": None}

    def run(argv, **kwargs):
        seen["argv"] = argv
        seal = eval_run.seal_path(tmp_path / "eval", "m")
        seen["sealed_before_eval"] = seal.exists()
        seen["uploaded_before_eval"] = list(seen["uploads"])
        (tmp_path / "staging" / "t1").mkdir(parents=True)
        (tmp_path / "staging" / "t1" / "metrics.json").write_text("{}")
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(hf_eval.subprocess, "run", run)
    monkeypatch.setattr(hf_jobs, "upload", seen["uploads"].append)
    return seen


def test_a_final_runs_seal_is_roots_claimed_and_uploaded_before_the_eval_whatever_its_outcome(final_play, tmp_path):
    spec = {"eval_set": "/runs/eval-sets/test", "args": [], "final": True}
    assert hf_eval.play(spec, {"run_id": "t1", "model": "m", "mode": "tools"}, {}, hf_jobs.upload) == 1
    seal = eval_run.seal_path(tmp_path / "eval", "m")
    assert final_play["sealed_before_eval"] and f"--seal-claimed={seal}" in final_play["argv"]
    assert final_play["uploaded_before_eval"] == [str(seal)]
    assert final_play["uploads"] == [str(seal), str(tmp_path / "eval" / "t1")]
    assert (tmp_path / "eval" / "t1" / "metrics.json").exists()
    with pytest.raises(SystemExit, match="already had its final test run"):
        hf_eval.play(spec, {"run_id": "t2", "model": "m", "mode": "tools"}, {}, hf_jobs.upload)


def test_a_seal_the_volume_refuses_stops_the_final_run_before_its_eval(final_play, monkeypatch):
    """Another container's claim of the same model reached the volume first: the upload refuses to overwrite it."""

    def refuse(path):
        raise FileExistsError(path)

    monkeypatch.setattr(hf_jobs, "upload", refuse)
    spec = {"eval_set": "/runs/eval-sets/test", "args": [], "final": True}
    with pytest.raises(FileExistsError):
        hf_eval.play(spec, {"run_id": "t1", "model": "m", "mode": "tools"}, {}, hf_jobs.upload)
    assert final_play["argv"] is None


def test_an_eval_refuses_a_seal_claimed_for_another_run(tmp_path):
    seal = eval_run.seal(tmp_path, "m", "t1")
    eval_run.require_seal(seal, "m", "t1")
    with pytest.raises(SystemExit, match="not m run t2"):
        eval_run.require_seal(seal, "m", "t2")


def test_an_exploratory_eval_passes_its_seeds_and_temperature_to_every_run(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/"))
    argv = [*EVAL_RUNS, *EVAL_SET, "--exploratory", "--seeds", "0,1", "--temperature", "1.0", "--dry-run"]
    parse(hf_eval, argv, monkeypatch)
    spec = job_spec(hf_command(launched)[0])
    assert spec["args"][-3:] == ["--exploratory", "--seeds=0,1", "--temperature=1.0"]
    argv = hf_eval._eval_argv(spec, spec["runs"][0], None)
    assert argv[argv.index("--temperature=1.0") - 1] == "--seeds=0,1"


def test_an_exploratory_eval_passes_a_models_own_sampler_to_every_run(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/"))
    sampler = ["--temperature", "1.0", "--top-p", "0.95", "--top-k", "64"]
    parse(hf_eval, [*EVAL_RUNS, *EVAL_SET, "--exploratory", *sampler, "--dry-run"], monkeypatch)
    spec = job_spec(hf_command(launched)[0])
    argv = hf_eval._eval_argv(spec, spec["runs"][0], None)
    assert {"--temperature=1.0", "--top-p=0.95", "--top-k=64"} <= set(argv)


def test_an_exploratory_eval_passes_its_tool_observations_to_every_run(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/"))
    runs = ["--run", "a", "m", "tools", "--run", "b", "n", "tools"]
    parse(hf_eval, [*runs, *EVAL_SET, "--exploratory", "--tool-observations", "sham", "--dry-run"], monkeypatch)
    spec = job_spec(hf_command(launched)[0])
    for run in spec["runs"]:
        assert "--tool-observations=sham" in hf_eval._eval_argv(spec, run, None)


def test_an_exploratory_eval_passes_its_prompt_variants_and_native_template_to_every_run(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/"))
    runs = ["--run", "a", "m", "no_tools", "--run", "b", "n", "no_tools"]
    variants = ["--native-template", "--box-convention", "gemma_yx1000", "--scope-instruction"]
    parse(hf_eval, [*runs, *EVAL_SET, "--exploratory", *variants, "--dry-run"], monkeypatch)
    spec = job_spec(hf_command(launched)[0])
    for run in spec["runs"]:
        argv = hf_eval._eval_argv(spec, run, None)
        assert {"--native-template", "--box-convention=gemma_yx1000", "--scope-instruction"} <= set(argv)


def test_an_eval_under_the_contract_passes_no_prompt_variant(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/"))
    parse(hf_eval, [*EVAL_RUNS, *EVAL_SET, "--dry-run"], monkeypatch)
    argv = " ".join(
        hf_eval._eval_argv(job_spec(hf_command(launched)[0]), {"run_id": "r", "model": "m", "mode": "tools"}, None)
    )
    assert "--box-convention" not in argv and "--scope-instruction" not in argv and "--native-template" not in argv


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--run", "a", "m", "tools", "--run", "a", "m", "no_tools"], "own run id"),
        (["--run", "a", "m", "tools", "--scope-instruction"], "--exploratory"),
        (["--run", "a", "m", "no_tools", "--box-convention", "gemma_yx1000"], "--exploratory"),
        (["--run", "a", "m", "no_tools", "--native-template"], "--exploratory"),
        (["--run", "a", "m", "tools", "--box-convention", "gemma_yx1000", "--exploratory"], "every --run in no_tools"),
        (["--run", "a", "m", "tools", "--native-template", "--exploratory"], "every --run in no_tools"),
        (["--run", "a", "m", "agentic"], "unknown mode"),
        (["--run", "a", "m", "tools", "--limit", "10"], "--exploratory"),
        (["--run", "a", "m", "tools", "--seeds", "0"], "--exploratory"),
        (["--run", "a", "m", "tools", "--temperature", "1.0"], "--exploratory"),
        (["--run", "a", "m", "tools", "--top-k", "64"], "--exploratory"),
        (["--run", "a", "m", "tools", "--top-p", "0.9"], "--exploratory"),
        (["--run", "a", "m", "tools", "--sandbox", "local"], "sandbox"),
        (["--run", "a", "m", "tools", "--tool-observations", "sham"], "--exploratory"),
        (["--run", "a", "m", "no_tools", "--tool-observations", "empty", "--exploratory"], "every --run in tools"),
    ],
)
def test_an_eval_launch_off_the_contract_is_refused(launched, monkeypatch, argv, message):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: False)
    with pytest.raises(SystemExit, match=message):
        parse(hf_eval, [*argv, *EVAL_SET, "--dry-run"], monkeypatch)


def test_a_final_eval_is_refused_for_a_model_whose_seal_is_on_the_volume(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/") or "sealed" in path)
    with pytest.raises(SystemExit, match="final test run"):
        parse(hf_eval, ["--run", "t", "Qwen/Qwen3.5-4B", "tools", *EVAL_SET, "--final", "--dry-run"], monkeypatch)


def test_a_final_launch_naming_one_model_twice_is_refused(launched, monkeypatch):
    monkeypatch.setattr(hf_jobs, "volume_exists", lambda path: not path.startswith("/runs/eval/"))
    runs = ["--run", "t", "Qwen/Qwen3.5-4B", "tools", "--run", "d", "Qwen/Qwen3.5-4B", "no_tools"]
    with pytest.raises(SystemExit, match="one final test run"):
        parse(hf_eval, [*runs, *EVAL_SET, "--final", "--dry-run"], monkeypatch)
    parse(hf_eval, [*runs, *EVAL_SET, "--dry-run"], monkeypatch)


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
