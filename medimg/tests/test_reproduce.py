import argparse
import json

import pytest

from medimg import vllm_server
from medimg.eval import eval_set, reproduce


def args(**overrides) -> argparse.Namespace:
    values = {
        "model": "org/model",
        "split": "nova",
        "out": "/tmp/out",
        "no_tools": False,
        "native_template": False,
        "seeds": "0,1,2",
        "limit": 0,
    }
    return argparse.Namespace(**{**values, **overrides})


def test_nova_under_the_contract_is_neither_final_nor_exploratory():
    argv = reproduce.eval_argv(args(), "/tmp/out/nova-eval-set")
    assert argv[argv.index("--eval-set") + 1] == "/tmp/out/nova-eval-set"
    assert argv[argv.index("--run-id") + 1] == "nova-tools"
    assert "--final" not in argv and "--exploratory" not in argv


def test_the_test_split_is_the_models_final_run_and_no_tools_is_passed_on():
    argv = reproduce.eval_argv(args(split="test", no_tools=True), reproduce.TEST_SET)
    assert "--final" in argv and "--no-tools" in argv and "--exploratory" not in argv
    assert argv[argv.index("--run-id") + 1] == "test-no_tools"


@pytest.mark.parametrize(("overrides", "flags"), [({"limit": 16}, "--limit=16"), ({"seeds": "0"}, "--seeds=0")])
def test_a_subset_or_other_seeds_on_nova_are_labelled_exploratory(overrides, flags):
    argv = reproduce.eval_argv(args(**overrides), "set")
    assert "--exploratory" in argv and flags in argv


def test_a_native_template_run_on_nova_is_exploratory_and_passed_on():
    argv = reproduce.eval_argv(args(no_tools=True, native_template=True), "set")
    assert "--native-template" in argv and "--no-tools" in argv and "--exploratory" in argv
    assert argv[argv.index("--run-id") + 1] == "nova-no_tools"


@pytest.mark.parametrize("overrides", [{"limit": 16}, {"seeds": "0"}, {"no_tools": True, "native_template": True}])
def test_the_test_split_off_the_contract_is_refused(overrides):
    with pytest.raises(SystemExit, match="test split runs whole"):
        reproduce.eval_argv(args(split="test", **overrides), "set")


def test_the_native_template_drops_the_students_template_and_parsers():
    student = vllm_server.serve_command("m", "s", 16384)
    native = vllm_server.serve_command("m", "s", 16384, native_template=True)
    flags = ("--chat-template", "--reasoning-parser", "--tool-call-parser", "--enable-auto-tool-choice")
    assert all(flag in student for flag in flags)
    assert not any(flag in native for flag in flags)
    assert "--max-model-len 16384" in native and "--limit-mm-per-prompt" in native


def release(tmp_path):
    (tmp_path / "images").mkdir(parents=True)
    for name in ("case0002_001.png", "case0001_002.png", "case0001_001.png"):
        (tmp_path / "images" / name).write_bytes(name.encode())
    (tmp_path / "bboxes_gold.csv").write_text(
        "filename,x,y,width,height\ncase0001_001.png,1,2,3,4\ncase0001_001.png,5,6,7,8\ncase0002_001.png,9,9,9,9\n"
    )
    return tmp_path


def test_hub_entries_build_the_same_rows_as_the_downloaded_manifest(tmp_path):
    entries = eval_set.nova_hub_entries(release(tmp_path / "hf"))
    assert [e["image"] for e in entries] == [
        "hf/images/case0001_001.png",
        "hf/images/case0001_002.png",
        "hf/images/case0002_001.png",
    ]
    assert entries[0]["boxes"] == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]] and entries[1]["boxes"] == []
    assert entries[2]["case_id"] == "case0002"
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(e) + "\n" for e in entries))
    eval_set.build_nova(manifest, tmp_path, tmp_path / "set")
    _, rows = eval_set.load(tmp_path / "set")
    assert [r["gold"] for r in rows] == [e["boxes"] for e in entries]


def test_a_release_whose_rows_differ_from_the_reported_set_is_refused(tmp_path, monkeypatch):
    hf = release(tmp_path / "hf")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(hf))
    with pytest.raises(SystemExit, match="not the reported NOVA set"):
        eval_set.build_nova_hub(tmp_path / "set")
