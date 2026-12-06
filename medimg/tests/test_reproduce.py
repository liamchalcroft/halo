import argparse
import http.server
import json
import threading

import pytest

from medimg import vllm_server
from medimg.eval import contract, eval_run, eval_set, reproduce


def args(**overrides) -> argparse.Namespace:
    values = {
        "model": "org/model",
        "split": "nova",
        "out": "/tmp/out",
        "no_tools": False,
        "native_template": False,
        "seeds": "0,1,2",
        "limit": 0,
        "vllm_url": None,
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


@pytest.mark.parametrize("overrides", [{"limit": 16}, {"no_tools": True, "native_template": True}])
def test_the_test_split_off_the_contract_is_refused(overrides):
    with pytest.raises(SystemExit, match="test split runs whole"):
        reproduce.eval_argv(args(split="test", **overrides), "set")


@pytest.mark.parametrize(("seeds", "name"), [("0", "test-tools-seeds0"), ("42,7", "test-tools-seeds42_7")])
def test_a_test_rerun_on_other_seeds_is_final_names_its_seeds_and_is_not_exploratory(seeds, name):
    argv = reproduce.eval_argv(args(split="test", seeds=seeds), reproduce.TEST_SET)
    assert "--final" in argv and f"--seeds={seeds}" in argv and "--exploratory" not in argv
    assert argv[argv.index("--run-id") + 1] == name


def test_the_test_split_on_the_contracts_seeds_passes_no_seeds():
    argv = reproduce.eval_argv(args(split="test"), reproduce.TEST_SET)
    assert not any(a.startswith("--seeds") for a in argv)


@pytest.mark.parametrize("split", ["test", "nova"])
def test_a_vllm_url_is_passed_on_as_the_eval_runs_server(split):
    argv = reproduce.eval_argv(args(split=split, vllm_url="http://gpu:8000"), "set")
    assert "--server-url=http://gpu:8000" in argv
    assert not any(a.startswith("--server-url") for a in reproduce.eval_argv(args(split=split), "set"))


def test_a_fresh_set_under_the_contract_is_neither_final_nor_exploratory():
    argv = reproduce.eval_argv(args(split="fresh"), "/tmp/fresh-set")
    assert "--final" not in argv and "--exploratory" not in argv
    assert argv[argv.index("--eval-set") + 1] == "/tmp/fresh-set"
    assert argv[argv.index("--run-id") + 1] == "fresh-tools"


def test_a_fresh_subset_on_one_seed_is_labelled_exploratory():
    argv = reproduce.eval_argv(args(split="fresh", seeds="0", limit=16), "set")
    assert "--exploratory" in argv and "--seeds=0" in argv and "--limit=16" in argv and "--final" not in argv


def test_an_api_key_reaches_eval_run_as_a_file_never_as_a_value(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "s3cret-value")
    argv = reproduce.eval_argv(args(vllm_url="http://127.0.0.1:8000"), "set")
    assert "--server-api-key-file=/tmp/out/.vllm-api-key" in argv
    assert not any("s3cret-value" in a for a in argv)
    monkeypatch.delenv("VLLM_API_KEY")
    assert not any(
        a.startswith("--server-api-key-file") for a in reproduce.eval_argv(args(vllm_url="http://x"), "set")
    )


def test_the_docker_line_publishes_on_loopback_only():
    line = reproduce.server_line("org/model")
    assert " -p 127.0.0.1:8000:8000 " in line and " -p 8000:8000 " not in line


def test_the_docker_line_passes_an_api_key_by_name_only(monkeypatch):
    assert "VLLM_API_KEY" not in reproduce.server_line("org/model")
    monkeypatch.setenv("VLLM_API_KEY", "s3cret-value")
    line = reproduce.server_line("org/model")
    assert " -e VLLM_API_KEY " in line and "s3cret-value" not in line and "--api-key" not in line


def test_the_docker_line_serves_the_contracts_server_from_its_image():
    line = reproduce.server_line("org/model@abc123")
    eval_run._require_serving(contract.load(), line)
    assert f" {vllm_server.VLLM_IMAGE} " in line and "--served-model-name student" in line
    assert "serve org/model " in line and line.endswith(" --revision abc123")
    assert "--host 0.0.0.0 --port 8000" in line and "-v $PWD:/workspace:ro" in line
    in_image = vllm_server.serve_command("org/model", "student", contract.load()["budgets"]["max_model_len"])
    assert in_image.split(" serve ", 1)[1].replace("127.0.0.1", "0.0.0.0") in line


def test_the_in_image_server_command_is_unchanged():
    assert vllm_server.serve_command("m", "s", 16384) == (
        "/opt/vllm-venv/bin/python -c 'import sys; from vllm.entrypoints.cli.main import main; "
        'sys.argv = ["vllm", *sys.argv[1:]]; main()\' serve m --served-model-name s --host 127.0.0.1 --port 8000 '
        "--gpu-memory-utilization 0.85 --dtype auto --max-model-len 16384 --reasoning-parser qwen3 --chat-template "
        "/workspace/jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja --limit-mm-per-prompt "
        '\'{"image":1,"video":0}\' --enable-auto-tool-choice --tool-call-parser qwen3_xml'
    )


@pytest.fixture
def server():
    """A stand-in for vLLM's /health and /v1/models on a local port: ``served`` sets what /v1/models lists, and
    /v1/models answers 401 unless the request carries ``Bearer <key>``, as vLLM started with an API key does."""

    class Handler(http.server.BaseHTTPRequestHandler):
        served: list[dict] = []
        key = "EMPTY"

        def do_GET(self):
            if self.path != "/health" and self.headers.get("Authorization") != f"Bearer {self.key}":
                self.send_response(401)
                self.end_headers()
                return
            body = b"" if self.path == "/health" else json.dumps({"data": self.served}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield Handler, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


HUB = {"model": "org/model", "revision": "abc"}


def test_an_external_server_serving_the_model_at_the_contracts_context_is_accepted(server):
    handler, url = server
    handler.served = [{"id": "student", "root": "org/model", "max_model_len": 16384}]
    info = eval_run.external_server(url, "student", 16384, HUB, 10, "EMPTY")
    assert info["served_model"] == "org/model" and info["max_model_len"] == 16384 and "unverified" in info


@pytest.mark.parametrize(
    ("served", "match"),
    [
        ({"id": "other", "root": "org/model", "max_model_len": 16384}, "not 'student'"),
        ({"id": "student", "root": "org/model", "max_model_len": 8192}, "context of 8192"),
        ({"id": "student", "root": "Qwen/Qwen3.5-4B", "max_model_len": 16384}, "not org/model"),
    ],
)
def test_an_external_server_off_the_contract_is_refused(server, served, match):
    handler, url = server
    handler.served = [served]
    with pytest.raises(SystemExit, match=match):
        eval_run.external_server(url, "student", 16384, HUB, 10, "EMPTY")


def test_a_local_model_directory_skips_the_repository_check(server):
    handler, url = server
    handler.served = [{"id": "student", "root": "/models/x", "max_model_len": 16384}]
    assert (
        eval_run.external_server(url, "student", 16384, {"model": "/models/x"}, 10, "EMPTY")["served_model"]
        == "/models/x"
    )


def test_an_external_server_that_never_answers_is_refused():
    with pytest.raises(SystemExit, match="did not answer"):
        eval_run.external_server("http://127.0.0.1:9", "student", 16384, HUB, 0, "EMPTY")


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


def test_an_external_server_with_an_api_key_is_sent_it(server):
    handler, url = server
    handler.served, handler.key = [{"id": "student", "root": "org/model", "max_model_len": 16384}], "k-1"
    assert eval_run.external_server(url, "student", 16384, HUB, 10, "k-1")["served_model"] == "org/model"
    with pytest.raises(SystemExit, match="refused the API key"):
        eval_run.external_server(url, "student", 16384, HUB, 10, "EMPTY")


def key_file(directory, value="k-1"):
    path = directory / ".vllm-api-key"
    path.write_text(value)
    path.chmod(0o600)
    return path


def test_eval_run_deletes_the_key_file_before_an_early_exit(tmp_path, monkeypatch):
    out_root = tmp_path / "out"
    (out_root / "run").mkdir(parents=True)
    (out_root / "run" / "left.json").write_text("{}")
    key = key_file(out_root)
    monkeypatch.setattr(eval_run.credentials, "reexec_without_credentials", lambda module: None)
    monkeypatch.setattr(eval_run.eval_set, "resolve", lambda reference: tmp_path)
    monkeypatch.setattr(eval_run.eval_set, "load", lambda d: ({"name": "s"}, [{"case": "c", "image": "images/x.png"}]))
    monkeypatch.setattr(eval_run.eval_set, "split_kind", lambda terms, rows: ("external", []))
    monkeypatch.setattr(eval_run.contract, "require_frozen", lambda terms, found, exploratory: None)
    argv = ["eval_run", "--model", "m", "--eval-set", "s", "--run-id", "run", "--out-root", str(out_root)]
    monkeypatch.setattr("sys.argv", [*argv, "--server-url=http://x", f"--server-api-key-file={key}"])
    with pytest.raises(SystemExit, match="exists and is not empty"):
        eval_run.main()
    assert not key.exists()


def test_reading_the_key_deletes_its_file(tmp_path):
    key = key_file(tmp_path, "k-2\n")
    assert eval_run.read_api_key(key) == "k-2" and not key.exists()
    assert eval_run.read_api_key(None) == "EMPTY"


def test_reproduce_deletes_the_key_file_when_eval_run_raises(tmp_path, monkeypatch):
    seen = []

    def run(argv, **kwargs):
        key = reproduce.api_key_path(tmp_path)
        seen.append((key.read_text(), oct(key.stat().st_mode & 0o777)))
        raise KeyboardInterrupt

    monkeypatch.setenv("VLLM_API_KEY", "k-3")
    monkeypatch.setattr(reproduce.subprocess, "run", run)
    monkeypatch.setattr(reproduce, "_commit", lambda: "c")
    with pytest.raises(KeyboardInterrupt):
        reproduce.run_eval(args(out=tmp_path, vllm_url="http://x"), ["eval_run"])
    assert seen == [("k-3", "0o600")] and not reproduce.api_key_path(tmp_path).exists()


def test_reproduce_writes_no_key_file_without_a_server_url(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "k-4")
    monkeypatch.setattr(reproduce.subprocess, "run", lambda argv, **kw: argparse.Namespace(returncode=0))
    monkeypatch.setattr(reproduce, "_commit", lambda: "c")
    assert reproduce.run_eval(args(out=tmp_path), ["eval_run"]) == 0
    assert not reproduce.api_key_path(tmp_path).exists()
