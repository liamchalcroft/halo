import os

import pytest

from medimg import credentials
from medimg.credentials import CREDENTIAL_ENV_VARS, is_credential


@pytest.mark.parametrize("name", [*CREDENTIAL_ENV_VARS, "GITHUB_PERSONAL_ACCESS_TOKEN", "my_db_password", "X_SECRET"])
def test_listed_and_credential_shaped_names_are_credentials(name):
    assert is_credential(name)


@pytest.mark.parametrize(
    "name",
    [
        "HF_HOME",
        "PATH",
        "HALO_HF_JOB_SPEC",
        "LANG",
        "CUDA_VISIBLE_DEVICES",
        "TOKENIZERS_PARALLELISM",
        "HF_HUB_DISABLE_TELEMETRY",
    ],
)
def test_ordinary_names_are_not(name):
    assert not is_credential(name)


def test_held_names_only_the_set_credentials_and_without_drops_them():
    environ = {"HF_TOKEN": "x", "MODAL_TOKEN_ID": "", "PATH": "/bin", "NEBIUS_API_KEY": "y"}
    assert credentials.held(environ) == ["HF_TOKEN", "NEBIUS_API_KEY"]
    assert credentials.without_credentials(environ) == {"PATH": "/bin"}


def test_the_restart_deletes_the_caches_and_execs_without_credentials(tmp_path, monkeypatch):
    for cache in (tmp_path / "hf/token", tmp_path / ".modal.toml", tmp_path / ".netrc"):
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("secret")
    monkeypatch.setattr(
        credentials.os,
        "environ",
        {"HOME": str(tmp_path), "HF_HOME": str(tmp_path / "hf"), "HF_TOKEN": "x", "PATH": "/bin"},
    )
    calls = []
    monkeypatch.setattr(credentials.os, "execve", lambda *args: calls.append(args))
    monkeypatch.setattr(credentials.sys, "argv", ["prog", "--model", "m"])
    credentials.reexec_without_credentials("medimg.eval.eval_run")
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
    ((executable, argv, env),) = calls
    assert argv[1:] == ["-m", "medimg.eval.eval_run", "--model", "m"] and "HF_TOKEN" not in env


def test_a_process_without_credentials_does_not_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(credentials.os, "environ", {"HOME": str(tmp_path), "PATH": "/bin"})
    monkeypatch.setattr(credentials.os, "execve", lambda *args: pytest.fail("restarted"))
    credentials.reexec_without_credentials("m")


def test_a_credential_in_the_environment_is_refused_with_its_name_only(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-value")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY") as raised:
        credentials.require_credential_free(cells_share_this_user=False)
    assert "sk-or-value" not in str(raised.value)


def test_cells_of_this_user_are_refused_beside_a_readable_credential_cache(tmp_path, monkeypatch):
    for name in [n for n in credentials.os.environ if credentials.is_credential(n)]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert "readable_credential_caches" not in credentials.require_credential_free(cells_share_this_user=False)
    (tmp_path / ".modal.toml").write_text("[default]")
    with pytest.raises(RuntimeError, match="modal.toml is readable"):
        credentials.require_credential_free(cells_share_this_user=True)


def test_an_api_key_file_left_on_disk_is_refused(tmp_path, monkeypatch):
    for name in list(credentials.held(os.environ)):
        monkeypatch.delenv(name)
    left = tmp_path / credentials.API_KEY_FILE
    left.write_text("k")
    with pytest.raises(RuntimeError, match="was not deleted"):
        credentials.require_credential_free(cells_share_this_user=False, key_files=[left])
    left.unlink()
    assert credentials.require_credential_free(cells_share_this_user=False, key_files=[left])["key_files_left"] == []
