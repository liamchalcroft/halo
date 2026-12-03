"""The eval's probe cell (medimg.eval.seed_pass): what a cell of each sandbox reports in reach before any episode.
Needs the Halo image and Linux, root for the confined sandbox:
``python -m pytest medimg/tests/test_eval_probe.py -q`` from the repository root."""

import os
import sys

import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")
if not sys.platform.startswith("linux"):
    pytest.skip("the local sandbox backends need Linux", allow_module_level=True)

from medimg.env.host_lockdown import lock_host_for_cells
from medimg.eval import eval_run, seed_pass

CLEAN = {"env": ["PATH"], "environs": {}, "paths": {"/runs": "PermissionError"}, "socket": "PermissionError"}


def test_the_eval_offers_exactly_the_sandboxes_it_can_build():
    assert tuple(seed_pass.SANDBOX_OPTIONS) == eval_run.SANDBOXES


def test_reach_names_credentials_listable_paths_and_sockets_only_where_refused():
    assert seed_pass.reach_of(CLEAN, sockets_refused=True) == []
    found = {
        **CLEAN,
        "env": ["PATH", "HF_TOKEN"],
        "environs": {"1": ["MODAL_TOKEN_SECRET", "LANG"]},
        "paths": {"/runs": "open", "/data": "FileNotFoundError"},
        "socket": "open",
    }
    assert seed_pass.reach_of(found, sockets_refused=True) == [
        "its environment holds HF_TOKEN",
        "pid 1's environment holds MODAL_TOKEN_SECRET",
        "it can list /runs",
        "it can open a socket",
    ]
    assert "it can open a socket" not in seed_pass.reach_of(found, sockets_refused=False)


def test_an_unconfined_cell_lists_what_its_user_can(tmp_path):
    report = seed_pass.probe_cells("local", [str(tmp_path), str(tmp_path / "missing")])
    assert report["cell"]["paths"] == {str(tmp_path): "open", str(tmp_path / "missing"): "FileNotFoundError"}
    assert f"it can list {tmp_path}" in report["reach"]
    assert str(os.getpid()) in report["cell"]["environs"]


@pytest.mark.skipif(os.geteuid() != 0, reason="confined cells drop root's privileges")
def test_a_confined_cell_reaches_no_root_only_directory_and_no_socket(tmp_path):
    lock_host_for_cells()
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o700)
    report = seed_pass.probe_cells("confined", [str(closed)])
    assert report["cell"]["paths"][str(closed)] == "PermissionError"
    assert report["cell"]["socket"] != "open" and str(os.getpid()) not in report["cell"]["environs"]
    assert report["reach"] == []
