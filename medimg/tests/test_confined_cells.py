"""Confined tool cells (``sandbox_options.drop_privileges``) against the host they run on: what a cell that slipped the
static guard could still reach. Needs the Halo image, Linux and root, as in an HF Jobs container:
``python -m pytest medimg/tests/test_confined_cells.py -q`` from the repository root."""

import ast
import os
import shutil
import sys
import tempfile

import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")
if not sys.platform.startswith("linux") or os.geteuid() != 0:
    pytest.skip("confined cells drop root's privileges: they need Linux and root", allow_module_level=True)

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from medimg.credentials import CREDENTIAL_ENV_VARS
from medimg.env import environment
from medimg.env.confined_sandbox import CELL_IDS, CELL_PROCESS_LIMIT, ConfinedCellSandbox, live_pids
from medimg.env.host_lockdown import expose_mount, find_open_dirs, lock_host_for_cells
from medimg.tests.test_environment import found_lesion_after

CANARY = "canary-not-a-real-key"
# What the local backend hands every program, what its start shell adds, and the locale CPython coerces to.
PROGRAM_ENV = {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "PWD", "SHLVL", "_"} | {
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
}
ATTEMPT = """
def attempt(action):
    try:
        action()
        return "open"
    except OSError as error:
        return type(error).__name__
"""


@pytest.fixture
def locked_dir():
    """A directory the host closed to every uid but root, standing in for /runs: the container's own /tmp and the
    rest of CELL_DENIED_DIRS stay as the image left them."""
    path = tempfile.mkdtemp(dir="/run")
    yield path
    os.rmdir(path)


def confined_options(locked_dir: str) -> dict:
    return {"drop_privileges": True, "denied_dirs": [locked_dir]}


@pytest.fixture
def sandbox(locked_dir):
    built = environment.build_cell_sandbox("local", None, confined_options(locked_dir))
    yield built
    built.close()


@pytest.fixture
def credentials(monkeypatch):
    for name in CREDENTIAL_ENV_VARS:
        monkeypatch.setenv(name, CANARY)


def cell(sandbox, code: str, timeout: float = 10.0):
    with sandbox.open_session() as session:
        return session.run(code, timeout=timeout)


def found(sandbox, code: str) -> dict:
    result = cell(sandbox, ATTEMPT + code)
    assert result.ok, result
    return ast.literal_eval(result.stdout.strip())


@pytest.fixture
def root_dir():
    """A root-owned directory every user may enter and list (0755), as /runs is before the job locks it."""
    path = tempfile.mkdtemp(dir="/run")
    os.chmod(path, 0o755)
    yield path
    lock_host_for_cells((path,))
    for name in os.listdir(path):
        os.remove(os.path.join(path, name))
    os.rmdir(path)


def test_a_cell_runs_as_its_own_unprivileged_uid_with_no_capabilities(sandbox):
    ids = found(
        sandbox,
        "import os\nstatus = dict(line.split(':', 1) for line in open('/proc/self/status'))\n"
        "print({'uid': os.getresuid(), 'gid': os.getresgid(), 'groups': os.getgroups(), "
        "'caps': status['CapEff'].strip(), 'nnp': status['NoNewPrivs'].strip(), 'root': attempt(lambda: os.setuid(0))})",
    )
    uid = ids["uid"][0]
    assert uid in CELL_IDS and ids["uid"] == (uid, uid, uid) and ids["gid"] == (uid, uid, uid)
    assert ids["groups"] == [] and int(ids["caps"], 16) == 0 and ids["nnp"] == "1"
    assert ids["root"] == "PermissionError"


def test_concurrent_sessions_get_distinct_uids_and_cannot_enter_each_other(sandbox):
    with sandbox.open_session() as first, sandbox.open_session() as second:
        assert first.workspace.owner != second.workspace.owner
        first.write_file("note.txt", CANARY)
        result = second.run(ATTEMPT + f"print(attempt(lambda: open({first.workdir + '/note.txt'!r}).read()))")
        assert result.stdout.strip() == "PermissionError"
    assert os.listdir(sandbox.claims) == []


def test_a_cell_sees_an_empty_environment(sandbox, credentials):
    result = cell(sandbox, "import os\nprint(dict(os.environ))")
    assert CANARY not in result.stdout
    assert set(ast.literal_eval(result.stdout.strip())) <= PROGRAM_ENV


def test_a_cell_cannot_read_root_processes_environments(sandbox, credentials):
    roots = [name for name in os.listdir("/proc") if name.isdigit() and os.stat(f"/proc/{name}").st_uid == 0]
    assert str(os.getpid()) in roots
    paths = [f"/proc/{pid}/environ" for pid in roots]
    reads = found(sandbox, f"print({{path: attempt(lambda: open(path, 'rb').read()) for path in {paths!r}}})")
    # A root process may exit between the listing and the read.
    assert set(reads.values()) <= {"PermissionError", "FileNotFoundError", "ProcessLookupError"}, reads
    assert reads[f"/proc/{os.getpid()}/environ"] == "PermissionError"


def test_a_cell_cannot_read_a_root_owned_private_file(sandbox, root_dir):
    gold = os.path.join(root_dir, "gold.jsonl")
    with open(gold, "w") as file:
        file.write(CANARY)
    os.chmod(gold, 0o600)
    assert found(sandbox, f"print({{'read': attempt(lambda: open({gold!r}).read())}})") == {"read": "PermissionError"}


def test_the_job_lockdown_closes_a_readable_input_directory(sandbox, root_dir):
    rows = os.path.join(root_dir, "rows.jsonl")
    with open(rows, "w") as file:
        file.write(CANARY)
    os.chmod(rows, 0o644)
    probe = f"print({{'list': attempt(lambda: __import__('os').listdir({root_dir!r})), 'read': attempt(lambda: open({rows!r}).read())}})"
    assert found(sandbox, probe) == {"list": "open", "read": "open"}
    lock_host_for_cells((root_dir,))
    assert found(sandbox, probe) == {"list": "PermissionError", "read": "PermissionError"}


def test_the_lockdown_takes_a_directory_an_untarred_archive_gave_another_uid(root_dir):
    os.chown(root_dir, 501, 501)
    os.chmod(root_dir, 0o700)
    assert find_open_dirs((root_dir,)) == [root_dir]
    lock_host_for_cells((root_dir,))
    assert find_open_dirs((root_dir,)) == []


def test_a_mount_behind_a_closed_parent_is_roots_through_its_links_and_no_cells(sandbox):
    """As modal_grpo lays out its volumes: the mount stays 0755 (a read-only volume ignores chmod), its parent and the
    directory of links are closed, root reads through a link and a cell reaches the file by neither path."""
    host = tempfile.mkdtemp(dir="/run")
    os.chmod(host, 0o755)
    mounts, exposed = os.path.join(host, "volumes"), os.path.join(host, "data")
    mount = os.path.join(mounts, "data")
    try:
        os.makedirs(os.path.join(mount, "slices"))
        for path in (mounts, mount, os.path.join(mount, "slices")):
            os.chmod(path, 0o755)
        gold = os.path.join(mount, "slices", "gold.jsonl")
        with open(gold, "w") as file:
            file.write(CANARY)
        os.chmod(gold, 0o644)
        expose_mount(mount, exposed)
        lock_host_for_cells((mounts, exposed))
        assert find_open_dirs((mounts, exposed)) == []
        linked = os.path.join(exposed, "slices", "gold.jsonl")
        with open(linked) as file:
            assert file.read() == CANARY
        reads = {path: f"attempt(lambda: open({path!r}).read())" for path in (gold, linked)}
        probe = "print({" + ", ".join(f"{path!r}: {read}" for path, read in reads.items()) + "})"
        assert found(sandbox, probe) == {gold: "PermissionError", linked: "PermissionError"}
    finally:
        shutil.rmtree(host)


def test_a_cell_cannot_write_outside_its_working_directory(sandbox, root_dir):
    shared = tempfile.mkdtemp(dir="/run")
    os.chmod(shared, 0o1777)
    targets = [f"{root_dir}/x", f"{sandbox.root}/x", "/x", "/etc/x"]
    try:
        writes = found(
            sandbox,
            f"r = {{path: attempt(lambda: open(path, 'w').write('x')) for path in {[*targets, f'{shared}/x']!r}}}\n"
            "r['here'] = attempt(lambda: open('here.txt', 'w').write('x'))\nprint(r)",
        )
        assert {writes[path] for path in targets} == {"PermissionError"} and writes["here"] == "open"
        # A world-writable directory takes the cell's writes until the job closes it, as it does /tmp and /dev/shm.
        assert writes[f"{shared}/x"] == "open"
        lock_host_for_cells((shared,))
        again = found(sandbox, f"print({{'shared': attempt(lambda: open({shared + '/y'!r}, 'w').write('x'))}})")
        assert again == {"shared": "PermissionError"}
    finally:
        for name in os.listdir(shared):
            os.remove(os.path.join(shared, name))
        os.rmdir(shared)


def test_a_cell_cannot_open_a_socket_or_touch_a_keyring(sandbox):
    reached = found(
        sandbox,
        "import ctypes, socket\nlibc = ctypes.CDLL(None, use_errno=True)\n"
        "print({'inet': attempt(socket.socket), 'inet6': attempt(lambda: socket.socket(socket.AF_INET6)), "
        "'unix': attempt(lambda: socket.socket(socket.AF_UNIX)), 'keyctl': (libc.syscall(250, 0, -3, 0), ctypes.get_errno())})",
    )
    assert {reached[key] for key in ("inet", "inet6", "unix")} == {"PermissionError"}
    if os.uname().machine == "x86_64":
        assert reached["keyctl"] == (-1, 1)  # EPERM from the filter, not ENOSYS or a key


def test_a_cell_that_leaves_its_process_group_does_not_outlive_its_run(sandbox):
    detach = "import os, time\nif os.fork() == 0:\n    os.setsid()\n    time.sleep(60)\n    os._exit(0)\nprint('left')"
    with sandbox.open_session() as session:
        assert session.run(detach).stdout.strip() == "left"
        assert live_pids(session.workspace.owner.uid) == []


def test_a_sandbox_refuses_a_host_that_left_a_denied_directory_open(root_dir):
    with pytest.raises(RuntimeError, match=root_dir):
        environment.build_cell_sandbox("local", None, confined_options(root_dir))


def test_a_sandbox_refuses_a_host_where_a_cell_can_read_a_credential_file(locked_dir, root_dir, monkeypatch):
    netrc = os.path.join(root_dir, ".netrc")
    with open(netrc, "w") as file:
        file.write(f"machine api.wandb.ai password {CANARY}")
    os.chmod(netrc, 0o644)
    monkeypatch.setenv("HOME", root_dir)
    with pytest.raises(RuntimeError, match=r"\.netrc"):
        environment.build_cell_sandbox("local", None, confined_options(locked_dir))


def test_a_cell_past_its_time_limit_is_killed(sandbox):
    assert cell(sandbox, "while True:\n    pass", timeout=1.0).timed_out


def test_a_cell_past_its_memory_limit_fails(sandbox):
    result = cell(sandbox, "blob = bytearray(1 << 30)\nprint(len(blob))")
    assert not result.ok and "MemoryError" in result.stderr


def test_a_cell_past_its_file_size_limit_fails(sandbox):
    result = cell(sandbox, "open('big', 'wb').write(b'x' * (65 << 20))")
    assert not result.ok and "File too large" in result.stderr


def test_a_cell_cannot_fork_past_its_process_limit(sandbox):
    forks = found(
        sandbox,
        "import os, time\nchildren = 0\nwhile children < 64:\n    try:\n        pid = os.fork()\n"
        "    except OSError:\n        break\n    if pid == 0:\n        time.sleep(5)\n        os._exit(0)\n"
        "    children += 1\nprint({'children': children})",
    )
    assert forks["children"] < CELL_PROCESS_LIMIT


def test_the_environment_runs_confined_cells_with_credentials_present(credentials, locked_dir):
    kwargs = {"sandbox_backend": "local", "sandbox_options": confined_options(locked_dir)}
    config = EnvironmentConfig(environment_type="brain_localiser", environment_kwargs=kwargs)
    env = build_environment("brain_localiser", config.to_env_config())
    try:
        assert isinstance(env.sandbox, ConfinedCellSandbox)
        step = found_lesion_after(env, "print(crop_stats(140, 190, 190, 240))\nprint(img[200:230, 150:180].mean())")
        assert step.trajectory.info["inspections"] == [
            [0, "crop_stats", 140, 190, 190, 240],
            [0, "slice", 150, 200, 180, 230],
        ]
        assert step.trajectory.total_reward == pytest.approx(1.0)
    finally:
        env.close()


def test_plain_local_cells_are_still_refused_with_credentials_present(credentials):
    kwargs = {"sandbox_backend": "local", "allow_unisolated_sandbox": True}
    config = EnvironmentConfig(environment_type="brain_localiser", environment_kwargs=kwargs)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        build_environment("brain_localiser", config.to_env_config())
