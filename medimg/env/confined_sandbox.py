"""The ``local`` backend with ``drop_privileges``: each session's cells run as a uid and gid of their own, never root,
with no groups, no_new_privs and, as HF Jobs grants no namespace, a seccomp filter for network isolation that refuses
every socket (:mod:`medimg.env.cell_launcher`), the local backend's empty environment and POSIX limits, in a private
working directory; no process of a cell outlives its run. The sandbox starts only on a host whose job closed what a
cell must not reach (:mod:`medimg.env.host_lockdown`), and checks that with a cell of its own."""

import contextlib
import dataclasses
import json
import os
import platform
import secrets
import signal
import sys
import tempfile
import time
from pathlib import Path

from halo.environments.sandbox.languages import LanguageSpec
from halo.environments.sandbox.limits import Limits
from halo.environments.sandbox.local import PYTHON_INTERPRETER, LocalSession, LocalSubprocessSandbox
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from halo.environments.sandbox.workspace import Owner, Workspace
from medimg.env import cell_launcher
from medimg.env.host_lockdown import CELL_DENIED_DIRS, find_open_dirs

LAUNCHER = str(Path(cell_launcher.__file__).resolve())
# The ids a session may take: inside the 65,536 an HF Jobs container's user namespace maps, clear of the image's users.
CELL_IDS = range(20_000, 60_000)
# One cell is one single-threaded Python process.
CELL_PROCESS_LIMIT = 16
# Under a root-only directory, so no cell can plant or replace it.
CELLS_ROOT = "/run/halo_cells"
# Reads its targets (a JSON list) from stdin and prints those it could open, and "socket" if it could open one.
REACH_PROBE = """
import json, os, socket, sys
reached = []
for path in json.load(sys.stdin):
    try:
        os.listdir(path) if os.path.isdir(path) else open(path, "rb").read(1)
        reached.append(path)
    except OSError:
        pass
try:
    socket.socket()
    reached.append("socket")
except OSError:
    pass
print(json.dumps(reached))
"""


def credential_files() -> list[str]:
    """Where this process's tools would keep a credential on disk: Modal, netrc, git, AWS, wandb and Hugging Face."""
    home = os.path.expanduser("~")
    hf_home = os.environ.get("HF_HOME", f"{home}/.cache/huggingface")
    names = (".modal.toml", ".netrc", ".git-credentials", ".aws/credentials", ".config/wandb/settings")
    return [*(f"{home}/{name}" for name in names), f"{hf_home}/token", f"{hf_home}/stored_tokens"]


def _is_live_process_of(pid: int, uid: int) -> bool:
    """Whether process ``pid`` has real uid ``uid`` and has not exited."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return False
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    return int(fields["Uid"].split()[0]) == uid and not fields["State"].strip().startswith(("Z", "X"))


def live_pids(uid: int) -> list[int]:
    """The processes whose real uid is ``uid`` and that have not exited yet."""
    return [int(name) for name in os.listdir("/proc") if name.isdigit() and _is_live_process_of(int(name), uid)]


def kill_processes_of(uid: int) -> None:
    """SIGKILL every live process of ``uid`` until none is left, however it left its run's process group. Each pid is
    held by a pidfd and checked again before the signal, so a pid reused by another process is never hit."""
    while pids := live_pids(uid):
        for pid in pids:
            try:
                pidfd = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            try:
                if _is_live_process_of(pid, uid):
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            finally:
                os.close(pidfd)
        time.sleep(0.01)


class ConfinedCellSession(LocalSession):
    """A local session that gives its uid back when it closes, once no process of it is left."""

    def close(self) -> None:
        super().close()
        self._executor.release(self.workspace.owner)


class ConfinedCellSandbox(LocalSubprocessSandbox):
    """Needs root on Linux (x86_64 or aarch64). A session claims a free uid by creating its entry in a root-only
    directory, so concurrent sessions of any process on the host never share one: no cell can signal, trace or share
    the process limit of another. ``denied_dirs`` are what the host must have closed to every uid but root."""

    def __init__(self, denied_dirs: tuple[str, ...] = CELL_DENIED_DIRS, **limits):
        if sys.platform != "linux" or os.geteuid() != 0 or platform.machine() not in cell_launcher.ARCHES:
            raise RuntimeError(
                "sandbox_options.drop_privileges runs each cell as an unprivileged uid of its own, which needs this "
                f"process to be root on x86_64 or aarch64 Linux (it is uid {os.geteuid()} on {sys.platform} "
                f"{platform.machine()}). Use sandbox_backend: modal elsewhere."
            )
        super().__init__(**limits)
        self.root = CELLS_ROOT
        self.claims = os.path.join(self.root, "claims")
        os.makedirs(self.claims, exist_ok=True)
        # A cell may traverse the root to its working directory but list neither it nor the claims.
        os.chmod(self.root, 0o711)
        os.chmod(self.claims, 0o700)
        self.verify_confinement(tuple(denied_dirs))

    def verify_confinement(self, denied_dirs: tuple[str, ...]) -> None:
        """Raises unless each existing directory of ``denied_dirs`` is root's alone and a cell opens none of them, no
        root process's environment, none of :func:`credential_files` and no socket."""
        open_dirs = find_open_dirs(denied_dirs)
        if open_dirs:
            raise RuntimeError(
                f"confined cells could reach {', '.join(open_dirs)}: close them to every uid but root first "
                "(medimg.env.host_lockdown.lock_host_for_cells, which HF GRPO jobs run after fetching their inputs)."
            )
        targets = ["/proc/1/environ", f"/proc/{os.getpid()}/environ", *credential_files(), *denied_dirs]
        with self.open_session() as session:
            result = session.run(REACH_PROBE, stdin=json.dumps(targets), timeout=30)
        reached = json.loads(result.stdout) if result.ok else None
        if reached != []:
            raise RuntimeError(
                f"a confined cell reached {reached if result.ok else result}: the host is not locked down"
            )

    def open_session(self) -> ConfinedCellSession:
        return ConfinedCellSession(self._new_workspace(), self)

    def release(self, owner: Owner) -> None:
        kill_processes_of(owner.uid)
        with contextlib.suppress(FileNotFoundError):
            os.rmdir(os.path.join(self.claims, str(owner.uid)))

    def _claim(self) -> Owner:
        for _ in range(64):
            uid = CELL_IDS[secrets.randbelow(len(CELL_IDS))]
            try:
                os.mkdir(os.path.join(self.claims, str(uid)), 0o700)
            except FileExistsError:
                continue
            return Owner(uid, uid)
        raise SandboxInfraError(f"no free cell uid in {CELL_IDS} after 64 tries: sessions are leaking their claims")

    def _new_workspace(self) -> Workspace:
        owner = self._claim()
        workspace = Workspace(tempfile.mkdtemp(dir=self.root), owner)
        workspace.hand_over()
        return workspace

    def _wrap_command(self, argv: list[str], workdir: str) -> list[str]:
        # Its owner is the session's claim: under the root-only root, no cell can replace the directory.
        info = os.lstat(workdir)
        return [PYTHON_INTERPRETER, "-I", "-S", LAUNCHER, str(info.st_uid), str(info.st_gid), *argv]

    def _run_program(self, workdir: str, spec: LanguageSpec, *, stdin: str, timeout: float) -> SandboxResult:
        """The local run, then every process of the cell's uid killed: one that left the run's process group
        (``setsid``) would otherwise outlive it."""
        try:
            return super()._run_program(workdir, spec, stdin=stdin, timeout=timeout)
        finally:
            kill_processes_of(os.lstat(workdir).st_uid)

    @staticmethod
    def _limit_wrap(argv: list[str], limits: Limits) -> list[str]:
        return LocalSubprocessSandbox._limit_wrap(argv, dataclasses.replace(limits, processes=CELL_PROCESS_LIMIT))
