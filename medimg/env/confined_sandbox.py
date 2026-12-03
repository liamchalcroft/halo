"""The ``local`` backend with ``drop_privileges``: each session's cells run as a uid and gid of their own, never root,
with no groups, no_new_privs and, as HF Jobs grants no namespace, a seccomp filter for network isolation that refuses
every socket (:mod:`medimg.env.cell_launcher`), the local backend's empty environment and POSIX limits, in a private
working directory. A cell reads only what the host leaves readable to every user, which the job locks down
(:func:`medimg.hf_jobs.lock_host_for_cells`); credentials live only in root's process environments."""

import contextlib
import dataclasses
import os
import platform
import secrets
import sys
import tempfile
from pathlib import Path

from halo.environments.sandbox.limits import Limits
from halo.environments.sandbox.local import PYTHON_INTERPRETER, LocalSession, LocalSubprocessSandbox
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.sandbox.workspace import Owner, Workspace
from medimg.env import cell_launcher

LAUNCHER = str(Path(cell_launcher.__file__).resolve())
# The ids a session may take: inside the 65,536 an HF Jobs container's user namespace maps, clear of the image's users.
CELL_IDS = range(20_000, 60_000)
# One cell is one single-threaded Python process.
CELL_PROCESS_LIMIT = 16
# Under a root-only directory, so no cell can plant or replace it.
CELLS_ROOT = "/run/halo_cells"


class ConfinedCellSession(LocalSession):
    """A local session that gives its uid back when it closes."""

    def close(self) -> None:
        super().close()
        self._executor.release(self.workspace.owner)


class ConfinedCellSandbox(LocalSubprocessSandbox):
    """Needs root on Linux (x86_64 or aarch64). A session claims a free uid by creating its entry in a root-only
    directory, so concurrent sessions of any process on the host never share one: no cell can signal, trace or share
    the process limit of another."""

    def __init__(self, **limits):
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

    def open_session(self) -> ConfinedCellSession:
        return ConfinedCellSession(self._new_workspace(), self)

    def release(self, owner: Owner) -> None:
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

    @staticmethod
    def _limit_wrap(argv: list[str], limits: Limits) -> list[str]:
        return LocalSubprocessSandbox._limit_wrap(argv, dataclasses.replace(limits, processes=CELL_PROCESS_LIMIT))
