"""What a confined tool cell (another uid) must neither read nor write on its host, and the root-side step that closes
it. Standard library only: the HF job's launcher runs it before the trainer starts."""

import logging
import os

logger = logging.getLogger(__name__)

# Where a Modal job mounts its volumes (medimg.rl.modal_grpo): a read-only volume's mount point keeps the volume's mode
# whatever chmod says, and a chmod on a writable one may persist on the volume, so a job closes this parent instead and
# reaches each volume through expose_mount.
MOUNTS_ROOT = "/volumes"
# The inputs (gold boxes included), the caches, the checkout, root's home, and the image's world-writable directories.
CELL_DENIED_DIRS = (
    MOUNTS_ROOT,
    "/runs",
    "/data",
    "/cache",
    "/workspace",
    "/root",
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/dev/mqueue",
    "/run/lock",
    "/run/screen",
)


def lock_host_for_cells(paths: tuple[str, ...] = CELL_DENIED_DIRS) -> None:
    """Make each directory of ``paths`` root's alone (owned by root, 0700), creating it if missing so what the job
    writes there later is covered too; a checkout untarred as root keeps the archive's owner. Root's processes are
    unaffected."""
    for path in paths:
        os.makedirs(path, exist_ok=True)
        os.chown(path, 0, 0)
        os.chmod(path, 0o700)
    logger.info("closed %s to every uid but root", ", ".join(paths))


def expose_mount(mount: str, path: str) -> None:
    """Make ``path`` a new directory holding a symlink to each entry of ``mount``, so root reads and writes
    ``path/<entry>`` on the mount; :func:`lock_host_for_cells` then closes ``path``, and a mount under
    :data:`MOUNTS_ROOT` is closed with it. An entry added to the mount later gets no link."""
    os.makedirs(path)
    for name in os.listdir(mount):
        os.symlink(os.path.join(mount, name), os.path.join(path, name))


def find_open_dirs(paths: tuple[str, ...]) -> list[str]:
    """The existing directories of ``paths`` that another uid may enter, list or write: not root's, or with any group
    or other permission bit."""
    found = []
    for path in paths:
        try:
            info = os.stat(path)
        except FileNotFoundError:
            continue
        if info.st_uid != 0 or info.st_mode & 0o077:
            found.append(path)
    return found
