"""What a confined tool cell (another uid) must neither read nor write on its host, and the root-side step that closes
it. Standard library only: the HF job's launcher runs it before the trainer starts."""

import logging
import os

logger = logging.getLogger(__name__)

# The inputs (gold boxes included), the caches, the checkout, root's home, and the image's world-writable directories.
CELL_DENIED_DIRS = (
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
