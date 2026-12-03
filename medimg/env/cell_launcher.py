"""Starts one brain-localiser cell confined: run as root with ``uid gid argv...``, it drops to that uid and gid with no
supplementary groups, sets no_new_privs, installs a seccomp filter that refuses every socket (and io_uring, which can
open one), the kernel keyrings (a session keyring survives the uid change) and any foreign syscall ABI, then execs
``argv``. Standard library only: :class:`ConfinedCellSandbox` runs it with ``python -I -S``, so nothing in the cell's
working directory or environment is imported."""

import ctypes
import errno
import os
import platform
import struct
import sys

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000
# Per machine: its AUDIT_ARCH and the numbers of socket, io_uring_setup, add_key, request_key and keyctl.
ARCHES = {
    "x86_64": (0xC000003E, (41, 425, 248, 249, 250)),
    "aarch64": (0xC00000B7, (198, 425, 217, 218, 219)),
}
# x32 syscalls reach the x86_64 table with this bit set, past a filter keyed on the plain numbers.
X32_SYSCALL_BIT = 0x40000000


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def socket_filter(machine: str) -> bytes:
    """Classic BPF over ``struct seccomp_data``: kill a foreign ABI, refuse the :data:`ARCHES` syscalls and every x32
    number with EPERM, allow the rest."""
    arch, refused = ARCHES[machine]
    deny = 6 + len(refused)  # the index of the EPERM return
    program = [
        (0x20, 0, 0, 4),  # A = seccomp_data.arch
        (0x15, 1, 0, arch),
        (0x06, 0, 0, SECCOMP_RET_KILL_PROCESS),
        (0x20, 0, 0, 0),  # A = seccomp_data.nr
        (0x35, deny - 5, 0, X32_SYSCALL_BIT),
        *((0x15, deny - 6 - i, 0, nr) for i, nr in enumerate(refused)),
        (0x06, 0, 0, SECCOMP_RET_ALLOW),
        (0x06, 0, 0, SECCOMP_RET_ERRNO | errno.EPERM),
    ]
    return b"".join(struct.pack("HBBI", *instruction) for instruction in program)


def _prctl(libc: ctypes.CDLL, *args) -> None:
    if libc.prctl(*args) != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"prctl{args[:2]}: {os.strerror(code)}")


def confine(uid: int, gid: int) -> None:
    """Make this process ``uid``/``gid`` for good, unable to gain privileges or open a socket."""
    if uid == 0 or gid == 0:
        raise ValueError("a cell never runs as root")
    os.setgroups([])
    os.setresgid(gid, gid, gid)
    os.setresuid(uid, uid, uid)
    try:
        os.setuid(0)
    except PermissionError:
        pass
    else:
        raise RuntimeError("the cell regained root after dropping it")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    _prctl(libc, PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    program = socket_filter(platform.machine())
    buffer = ctypes.create_string_buffer(program, len(program))
    fprog = _SockFprog(len(program) // 8, ctypes.cast(buffer, ctypes.c_void_p))
    _prctl(libc, PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(fprog), 0, 0)


def main() -> None:
    uid, gid, *argv = sys.argv[1:]
    confine(int(uid), int(gid))
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
