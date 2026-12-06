"""The credentials a process that runs model-written code without confinement must not hold: their environment
variable names and on-disk caches, the restart that sheds them and the check that none is left in reach. Standard
library only: launchers import it without a Halo environment."""

import logging
import os
import pathlib
import re
import sys
from collections.abc import Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

CREDENTIAL_ENV_VARS = (
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "NEBIUS_API_KEY",
    "BASETEN_API_KEY",
    "WHITECIRCLE_API_KEY",
    "WANDB_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)
# Any other variable with one of these words in its name is treated as one (TOKENIZERS_PARALLELISM is not).
_CREDENTIAL_NAME = re.compile(r"(^|_)(TOKEN|SECRET|API_KEY|ACCESS_KEY|PASSWORD)(_|$)")
# A container platform's service-account token, readable by any user where it is mounted.
SERVICE_ACCOUNT_TOKEN = pathlib.Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
# The file medimg.eval.reproduce hands a vLLM server's API key to eval_run in, under the run's output root.
API_KEY_FILE = ".vllm-api-key"


def is_credential(name: str) -> bool:
    return name in CREDENTIAL_ENV_VARS or bool(_CREDENTIAL_NAME.search(name.upper()))


def token_files(environ: Mapping[str, str]) -> list[pathlib.Path]:
    """The on-disk credential caches this process's user may hold: Hugging Face token files (under ``HF_HOME`` and the
    defaults), Modal's profile file and ``~/.netrc``."""
    home = pathlib.Path(environ.get("HOME") or pathlib.Path.home())
    hf_homes = {pathlib.Path(environ["HF_HOME"])} if environ.get("HF_HOME") else set()
    hf_homes |= {home / ".cache/huggingface", home / ".huggingface"}
    paths = [hf / name for hf in sorted(hf_homes) for name in ("token", "stored_tokens")]
    if environ.get("HF_TOKEN_PATH"):
        paths.append(pathlib.Path(environ["HF_TOKEN_PATH"]))
    return [*paths, home / ".modal.toml", home / ".netrc"]


def held(environ: Mapping[str, str]) -> list[str]:
    """The names of the credentials ``environ`` holds (non-empty values only)."""
    return sorted(name for name, value in environ.items() if value and is_credential(name))


def without_credentials(environ: Mapping[str, str]) -> dict[str, str]:
    return {name: value for name, value in environ.items() if not is_credential(name)}


def reexec_without_credentials(module: str) -> None:
    """Delete the credential caches and, if this process's environment holds a credential, replace the process with
    ``python -m module`` and the same arguments under an environment without them. Deleting a variable in-process
    would not do: /proc/<pid>/environ keeps the environment the process started with, and a cell can read it."""
    for path in token_files(os.environ):
        if os.path.isfile(path):
            path.unlink()
            logger.warning("removed the credential cache %s", path)
    if held(os.environ):
        logger.warning("restarting without %s in the environment", ", ".join(held(os.environ)))
        os.execve(sys.executable, [sys.executable, "-m", module, *sys.argv[1:]], without_credentials(os.environ))


def _process_scan() -> dict[str, Any]:
    readable, unreadable, leaks = 0, 0, []
    for proc in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            raw = (proc / "environ").read_bytes()
        except OSError:
            unreadable += 1
            continue
        readable += 1
        names = held(dict(entry.split("=", 1) for entry in raw.decode(errors="replace").split("\0") if "=" in entry))
        if names:
            try:
                command = (proc / "comm").read_text().strip()
            except OSError:
                command = "?"
            leaks.append({"pid": int(proc.name), "command": command, "credentials": names})
    return {"readable": readable, "unreadable": unreadable, "leaks": leaks}


def require_credential_free(cells_share_this_user: bool, key_files: Iterable[pathlib.Path] = ()) -> dict[str, Any]:
    """Evidence (names only, never values) that this process holds no credential in its environment, that none of
    ``key_files`` (API-key handoff files, deleted once read) is left on disk and, where its tool cells run as its own
    user (``cells_share_this_user``), that none is in a process environment or a credential cache that user can read; a
    sandbox that runs cells as another user is probed from a cell instead. Raises ``RuntimeError`` listing what is in
    reach otherwise."""
    evidence: dict[str, Any] = {
        "uid": os.getuid(),
        "environment_names": sorted(os.environ),
        "credentials_in_environment": held(os.environ),
        "key_files_left": sorted(str(p) for p in key_files if os.path.lexists(p)),
    }
    reach = [f"this process's environment holds {name}" for name in evidence["credentials_in_environment"]]
    reach += [f"the API-key file {path} was not deleted" for path in evidence["key_files_left"]]
    if cells_share_this_user:
        caches = [*token_files(os.environ), *token_files({"HOME": "/root"}), SERVICE_ACCOUNT_TOKEN]
        # os.path.isfile, unlike Path.is_file, answers False for a path behind a directory this user cannot enter.
        evidence["readable_credential_caches"] = sorted(
            {str(p) for p in caches if os.path.isfile(p) and os.access(p, os.R_OK)}
        )
        evidence["process_environments"] = _process_scan()
        reach += [f"{path} is readable" for path in evidence["readable_credential_caches"]]
        reach += [
            f"pid {leak['pid']} ({leak['command']}) holds {', '.join(leak['credentials'])}"
            for leak in evidence["process_environments"]["leaks"]
        ]
    if reach:
        raise RuntimeError(f"a credential is in reach of the tool cells: {'; '.join(reach)}. Run without it.")
    return evidence
