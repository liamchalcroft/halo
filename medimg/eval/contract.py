"""The localiser eval's frozen contract (contract.toml): its terms, the run settings and pinned files that differ from
them, and the record of both that every metrics JSON carries. Standard library only."""

import hashlib
import pathlib
import tomllib
from typing import Any

PATH = pathlib.Path(__file__).with_name("contract.toml")
REPO = pathlib.Path(__file__).resolve().parents[2]
MODES = ("tools", "no_tools")


def load() -> dict[str, Any]:
    return tomllib.loads(PATH.read_text())


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ids(relative: str) -> list[str]:
    """One id per line of a committed split file."""
    return [line.strip() for line in (REPO / relative).read_text().splitlines() if line.strip()]


def deviations(terms: dict[str, Any], settings: dict[str, Any]) -> list[str]:
    """How ``settings`` (``mode``, ``sandbox``, ``seeds``, ``temperature``, ``top_p``, ``top_k``, ``max_turns``,
    ``limit``) and the pinned files differ from ``terms``; empty for a run under the contract."""
    sampling = terms["sampling"]
    expected = {
        "seeds": list(sampling["seeds"]),
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "top_k": sampling["top_k"],
        "max_turns": terms["modes"][settings["mode"]]["max_turns"],
        "limit": 0,
    }
    found = [
        f"{name}: {settings[name]!r}, contract {value!r}"
        for name, value in expected.items()
        if settings[name] != value
    ]
    sandboxes = terms["modes"][settings["mode"]].get("sandboxes")
    if sandboxes is not None and settings["sandbox"] not in sandboxes:
        found.append(f"sandbox: {settings['sandbox']!r}, contract one of {sandboxes}")
    for relative, pinned in terms["pins"].items():
        actual = sha256(REPO / relative)
        if actual != pinned:
            found.append(f"{relative}: sha256 {actual[:12]}, contract {pinned[:12]}")
    return found


def require_frozen(terms: dict[str, Any], found: list[str], exploratory: bool) -> None:
    """Raises ``SystemExit`` when a run differs from the contract and is not marked exploratory."""
    if found and not exploratory:
        raise SystemExit(
            f"this run differs from {PATH.name} ({terms['version']}): " + "; ".join(found) + ". Run it under the "
            "contract, or pass --exploratory to label its outputs exploratory."
        )


def record(terms: dict[str, Any], found: list[str], exploratory: bool) -> dict[str, Any]:
    """The block every metrics JSON carries: the terms, the contract file's sha256 and how the run stood to them."""
    return {
        "label": "exploratory" if exploratory else "frozen",
        "version": terms["version"],
        "sha256": sha256(PATH),
        "deviations": found,
        "terms": terms,
    }
