"""The tool-regret probe's read-out: from the probe set (medimg.data.build_forged probe) and the eval records of one
model on it with tools and without, each cell's solve rates S_t and S_d (Beta(1, 1) posterior means), tool regret
rho = S_t - S_d, utility U, gate acceptance, and the certificate rate per gold box and per render (logged, not
fitted); the fitted proposal q over the cells; and the shams' solve rates.

    python -m medimg.eval.forger_probe --probe-set <dir> --tools <tools predictions.jsonl> \
        --direct <no_tools predictions.jsonl> --out <q.json>
"""

import argparse
import collections
import json
import logging
import pathlib
from typing import Any

import numpy as np

from medimg.data.build_forged import PROBE_CELLS
from medimg.env import rewards
from medimg.env.forger_environment import CELLS
from medimg.env.forger_proposal import (
    CellCounts,
    fit_proposal,
    is_eligible,
    kind_shares,
    normalised_entropy,
    tool_regret_utility,
)
from medimg.eval import eval_set

logger = logging.getLogger(__name__)


def is_solved(record: dict[str, Any]) -> bool:
    """The episode's ``solve_rate``: its answer parsed and matched every gold box at DETECTION_IOU with no other box."""
    if not record["parsed"]:
        return False
    predictions = np.array([p["box"] for p in record["predictions"]], float).reshape(-1, 4)
    gold = rewards.xywh_to_xyxy(record["gold"])
    return len(rewards.match_boxes(predictions, gold, rewards.DETECTION_IOU)) == len(gold) == len(predictions)


def _solves(records: list[dict[str, Any]], cell_of_image: dict[str, str | None]) -> dict[str | None, list[int]]:
    """[solved, episodes] per cell (None: shams) over ``records``; raises on a record of an image not in the set."""
    tally: dict[str | None, list[int]] = collections.defaultdict(lambda: [0, 0])
    for record in records:
        if record["image"] not in cell_of_image:
            raise SystemExit(f"{record['image']} is not in the probe set: these records come from another eval set")
        counts = tally[cell_of_image[record["image"]]]
        counts[0] += is_solved(record)
        counts[1] += 1
    return tally


def read_out(
    rows: list[dict[str, Any]],
    draws: dict[str, dict[str, Any]],
    tools_records: list[dict[str, Any]],
    direct_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Per-cell statistics, the fitted q, its normalised entropy and per-kind shares, and the shams' solve rates."""
    cell_of_image = {row["image"]: row[eval_set.FORGERY_FIELD]["cell"] for row in rows}
    boxes: dict[str, list[bool]] = collections.defaultdict(list)
    for row in rows:
        if row[eval_set.FORGERY_FIELD]["cell"] is not None:
            boxes[row[eval_set.FORGERY_FIELD]["cell"]] += row[eval_set.FORGERY_FIELD]["certified"]
    tools, direct = _solves(tools_records, cell_of_image), _solves(direct_records, cell_of_image)
    counts = {
        cell: CellCounts(
            *tools[cell],
            *direct[cell],
            acceptance=draws[cell]["accepted"] / max(draws[cell]["draws"], 1),
            certified=float(np.mean(boxes[cell])) if boxes[cell] else 0.0,
        )
        for cell in CELLS
        if cell in draws and tools[cell][1] and direct[cell][1]
    }
    q = fit_proposal(counts)
    cells = {
        cell: {
            "S_t": c.tools_rate,
            "S_d": c.direct_rate,
            "rho": c.tools_rate - c.direct_rate,
            "U": tool_regret_utility(c.tools_rate, c.direct_rate),
            "tools": [c.tools_solved, c.tools_episodes],
            "direct": [c.direct_solved, c.direct_episodes],
            "acceptance": c.acceptance,
            "certified_per_box": c.certified,
            "certified_per_render": draws[cell]["certified"] / max(draws[cell]["accepted"], 1),
            "eligible": is_eligible(c),
            "q": q[cell],
        }
        for cell, c in counts.items()
    }
    return {
        "q": q,
        "cells": cells,
        "unplayed": [cell for cell in CELLS if cell not in counts],
        "normalised_entropy": normalised_entropy(q),
        "kind_shares": kind_shares(q),
        "shams": {"tools": tools[None], "direct": direct[None]},
    }


def _records(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--probe-set", type=pathlib.Path, required=True)
    parser.add_argument("--tools", type=pathlib.Path, required=True, help="the tools run's predictions JSONL")
    parser.add_argument("--direct", type=pathlib.Path, required=True, help="the no_tools run's predictions JSONL")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    _, rows = eval_set.load(args.probe_set)
    draws = json.loads((args.probe_set / PROBE_CELLS).read_text())
    result = read_out(rows, draws, _records(args.tools), _records(args.direct))
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    logger.info("%s", json.dumps({k: result[k] for k in ("normalised_entropy", "kind_shares", "shams")}, indent=1))


if __name__ == "__main__":
    main()
