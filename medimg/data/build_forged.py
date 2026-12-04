"""Forged IXI-train slices on disk, as PNGs and JSONL rows that carry each render's provenance: the tool-regret probe
set (eval-set format: every proposal cell at a fixed count, plus shams) and the paired forged and static training pools
(one JSONL per arm, synthetic rows at the same positions among the same real rows, synthetic row i on the same slice
with the same render seed in both arms). Only IXI train slices are read; a dev, test, NOVA or Eurorad source raises.

    python -m medimg.data.build_forged probe --slices <slice set> --out <dir>
    python -m medimg.data.build_forged pools --slices <slice set> --real <train.jsonl> --q <q.json> \
        --image-root /data/forger/<name> --out <dir>
"""

import argparse
import collections
import hashlib
import json
import logging
import pathlib
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from medimg.env import synth_lib
from medimg.env.forger_environment import (
    CELLS,
    SHAM,
    LesionProgram,
    Render,
    certify_visibility,
    render_program,
)
from medimg.env.forger_proposal import sample_cell, sample_program
from medimg.env.forger_slices import FORGER_DATASET, FORGER_SPLIT, ForgerSlice, read_forger_slice
from medimg.eval import contract, eval_set

logger = logging.getLogger(__name__)

IXI_LISTINGS = ("ixi_stripped.jsonl", "ixi_unstripped.jsonl")
HELD_OUT_SOURCE = re.compile(r"(?<![a-z])(nova|eurorad)(?![a-z])")
# The probe's per-cell draw counts, written beside the eval set's rows.
PROBE_CELLS = "forger_cells.json"
PROBE_PER_CELL = 8
# Shams as a share of synthetic rows: lesion prevalence among processed IXI slices then matches brain_v3b's.
SHAM_SHARE = 0.25
# A probe slot tries PROBE_ATTEMPTS programs on one slice before moving on, over at most PROBE_SLICES_PER_SLOT slices
# per slot of its cell.
PROBE_ATTEMPTS = 12
PROBE_SLICES_PER_SLOT = 3
# A pool row tries POOL_ATTEMPTS programs of a cell before redrawing the cell, at most POOL_CELL_DRAWS times.
POOL_ATTEMPTS = 20
POOL_CELL_DRAWS = 4
# Each IXI slice backs at most this many synthetic rows of a pool.
ROWS_PER_SLICE = 2
ARMS = {"forged": 1, "static": 2}
POOLS = "pools.json"


@dataclass(frozen=True)
class Attempts:
    """Programs tried on one slice: the accepted ``program`` and its ``render`` (both None when every try failed),
    how many were ``tried`` and their failure codes."""

    program: LesionProgram | None
    render: Render | None
    tried: int
    failures: collections.Counter


def reject_held_out(row: dict[str, Any], root: pathlib.Path) -> None:
    """Raises ValueError when ``row`` (an IXI listing row about to be forged) is not an IXI train slice, belongs to a
    brain_v3b dev or test patient, or is read from a NOVA or Eurorad path."""
    path = str(root / "slices" / row["image"]).lower()
    if HELD_OUT_SOURCE.search(path):
        raise ValueError(f"{path} reads NOVA or Eurorad data, which never reach the Forger")
    if (row["dataset"], row["split"]) != (FORGER_DATASET, FORGER_SPLIT):
        raise ValueError(f"{row['image']} is {row['dataset']}/{row['split']}: the Forger forges only IXI train slices")
    splits = contract.load()["splits"]
    held = set(contract.read_ids(splits["dev_patients"])) | set(contract.read_ids(splits["test_patients"]))
    if row["patient_id"] in held:
        raise ValueError(f"{row['image']} is of brain_v3b dev or test patient {row['patient_id']}")


def read_train_rows(root: pathlib.Path) -> list[dict[str, Any]]:
    """The IXI listings' train rows under ``root``, in image order, each passed through :func:`reject_held_out`."""
    rows = [json.loads(line) for name in IXI_LISTINGS for line in (root / name).read_text().splitlines() if line]
    rows = sorted((row for row in rows if row["split"] == FORGER_SPLIT), key=lambda row: row["image"])
    for row in rows:
        reject_held_out(row, root)
    return rows


class _Slices:
    """IXI train slices with their synth_lib anatomy, the last one read kept (callers visit each slice in a run)."""

    def __init__(self, root: pathlib.Path, rows: list[dict[str, Any]]) -> None:
        self.root, self.rows, self._last = root, rows, None

    def get(self, index: int) -> tuple[dict[str, Any], ForgerSlice, synth_lib.Anatomy]:
        if self._last is None or self._last[0] != index:
            row = self.rows[index]
            forger_slice = read_forger_slice(row, self.root)
            anatomy = synth_lib.build_anatomy(forger_slice.image, forger_slice.brain_mask, forger_slice.sequence)
            self._last = (index, (row, forger_slice, anatomy))
        return self._last[1]


def forge(
    forger_slice: ForgerSlice,
    anatomy: synth_lib.Anatomy,
    cell: str,
    rng: np.random.Generator,
    seed: int,
    attempts: int,
) -> Attempts:
    """Up to ``attempts`` programs of ``cell`` drawn from ``rng``, stopping at the first whose render passes the
    gate; every render seeded by (slice, program, ``seed``)."""
    failures: collections.Counter = collections.Counter()
    for tried in range(1, attempts + 1):
        program = sample_program(cell, forger_slice.sequence, rng)
        result = render_program(program, forger_slice.image, anatomy, forger_slice.name, seed)
        if isinstance(result, Render):
            return Attempts(program, result, tried, failures)
        failures[result.code] += 1
    return Attempts(None, None, attempts, failures)


def _provenance(
    source: str, cell: str | None, program: LesionProgram, render: Render, slice_id: str, seed: int
) -> dict[str, Any]:
    checks = render.verdict.lesions if render.verdict else ()
    return {
        "source": source,
        "cell": cell,
        "program": program.to_json(),
        "slice_id": slice_id,
        "render_seed": seed,
        "cnr": [round(check.cnr, 3) for check in checks],
        "rim_cnr": [None if check.rim_cnr is None else round(check.rim_cnr, 3) for check in checks],
        "certified": certify_visibility(render.image, render.boxes),
    }


def _save_png(image: np.ndarray, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def _sham(forger_slice: ForgerSlice, anatomy: synth_lib.Anatomy, seed: int) -> tuple[LesionProgram, Render]:
    program = LesionProgram(SHAM)
    return program, render_program(program, forger_slice.image, anatomy, forger_slice.name, seed)


def _listing_source(root: pathlib.Path) -> str:
    digests = [f"{name} sha256 {contract.sha256(root / name)}" for name in IXI_LISTINGS]
    return "build_forged from " + ", ".join(digests)


def build_probe(
    root: pathlib.Path,
    out: pathlib.Path,
    per_cell: int = PROBE_PER_CELL,
    sham_share: float = SHAM_SHARE,
    seed: int = 0,
) -> dict[str, Any]:
    """The probe set under ``out``: ``per_cell`` accepted renders of every cell, each on its own IXI train slice, and
    shams making ``sham_share`` of all rows, in eval-set format; :data:`PROBE_CELLS` holds each cell's draws, accepted
    renders and certified renders. Returns that per-cell record."""
    rows = read_train_rows(root)
    order = np.random.default_rng(seed).permutation(len(rows))
    slices = _Slices(root, rows)
    out.mkdir(parents=True, exist_ok=False)
    next_slice = 0
    set_rows, cells = [], {}
    for cell_index, cell in enumerate(CELLS):
        rng = np.random.default_rng([seed, cell_index])
        record = {"draws": 0, "accepted": 0, "certified": 0, "failures": collections.Counter()}
        for _ in range(per_cell * PROBE_SLICES_PER_SLOT):
            if record["accepted"] == per_cell:
                break
            row, forger_slice, anatomy = slices.get(int(order[next_slice]))
            render_seed = next_slice
            next_slice += 1
            attempts = forge(forger_slice, anatomy, cell, rng, render_seed, PROBE_ATTEMPTS)
            record["draws"] += attempts.tried
            record["failures"].update(attempts.failures)
            if attempts.render is None:
                continue
            provenance = _provenance("probe", cell, attempts.program, attempts.render, forger_slice.name, render_seed)
            record["accepted"] += 1
            record["certified"] += all(provenance["certified"])
            set_rows.append((row, attempts.render, provenance))
        cells[cell] = {**record, "failures": dict(record["failures"])}
        logger.info("probe %s: %s", cell, cells[cell])
    shams = round(len(set_rows) * sham_share / (1 - sham_share))
    for _ in range(shams):
        row, forger_slice, anatomy = slices.get(int(order[next_slice]))
        program, render = _sham(forger_slice, anatomy, next_slice)
        set_rows.append((row, render, _provenance("probe", None, program, render, forger_slice.name, next_slice)))
        next_slice += 1
    written = []
    for index, (row, render, provenance) in enumerate(set_rows):
        relative = f"images/{index:04d}-{pathlib.PurePosixPath(row['image']).stem}.png"
        _save_png(render.image, out / relative)
        written.append(
            {
                "image": relative,
                "case": row["patient_id"],
                "sequence": row["sequence"],
                "gold": render.boxes,
                eval_set.FORGERY_FIELD: provenance,
            }
        )
    eval_set.write_rows(out, f"forger-probe-s{seed}", _listing_source(root), written)
    (out / PROBE_CELLS).write_text(json.dumps(cells, indent=1) + "\n")
    return cells


def _pool_row(row: dict[str, Any], render: Render, provenance: dict[str, Any], image: str) -> dict[str, Any]:
    return {
        "prompt": eval_set.brain_prompt(row["sequence"]),
        "image": image,
        "boxes": render.boxes,
        "case_id": row["case_id"],
        "dataset": FORGER_DATASET,
        eval_set.FORGERY_FIELD: provenance,
    }


def build_pools(
    root: pathlib.Path,
    real: pathlib.Path,
    q: dict[str, float],
    image_root: str,
    out: pathlib.Path,
    rows: int,
    synthetic_share: float = 0.5,
    sham_share: float = SHAM_SHARE,
    seed: int = 0,
) -> dict[str, Any]:
    """``forged.jsonl`` (programs from ``q``) and ``static.jsonl`` (programs uniform over CELLS) under ``out``, each
    ``rows`` long: the same real rows of ``real`` and the same synthetic positions, sham positions, IXI slices (each
    backing at most ROWS_PER_SLICE synthetic rows) and render seeds in both; only the programs differ. PNGs go to
    ``out``/images/<arm>/ and rows name them under ``image_root``. Returns the pools' record (also :data:`POOLS`)."""
    train = read_train_rows(root)
    real_rows = [json.loads(line) for line in real.read_text().splitlines() if line.strip()]
    rng = np.random.default_rng(seed)
    synthetic = round(rows * synthetic_share)
    picked = rng.choice(len(real_rows), rows - synthetic, replace=False)
    positions = sorted(int(p) for p in rng.choice(rows, synthetic, replace=False))
    shams = {int(j) for j in rng.permutation(synthetic)[: round(synthetic * sham_share)]}
    order = rng.permutation(len(train))
    slices = _Slices(root, train)
    arms = {"forged": q, "static": {cell: 1 / len(CELLS) for cell in CELLS}}
    synthetic_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    record = {
        arm: {
            "draws": 0,
            "cells": collections.Counter(),
            "certified": 0,
            "boxes": [],
            "failures": collections.Counter(),
        }
        for arm in arms
    }
    out.mkdir(parents=True, exist_ok=False)
    for j in range(synthetic):
        row, forger_slice, anatomy = slices.get(int(order[j // ROWS_PER_SLICE]))
        render_seed = seed * 1_000_000 + j
        name = f"{j:04d}-{pathlib.PurePosixPath(row['image']).stem}.png"
        for arm, proposal in arms.items():
            if j in shams:
                program, render = _sham(forger_slice, anatomy, render_seed)
                cell = None
            else:
                program_rng = np.random.default_rng([seed, j, ARMS[arm]])
                for _ in range(POOL_CELL_DRAWS):
                    cell = sample_cell(proposal, program_rng)
                    attempts = forge(forger_slice, anatomy, cell, program_rng, render_seed, POOL_ATTEMPTS)
                    record[arm]["draws"] += attempts.tried
                    record[arm]["failures"].update(attempts.failures)
                    if attempts.render is not None:
                        break
                else:
                    raise RuntimeError(f"no {arm} program passed the gate on {forger_slice.name}: pick another seed")
                program, render = attempts.program, attempts.render
                record[arm]["cells"][cell] += 1
            provenance = _provenance(arm, cell, program, render, forger_slice.name, render_seed)
            record[arm]["certified"] += cell is not None and all(provenance["certified"])
            record[arm]["boxes"] += provenance["certified"]
            _save_png(render.image, out / "images" / arm / name)
            synthetic_rows[arm].append(_pool_row(row, render, provenance, f"{image_root}/{arm}/{name}"))
    slot = {position: k for k, position in enumerate(positions)}
    real_at = dict(zip((i for i in range(rows) if i not in slot), (real_rows[int(i)] for i in picked), strict=True))
    for arm, made in synthetic_rows.items():
        lines = [json.dumps(made[slot[i]] if i in slot else real_at[i]) for i in range(rows)]
        (out / f"{arm}.jsonl").write_text("\n".join(lines) + "\n")
    summary = {
        "seed": seed,
        "rows": rows,
        "synthetic_positions": positions,
        "sham_rows": sorted(positions[j] for j in shams),
        "q": q,
        "source": _listing_source(root),
        "real": f"{real} sha256 {hashlib.sha256(real.read_bytes()).hexdigest()}",
        "arms": {
            arm: {
                "draws": r["draws"],
                "cells": dict(r["cells"]),
                "certified_lesion_rows": r["certified"],
                "certified_box_rate": float(np.mean(r["boxes"])) if r["boxes"] else 0.0,
                "failures": dict(r["failures"]),
            }
            for arm, r in record.items()
        },
    }
    (out / POOLS).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    kinds = parser.add_subparsers(dest="kind", required=True)
    probe = kinds.add_parser("probe")
    pools = kinds.add_parser("pools")
    for sub in (probe, pools):
        sub.add_argument(
            "--slices", type=pathlib.Path, required=True, help="slice set: IXI listings, slices/, brain_masks/"
        )
        sub.add_argument("--out", type=pathlib.Path, required=True)
        sub.add_argument("--sham-share", type=float, default=SHAM_SHARE)
        sub.add_argument("--seed", type=int, default=0)
    probe.add_argument("--per-cell", type=int, default=PROBE_PER_CELL)
    pools.add_argument("--real", type=pathlib.Path, required=True, help="the real training rows (JSONL)")
    pools.add_argument("--q", type=pathlib.Path, required=True, help="forger_probe's fitted proposal (JSON)")
    pools.add_argument("--image-root", required=True, help="where the PNGs will sit on the data volume")
    pools.add_argument("--rows", type=int, required=True)
    pools.add_argument("--synthetic-share", type=float, default=0.5)
    args = parser.parse_args()
    if args.kind == "probe":
        result = build_probe(args.slices, args.out, args.per_cell, args.sham_share, args.seed)
    else:
        q = json.loads(args.q.read_text())["q"]
        result = build_pools(
            args.slices,
            args.real,
            q,
            args.image_root,
            args.out,
            args.rows,
            args.synthetic_share,
            args.sham_share,
            args.seed,
        )
    logger.info("%s", json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
