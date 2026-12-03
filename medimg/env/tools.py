"""The brain localiser's sandboxed Python cell: ``img`` and the helpers a cell runs against; the static guard a cell
passes before it runs; the runner's log of the regions the cell's reads selected, which the runner prints after the cell
under a per-cell nonce the cell cannot read; and the host side of the exchange (session files, the stdin payload, and
the log's validation).

This file is copied verbatim into the sandbox as ``radlib.py``, so it imports only numpy, scipy and the standard library.
"""

import ast
import base64
import builtins
import gc
import importlib
import json
import os
import secrets
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

LIBRARY_FILE = "radlib.py"
IMAGE_FILE = "slice.b64"
FRAME_FILE = "frame.json"
RUNNER = "import radlib\nradlib.main()\n"
CELL_NAME = "<cell>"
NO_OUTPUT = "(no output)"
ALLOWED_IMPORTS = frozenset({"numpy"})
IMPORT_REFUSAL = "imports are limited to numpy, which is already `np` (no numpy.random, no files, no submodules)"
# The modules numpy's C extension imports lazily (ndarray.min, ndarray.__str__, dtype and error paths). It imports them
# through the calling frame's __import__, which inside a cell is the guard.
NUMPY_LAZY_MODULES = frozenset(
    {
        "numpy._core._dtype",
        "numpy._core._dtype_ctypes",
        "numpy._core._exceptions",
        "numpy._core._internal",
        "numpy._core._methods",
        "numpy._core.arrayprint",
        "numpy._core.numeric",
        "numpy._core.printoptions",
        "numpy._globals",
        "numpy.dtypes",
        "numpy.exceptions",
    }
)
# Builtins that reach files, the interpreter's own state or attributes by string, and the ways to end the process
# early (only the runner ends it, after writing the cell's log and its exit status).
FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
        "help",
        "exit",
        "quit",
        "SystemExit",
        "KeyboardInterrupt",
        "GeneratorExit",
        "BaseException",
        "type",
        "object",
        "super",
    }
)
# Attributes refused on any object: frame and traceback links (the way to the runner's state), the string formatters
# that walk attributes outside the syntax tree, and the I/O and foreign-memory methods of arrays.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "f_back",
        "f_locals",
        "f_globals",
        "f_builtins",
        "f_code",
        "tb_frame",
        "tb_next",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "ag_frame",
        "with_traceback",
        "format",
        "format_map",
        "tofile",
        "dump",
        "dumps",
        "ctypes",
        "lib",
        "load",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "memmap",
        "DataSource",
        "os",
        "sys",
        "io",
        "random",
        "testing",
        "f2py",
        "ctypeslib",
        "modules",
        "system",
        "popen",
        "subprocess",
        "builtins",
        "import_module",
        "exit",
        "abort",
        "mro",
        "base",
    }
)
# The whole of numpy a cell sees (``np``, and ``import numpy``): pure array, math and statistics functions, constants
# and dtypes. Nothing here reads or writes files, reaches a module or calls foreign code.
NUMPY_NAMES = [
    "array",
    "asarray",
    "zeros",
    "ones",
    "full",
    "empty",
    "zeros_like",
    "ones_like",
    "full_like",
    "arange",
    "linspace",
    "meshgrid",
    "mgrid",
    "ogrid",
    "indices",
    "eye",
    "stack",
    "vstack",
    "hstack",
    "column_stack",
    "concatenate",
    "ravel",
    "reshape",
    "transpose",
    "flip",
    "fliplr",
    "flipud",
    "rot90",
    "roll",
    "pad",
    "tile",
    "repeat",
    "squeeze",
    "expand_dims",
    "copy",
    "unique",
    "diff",
    "gradient",
    "cumsum",
    "cumprod",
    "sum",
    "mean",
    "median",
    "std",
    "var",
    "min",
    "max",
    "amin",
    "amax",
    "ptp",
    "prod",
    "argmin",
    "argmax",
    "average",
    "count_nonzero",
    "any",
    "all",
    "nanmean",
    "nanmedian",
    "nanstd",
    "nanvar",
    "nanmin",
    "nanmax",
    "nansum",
    "nanpercentile",
    "nanquantile",
    "sort",
    "argsort",
    "partition",
    "searchsorted",
    "where",
    "argwhere",
    "nonzero",
    "flatnonzero",
    "isclose",
    "allclose",
    "isnan",
    "isfinite",
    "logical_and",
    "logical_or",
    "logical_not",
    "logical_xor",
    "maximum",
    "minimum",
    "percentile",
    "quantile",
    "histogram",
    "histogram2d",
    "bincount",
    "digitize",
    "corrcoef",
    "correlate",
    "convolve",
    "abs",
    "absolute",
    "sqrt",
    "square",
    "exp",
    "log",
    "log2",
    "log10",
    "log1p",
    "clip",
    "round",
    "floor",
    "ceil",
    "sign",
    "sin",
    "cos",
    "tan",
    "arctan2",
    "hypot",
    "power",
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "mod",
    "dot",
    "matmul",
    "outer",
    "pi",
    "e",
    "inf",
    "nan",
    "newaxis",
    "float32",
    "float64",
    "int32",
    "int64",
    "uint8",
    "bool_",
    "set_printoptions",
    "errstate",
]
NUMPY_LINALG_NAMES = ("norm",)
MAX_LISTED_REGIONS = 8
# The runner's exit status when the cell raised: the host reads success from the exit status, never from the log.
CELL_FAILED_EXIT = 3
CREDITED_REGIONS_PER_CELL = 6
HELPER_NAMES = (
    "crop_stats",
    "symmetry_diff",
    "threshold_regions",
    "window",
    "intensity_profile",
    "focal_anomalies",
)
PROTECTED_NAMES = frozenset({"img", *HELPER_NAMES})
# The tools a logged region may name: ``img`` slicing and the helpers.
REGION_TOOLS = frozenset({"slice", *HELPER_NAMES})
# The helpers whose results list region boxes, and how many of those boxes a cell's log keeps.
RETURNING_TOOLS = frozenset({"threshold_regions", "focal_anomalies"})
RETURNED_REGIONS_PER_CELL = 64
# focal_anomalies' patch sides: a patch is four blocks wide and its ring reaches one and a half patches out, so 8 is
# the smallest patch of whole blocks and 96 the largest whose ring still fits inside a head.
ANOMALY_PATCH_SIZES = range(8, 97)
Record = Callable[[str, tuple[int, int, int, int] | None], None]


@dataclass(frozen=True)
class CellOutcome:
    """What the model reads, whether the cell ran to its end, the first ``CREDITED_REGIONS_PER_CELL`` (tool, box)
    regions its reads selected, how many boxed regions it read in all, whether it compared the image's two halves
    (``symmetry_diff()``), and the first ``RETURNED_REGIONS_PER_CELL`` (tool, box) regions the
    :data:`RETURNING_TOOLS` returned to it."""

    observation: str
    ok: bool
    regions: tuple[tuple[str, tuple[int, int, int, int]], ...]
    box_reads: int
    bilateral_global: bool
    returned: tuple[tuple[str, tuple[int, int, int, int]], ...]


class RegionLog:
    """The runner's record of a cell's reads (``record``, also ``img``'s) and of the region boxes helpers return
    (``record_returned``). A boxed read past the first ``CREDITED_REGIONS_PER_CELL`` is only counted, and returned
    boxes past ``RETURNED_REGIONS_PER_CELL`` are dropped, so a looping cell keeps the log small."""

    def __init__(self) -> None:
        self.regions: list[tuple[str, tuple[int, int, int, int]]] = []
        self.box_reads = 0
        self.bilateral_global = False
        self.returned: list[tuple[str, tuple[int, int, int, int]]] = []

    def record(self, tool: str, box: tuple[int, int, int, int] | None) -> None:
        if box is None:
            self.bilateral_global |= tool == "symmetry_diff"
            return
        self.box_reads += 1
        if len(self.regions) < CREDITED_REGIONS_PER_CELL:
            self.regions.append((tool, tuple(int(v) for v in box)))

    def record_returned(self, tool: str, boxes: list[list[int]]) -> None:
        room = RETURNED_REGIONS_PER_CELL - len(self.returned)
        self.returned.extend((tool, tuple(int(v) for v in box)) for box in boxes[: max(room, 0)])

    def to_json(self, ok: bool) -> str:
        return json.dumps(
            {
                "ok": ok,
                "regions": [[tool, list(box)] for tool, box in self.regions],
                "box_reads": self.box_reads,
                "bilateral_global": self.bilateral_global,
                "returned": [[tool, list(box)] for tool, box in self.returned],
            }
        )


def region_of_key(key: object, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """The (x1, y1, x2, y2) bounding box of the pixels ``key`` selects from a 2D array of ``shape``, or None when it
    selects none, read off the row and column of every selected pixel, so numpy's own indexing rules decide."""
    rows = np.broadcast_to(np.arange(shape[0])[:, None], shape)[key]
    cols = np.broadcast_to(np.arange(shape[1])[None, :], shape)[key]
    if not np.size(rows):
        return None
    return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1


def _plain(value: object) -> object:
    if isinstance(value, InspectedImage):
        return value.view(np.ndarray)
    if isinstance(value, tuple | list):
        return type(value)(_plain(item) for item in value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


class InspectedImage(np.ndarray):
    """A read-only image whose direct indexing records the selected region; arithmetic, numpy functions and indexing
    return plain arrays, and arrays derived from it record nothing."""

    def __new__(cls, pixels: np.ndarray, record: Record) -> "InspectedImage":
        image = np.asarray(pixels).view(cls)
        image.flags.writeable = False
        image._record = record
        return image

    def __array_finalize__(self, obj: object) -> None:
        self._record = None

    def __getitem__(self, key: object) -> object:
        selected = self.view(np.ndarray)[key]
        if self._record is not None:
            region = region_of_key(key, self.shape)
            if region is not None:
                self._record("slice", region)
        return selected

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return getattr(ufunc, method)(*_plain(inputs), **_plain(kwargs))

    def __array_function__(self, func, types, args, kwargs):
        return func(*_plain(args), **_plain(kwargs))


def _round(value: float) -> float:
    return round(float(value), 4)


def _require_box(box: tuple, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Integer (x1, y1, x2, y2) inside the frame with x1 < x2 and y1 < y2, or ValueError naming the rule."""
    height, width = shape
    if len(box) != 4 or not all(isinstance(v, int | float | np.integer | np.floating) for v in box):
        raise ValueError(f"a box is four numbers x1, y1, x2, y2, got {box!r}")
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"box {[x1, y1, x2, y2]} must satisfy 0 <= x1 < x2 <= {width} and 0 <= y1 < y2 <= {height}")
    return x1, y1, x2, y2


def _panel_midline(frame: dict, x: float, y: float) -> dict:
    for panel in frame["panels"]:
        x0, y0, x1, y1 = panel["bounds"]
        if x0 <= x < x1 and y0 <= y < y1:
            if panel["midline"] is None:
                raise ValueError("no midline could be estimated for this part of the image")
            return panel["midline"]
    raise ValueError(f"({x}, {y}) lies in no image panel")


def _mirror(xs: np.ndarray, ys: np.ndarray, midline: dict) -> tuple[np.ndarray, np.ndarray]:
    (px, py), (dx, dy) = midline["point"], midline["direction"]
    across = (xs - px) * dy - (ys - py) * dx
    return xs - 2 * across * dy, ys + 2 * across * dx


def mirror_box(box: tuple[int, int, int, int], frame: dict, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """The bounding box of ``box``'s pixels mirrored across its panel's midline, or ValueError when it has none."""
    midline = _panel_midline(frame, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    ys, xs = np.mgrid[box[1] : box[3], box[0] : box[2]].astype(float)
    mx, my = (np.rint(c).astype(int) for c in _mirror(xs, ys, midline))
    inside = (mx >= 0) & (mx < shape[1]) & (my >= 0) & (my < shape[0])
    if not inside.any():
        raise ValueError(f"the mirror of box {list(box)} falls outside the image")
    return int(mx[inside].min()), int(my[inside].min()), int(mx[inside].max()) + 1, int(my[inside].max()) + 1


def _mirrored_image(pixels: np.ndarray, frame: dict) -> np.ndarray:
    """Each pixel's value at its mirror across its panel's midline; NaN where there is none."""
    mirrored = np.full(pixels.shape, np.nan, np.float32)
    for panel in frame["panels"]:
        if panel["midline"] is None:
            continue
        x0, y0, x1, y1 = panel["bounds"]
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(float)
        mx, my = (np.rint(c).astype(int) for c in _mirror(xs, ys, panel["midline"]))
        inside = (mx >= x0) & (mx < x1) & (my >= y0) & (my < y1)
        mirrored[ys.astype(int)[inside], xs.astype(int)[inside]] = pixels[my[inside], mx[inside]]
    return mirrored


def _block_means(array: np.ndarray, size: int) -> np.ndarray:
    """Means over ``size`` x ``size`` blocks from the top-left, a partial last row or column of blocks dropped."""
    rows, cols = array.shape[0] // size, array.shape[1] // size
    blocks = array[: rows * size, : cols * size].reshape(rows, size, cols, size, *array.shape[2:])
    return blocks.mean(axis=(1, 3))


def _anomaly_scores(
    pixels: np.ndarray, frame: dict, patch_size: int
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Per block of side ``patch_size // 4`` inside the head: its robust z against the ring of blocks from half a patch
    to one and a half patches away (median and 1.4826 MAD over that ring's head blocks), and against its mirror block in
    the same units (NaN where the mirror leaves the head or the panel has no midline). Returns the block side, the
    block indices (rows, cols), and z and asymmetry per listed block; the patch around a block is left out of its ring,
    so a lesion up to a patch wide never lowers its own contrast."""
    side = max(2, patch_size // 4)
    head = ndimage.binary_fill_holes(pixels > 0.05)
    mirrored = _mirrored_image(np.stack([pixels, head.astype(np.float32)], axis=-1), frame)
    mirror_ok = np.isfinite(mirrored[..., 0]) & (mirrored[..., 1] > 0.5) & head
    means = _block_means(np.stack([pixels, head, np.nan_to_num(mirrored[..., 0]), mirror_ok], axis=-1), side)
    values = np.where(means[..., 1] == 1, means[..., 0], np.nan)
    inner, outer = patch_size // (2 * side), 3 * patch_size // (2 * side)
    steps = np.arange(-outer, outer + 1)
    dy, dx = (a.ravel() for a in np.meshgrid(steps, steps, indexing="ij"))
    in_ring = np.maximum(np.abs(dy), np.abs(dx)) > inner
    dy, dx = dy[in_ring], dx[in_ring]
    padded = np.pad(values, outer, constant_values=np.nan)
    rows, cols = np.nonzero(np.isfinite(values))
    ring = padded[rows[:, None] + outer + dy, cols[:, None] + outer + dx]
    supported = np.isfinite(ring).sum(axis=1) >= len(dy) / 4
    rows, cols, ring = rows[supported], cols[supported], ring[supported]
    median = np.nanmedian(ring, axis=1)
    # 0.01 is under three grey levels: a flat ring (MAD 0) still gives a finite z.
    scale = np.maximum(1.4826 * np.nanmedian(np.abs(ring - median[:, None]), axis=1), 0.01)
    centre = values[rows, cols]
    z = (centre - median) / scale
    mirror_whole = means[rows, cols, 3] == 1
    asymmetry = np.where(mirror_whole, (centre - means[rows, cols, 2]) / scale, np.nan)
    return side, np.stack([rows, cols], axis=1), z, asymmetry


def build_helpers(pixels: np.ndarray, frame: dict, log: RegionLog) -> dict[str, Callable]:
    """The helpers a cell calls by name; each records in ``log`` the box it reads (None: the whole image), and the
    region boxes it returns, once it has them, and returns a small dict of rounded numbers."""
    record = log.record
    shape = pixels.shape
    head = pixels[pixels > 0.05]
    head_mean = float(head.mean()) if head.size else 0.0
    head_std = float(head.std()) if head.size else 1.0

    def crop_stats(x1, y1, x2, y2):
        box = _require_box((x1, y1, x2, y2), shape)
        values = pixels[box[1] : box[3], box[0] : box[2]]
        p05, median, p95 = np.percentile(values, [5, 50, 95])
        stats = {
            "box": list(box),
            "pixels": int(values.size),
            "mean": _round(values.mean()),
            "std": _round(values.std()),
            "min": _round(values.min()),
            "p05": _round(p05),
            "median": _round(median),
            "p95": _round(p95),
            "max": _round(values.max()),
            "z_vs_head": _round((values.mean() - head_mean) / max(head_std, 1e-6)),
        }
        record("crop_stats", box)
        return stats

    def _global_symmetry():
        mirrored = _mirrored_image(pixels, frame)
        both = (pixels > 0.05) & (mirrored > 0.05)
        if not both.any():
            raise ValueError("no midline could be estimated for this image")
        diff = np.where(both, np.abs(pixels - np.nan_to_num(mirrored)), np.nan)
        rows, cols = np.flatnonzero(both.any(axis=1)), np.flatnonzero(both.any(axis=0))
        row_edges = np.linspace(rows[0], rows[-1] + 1, 9).astype(int)
        col_edges = np.linspace(cols[0], cols[-1] + 1, 9).astype(int)
        cells = []
        for r0, r1 in zip(row_edges[:-1], row_edges[1:], strict=True):
            for c0, c1 in zip(col_edges[:-1], col_edges[1:], strict=True):
                cell = diff[r0:r1, c0:c1]
                if np.isfinite(cell).mean() >= 0.5:
                    cells.append((float(np.nanmean(cell)), [int(c0), int(r0), int(c1), int(r1)]))
        cells.sort(key=lambda item: -item[0])
        summary = {
            "midline_scores": [_round(p["midline"]["score"]) if p["midline"] else None for p in frame["panels"]],
            "abs_diff": _round(np.nanmean(diff)),
            "most_asymmetric": [{"box": box, "abs_diff": _round(value)} for value, box in cells[:3]],
        }
        record("symmetry_diff", None)
        return summary

    def symmetry_diff(x1=None, y1=None, x2=None, y2=None):
        corners = (x1, y1, x2, y2)
        if all(c is None for c in corners):
            return _global_symmetry()
        box = _require_box(corners, shape)
        mirrored = mirror_box(box, frame, shape)
        midline = _panel_midline(frame, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        ys, xs = np.mgrid[box[1] : box[3], box[0] : box[2]].astype(float)
        mx, my = (np.rint(c).astype(int) for c in _mirror(xs, ys, midline))
        inside = (mx >= 0) & (mx < shape[1]) & (my >= 0) & (my < shape[0])
        a = pixels[ys.astype(int)[inside], xs.astype(int)[inside]]
        b = pixels[my[inside], mx[inside]]
        spread = float(a.std() * b.std())
        comparison = {
            "box": list(box),
            "mirror_box": list(mirrored),
            "mean": _round(a.mean()),
            "mirror_mean": _round(b.mean()),
            "mean_diff": _round(a.mean() - b.mean()),
            "abs_diff": _round(np.abs(a - b).mean()),
            "correlation": _round(((a - a.mean()) * (b - b.mean())).mean() / spread) if spread > 0 else 0.0,
            "midline_score": _round(midline["score"]),
        }
        record("symmetry_diff", box)
        record("symmetry_diff", mirrored)
        return comparison

    def _bounds(box):
        return (0, 0, shape[1], shape[0]) if box is None else _require_box(box, shape)

    def threshold_regions(lo, hi, min_area=20, box=None):
        bounds = _bounds(box)
        x0, y0 = bounds[:2]
        values = pixels[bounds[1] : bounds[3], bounds[0] : bounds[2]]
        labels, count = ndimage.label((values >= lo) & (values <= hi))
        areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        kept = [int(k) + 1 for k in np.argsort(-areas, kind="stable") if areas[k] >= min_area]
        objects = ndimage.find_objects(labels)
        listed = []
        for label in kept[:MAX_LISTED_REGIONS]:
            rows, cols = objects[label - 1]
            inside = labels[rows, cols] == label
            listed.append(
                {
                    "box": [x0 + cols.start, y0 + rows.start, x0 + cols.stop, y0 + rows.stop],
                    "area": int(areas[label - 1]),
                    "mean": _round(values[rows, cols][inside].mean()),
                }
            )
        record("threshold_regions", None if box is None else bounds)
        log.record_returned("threshold_regions", [region["box"] for region in listed])
        return {"count": len(kept), "regions": listed}

    def window(level, width, box=None):
        if width <= 0:
            raise ValueError(f"window width must be positive, got {width}")
        bounds = _bounds(box)
        values = pixels[bounds[1] : bounds[3], bounds[0] : bounds[2]]
        low = level - width / 2
        shares = {
            "below": _round((values < low).mean()),
            "inside": _round(((values >= low) & (values <= low + width)).mean()),
            "above": _round((values > low + width).mean()),
            "mean_display": _round(np.clip((values - low) / width, 0, 1).mean()),
        }
        record("window", None if box is None else bounds)
        return shares

    def intensity_profile(x1, y1, x2, y2, samples=16):
        height, width = shape
        if not (0 <= x1 < width and 0 <= x2 < width and 0 <= y1 < height and 0 <= y2 < height):
            raise ValueError(f"profile end points must lie in 0 <= x < {width}, 0 <= y < {height}")
        if not 2 <= int(samples) <= 64:
            raise ValueError(f"samples must be between 2 and 64, got {samples}")
        xs = np.rint(np.linspace(x1, x2, int(samples))).astype(int)
        ys = np.rint(np.linspace(y1, y2, int(samples))).astype(int)
        profile = {
            "from": [int(xs[0]), int(ys[0])],
            "to": [int(xs[-1]), int(ys[-1])],
            "values": [_round(v) for v in pixels[ys, xs]],
        }
        record("intensity_profile", (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        return profile

    def focal_anomalies(patch_size=24, top_k=6, box=None):
        if isinstance(patch_size, bool) or not isinstance(patch_size, int | np.integer):
            raise ValueError(f"patch_size must be an integer, got {patch_size!r}")
        if patch_size not in ANOMALY_PATCH_SIZES:
            raise ValueError(
                f"patch_size must be between {ANOMALY_PATCH_SIZES[0]} and {ANOMALY_PATCH_SIZES[-1]}, got {patch_size}"
            )
        if not 1 <= int(top_k) <= MAX_LISTED_REGIONS:
            raise ValueError(f"top_k must be between 1 and {MAX_LISTED_REGIONS}, got {top_k}")
        x0, y0, x1, y1 = _bounds(box)
        side, blocks, z, asymmetry = _anomaly_scores(pixels, frame, int(patch_size))
        # Symmetric findings are mostly anatomy (midline, ventricles, rim): a mirror difference of the local contrast's
        # sign adds up to twice that contrast, so a fully corroborated spot outranks a symmetric one three to one.
        corroboration = np.minimum(np.abs(z), np.maximum(np.nan_to_num(np.sign(z) * asymmetry), 0))
        score = np.abs(z) + 2 * corroboration
        centres = blocks * side + side / 2
        inside = (centres[:, 1] >= x0) & (centres[:, 1] < x1) & (centres[:, 0] >= y0) & (centres[:, 0] < y1)
        picked: list[int] = []
        for index in np.flatnonzero(inside)[np.argsort(-score[inside], kind="stable")]:
            if len(picked) == int(top_k):
                break
            if all(np.abs(centres[index] - centres[other]).max() >= patch_size for other in picked):
                picked.append(int(index))
        candidates = []
        for index in picked:
            cy, cx = centres[index]
            left = int(np.clip(round(cx - patch_size / 2), 0, shape[1] - patch_size))
            top = int(np.clip(round(cy - patch_size / 2), 0, shape[0] - patch_size))
            candidates.append(
                {
                    "box": [left, top, left + int(patch_size), top + int(patch_size)],
                    "local_z": _round(z[index]),
                    "asymmetry": None if np.isnan(asymmetry[index]) else _round(asymmetry[index]),
                }
            )
        record("focal_anomalies", None if box is None else (x0, y0, x1, y1))
        log.record_returned("focal_anomalies", [candidate["box"] for candidate in candidates])
        return {"patch_size": int(patch_size), "candidates": candidates}

    return {
        "crop_stats": crop_stats,
        "symmetry_diff": symmetry_diff,
        "threshold_regions": threshold_regions,
        "window": window,
        "intensity_profile": intensity_profile,
        "focal_anomalies": focal_anomalies,
    }


def is_import_allowed(module: str, names: tuple[str, ...] = ()) -> bool:
    """``import numpy`` or ``from numpy import <names of NUMPY_NAMES or linalg>``; both bind the cell's numpy."""
    return module in ALLOWED_IMPORTS and all(name in NUMPY_NAMES or name == "linalg" for name in names)


def _bound_names(tree: ast.Module) -> set[str]:
    """Every name the cell binds anywhere: assignment and deletion targets, parameters, definitions, imports, exception
    and pattern captures."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.alias):
            names.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.Global | ast.Nonlocal):
            names.update(node.names)
    return names


def find_forbidden_construct(code: str) -> str | None:
    """Why ``code`` may not run, or None. Code that does not parse is let through to fail as the cell's own error."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    rebound = _bound_names(tree) & PROTECTED_NAMES
    if rebound:
        return (
            f"the cell rebinds {', '.join(sorted(rebound))}: img and the helpers ({', '.join(HELPER_NAMES)}) "
            "cannot be assigned, deleted or redefined"
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.Match):
            return "match statements are not available in this tool"
        if isinstance(node, ast.ClassDef):
            return "class definitions are not available in this tool"
        defined = None
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            defined = node.name
        elif isinstance(node, ast.arg | ast.keyword):
            defined = node.arg
        elif isinstance(node, ast.alias):
            defined = node.asname
        if defined and (defined.startswith("_") or defined in FORBIDDEN_NAMES):
            return f"the name {defined!r} is not available in this tool"
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            return f"the name {node.id!r} is not available in this tool"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES):
            return f"the attribute {node.attr!r} is not available in this tool"
        if isinstance(node, ast.Import) and not all(is_import_allowed(alias.name) for alias in node.names):
            return IMPORT_REFUSAL
        if isinstance(node, ast.ImportFrom) and (
            node.level or not is_import_allowed(node.module or "", tuple(alias.name for alias in node.names))
        ):
            return IMPORT_REFUSAL
    return None


class _Namespace:
    """Attributes copied from ``source``; any other name raises AttributeError naming ``label``."""

    def __init__(self, label: str, source: object, names: tuple[str, ...], **extra: object):
        object.__setattr__(self, "_label", label)
        for name in names:
            object.__setattr__(self, name, getattr(source, name))
        for name, value in extra.items():
            object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> object:
        raise AttributeError(f"{self._label}.{name} is not available in this tool")

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{self._label} is read-only in this tool")


def numpy_allowlist() -> _Namespace:
    """The cell's numpy: only ``NUMPY_NAMES``, and ``linalg`` holding only ``NUMPY_LINALG_NAMES``."""
    return _Namespace("np", np, tuple(NUMPY_NAMES), linalg=_Namespace("np.linalg", np.linalg, NUMPY_LINALG_NAMES))


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    # Cell source cannot reach this branch: the static guard refuses importing a submodule and naming __import__.
    if not level and name in NUMPY_LAZY_MODULES:
        return importlib.import_module(name)
    if level or not is_import_allowed(name, tuple(fromlist or ())):
        raise ImportError(IMPORT_REFUSAL)
    return numpy_allowlist()


def build_namespace(pixels: np.ndarray, frame: dict, log: RegionLog) -> dict:
    # Backed by bytes, so no view of the image (np.asarray(img), img.data) can be made writeable to feed the helpers.
    pixels = np.frombuffer(np.ascontiguousarray(pixels, np.float32).tobytes(), np.float32).reshape(pixels.shape)
    allowed = {k: v for k, v in vars(builtins).items() if k not in FORBIDDEN_NAMES and not k.startswith("_")}
    allowed.update({"__import__": _guarded_import, "__name__": "cell"})
    return {
        "__builtins__": allowed,
        "__name__": "cell",
        "np": numpy_allowlist(),
        "img": InspectedImage(pixels, log.record),
        **build_helpers(pixels, frame, log),
    }


def describe_cell_error(exc: BaseException) -> str:
    """``Error (line N): Type: message``, the line being the deepest frame inside the cell."""
    lines = [frame.lineno for frame in traceback.extract_tb(exc.__traceback__) if frame.filename == CELL_NAME]
    if isinstance(exc, SyntaxError) and exc.filename == CELL_NAME:
        lines.append(exc.lineno)
    where = f" (line {lines[-1]})" if lines else ""
    return f"Error{where}: {''.join(traceback.format_exception_only(exc)).strip()}"


def main() -> None:
    """The sandbox program: stdin carries the nonce line, then the cell's source. The nonce and the log stay in this
    frame and the log's ``record`` method, which the static guard keeps the cell from reaching (no frame, closure,
    underscore or by-name attribute access); stdin is drained before the cell runs, and the process ends right after
    the log is written, so nothing the cell left behind prints after it."""
    nonce, _, code = sys.stdin.read().partition("\n")
    frame = json.loads(Path(FRAME_FILE).read_text())
    height, width = frame["shape"]
    raw = np.frombuffer(base64.b64decode(Path(IMAGE_FILE).read_text()), np.uint8)
    pixels = (raw.reshape(height, width) / np.float32(255)).astype(np.float32)
    log = RegionLog()
    namespace = build_namespace(pixels, frame, log)
    refusal = find_forbidden_construct(code)
    ok = refusal is None
    if refusal is not None:
        sys.stdout.write(f"Error: {refusal}\n")
    else:
        # Once the cell returns, no collection may run a finaliser it left (a generator's finally) inside the runner;
        # ``namespace`` holds its objects to the end, so none is freed by reference count either.
        try:
            exec(compile(code, CELL_NAME, "exec"), namespace)
        except BaseException as exc:  # the cell's failure is what the model reads, never the runner's
            gc.disable()
            ok = False
            sys.stdout.write(describe_cell_error(exc) + "\n")
        else:
            gc.disable()
    sys.stdout.write(f"\n{nonce}\n{log.to_json(ok)}\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if ok else CELL_FAILED_EXIT)


def session_files(image: np.ndarray, frame: dict) -> dict[str, str]:
    """The text files a session holds: this library, the uint8 slice as base64 and the frame (shape, panels and
    midlines). Sandbox file writes are text-only, hence base64."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"the slice must be a 2D uint8 array, got {image.dtype} with shape {image.shape}")
    return {
        LIBRARY_FILE: Path(__file__).read_text(),
        IMAGE_FILE: base64.b64encode(np.ascontiguousarray(image).tobytes()).decode("ascii"),
        FRAME_FILE: json.dumps({**frame, "shape": list(image.shape)}),
    }


def new_nonce() -> str:
    return secrets.token_hex(16)


def cell_stdin(nonce: str, code: str) -> str:
    return f"{nonce}\n{code}"


def _is_box(value: object, shape: tuple[int, int]) -> bool:
    if not isinstance(value, list) or len(value) != 4 or not all(type(v) is int for v in value):
        return False
    x1, y1, x2, y2 = value
    return 0 <= x1 < x2 <= shape[1] and 0 <= y1 < y2 <= shape[0]


def _read_log(text: str, shape: tuple[int, int]) -> dict | None:
    """The runner's log, or None unless it is exactly what :class:`RegionLog` writes for a ``shape`` image."""
    try:
        log = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(log, dict) or set(log) != {"ok", "regions", "box_reads", "bilateral_global", "returned"}:
        return None
    regions, box_reads = log["regions"], log["box_reads"]
    if not (isinstance(log["ok"], bool) and isinstance(log["bilateral_global"], bool) and type(box_reads) is int):
        return None
    if not isinstance(regions, list) or len(regions) != min(box_reads, CREDITED_REGIONS_PER_CELL):
        return None
    returned = log["returned"]
    if not isinstance(returned, list) or len(returned) > RETURNED_REGIONS_PER_CELL:
        return None
    for entries, named in ((regions, REGION_TOOLS), (returned, RETURNING_TOOLS)):
        for entry in entries:
            if not (isinstance(entry, list) and len(entry) == 2 and entry[0] in named and _is_box(entry[1], shape)):
                return None
    return log


def parse_cell_output(stdout: str, nonce: str, shape: tuple[int, int]) -> CellOutcome | None:
    """The cell's outcome from a run's stdout, or None when the run ended before printing its log or the text after
    the last nonce line is not a well-formed log for a ``shape`` image."""
    head, separator, tail = stdout.rpartition(f"\n{nonce}\n")
    if not separator:
        return None
    log = _read_log(tail, shape)
    if log is None:
        return None
    regions = tuple((tool, tuple(box)) for tool, box in log["regions"])
    returned = tuple((tool, tuple(box)) for tool, box in log["returned"])
    return CellOutcome(
        head.strip("\n") or NO_OUTPUT, log["ok"], regions, log["box_reads"], log["bilateral_global"], returned
    )
