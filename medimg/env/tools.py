"""The brain localiser's sandboxed Python cell: ``img`` and the helpers a cell runs against; the static guard a cell
passes before it runs; the host's static credit of the regions a cell reads, taken from its source; and the host side
of the exchange (session files, the stdin payload, and the runtime region log, which shares the cell's process and so
may only withdraw credit, never add it).

This file is copied verbatim into the sandbox as ``radlib.py``, so it imports only numpy, scipy and the standard library.
"""

import ast
import base64
import builtins
import importlib
import json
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
# early (an exit skips the statements after it, which the static credit would otherwise count).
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
# Each helper's parameters in call order, and which of them carry its region.
HELPER_PARAMETERS = {
    "crop_stats": ("x1", "y1", "x2", "y2"),
    "symmetry_diff": ("x1", "y1", "x2", "y2"),
    "threshold_regions": ("lo", "hi", "min_area", "box"),
    "window": ("level", "width", "box"),
    "intensity_profile": ("x1", "y1", "x2", "y2", "samples"),
}
PROTECTED_NAMES = frozenset({"img", *HELPER_PARAMETERS})
# Nodes whose children always run when they do (and a single comparison): credit stops at loops, branches,
# short-circuits (boolean operators, conditional expressions, chained comparisons), function bodies and comprehensions.
_ALWAYS_RUN = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.Call,
    ast.keyword,
    ast.Subscript,
    ast.Attribute,
    ast.BinOp,
    ast.UnaryOp,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Starred,
    ast.Slice,
)

Record = Callable[[str, tuple[int, int, int, int] | None], None]


@dataclass(frozen=True)
class StaticCredit:
    """The (tool, box) regions a cell's source reads for certain if it runs to its end, at most
    ``CREDITED_REGIONS_PER_CELL``, and whether it compares the two halves of the image (``symmetry_diff()``)."""

    regions: tuple[tuple[str, tuple[int, int, int, int]], ...]
    bilateral_global: bool


@dataclass(frozen=True)
class CellOutcome:
    """What the model reads, whether the cell ran to its end, and the (tool, box) regions it read; a ``None`` box is
    a whole-image read."""

    observation: str
    ok: bool
    regions: tuple[tuple[str, tuple[int, int, int, int] | None], ...]


def _axis_span(key: object, size: int) -> tuple[int, int] | None:
    if isinstance(key, slice):
        indices = range(*key.indices(size))
        return (min(indices), max(indices) + 1) if indices else None
    array = np.asarray(key)
    indices = np.flatnonzero(array) if array.dtype == bool else array.astype(np.int64).ravel() % size
    return (int(indices.min()), int(indices.max()) + 1) if indices.size else None


def region_of_key(key: object, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """The (x1, y1, x2, y2) bounding box of the pixels ``key`` selects from a 2D array of ``shape``, or None when it
    selects none. Steps and fancy indices are bounded by their extremes."""
    parts = [part for part in (key if isinstance(key, tuple) else (key,)) if part is not None]
    if any(part is Ellipsis for part in parts):
        at = next(i for i, part in enumerate(parts) if part is Ellipsis)
        parts[at : at + 1] = [slice(None)] * (3 - len(parts))
    if len(parts) == 1 and np.asarray(parts[0]).dtype == bool and np.ndim(parts[0]) == 2:
        rows, cols = np.nonzero(parts[0])
        if not rows.size:
            return None
        return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1
    parts += [slice(None)] * (2 - len(parts))
    rows, cols = _axis_span(parts[0], shape[0]), _axis_span(parts[1], shape[1])
    if rows is None or cols is None:
        return None
    return cols[0], rows[0], cols[1], rows[1]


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


def build_helpers(pixels: np.ndarray, frame: dict, record: Record) -> dict[str, Callable]:
    """The helpers a cell calls by name; each records the box it reads (None: the whole image) and returns a small
    dict of rounded numbers."""
    shape = pixels.shape
    head = pixels[pixels > 0.05]
    head_mean = float(head.mean()) if head.size else 0.0
    head_std = float(head.std()) if head.size else 1.0

    def crop_stats(x1, y1, x2, y2):
        box = _require_box((x1, y1, x2, y2), shape)
        record("crop_stats", box)
        values = pixels[box[1] : box[3], box[0] : box[2]]
        p05, median, p95 = np.percentile(values, [5, 50, 95])
        return {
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

    def _global_symmetry():
        mirrored = _mirrored_image(pixels, frame)
        both = (pixels > 0.05) & (mirrored > 0.05)
        if not both.any():
            raise ValueError("no midline could be estimated for this image")
        record("symmetry_diff", None)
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
        return {
            "midline_scores": [_round(p["midline"]["score"]) if p["midline"] else None for p in frame["panels"]],
            "abs_diff": _round(np.nanmean(diff)),
            "most_asymmetric": [{"box": box, "abs_diff": _round(value)} for value, box in cells[:3]],
        }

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
        record("symmetry_diff", box)
        record("symmetry_diff", mirrored)
        a = pixels[ys.astype(int)[inside], xs.astype(int)[inside]]
        b = pixels[my[inside], mx[inside]]
        spread = float(a.std() * b.std())
        return {
            "box": list(box),
            "mirror_box": list(mirrored),
            "mean": _round(a.mean()),
            "mirror_mean": _round(b.mean()),
            "mean_diff": _round(a.mean() - b.mean()),
            "abs_diff": _round(np.abs(a - b).mean()),
            "correlation": _round(((a - a.mean()) * (b - b.mean())).mean() / spread) if spread > 0 else 0.0,
            "midline_score": _round(midline["score"]),
        }

    def _region(tool, box):
        bounds = (0, 0, shape[1], shape[0]) if box is None else _require_box(box, shape)
        record(tool, None if box is None else bounds)
        return bounds, pixels[bounds[1] : bounds[3], bounds[0] : bounds[2]]

    def threshold_regions(lo, hi, min_area=20, box=None):
        (x0, y0, _, _), values = _region("threshold_regions", box)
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
        return {"count": len(kept), "regions": listed}

    def window(level, width, box=None):
        if width <= 0:
            raise ValueError(f"window width must be positive, got {width}")
        _, values = _region("window", box)
        low = level - width / 2
        return {
            "below": _round((values < low).mean()),
            "inside": _round(((values >= low) & (values <= low + width)).mean()),
            "above": _round((values > low + width).mean()),
            "mean_display": _round(np.clip((values - low) / width, 0, 1).mean()),
        }

    def intensity_profile(x1, y1, x2, y2, samples=16):
        height, width = shape
        if not (0 <= x1 < width and 0 <= x2 < width and 0 <= y1 < height and 0 <= y2 < height):
            raise ValueError(f"profile end points must lie in 0 <= x < {width}, 0 <= y < {height}")
        if not 2 <= int(samples) <= 64:
            raise ValueError(f"samples must be between 2 and 64, got {samples}")
        xs = np.rint(np.linspace(x1, x2, int(samples))).astype(int)
        ys = np.rint(np.linspace(y1, y2, int(samples))).astype(int)
        record("intensity_profile", (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        return {
            "from": [int(xs[0]), int(ys[0])],
            "to": [int(xs[-1]), int(ys[-1])],
            "values": [_round(v) for v in pixels[ys, xs]],
        }

    return {
        "crop_stats": crop_stats,
        "symmetry_diff": symmetry_diff,
        "threshold_regions": threshold_regions,
        "window": window,
        "intensity_profile": intensity_profile,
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
            f"the cell rebinds {', '.join(sorted(rebound))}: img and the helpers ({', '.join(HELPER_PARAMETERS)}) "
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


def _literal(node: ast.AST) -> int | float | None:
    """The value of a numeric literal, optionally signed or combined with +, -, *, / and // on literals; None
    otherwise."""
    if isinstance(node, ast.Constant):
        value = node.value
        return value if isinstance(value, int | float) and not isinstance(value, bool) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        value = _literal(node.operand)
        return None if value is None else (-value if isinstance(node.op, ast.USub) else value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.FloorDiv):
        left, right = _literal(node.left), _literal(node.right)
        if left is None or right is None or (isinstance(node.op, ast.Div | ast.FloorDiv) and right == 0):
            return None
        operations = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b}
        operations.update({ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b})
        return operations[type(node.op)](left, right)
    return None


def _always_run_nodes(tree: ast.Module) -> list[ast.AST]:
    nodes, stack = [], [tree]
    while stack:
        node = stack.pop()
        nodes.append(node)
        if isinstance(node, _ALWAYS_RUN) or (isinstance(node, ast.Compare) and len(node.ops) == 1):
            stack.extend(ast.iter_child_nodes(node))
    return nodes


def _call_arguments(call: ast.Call, parameters: tuple[str, ...]) -> dict[str, ast.AST] | None:
    if len(call.args) > len(parameters) or any(isinstance(a, ast.Starred) for a in call.args):
        return None
    arguments = dict(zip(parameters, call.args, strict=False))
    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg not in parameters or keyword.arg in arguments:
            return None
        arguments[keyword.arg] = keyword.value
    return arguments


def _literal_box(nodes: list[ast.AST], shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    values = [_literal(node) for node in nodes]
    if len(values) != 4 or None in values:
        return None
    try:
        return _require_box(tuple(values), shape)
    except ValueError:
        return None


def _helper_regions(
    call: ast.Call, frame: dict, shape: tuple[int, int]
) -> tuple[list[tuple[str, tuple[int, int, int, int]]], bool]:
    """A literal helper call's regions, and whether it is the whole-image ``symmetry_diff()``."""
    tool = call.func.id
    arguments = _call_arguments(call, HELPER_PARAMETERS[tool])
    if arguments is None:
        return [], False
    corners = [arguments.get(name) for name in ("x1", "y1", "x2", "y2")]
    if tool == "symmetry_diff" and not arguments:
        return [], True
    if tool in ("crop_stats", "symmetry_diff"):
        box = _literal_box(corners, shape) if None not in corners else None
        if box is None:
            return [], False
        if tool == "crop_stats":
            return [(tool, box)], False
        try:
            return [(tool, box), (tool, mirror_box(box, frame, shape))], False
        except ValueError:
            return [], False
    if tool == "intensity_profile":
        ends = [_literal(node) for node in corners] if None not in corners else [None]
        if None in ends:
            return [], False
        x1, y1, x2, y2 = ends
        if not (0 <= x1 < shape[1] and 0 <= x2 < shape[1] and 0 <= y1 < shape[0] and 0 <= y2 < shape[0]):
            return [], False
        x1, y1, x2, y2 = (int(np.rint(v)) for v in ends)
        return [(tool, (min(x1, x2), min(y1, y2), max(x1, x2) + 1, max(y1, y2) + 1))], False
    box_node = arguments.get("box")
    if not isinstance(box_node, ast.Tuple | ast.List):
        return [], False
    box = _literal_box(list(box_node.elts), shape)
    return ([(tool, box)] if box is not None else []), False


def _slice_region(node: ast.Subscript, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """The region of ``img[...]`` whose bounds are integer literals or omitted."""
    parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    if len(parts) > 2:
        return None
    key = []
    for part in parts:
        if isinstance(part, ast.Slice):
            bounds = [None if b is None else _literal(b) for b in (part.lower, part.upper, part.step)]
            given = [b for b, n in zip(bounds, (part.lower, part.upper, part.step), strict=True) if n is not None]
            if not all(isinstance(b, int) for b in given) or bounds[2] == 0:
                return None
            key.append(slice(*bounds))
        else:
            index = _literal(part)
            if not isinstance(index, int) or not -shape[len(key)] <= index < shape[len(key)]:
                return None
            key.append(index)
    return region_of_key(tuple(key), shape)


def credited_regions(code: str, frame: dict, shape: tuple[int, int]) -> StaticCredit:
    """The regions credited to ``code`` from its source alone: ``img`` subscripts with literal bounds and helper calls
    with literal region arguments, in statements that always run once the cell runs to its end. Computed bounds, loops,
    comprehensions, branches, function bodies and calls through other names earn nothing, and so does every region of
    a cell that rebinds ``img`` or a helper name."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return StaticCredit((), False)
    if _bound_names(tree) & PROTECTED_NAMES:
        return StaticCredit((), False)
    found: list[tuple[int, int, str, tuple[int, int, int, int]]] = []
    bilateral = False
    for node in _always_run_nodes(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in HELPER_PARAMETERS:
            regions, whole = _helper_regions(node, frame, shape)
            bilateral |= whole
            found.extend((node.lineno, node.col_offset, tool, box) for tool, box in regions)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id == "img"
        ):
            region = _slice_region(node, shape)
            if region is not None:
                found.append((node.lineno, node.col_offset, "slice", region))
    found.sort(key=lambda item: item[:2])
    return StaticCredit(tuple((tool, box) for _, _, tool, box in found[:CREDITED_REGIONS_PER_CELL]), bilateral)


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


def build_namespace(pixels: np.ndarray, frame: dict, record: Record) -> dict:
    allowed = {k: v for k, v in vars(builtins).items() if k not in FORBIDDEN_NAMES and not k.startswith("_")}
    allowed.update({"__import__": _guarded_import, "__name__": "cell"})
    return {
        "__builtins__": allowed,
        "__name__": "cell",
        "np": numpy_allowlist(),
        "img": InspectedImage(pixels, record),
        **build_helpers(pixels, frame, record),
    }


def describe_cell_error(exc: BaseException) -> str:
    """``Error (line N): Type: message``, the line being the deepest frame inside the cell."""
    lines = [frame.lineno for frame in traceback.extract_tb(exc.__traceback__) if frame.filename == CELL_NAME]
    if isinstance(exc, SyntaxError) and exc.filename == CELL_NAME:
        lines.append(exc.lineno)
    where = f" (line {lines[-1]})" if lines else ""
    return f"Error{where}: {''.join(traceback.format_exception_only(exc)).strip()}"


def _box_json(box: tuple[int, int, int, int] | None) -> list[int] | None:
    return None if box is None else [int(v) for v in box]


def main() -> None:
    """The sandbox program: stdin carries the nonce line, then the cell's source."""
    nonce, _, code = sys.stdin.read().partition("\n")
    frame = json.loads(Path(FRAME_FILE).read_text())
    height, width = frame["shape"]
    raw = np.frombuffer(base64.b64decode(Path(IMAGE_FILE).read_text()), np.uint8)
    pixels = (raw.reshape(height, width) / np.float32(255)).astype(np.float32)
    pixels.flags.writeable = False
    regions: list[dict] = []
    namespace = build_namespace(pixels, frame, lambda tool, box: regions.append({"tool": tool, "box": box}))
    refusal = find_forbidden_construct(code)
    ok = refusal is None
    if refusal is not None:
        sys.stdout.write(f"Error: {refusal}\n")
    else:
        try:
            exec(compile(code, CELL_NAME, "exec"), namespace)
        except BaseException as exc:  # the cell's failure is what the model reads, never the runner's
            ok = False
            sys.stdout.write(describe_cell_error(exc) + "\n")
    log = {"ok": ok, "regions": [{"tool": r["tool"], "box": _box_json(r["box"])} for r in regions]}
    sys.stdout.write(f"\n{nonce}\n{json.dumps(log)}\n")
    if not ok:
        sys.exit(CELL_FAILED_EXIT)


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


def parse_cell_output(stdout: str, nonce: str) -> CellOutcome | None:
    """The cell's outcome from a run's stdout, or None when the run ended before printing its region log."""
    head, separator, tail = stdout.rpartition(f"\n{nonce}\n")
    if not separator:
        return None
    try:
        log = json.loads(tail)
    except json.JSONDecodeError:
        return None
    regions = tuple((r["tool"], None if r["box"] is None else tuple(r["box"])) for r in log["regions"])
    return CellOutcome(head.strip("\n") or NO_OUTPUT, bool(log["ok"]), regions)
