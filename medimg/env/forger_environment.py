"""The Forger's lesion programs: one synth_lib primitive (or a sham) as JSON, parsed against exact key sets and
ranges, rendered on a clean IXI-train slice behind synth_lib's validity gate, placed in its proposal cell, and given a
tool-visibility certificate. Parse, render and gate failures share one coded :class:`synth_lib.Failure` taxonomy.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from medimg.env import rewards, synth_lib, tools
from medimg.env.synth_lib import Failure, Forgery, RenderError

SHAM = "none"
PRIMITIVES = ("focal", "ring", "subtle", "multifocal")
# Program ranges; signed fields bound their magnitude.
RADIUS = (6.0, 60.0)
CONTRAST = (1.4, 5.0)
ELONGATION = (1.0, 2.0)
IRREGULARITY = (0.0, 0.5)
RIM_WIDTH = (2.0, 8.0)
RIM_CONTRAST = (synth_lib.MIN_RIM_CONTRAST, 6.0)
CORE_CONTRAST = (0.0, 6.0)
COUNT = (2, 5)
EDEMA_WIDTH = (4.0, 24.0)
EDEMA_CONTRAST = (1.0, 3.0)
# A placement names one cell ``c<row><col>`` of a PLACEMENT_GRID x PLACEMENT_GRID grid over the brain's bounding box.
PLACEMENT_GRID = 6
# A multifocal program's radius is the top of its lesions' radius range, which spans down to this share of it.
MULTIFOCAL_SPAN = 0.7
# The proposal's cells: kind (primitive, optionally with edema) x contrast tier x size tier. A tier's range is what
# the sampler draws from; cell_of splits a program's contrast at CONTRAST_SPLIT and its radius at SIZE_SPLIT.
KINDS = ("focal", "ring", "subtle", "multifocal", "focal+edema", "ring+edema")
CONTRAST_TIERS = {
    "focal": {"low": (1.4, 3.2), "high": (3.2, 5.0)},
    "multifocal": {"low": (1.4, 3.2), "high": (3.2, 5.0)},
    "subtle": {"low": (synth_lib.SUBTLE_CONTRAST[0], 2.15), "high": (2.15, synth_lib.SUBTLE_CONTRAST[1])},
    "ring": {"low": (synth_lib.MIN_RIM_CONTRAST, 3.8), "high": (3.8, 6.0)},
}
CONTRAST_SPLIT = {primitive: tiers["high"][0] for primitive, tiers in CONTRAST_TIERS.items()}
# The large tier reaches NOVA's median gold box (about 5 percent of the frame) from a radius near 45.
SIZE_TIERS = {"small": (6.0, 12.0), "large": (30.0, 60.0)}
SIZE_SPLIT = 18.0
CELLS = tuple(f"{kind}/{contrast}/{size}" for kind in KINDS for contrast in ("low", "high") for size in SIZE_TIERS)
# A gold box is certified when one of focal_anomalies' default candidates overlaps it by this share of the smaller.
CERTIFY_OVERLAP = 0.5

_FENCED_JSON = re.compile(r"```json\s*(.*?)```", re.DOTALL)
_PLACEMENT = re.compile(rf"c([0-{PLACEMENT_GRID - 1}])([0-{PLACEMENT_GRID - 1}])")
_SHAPE_KEYS = {"type", "placement", "radius", "elongation", "irregularity"}
_KEYS = {
    SHAM: ({"type"}, set()),
    "focal": (_SHAPE_KEYS | {"contrast"}, {"edema"}),
    "ring": (_SHAPE_KEYS | {"rim"}, {"edema"}),
    "subtle": (_SHAPE_KEYS | {"contrast"}, set()),
    "multifocal": (_SHAPE_KEYS | {"contrast", "count"}, set()),
}


@dataclass(frozen=True)
class Rim:
    width: float
    contrast: float
    core_contrast: float


@dataclass(frozen=True)
class Edema:
    width: float
    contrast: float


@dataclass(frozen=True)
class LesionProgram:
    """One render request. ``type`` is a primitive or SHAM, which carries no other field; ``rim`` belongs to a ring,
    ``count`` to multifocal, ``edema`` (optional) to focal and ring."""

    type: str
    placement: str | None = None
    radius: float | None = None
    contrast: float | None = None
    elongation: float | None = None
    irregularity: float | None = None
    rim: Rim | None = None
    count: int | None = None
    edema: Edema | None = None

    def to_json(self) -> dict[str, Any]:
        required, optional = _KEYS[self.type]
        fields = {
            "type": self.type,
            "placement": self.placement,
            "radius": self.radius,
            "contrast": self.contrast,
            "elongation": self.elongation,
            "irregularity": self.irregularity,
            "rim": None if self.rim is None else vars(self.rim),
            "count": self.count,
            "edema": None if self.edema is None else vars(self.edema),
        }
        return {key: fields[key] for key in sorted(required | (optional & {k for k, v in fields.items() if v}))}


@dataclass(frozen=True)
class Render:
    """A gated render: the uint8 ``image``, its gold ``boxes`` as [x, y, w, h] (the row format), the ``verdict``
    (None for a sham, which the gate would refuse as lesion-free) and the ``forgery``."""

    image: np.ndarray
    boxes: list[list[int]]
    verdict: synth_lib.Verdict | None
    forgery: Forgery


class ProgramError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


def _number(payload: dict, key: str, bounds: tuple[float, float], signed: bool = False) -> float:
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ProgramError("bad_value", f"{key} must be a number, got {value!r}")
    # NaN fails the comparison too.
    if not bounds[0] <= (abs(value) if signed else value) <= bounds[1]:
        raise ProgramError("bad_value", f"{key} {value} lies outside {bounds}{' in magnitude' if signed else ''}")
    return float(value)


def _object(payload: dict, key: str, keys: set[str]) -> dict:
    value = payload[key]
    if not isinstance(value, dict) or set(value) != keys:
        raise ProgramError("bad_keys", f"{key} must be an object with exactly the keys {sorted(keys)}, got {value!r}")
    return value


def read_program(payload: Any) -> LesionProgram:
    """The program a JSON object states: exactly its type's keys, finite numbers in range. Raises ProgramError."""
    if not isinstance(payload, dict) or payload.get("type") not in _KEYS:
        raise ProgramError("bad_keys", f"a program is an object whose type is one of {sorted(_KEYS)}")
    kind = payload["type"]
    required, optional = _KEYS[kind]
    if not required <= set(payload) <= required | optional:
        raise ProgramError(
            "bad_keys", f"a {kind} program has the keys {sorted(required)}, optionally {sorted(optional)}"
        )
    if kind == SHAM:
        return LesionProgram(SHAM)
    placement = payload["placement"]
    if placement is not None and (not isinstance(placement, str) or not _PLACEMENT.fullmatch(placement)):
        raise ProgramError("bad_value", f"placement is null or a grid cell c<row><col>, got {placement!r}")
    radius = _number(payload, "radius", RADIUS)
    rim = None
    if kind == "ring":
        fields = _object(payload, "rim", {"width", "contrast", "core_contrast"})
        rim = Rim(
            _number(fields, "width", RIM_WIDTH),
            _number(fields, "contrast", RIM_CONTRAST, signed=True),
            _number(fields, "core_contrast", CORE_CONTRAST, signed=True),
        )
        if rim.width >= radius / 2:
            raise ProgramError("bad_value", f"rim width {rim.width} leaves no core inside radius {radius}")
    count = None
    if kind == "multifocal":
        count = payload["count"]
        if isinstance(count, bool) or not isinstance(count, int) or not COUNT[0] <= count <= COUNT[1]:
            raise ProgramError("bad_value", f"count must be an integer in {COUNT}, got {count!r}")
    edema = None
    if "edema" in payload:
        fields = _object(payload, "edema", {"width", "contrast"})
        edema = Edema(_number(fields, "width", EDEMA_WIDTH), _number(fields, "contrast", EDEMA_CONTRAST, signed=True))
    contrast_range = synth_lib.SUBTLE_CONTRAST if kind == "subtle" else CONTRAST
    return LesionProgram(
        kind,
        placement=placement,
        radius=radius,
        contrast=None if kind == "ring" else _number(payload, "contrast", contrast_range, signed=True),
        elongation=_number(payload, "elongation", ELONGATION),
        irregularity=_number(payload, "irregularity", IRREGULARITY),
        rim=rim,
        count=count,
        edema=edema,
    )


def parse_program(text: str) -> LesionProgram | Failure:
    """The program in the last fenced ```json block of ``text``, or the coded Failure (``no_program``, ``bad_json``,
    ``bad_keys``, ``bad_value``) that refuses it."""
    blocks = _FENCED_JSON.findall(text)
    if not blocks:
        return Failure(None, "no_program", "no fenced ```json block")
    try:
        payload = json.loads(blocks[-1])
    except json.JSONDecodeError as error:
        return Failure(None, "bad_json", str(error))
    try:
        return read_program(payload)
    except ProgramError as error:
        return Failure(None, error.code, str(error))


def cell_of(program: LesionProgram) -> str | None:
    """The proposal cell ``kind/contrast/size`` of a lesion program; None for a sham."""
    if program.type == SHAM:
        return None
    kind = program.type + ("+edema" if program.edema else "")
    strength = abs(program.rim.contrast if program.rim else program.contrast)
    contrast = "high" if strength >= CONTRAST_SPLIT[program.type] else "low"
    return f"{kind}/{contrast}/{'large' if program.radius >= SIZE_SPLIT else 'small'}"


def render_seed(slice_id: str, program: LesionProgram, seed: int) -> int:
    """The render's RNG seed, a stable hash of the slice, the program and ``seed``."""
    key = json.dumps([slice_id, program.to_json(), seed], sort_keys=True)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def placement_region(placement: str, brain: np.ndarray) -> np.ndarray:
    """The pixels of grid cell ``placement`` over the bounding box of ``brain``."""
    row, col = (int(index) for index in _PLACEMENT.fullmatch(placement).groups())
    ys, xs = np.nonzero(brain)
    y_edges = np.linspace(ys.min(), ys.max() + 1, PLACEMENT_GRID + 1)
    x_edges = np.linspace(xs.min(), xs.max() + 1, PLACEMENT_GRID + 1)
    grid_y, grid_x = np.mgrid[0 : brain.shape[0], 0 : brain.shape[1]]
    return (
        (grid_y >= y_edges[row]) & (grid_y < y_edges[row + 1]) & (grid_x >= x_edges[col]) & (grid_x < x_edges[col + 1])
    )


def _draw(program: LesionProgram, image: np.ndarray, anatomy: synth_lib.Anatomy, rng: np.random.Generator) -> Forgery:
    region = None if program.placement is None else placement_region(program.placement, anatomy.brain)
    shape = {"elongation": program.elongation, "irregularity": program.irregularity, "region": region}
    if program.type == "focal":
        forgery = synth_lib.add_focal_lesion(
            image, anatomy, rng, radius=program.radius, contrast=program.contrast, **shape
        )
    elif program.type == "ring":
        rim = program.rim
        forgery = synth_lib.add_ring_lesion(
            image,
            anatomy,
            rng,
            radius=program.radius,
            rim_width=rim.width,
            rim_contrast=rim.contrast,
            core_contrast=rim.core_contrast,
            **shape,
        )
    elif program.type == "subtle":
        forgery = synth_lib.add_subtle_patch(
            image, anatomy, rng, radius=program.radius, contrast=program.contrast, **shape
        )
    else:
        forgery = synth_lib.add_multifocal(
            image,
            anatomy,
            rng,
            count=program.count,
            radius_range=(max(RADIUS[0], MULTIFOCAL_SPAN * program.radius), program.radius),
            contrast=program.contrast,
            **shape,
        )
    if program.edema:
        forgery = synth_lib.apply_edema_halo(
            forgery, anatomy, rng, width=program.edema.width, contrast=program.edema.contrast
        )
    return forgery


def render_program(
    program: LesionProgram, image: np.ndarray, anatomy: synth_lib.Anatomy, slice_id: str, seed: int
) -> Render | Failure:
    """``program`` on the slice, bit-deterministic under (``slice_id``, ``program``, ``seed``). A lesion render that
    synth_lib cannot make or its gate refuses comes back as the coded Failure, never as a render."""
    rng = np.random.default_rng(render_seed(slice_id, program, seed))
    if program.type == SHAM:
        sham = synth_lib.render_sham(image, anatomy, rng)
        return Render(sham.image, [], None, sham)
    try:
        forgery = _draw(program, image, anatomy, rng)
    except RenderError as error:
        return Failure(None, error.code, str(error))
    verdict = synth_lib.assess_validity(forgery.image, anatomy, forgery.weights, forgery.parts)
    if not verdict.valid:
        return verdict.failures[0]
    boxes = [[int(x1), int(y1), int(x2 - x1), int(y2 - y1)] for x1, y1, x2, y2 in forgery.boxes]
    return Render(forgery.image, boxes, verdict, forgery)


def certify_visibility(image: np.ndarray, boxes: list[list[int]]) -> list[bool]:
    """Per gold box ([x, y, w, h]): whether the sandbox's ``focal_anomalies()``, run with its defaults on ``image``,
    returns a candidate overlapping it by CERTIFY_OVERLAP of the smaller box's area."""
    pixels = (image / np.float32(255)).astype(np.float32)
    frame = {**rewards.panel_frame(rewards.build_anatomy(image)), "shape": list(image.shape)}
    found = tools.build_helpers(pixels, frame, tools.RegionLog())["focal_anomalies"]()
    candidates = np.array([c["box"] for c in found["candidates"]], float).reshape(-1, 4)
    gold = rewards.xywh_to_xyxy(boxes)
    if not len(gold) or not len(candidates):
        return [False] * len(gold)
    smaller = np.minimum(rewards.box_area(candidates)[:, None], rewards.box_area(gold)[None, :])
    overlap = rewards.box_intersection(candidates, gold) >= CERTIFY_OVERLAP * smaller
    return [bool(hit) for hit in overlap.any(axis=0)]
