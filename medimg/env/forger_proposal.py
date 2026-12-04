"""The Forger's proposal over lesion cells: the tool-regret utility U = 4 S_t (1 - S_t) (1 - S_d) of each cell from
probe counts, the fitted distribution q (a softmax of U with a uniform floor, a per-kind quota, and cells the gate rarely passes
held at zero), and the draw of a lesion program from a cell for one slice.
"""

import collections
from dataclasses import dataclass

import numpy as np

from medimg.env.forger_environment import (
    CELLS,
    CONTRAST_TIERS,
    ELONGATION,
    KINDS,
    SIZE_TIERS,
    Edema,
    LesionProgram,
    Rim,
)

TEMPERATURE = 0.1
UNIFORM_FLOOR = 0.2
KIND_QUOTA = 0.08
MIN_ACCEPTANCE = 0.3
# On T1, a focal, subtle or multifocal lesion is dark with this probability and bright otherwise, so dark-on-T1
# lesions (which can read as CSF) make about half of a cell, not all of it.
DARK_ON_T1 = 0.5
# The sampler's ranges inside a cell; the program ranges in forger_environment are wider.
IRREGULARITY = (0.1, 0.45)
RIM_WIDTH = (2.0, 6.0)
# A ring is bright-rimmed on T1 (enhancing, as on T1c) and dark-rimmed around a bright core on T2.
CORE_CONTRAST = {"T1": (-1.0, 0.5), "T2": (2.5, 4.5)}
EDEMA_WIDTH = (8.0, 16.0)
# Edema is bright on T2 and dark on T1.
EDEMA_CONTRAST = {"T1": (-1.8, -1.2), "T2": (1.8, 2.6)}
COUNT = (2, 5)


@dataclass(frozen=True)
class CellCounts:
    """One cell's probe counts: solved over played episodes with tools and without, the share of its draws the gate
    accepted, and the share of its accepted renders' gold boxes the certificate passed. The certificate is logged
    only: focal_anomalies' fixed patch misses lesions far larger than it, so it is no test of visibility."""

    tools_solved: int
    tools_episodes: int
    direct_solved: int
    direct_episodes: int
    acceptance: float
    certified: float

    @property
    def tools_rate(self) -> float:
        return (self.tools_solved + 1) / (self.tools_episodes + 2)

    @property
    def direct_rate(self) -> float:
        return (self.direct_solved + 1) / (self.direct_episodes + 2)


def tool_regret_utility(tools_rate: float, direct_rate: float) -> float:
    """U = 4 S_t (1 - S_t) (1 - S_d): zero when the tool path always or never solves and when the direct reading
    solves, largest at S_t = 0.5, S_d = 0."""
    return 4 * tools_rate * (1 - tools_rate) * (1 - direct_rate)


def kind_of(cell: str) -> str:
    return cell.split("/")[0]


def is_eligible(counts: CellCounts) -> bool:
    return counts.acceptance >= MIN_ACCEPTANCE


def fit_proposal(counts: dict[str, CellCounts]) -> dict[str, float]:
    """q over CELLS: (1 - UNIFORM_FLOOR) softmax(U / TEMPERATURE) + UNIFORM_FLOOR uniform over the eligible cells
    (a cell the probe never played, or one under MIN_ACCEPTANCE, gets 0), U from Beta(1, 1)
    posterior means. Every kind with an eligible cell is then raised to KIND_QUOTA of the mass, taken from the
    other kinds' mass above the floor, so no eligible cell falls under UNIFORM_FLOOR / (eligible cells)."""
    eligible = [cell for cell in CELLS if cell in counts and is_eligible(counts[cell])]
    if not eligible:
        raise ValueError("no cell passes the acceptance floor: the probe leaves nothing to propose")
    utility = np.array([tool_regret_utility(counts[c].tools_rate, counts[c].direct_rate) for c in eligible])
    soft = np.exp((utility - utility.max()) / TEMPERATURE)
    floor = UNIFORM_FLOOR / len(eligible)
    q = dict(zip(eligible, ((1 - UNIFORM_FLOOR) * soft / soft.sum() + floor).tolist(), strict=True))
    fixed: set[str] = set()
    while True:
        share = collections.Counter()
        for cell, value in q.items():
            share[kind_of(cell)] += value
        short = {kind for kind, value in share.items() if value < KIND_QUOTA - 1e-12} - fixed
        if not short:
            break
        fixed |= short
        deficit = sum(KIND_QUOTA - share[kind] for kind in short)
        excess = {cell: value - floor for cell, value in q.items() if kind_of(cell) not in fixed}
        for cell in q:
            if kind_of(cell) in short:
                q[cell] *= KIND_QUOTA / share[kind_of(cell)]
            elif cell in excess:
                q[cell] -= deficit * excess[cell] / sum(excess.values())
    return {cell: q.get(cell, 0.0) for cell in CELLS}


def normalised_entropy(q: dict[str, float]) -> float:
    """H(q) over log of the number of cells q may draw; 1 for uniform over them."""
    mass = np.array([v for v in q.values() if v > 0])
    return float(-(mass * np.log(mass)).sum() / np.log(len(mass))) if len(mass) > 1 else 0.0


def kind_shares(q: dict[str, float]) -> dict[str, float]:
    return {kind: sum(v for c, v in q.items() if kind_of(c) == kind) for kind in KINDS}


def sample_cell(q: dict[str, float], rng: np.random.Generator) -> str:
    return CELLS[rng.choice(len(CELLS), p=np.array([q[cell] for cell in CELLS]))]


def sample_program(cell: str, sequence: str, rng: np.random.Generator) -> LesionProgram:
    """A program of ``cell`` for a slice of ``sequence`` (T1 or T2), every parameter uniform in the cell's ranges."""
    kind, contrast_tier, size_tier = cell.split("/")
    primitive = kind.removesuffix("+edema")
    u = rng.uniform
    radius = u(*SIZE_TIERS[size_tier])
    strength = u(*CONTRAST_TIERS[primitive][contrast_tier])
    shape = {"radius": radius, "elongation": u(ELONGATION[0], 1.6), "irregularity": u(*IRREGULARITY)}
    edema = Edema(u(*EDEMA_WIDTH), u(*EDEMA_CONTRAST[sequence])) if kind.endswith("+edema") else None
    if primitive == "ring":
        width = u(RIM_WIDTH[0], min(RIM_WIDTH[1], radius / 2))
        rim = Rim(width, strength if sequence == "T1" else -strength, u(*CORE_CONTRAST[sequence]))
        return LesionProgram("ring", rim=rim, edema=edema, **shape)
    dark = sequence == "T1" and rng.random() < DARK_ON_T1
    contrast = -strength if dark else strength
    count = int(rng.integers(COUNT[0], COUNT[1] + 1)) if primitive == "multifocal" else None
    return LesionProgram(primitive, contrast=contrast, count=count, edema=edema, **shape)
