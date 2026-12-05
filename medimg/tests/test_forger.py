"""The Forger's programs, renders, certificate, proposal, probe read-out, builders and arm configs, on synthetic brain
slices: ``python -m pytest medimg/tests/test_forger.py -q`` from the repository root."""

import json
import pathlib

import numpy as np
import pytest
import yaml
from PIL import Image

from medimg.data import build_forged
from medimg.env import forger_environment, forger_proposal, rewards, synth_lib
from medimg.env.forger_environment import (
    CELLS,
    SHAM,
    LesionProgram,
    Render,
    cell_of,
    certify_visibility,
    parse_program,
    read_program,
    render_program,
)
from medimg.env.forger_proposal import CellCounts, fit_proposal, tool_regret_utility
from medimg.env.synth_lib import Failure
from medimg.eval import contract, eval_set, forger_probe
from medimg.tests.brains import HEAD_RADIUS, with_ventricles

TERMS = contract.load()
DEV = contract.read_ids(TERMS["splits"]["dev_patients"])
TEST = contract.read_ids(TERMS["splits"]["test_patients"])
ARMS = pathlib.Path(__file__).parents[2] / "examples/grpo/environmental/medimg"
SHAPE = {"placement": None, "radius": 10.0, "elongation": 1.3, "irregularity": 0.3}
CANONICAL = [
    {"type": SHAM},
    {"type": "focal", **SHAPE, "contrast": -3.0},
    {"type": "focal", **SHAPE, "contrast": 3.0, "edema": {"width": 12.0, "contrast": 2.2}},
    {"type": "ring", **SHAPE, "radius": 14.0, "rim": {"width": 4.0, "contrast": 5.0, "core_contrast": -0.5}},
    {
        "type": "ring",
        **SHAPE,
        "radius": 14.0,
        "rim": {"width": 4.0, "contrast": -5.0, "core_contrast": 3.0},
        "edema": {"width": 10.0, "contrast": -1.5},
    },
    {"type": "subtle", **SHAPE, "placement": "c23", "radius": 18.0, "contrast": 2.0},
    {"type": "multifocal", **SHAPE, "contrast": -3.0, "count": 3},
]


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    return with_ventricles(25)


@pytest.fixture(scope="module")
def anatomy(image) -> synth_lib.Anatomy:
    return synth_lib.build_anatomy(image, HEAD_RADIUS < 0.85, "T1")


def fenced(payload) -> str:
    return f"Here is the lesion.\n```json\n{json.dumps(payload)}\n```"


def edit(base: dict, **changes) -> dict:
    out = {**base, **changes}
    return {k: v for k, v in out.items() if v is not ...}


# 1. Parsing


@pytest.mark.parametrize("payload", CANONICAL, ids=lambda p: p["type"] + ("+edema" if "edema" in p else ""))
def test_every_canonical_program_parses_and_round_trips(payload):
    program = parse_program(fenced(payload))
    assert isinstance(program, LesionProgram) and program.type == payload["type"]
    assert program.to_json() == payload
    assert parse_program(fenced(program.to_json())) == program


FOCAL, RING, MULTI, SUBTLE = CANONICAL[1], CANONICAL[3], CANONICAL[6], CANONICAL[5]


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("no program here", "no_program"),
        ("```json\n{radius: 10}\n```", "bad_json"),
        (fenced(edit(FOCAL, colour="red")), "bad_keys"),
        (fenced(edit(FOCAL, centre=[200, 200])), "bad_keys"),
        (fenced(edit(FOCAL, placement=[2, 3])), "bad_value"),
        (fenced(edit(FOCAL, placement="c66")), "bad_value"),
        (fenced(edit(FOCAL, radius="10")), "bad_value"),
        (fenced(edit(FOCAL, radius=True)), "bad_value"),
        (fenced(edit(FOCAL, radius=float("nan"))), "bad_value"),
        (fenced(edit(FOCAL, radius=float("inf"))), "bad_value"),
        (fenced(edit(FOCAL, radius=61.0)), "bad_value"),
        (fenced(edit(FOCAL, radius=5.0)), "bad_value"),
        (fenced(edit(FOCAL, contrast=1.2)), "bad_value"),
        (fenced(edit(FOCAL, contrast=-5.5)), "bad_value"),
        (fenced(edit(SUBTLE, contrast=1.7)), "bad_value"),
        (fenced(edit(SUBTLE, contrast=2.6)), "bad_value"),
        (fenced(edit(FOCAL, rim=RING["rim"])), "bad_keys"),
        (fenced(edit(FOCAL, count=3)), "bad_keys"),
        (fenced(edit(MULTI, count=...)), "bad_keys"),
        (fenced(edit(MULTI, count=6)), "bad_value"),
        (fenced(edit(MULTI, count=3.0)), "bad_value"),
        (fenced(edit(RING, rim=...)), "bad_keys"),
        (fenced(edit(RING, contrast=3.0)), "bad_keys"),
        (fenced(edit(RING, rim={**RING["rim"], "contrast": 1.5})), "bad_value"),
        (fenced(edit(RING, rim={**RING["rim"], "contrast": -1.5})), "bad_value"),
        (fenced(edit(RING, rim={**RING["rim"], "width": 7.0})), "bad_value"),
        (fenced(edit(RING, rim={**RING["rim"], "extra": 1})), "bad_keys"),
        (fenced(edit(SUBTLE, edema={"width": 10.0, "contrast": 2.0})), "bad_keys"),
        (fenced(edit(FOCAL, edema={"width": 10.0, "contrast": 4.0})), "bad_value"),
        (fenced({"type": SHAM, "radius": 10.0}), "bad_keys"),
        (fenced({"type": "glioma", **SHAPE, "contrast": 3.0}), "bad_keys"),
        (fenced([FOCAL]), "bad_keys"),
    ],
)
def test_a_malformed_program_is_refused_with_its_code(text, code):
    failure = parse_program(text)
    assert isinstance(failure, Failure) and failure.code == code, failure


def test_the_last_fenced_block_is_the_program():
    assert parse_program(fenced(FOCAL) + "\n" + fenced(SUBTLE)).type == "subtle"


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("sequence", ["T1", "T2"])
def test_every_sampled_program_parses_back_into_its_cell(cell, sequence):
    rng = np.random.default_rng(0)
    for _ in range(20):
        program = forger_proposal.sample_program(cell, sequence, rng)
        assert cell_of(program) == cell
        assert read_program(json.loads(json.dumps(program.to_json()))) == program


def test_rings_are_bright_rimmed_on_t1_and_dark_rimmed_around_a_bright_core_on_t2():
    rng = np.random.default_rng(0)
    for _ in range(20):
        t1 = forger_proposal.sample_program("ring/high/small", "T1", rng).rim
        t2 = forger_proposal.sample_program("ring/high/small", "T2", rng).rim
        assert t1.contrast > 0 and t2.contrast < 0 < t2.core_contrast


def test_t1_lesions_are_dark_about_half_the_time_and_t2_lesions_never():
    rng = np.random.default_rng(0)
    t1 = [forger_proposal.sample_program("focal/low/small", "T1", rng).contrast < 0 for _ in range(400)]
    t2 = [forger_proposal.sample_program("focal/low/small", "T2", rng).contrast < 0 for _ in range(100)]
    assert 0.4 < np.mean(t1) < 0.6 and not any(t2)


# 2-3. Rendering


def test_rendering_is_deterministic_under_slice_program_and_seed(image, anatomy):
    program = read_program(FOCAL)
    first, again = (render_program(program, image, anatomy, "ixi/train/a.png", 3) for _ in range(2))
    assert isinstance(first, Render)
    assert np.array_equal(first.image, again.image) and first.boxes == again.boxes
    for other in (
        render_program(program, image, anatomy, "ixi/train/a.png", 4),
        render_program(program, image, anatomy, "ixi/train/b.png", 3),
    ):
        assert not np.array_equal(first.image, other.image)


def test_a_gate_failure_is_a_coded_failure_and_no_render(image, anatomy):
    """A dark rim at the floor around a bright core: synth_lib renders it, the gate refuses its faint rim."""
    faint = read_program(edit(RING, rim={"width": 4.0, "contrast": -1.6, "core_contrast": 5.0}))
    result = render_program(faint, image, anatomy, "ixi/train/a.png", 0)
    assert isinstance(result, Failure) and result.code == "low_rim_cnr"


def test_a_render_error_is_a_coded_failure(image, anatomy):
    """A placement cell at the corner of the brain's bounding box holds no parenchyma deep enough to seat a lesion."""
    corner = read_program(edit(FOCAL, placement="c00", radius=20.0))
    result = render_program(corner, image, anatomy, "ixi/train/a.png", 0)
    assert isinstance(result, Failure) and result.code == "cannot_seat"


def test_a_placement_confines_the_lesion_to_its_grid_cell(image, anatomy):
    for placement in ("c13", "c42", "c24"):
        region = forger_environment.placement_region(placement, anatomy.brain)
        render = render_program(read_program(edit(FOCAL, placement=placement)), image, anatomy, "s", 0)
        x, y, w, h = render.boxes[0]
        assert region[y + h // 2, x + w // 2], placement


def test_forge_writes_no_row_when_every_program_fails(image, anatomy, monkeypatch):
    faint = read_program(edit(RING, rim={"width": 4.0, "contrast": -1.6, "core_contrast": 5.0}))
    monkeypatch.setattr(build_forged, "sample_program", lambda cell, sequence, rng: faint)
    forger_slice = build_forged.ForgerSlice(image, anatomy.brain, "T1", "ixi/train/a.png")
    attempts = build_forged.forge(forger_slice, anatomy, "ring/low/small", np.random.default_rng(0), 0, 3)
    assert attempts.render is None and attempts.program is None
    assert attempts.tried == 3 and attempts.failures == {"low_rim_cnr": 3}


# 4-5. Boxes and shams under the localiser's grading


def perfect_answer(boxes: np.ndarray) -> rewards.Answer:
    return rewards.Answer(boxes.astype(float), np.ones(len(boxes)), True)


@pytest.mark.parametrize("payload", CANONICAL[1:], ids=lambda p: p["type"] + ("+edema" if "edema" in p else ""))
def test_row_boxes_grade_a_perfect_answer_one_and_a_shifted_one_zero(image, anatomy, payload):
    render = render_program(read_program(payload), image, anatomy, "ixi/train/a.png", 1)
    gold = rewards.xywh_to_xyxy(render.boxes)
    tight = []
    for mask in render.forgery.masks:
        ys, xs = np.nonzero(mask)
        tight.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    grade = rewards.build_anatomy(render.image)
    perfect = rewards.score_episode(perfect_answer(np.array(tight)), gold, grade, [], True)
    assert perfect.outcome == 1.0 and perfect.metrics["solve_rate"] == 1.0
    shifted = np.array(tight, float)
    shifted[:, [0, 2]] += (shifted[:, 2] - shifted[:, 0])[:, None]
    assert rewards.score_episode(perfect_answer(shifted), gold, grade, [], True).outcome == 0.0


def test_a_sham_has_no_boxes_and_an_examined_empty_answer_scores_one(image, anatomy):
    sham = render_program(LesionProgram(SHAM), image, anatomy, "ixi/train/a.png", 0)
    assert sham.boxes == [] and sham.verdict is None and not np.array_equal(sham.image, image)
    empty = rewards.Answer(np.zeros((0, 4)), np.zeros(0), True)
    score = rewards.score_episode(empty, rewards.xywh_to_xyxy(sham.boxes), rewards.build_anatomy(sham.image), [], True)
    assert score.outcome == 1.0 and score.metrics["solve_rate"] == 1.0


# 9. Certificate


def test_the_certificate_holds_for_a_strong_lesion_and_fails_at_zero_contrast(image, anatomy):
    for seed in range(3):
        strong = synth_lib.add_focal_lesion(image, anatomy, np.random.default_rng(seed), radius=10.0, contrast=5.0)
        flat = synth_lib.add_focal_lesion(image, anatomy, np.random.default_rng(seed), radius=10.0, contrast=0.0)
        assert synth_lib.assess_validity(flat.image, anatomy, flat.weights, flat.parts).failures[0].code == "low_cnr"
        for forgery, expected in ((strong, True), (flat, False)):
            (x1, y1, x2, y2), *_ = forgery.boxes
            assert certify_visibility(forgery.image, [[x1, y1, x2 - x1, y2 - y1]]) == [expected], (seed, expected)


def test_a_sham_has_nothing_to_certify(image, anatomy):
    assert certify_visibility(image, []) == []


# 8. Utility and proposal


def test_tool_regret_utility_vanishes_where_it_should_and_peaks_at_half():
    for direct in (0.0, 0.3):
        assert tool_regret_utility(0.0, direct) == tool_regret_utility(1.0, direct) == 0.0
    assert tool_regret_utility(0.5, 1.0) == 0.0
    grid = np.linspace(0, 1, 101)
    assert grid[np.argmax([tool_regret_utility(s, 0.0) for s in grid])] == 0.5
    assert tool_regret_utility(0.5, 0.0) == 1.0
    assert tool_regret_utility(0.5, 0.0) > tool_regret_utility(0.5, 0.2) > tool_regret_utility(0.5, 0.6)


def counts(tools=(0, 10), direct=(0, 10), acceptance=0.8, certified=0.8) -> CellCounts:
    return CellCounts(*tools, *direct, acceptance=acceptance, certified=certified)


@pytest.fixture
def planted() -> tuple[dict[str, CellCounts], str, list[str]]:
    """Every cell unsolved with tools, except a best cell solved half the time with tools and never without, a cell
    with an even higher U that the gate rarely passes, and a cell the certificate rarely passes, which stays eligible."""
    table = {cell: counts() for cell in CELLS}
    table["ring/high/small"] = counts(tools=(5, 10))
    table["focal/high/small"] = counts(tools=(10, 20), direct=(0, 40), acceptance=0.2)
    table["subtle/low/small"] = counts(certified=0.0)
    table["multifocal/low/large"] = counts(tools=(9, 10), direct=(9, 10))
    return table, "ring/high/small", ["focal/high/small"]


def test_the_fitted_proposal_favours_the_best_cell_within_floor_quota_and_exclusions(planted):
    table, best, excluded = planted
    q = fit_proposal(table)
    assert set(q) == set(CELLS) and abs(sum(q.values()) - 1) < 1e-9
    assert all(q[cell] == 0.0 for cell in excluded)
    assert q["subtle/low/small"] > 0.0
    assert max(q, key=q.get) == best and q[best] > 0.3
    eligible = [cell for cell in CELLS if cell not in excluded]
    assert all(q[cell] >= 0.2 / len(eligible) - 1e-12 for cell in eligible)
    shares = forger_proposal.kind_shares(q)
    assert all(share >= 0.08 - 1e-9 for share in shares.values()), shares
    assert forger_proposal.normalised_entropy(q) < 0.95


def test_the_quota_takes_mass_only_from_above_the_floor(planted):
    """Without the quota every kind but the best cell's would hold about 3.5 percent; with it each holds 8 percent,
    and the best kind pays for it while its other cells keep the floor."""
    table, best, excluded = planted
    q = fit_proposal(table)
    shares = forger_proposal.kind_shares(q)
    assert all(abs(shares[kind] - forger_proposal.KIND_QUOTA) < 1e-9 for kind in shares if kind != "ring")
    assert abs(shares["ring"] - (1 - 5 * forger_proposal.KIND_QUOTA)) < 1e-9


def test_a_proposal_with_no_eligible_cell_raises():
    with pytest.raises(ValueError, match="nothing to propose"):
        fit_proposal({cell: counts(acceptance=0.1) for cell in CELLS})


# Probe read-out


def record(image: str, gold: list, boxes: list, parsed: bool = True) -> dict:
    return {
        "image": image,
        "gold": gold,
        "parsed": parsed,
        "predictions": [{"box": box, "confidence": 0.9} for box in boxes],
    }


def test_a_record_is_solved_only_when_every_gold_box_and_nothing_else_is_found():
    gold = [[100, 100, 20, 20]]
    assert forger_probe.is_solved(record("a", gold, [[100, 100, 120, 120]]))
    assert not forger_probe.is_solved(record("a", gold, [[100, 100, 20, 20]]))
    assert not forger_probe.is_solved(record("a", gold, [[100, 100, 120, 120], [300, 300, 320, 320]]))
    assert not forger_probe.is_solved(record("a", gold, [[100, 100, 120, 120]], parsed=False))
    assert forger_probe.is_solved(record("a", [], []))
    assert not forger_probe.is_solved(record("a", [], [[1, 1, 9, 9]]))


def test_the_read_out_fits_q_toward_the_cell_the_tools_solve_and_the_direct_reading_does_not():
    gold, hit, miss = [[100, 100, 20, 20]], [[100, 100, 120, 120]], [[300, 300, 320, 320]]
    rows = [
        {"image": f"images/{cell}.png", "forgery": {"cell": cell, "certified": [True, False, False]}} for cell in CELLS
    ]
    rows.append({"image": "images/sham.png", "forgery": {"cell": None}})
    draws = {cell: {"draws": 10, "accepted": 8, "certified": 6} for cell in CELLS}
    best = "focal/high/large"
    tools = [record(f"images/{c}.png", gold, hit if c == best and s < 3 else miss) for c in CELLS for s in range(8)]
    direct = [record(f"images/{c}.png", gold, miss) for c in CELLS for s in range(8)]
    tools += [record("images/sham.png", [], [])] * 8
    direct += [record("images/sham.png", [], miss)] * 8
    result = forger_probe.read_out(rows, draws, tools, direct)
    assert max(result["q"], key=result["q"].get) == best
    assert result["cells"][best]["tools"] == [3, 8] and result["cells"][best]["S_t"] == pytest.approx(0.4)
    assert result["cells"][best]["rho"] == pytest.approx(0.4 - 0.1)
    assert result["cells"][best]["acceptance"] == 0.8
    assert result["cells"][best]["certified_per_box"] == pytest.approx(1 / 3)
    assert result["cells"][best]["certified_per_render"] == 0.75
    assert result["shams"] == {"tools": [8, 8], "direct": [0, 8]}
    with pytest.raises(SystemExit, match="not in the probe set"):
        forger_probe.read_out(rows, draws, [record("images/other.png", gold, hit)], direct)


# 6, 7, 10. The builders


def write_slice_set(root: pathlib.Path, rows: list[dict]) -> None:
    listing = []
    for index, row in enumerate(rows):
        noise = np.random.default_rng(index).normal(0.0, 2.0, (480, 480))
        image = np.clip(with_ventricles(25) + noise * (HEAD_RADIUS < 0.85), 0, 255).astype(np.uint8)
        for folder, array in (("slices", image), ("brain_masks", (HEAD_RADIUS < 0.85).astype(np.uint8) * 255)):
            (root / folder / row["image"]).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(root / folder / row["image"])
        listing.append(json.dumps(row))
    (root / "ixi_stripped.jsonl").write_text("\n".join(listing) + "\n")
    (root / "ixi_unstripped.jsonl").write_text("")


def ixi_row(patient: str, split: str = "train", dataset: str = "ixi") -> dict:
    case = f"{patient}-Guys-0001-T1"
    return {
        "image": f"{dataset}/{split}/{case}_z100.png",
        "dataset": dataset,
        "case_id": case,
        "patient_id": patient,
        "split": split,
        "sequence": "T1",
    }


@pytest.fixture(scope="module")
def slice_set(tmp_path_factory) -> pathlib.Path:
    root = tmp_path_factory.mktemp("slices")
    write_slice_set(
        root, [ixi_row(f"IXI99{k}") for k in range(4)] + [ixi_row(next(p for p in DEV if p.startswith("IXI")), "dev")]
    )
    return root


def test_the_builder_reads_only_train_rows(slice_set):
    rows = build_forged.read_train_rows(slice_set)
    assert [row["patient_id"] for row in rows] == [f"IXI99{k}" for k in range(4)]


@pytest.mark.parametrize(
    "row",
    [
        ixi_row(next(p for p in DEV if p.startswith("IXI"))),
        ixi_row(next(p for p in TEST if p.startswith("IXI"))),
        ixi_row("IXI990", dataset="soop"),
    ],
    ids=["dev-patient", "test-patient", "non-ixi"],
)
def test_the_builder_refuses_a_held_out_or_foreign_slice(tmp_path, row):
    write_slice_set(tmp_path, [ixi_row("IXI991"), row])
    with pytest.raises(ValueError, match="dev or test patient|forges only IXI train"):
        build_forged.read_train_rows(tmp_path)


@pytest.mark.parametrize("folder", ["nova", "NOVA_v2", "eurorad-cases"])
def test_the_builder_refuses_nova_and_eurorad_paths(tmp_path, folder):
    write_slice_set(tmp_path / folder, [ixi_row("IXI991")])
    with pytest.raises(ValueError, match="NOVA or Eurorad"):
        build_forged.read_train_rows(tmp_path / folder)


def test_a_folder_that_merely_contains_the_letters_is_not_refused(tmp_path):
    write_slice_set(tmp_path / "innovation", [ixi_row("IXI991")])
    assert len(build_forged.read_train_rows(tmp_path / "innovation")) == 1


@pytest.fixture(scope="module")
def pools(slice_set, tmp_path_factory) -> tuple[pathlib.Path, dict]:
    out = tmp_path_factory.mktemp("pools") / "pools"
    real = out.parent / "real.jsonl"
    real.write_text(
        "".join(json.dumps({"image": f"/data/real/{i}.png", "boxes": [[i, i, 5, 5]]}) + "\n" for i in range(20))
    )
    q = dict.fromkeys(CELLS, 0.0)
    q.update({"focal/high/small": 0.5, "ring/high/small": 0.5})
    summary = build_forged.build_pools(slice_set, real, q, "/data/forger/test", out, rows=12, seed=3)
    return out, summary


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_arms_align_row_for_row_and_differ_only_in_programs(pools):
    out, summary = pools
    forged, static = read_jsonl(out / "forged.jsonl"), read_jsonl(out / "static.jsonl")
    assert len(forged) == len(static) == 12
    synthetic = [i for i, row in enumerate(forged) if "forgery" in row]
    assert synthetic == [i for i, row in enumerate(static) if "forgery" in row] == summary["synthetic_positions"]
    assert len(synthetic) == 6
    for i in range(12):
        if i not in synthetic:
            assert forged[i] == static[i] and forged[i]["image"].startswith("/data/real/")
            continue
        a, b = forged[i]["forgery"], static[i]["forgery"]
        assert (a["slice_id"], a["render_seed"]) == (b["slice_id"], b["render_seed"])
        assert forged[i]["prompt"] == static[i]["prompt"] == eval_set.brain_prompt("T1")
        assert forged[i]["image"].startswith("/data/forger/test/forged/")
        assert static[i]["image"].startswith("/data/forger/test/static/")
    slices = [forged[i]["forgery"]["slice_id"] for i in synthetic]
    assert max(slices.count(s) for s in slices) <= build_forged.ROWS_PER_SLICE
    lesions = [i for i in synthetic if forged[i]["forgery"]["cell"] is not None]
    assert {forged[i]["forgery"]["cell"] for i in lesions} <= {"focal/high/small", "ring/high/small"}
    assert any(forged[i]["forgery"]["program"] != static[i]["forgery"]["program"] for i in lesions)


def test_shams_sit_at_the_same_positions_with_no_boxes(pools):
    out, summary = pools
    forged, static = read_jsonl(out / "forged.jsonl"), read_jsonl(out / "static.jsonl")
    shams = [i for i, row in enumerate(forged) if "forgery" in row and row["forgery"]["cell"] is None]
    assert shams == summary["sham_rows"] and len(shams) == round(6 * build_forged.SHAM_SHARE)
    for i in shams:
        assert forged[i]["boxes"] == static[i]["boxes"] == []
        assert forged[i]["forgery"]["program"] == static[i]["forgery"]["program"] == {"type": SHAM}
    for row in forged:
        if "forgery" in row and row["forgery"]["cell"] is not None:
            assert row["boxes"] and len(row["forgery"]["certified"]) == len(row["boxes"])


def test_emitted_pngs_decode_unresized_at_the_frame_size(pools):
    out, _ = pools
    for row in read_jsonl(out / "forged.jsonl"):
        if "forgery" in row:
            path = out / "images" / row["image"].removeprefix("/data/forger/test/")
            decoded, resized = rewards.decode_slice(eval_set.image_data_uri(str(path)), rewards.FRAME_SIZE)
            assert not resized and decoded.shape == (480, 480)
            assert np.array_equal(decoded, np.asarray(Image.open(path)))


def test_the_probe_set_is_a_synthetic_eval_set_of_every_cell(slice_set, tmp_path, monkeypatch):
    monkeypatch.setattr(build_forged, "CELLS", ("focal/high/small", "subtle/high/small"))
    cells = build_forged.build_probe(slice_set, tmp_path / "probe", per_cell=1, sham_share=1 / 3, seed=0)
    assert all(cells[cell]["accepted"] == 1 for cell in cells)
    meta, rows = eval_set.load(tmp_path / "probe")
    assert meta["rows"] == 3 and [row["forgery"]["cell"] for row in rows] == [*cells, None]
    assert len({row["forgery"]["slice_id"] for row in rows}) == 3
    for row in rows:
        decoded, resized = rewards.decode_slice(eval_set.image_data_uri(row["path"]), rewards.FRAME_SIZE)
        assert not resized and len(row["gold"]) == (row["forgery"]["cell"] is not None)
    kind, deviations = eval_set.split_kind(TERMS, rows)
    assert kind == "synthetic" and deviations
    with pytest.raises(SystemExit, match="exploratory"):
        contract.require_frozen(TERMS, deviations, exploratory=False)


# 12. Arm configs


def test_the_forged_and_static_arms_differ_only_in_dataset_output_dir_and_run_name():
    texts = {
        arm: (ARMS / f"qwen3.5-4b-brain-localiser-stage2-{arm}-lora.yaml").read_text() for arm in ("forged", "static")
    }
    forged, static = (yaml.safe_load(text) for text in texts.values())
    assert {key for key in forged.keys() | static.keys() if forged.get(key) != static.get(key)} == {
        "dataset",
        "output_dir",
    }
    assert forged["model_name_or_path"] == "/runs/causal-c0-s2-25-qwen3.5-4b-brain-localiser/merged"
    assert forged["dataset"] == ["/runs/datasets/stage2/forged.jsonl"]
    assert static["dataset"] == ["/runs/datasets/stage2/static.jsonl"]
    run_names = {arm: text.split("--run-name ")[1].split()[0] for arm, text in texts.items()}
    assert run_names == {arm: f"stage2-{arm}-s3-25-qwen3.5-4b-brain-localiser" for arm in texts}


# Synthetic eval sets


def test_a_synthetic_set_refuses_real_rows_and_held_out_patients():
    forged = {"image": "images/a.png", "case": "IXI990", "sequence": "T1", "gold": [], "forgery": {"cell": None}}
    real = {"image": "images/b.png", "case": "IXI991", "sequence": "T1", "gold": []}
    with pytest.raises(SystemExit, match="mixes 1 forged"):
        eval_set.split_kind(TERMS, [forged, real])
    for held in (DEV[0], TEST[0]):
        with pytest.raises(SystemExit, match="dev or test patients"):
            eval_set.split_kind(TERMS, [forged, {**forged, "case": held}])
    assert eval_set.split_kind(TERMS, [real])[0] == "external"
