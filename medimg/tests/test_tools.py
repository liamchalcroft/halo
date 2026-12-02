import json
import subprocess
import sys
import types

import numpy as np
import pytest

from medimg.env import rewards, tools
from medimg.env.tools import InspectedImage, find_forbidden_construct, region_of_key
from medimg.tests.brains import synthetic_brain

FRAME = {
    "panels": [{"bounds": [0, 0, 480, 480], "midline": {"point": [240.0, 0.0], "direction": [0.0, 1.0], "score": 0.9}}]
}


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """A working directory laid out as a sandbox session holds it."""
    directory = tmp_path_factory.mktemp("session")
    for name, text in tools.session_files(synthetic_brain(lesions=((150, 200, 180, 230),)), FRAME).items():
        (directory / name).write_text(text)
    (directory / "main.py").write_text(tools.RUNNER)
    return directory


def run_cell(workdir, code: str, nonce: str | None = None) -> tools.CellOutcome | None:
    nonce = nonce or tools.new_nonce()
    completed = subprocess.run(
        [sys.executable, "-s", "-E", "main.py"],
        input=tools.cell_stdin(nonce, code),
        capture_output=True,
        text=True,
        cwd=workdir,
        timeout=60,
    )
    outcome = tools.parse_cell_output(completed.stdout, nonce)
    assert completed.returncode == (0 if outcome.ok else tools.CELL_FAILED_EXIT)
    return outcome


# Slice regions


@pytest.mark.parametrize(
    ("key", "region"),
    [
        ((slice(10, 20), slice(30, 50)), (30, 10, 50, 20)),
        ((5, 7), (7, 5, 8, 6)),
        ((-1, slice(None)), (0, 479, 480, 480)),
        ((slice(None), 3), (3, 0, 4, 480)),
        (slice(100, 110), (0, 100, 480, 110)),
        ((slice(0, 100, 10), slice(50, 60)), (50, 0, 60, 91)),
        ((Ellipsis, slice(5, 9)), (5, 0, 9, 480)),
        ((None, slice(2, 4), slice(6, 8)), (6, 2, 8, 4)),
        (([3, 40, 9], slice(0, 2)), (0, 3, 2, 41)),
        ((slice(20, 10), slice(None)), None),
    ],
)
def test_region_of_key_bounds_the_selection(key, region):
    assert region_of_key(key, (480, 480)) == region


def test_region_of_a_boolean_mask_is_its_bounding_box():
    mask = np.zeros((480, 480), bool)
    mask[100:120, 200:230] = True
    mask[150, 210] = True
    assert region_of_key(mask, mask.shape) == (200, 100, 230, 151)
    assert region_of_key(np.zeros((480, 480), bool), (480, 480)) is None


# The logging image


def test_inspected_image_logs_direct_reads_only():
    log = []
    image = InspectedImage(
        np.arange(480 * 480, dtype=np.float32).reshape(480, 480), lambda tool, box: log.append((tool, box))
    )
    patch = image[10:20, 30:50]
    assert type(patch) is np.ndarray and patch.shape == (10, 20)
    assert log == [("slice", (30, 10, 50, 20))]
    doubled = image * 2
    assert type(doubled) is np.ndarray
    assert type(float(np.mean(image))) is float and type(image.max()) is not InspectedImage
    doubled[0:5, 0:5]
    image.T[0:5, 0:5]
    image.copy()[0:5, 0:5]
    assert log == [("slice", (30, 10, 50, 20))]


def test_inspected_image_is_read_only():
    image = InspectedImage(np.zeros((4, 4), np.float32), lambda tool, box: None)
    with pytest.raises(ValueError):
        image[0, 0] = 1.0


def test_invalid_index_raises_before_logging():
    log = []
    image = InspectedImage(np.zeros((480, 480), np.float32), lambda tool, box: log.append(box))
    with pytest.raises(IndexError):
        image[500, 0]
    assert log == []


# The static guard


@pytest.mark.parametrize(
    "code",
    [
        "x = img[10:20, 30:40].mean()\nprint(x)",
        "import numpy as np\nprint(np.median(img[0:10, 0:10]), np.percentile(img, 99))",
        "for _ in range(3):\n    print(crop_stats(0, 0, 10, 10))",
        "from numpy import median\nstats = crop_stats(0, 0, 10, 10)\nprint(f'{median(img[0:4, 0:4]):.2f}', stats)",
    ],
)
def test_guard_admits_ordinary_analysis(code):
    assert find_forbidden_construct(code) is None


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "import sys",
        "import scipy\nscipy.io",
        "from scipy import ndimage",
        "import math",
        "import random",
        "raise SystemExit(0)",
        "quit()",
        "raise KeyboardInterrupt",
        "from numpy import load",
        "from numpy import *",
        "from numpy.lib import format",
        "open('frame.json').read()",
        "getattr(np, 'lo' + 'ad')",
        "print(img.__class__)",
        "print(crop_stats.__closure__)",
        "try:\n    1 / 0\nexcept Exception as e:\n    print('{0.args}'.format(e))",
        "g = (i for i in [1])\nprint(g.gi_frame)",
        "__builtins__",
        "from . import radlib",
        "(lambda: 0).__globals__",
        "().__class__.__mro__",
        "img.tofile('x')",
        "img[0:2, 0:2].dump('x')",
        "img.ctypes",
        "import numpy.lib",
        "from numpy import fromfile",
        "from numpy import random",
        "match np:\n    case object(__class__=c):\n        print(c)",
        "match img:\n    case object(base=b):\n        print(b)",
        "print(type(np))",
        "print(object.__subclasses__())",
        "super()",
        "np.load('x')",
        "np.lib",
        "x = np.random",
        "np.testing",
        "np.memmap",
        "np.fromfile('x')",
        "img.base.os",
        "class A:\n    pass",
        "def __getattr__(name):\n    return name",
        "def f(__x):\n    return __x",
        "f = lambda _q: _q",
        "print(dict(__class__=1))",
        "import numpy as _np",
        "print(int.mro())",
    ],
)
def test_guard_refuses_escapes(code):
    assert find_forbidden_construct(code) is not None


@pytest.mark.parametrize(
    "code",
    [
        "img = np.zeros((480, 480))",
        "img += 1",
        "del img",
        "global img",
        "(img := img * 2)",
        "for img in [1]:\n    pass",
        "import numpy as img",
        "crop_stats = print",
        "def window(*a):\n    return 0",
        "x, threshold_regions = 1, 2",
    ],
)
def test_guard_refuses_rebinding_img_or_a_helper(code):
    assert "cannot be assigned, deleted or redefined" in find_forbidden_construct(code)


@pytest.mark.parametrize(
    ("code", "missing"),
    [
        ("np.load('slice.b64')", "np.load"),
        ("np.lib.npyio", "np.lib"),
        ("np.ctypeslib", "np.ctypeslib"),
        ("np.testing", "np.testing"),
        ("np.f2py", "np.f2py"),
        ("np.fromfile('/proc/self/environ')", "np.fromfile"),
        ("np.save('x.npy', img)", "np.save"),
        ("np.random.rand(480, 480)", "np.random"),
        ("np.linalg.inv(np.eye(2))", "np.linalg.inv"),
        ("import numpy\nnumpy.memmap('slice.b64')", "np.memmap"),
    ],
)
def test_numpy_outside_the_allowlist_is_missing_at_run_time(code, missing):
    namespace = {"np": tools.numpy_allowlist(), "img": np.zeros((4, 4))}
    namespace["__builtins__"] = {"__import__": tools._guarded_import}
    with pytest.raises(AttributeError, match=f"{missing} is not available in this tool"):
        exec(code, namespace)


def test_numpy_allowlist_exposes_no_modules_and_cannot_be_patched(workdir):
    proxy = tools.numpy_allowlist()
    public = {name for name in dir(proxy) if not name.startswith("_")}
    assert public == set(tools.NUMPY_NAMES) | {"linalg"}
    assert not any(isinstance(getattr(proxy, name), types.ModuleType) for name in public)
    with pytest.raises(AttributeError, match="read-only"):
        proxy.mean = print
    outcome = run_cell(
        workdir,
        "import numpy\nfrom numpy import median, linalg\nprint(numpy.median(img[0:4, 0:4]) == median(img[0:4, 0:4]), linalg.norm([3, 4]))",
    )
    assert outcome.ok and outcome.observation == "True 5.0"


def test_guard_lets_syntax_errors_fail_in_the_cell():
    assert find_forbidden_construct("def (") is None


# The runner, end to end


def test_cell_output_and_regions(workdir):
    outcome = run_cell(
        workdir,
        "print(round(float(img[200:230, 150:180].mean()), 3))\n"
        "print(crop_stats(140, 190, 190, 240)['mean'] > 0.5)\n"
        "print(symmetry_diff(140, 190, 190, 240)['mirror_box'])\n"
        "print(symmetry_diff()['abs_diff'] > 0)\n"
        "threshold_regions(0.95, 1.0, box=(100, 100, 300, 300))\n"
        "window(0.5, 0.4)\n"
        "intensity_profile(10, 20, 30, 25, samples=8)\n",
    )
    assert outcome.ok
    assert outcome.observation == "1.0\nTrue\n[291, 190, 341, 240]\nTrue"
    assert outcome.regions == (
        ("slice", (150, 200, 180, 230)),
        ("crop_stats", (140, 190, 190, 240)),
        ("symmetry_diff", (140, 190, 190, 240)),
        ("symmetry_diff", (291, 190, 341, 240)),
        ("symmetry_diff", None),
        ("threshold_regions", (100, 100, 300, 300)),
        ("window", None),
        ("intensity_profile", (10, 20, 31, 26)),
    )


def test_threshold_regions_finds_the_lesion(workdir):
    outcome = run_cell(workdir, "print(threshold_regions(0.97, 1.0, min_area=50)['regions'][0]['box'])")
    assert outcome.observation == "[150, 200, 180, 230]"


def test_failing_cell_reports_its_line_and_is_not_ok(workdir):
    outcome = run_cell(workdir, "img[0:10, 0:10]\nx = 1\ncrop_stats(0, 0, 900, 10)")
    assert not outcome.ok
    assert outcome.observation.startswith("Error (line 3): ValueError: box [0, 0, 900, 10]")
    assert outcome.regions == (("slice", (0, 0, 10, 10)),)


def test_early_exit_is_refused_before_anything_runs(workdir):
    outcome = run_cell(workdir, "crop_stats(140, 190, 190, 240)\nraise SystemExit(0)")
    assert not outcome.ok and outcome.regions == ()
    assert "SystemExit" in outcome.observation


def test_runner_refuses_guarded_code_itself(workdir):
    outcome = run_cell(workdir, "import os\nprint(os.listdir('.'))")
    assert (
        not outcome.ok
        and outcome.observation.startswith("Error: imports are limited to numpy")
        and outcome.regions == ()
    )


def test_printed_fake_log_cannot_replace_the_real_one(workdir):
    fake = json.dumps({"ok": True, "regions": [{"tool": "crop_stats", "box": [150, 200, 180, 230]}]})
    outcome = run_cell(workdir, f"print('\\nfeedfacefeedfacefeedfacefeedface\\n' + {fake!r})")
    assert outcome.ok and outcome.regions == ()
    assert "feedface" in outcome.observation


def test_parse_reports_a_run_that_never_printed_its_log():
    assert tools.parse_cell_output("partial output", "abc") is None
    assert tools.parse_cell_output('out\nabc\n{"ok": tr', "abc") is None


def test_session_files_need_a_uint8_slice():
    with pytest.raises(ValueError, match="uint8"):
        tools.session_files(np.zeros((480, 480), np.float32), FRAME)


# Static credit: what the host credits, read off the source before the cell runs


def credit(code: str) -> tools.StaticCredit:
    return tools.credited_regions(code, FRAME, (480, 480))


def test_literal_slices_are_credited():
    code = "x = img[200:230, 150:180].mean()\nprint(img[10, 20], img[100 + 5:120, -1 + 11:20])\nimg[:, 7:9]"
    assert credit(code).regions == (
        ("slice", (150, 200, 180, 230)),
        ("slice", (20, 10, 21, 11)),
        ("slice", (10, 105, 20, 120)),
        ("slice", (7, 0, 9, 480)),
    )


def test_literal_helper_calls_are_credited():
    code = (
        "print(crop_stats(140, 190, 190, 240)['mean'] > 0.5)\n"
        "symmetry_diff(140, 190, 190, 240)\n"
        "threshold_regions(0.5, 1.0, box=(0, 0, 50, 50))\n"
        "window(0.5, 0.2, None, ) if False else None\n"
        "window(0.5, 0.2, [10, 10, 20, 20])\n"
        "r = intensity_profile(10, 20, 30, 25, samples=8)\n"
    )
    assert credit(code).regions == (
        ("crop_stats", (140, 190, 190, 240)),
        ("symmetry_diff", (140, 190, 190, 240)),
        ("symmetry_diff", (291, 190, 341, 240)),
        ("threshold_regions", (0, 0, 50, 50)),
        ("window", (10, 10, 20, 20)),
        ("intensity_profile", (10, 20, 31, 26)),
    )
    assert not credit(code).bilateral_global
    assert credit("d = symmetry_diff()").bilateral_global
    assert credit("crop_stats(x1=1, y1=2, x2=3, y2=4)").regions == (("crop_stats", (1, 2, 3, 4)),)


@pytest.mark.parametrize(
    "code",
    [
        "x = 10\nimg[x:x + 10, 0:10]",
        "crop_stats(0, 0, 10, 10 * n)",
        "for y in range(0, 480, 60):\n    crop_stats(0, y, 60, y + 60)",
        "while False:\n    img[0:10, 0:10]",
        "[crop_stats(0, 0, 10, 10) for _ in range(1)]",
        "def look():\n    return crop_stats(0, 0, 10, 10)\nlook()",
        "(lambda: img[0:10, 0:10])()",
        "if True:\n    crop_stats(0, 0, 10, 10)",
        "try:\n    crop_stats(0, 0, 10, 10)\nexcept Exception:\n    pass",
        "flag = False\nflag and crop_stats(0, 0, 10, 10)",
        "None if True else crop_stats(0, 0, 10, 10)",
        "1 > 2 > crop_stats(0, 0, 10, 10)['mean']",
        "look = crop_stats\nlook(0, 0, 10, 10)",
        "crop_stats(*[0, 0, 10, 10])",
        "img[0.5:10, 0:10]",
        "crop_stats(0, 0, 900, 10)",
        "window(0.5, 0.2)",
        "crop_stats = print\ncrop_stats(0, 0, 10, 10)",
        "img[0:10, 0:10]\nimg = img * 2",
    ],
)
def test_computed_indirect_or_conditional_reads_earn_no_credit(code):
    assert credit(code).regions == ()


def test_credit_is_capped_per_cell_in_source_order():
    code = "\n".join(f"crop_stats({10 * i}, 0, {10 * i + 10}, 10)" for i in range(10))
    regions = credit(code).regions
    assert len(regions) == tools.CREDITED_REGIONS_PER_CELL
    assert [box[0] for _, box in regions] == [0, 10, 20, 30, 40, 50]


def test_loop_tiling_earns_no_coverage_even_though_it_reads_everything(workdir):
    code = "for y in range(0, 480, 60):\n    for x in range(0, 480, 60):\n        img[y:y + 60, x:x + 60].mean()"
    assert len(run_cell(workdir, code).regions) == 64
    anatomy = rewards.build_anatomy(synthetic_brain())
    inspections = [rewards.Inspection(0, tool, box) for tool, box in credit(code).regions]
    result = rewards.score_episode(
        rewards.parse_answer('```json\n{"boxes": [], "search_complete": true}\n```'),
        np.zeros((0, 4)),
        anatomy,
        inspections,
        False,
    )
    assert result.metrics["coverage"] == 0.0 and result.metrics["empty_answer_examined"] == 0.0
    assert result.outcome == 0.5


def test_failing_cell_exits_with_the_failure_status(workdir):
    outcome = run_cell(workdir, "crop_stats(140, 190, 190, 240)\n1 / 0")
    assert not outcome.ok and credit("crop_stats(140, 190, 190, 240)\n1 / 0").regions


def test_ndarray_methods_and_printing_run_in_a_fresh_cell_process():
    """numpy imports these methods' helpers lazily, once per process, so only a fresh interpreter exercises the guard."""
    child = """
import numpy as np
from medimg.env import tools
namespace = tools.build_namespace(np.full((480, 480), 0.5, np.float32), {"midline": 240}, lambda *a: None)
code = "print(img.min(), img.max(), round(float(img.mean()), 2), img.std())\\nprint(img[0:1, 0:2])"
exec(compile(code, tools.CELL_NAME, "exec"), namespace)
"""
    result = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, check=True)
    assert result.stdout.split("\n")[:2] == ["0.5 0.5 0.5 0.0", "[[0.5 0.5]]"]


def test_cell_source_cannot_name_a_numpy_core_submodule():
    assert find_forbidden_construct("import numpy._core._methods") is not None
    assert find_forbidden_construct("from numpy._core import _methods") is not None


def test_guard_hands_out_only_the_named_lazy_submodule():
    methods = tools._guarded_import("numpy._core._methods", {}, {}, ("__doc__",), 0)
    assert methods.__name__ == "numpy._core._methods"
    for name in ("numpy._core.multiarray", "numpy._core", "numpy.lib", "numpy.ctypeslib", "os"):
        with pytest.raises(ImportError, match="imports are limited to numpy"):
            tools._guarded_import(name, {}, {}, ("__doc__",), 0)
