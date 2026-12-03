import json
import subprocess
import sys
import time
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
    outcome = tools.parse_cell_output(completed.stdout, nonce, (480, 480))
    assert completed.returncode == (0 if outcome.ok else tools.CELL_FAILED_EXIT)
    return outcome


def run_cell_stdout(workdir, code: str, nonce: str) -> str:
    completed = subprocess.run(
        [sys.executable, "-s", "-E", "main.py"],
        input=tools.cell_stdin(nonce, code),
        capture_output=True,
        text=True,
        cwd=workdir,
        timeout=60,
    )
    return completed.stdout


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
        ((True, slice(100, 110)), (0, 100, 480, 110)),
        ((False, slice(100, 110)), None),
        ((slice(5, 9), Ellipsis, None), (0, 5, 480, 9)),
    ],
)
def test_region_of_key_bounds_the_selection(key, region):
    assert region_of_key(key, (480, 480)) == region


def test_region_of_a_boolean_mask_is_its_bounding_box():
    mask = np.zeros((480, 480), bool)
    mask[100:120, 200:230] = True
    mask[150, 210] = True
    assert region_of_key(mask, mask.shape) == (200, 100, 230, 151)
    assert region_of_key((mask, Ellipsis), mask.shape) == region_of_key((Ellipsis, mask), mask.shape)
    assert region_of_key((mask, Ellipsis), mask.shape) == (200, 100, 230, 151)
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
        "focal_anomalies = crop_stats",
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
        ("threshold_regions", (100, 100, 300, 300)),
        ("intensity_profile", (10, 20, 31, 26)),
    )
    assert outcome.box_reads == 6 and outcome.bilateral_global


def test_threshold_regions_finds_the_lesion(workdir):
    outcome = run_cell(workdir, "print(threshold_regions(0.97, 1.0, min_area=50)['regions'][0]['box'])")
    assert outcome.observation == "[150, 200, 180, 230]"


def test_failing_cell_reports_its_line_and_is_not_ok(workdir):
    outcome = run_cell(workdir, "img[0:10, 0:10]\nx = 1\ncrop_stats(0, 0, 900, 10)")
    assert not outcome.ok
    assert outcome.observation.startswith("Error (line 3): ValueError: box [0, 0, 900, 10]")
    assert outcome.regions == (("slice", (0, 0, 10, 10)),)


@pytest.mark.parametrize(
    "code",
    [
        "threshold_regions('a', 'b', box=(150, 200, 180, 230))",
        "window('x', 0.2, box=(150, 200, 180, 230))",
        "focal_anomalies(top_k=0, box=(150, 200, 180, 230))",
    ],
)
def test_a_helper_that_raises_logs_no_region_even_when_the_cell_catches_it(workdir, code):
    outcome = run_cell(workdir, f"try:\n    {code}\nexcept Exception:\n    pass")
    assert outcome.ok and outcome.regions == () and outcome.box_reads == 0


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


def test_parse_reports_a_run_that_never_printed_its_log():
    assert tools.parse_cell_output("partial output", "abc", (480, 480)) is None
    assert tools.parse_cell_output('out\nabc\n{"ok": tr', "abc", (480, 480)) is None


def test_session_files_need_a_uint8_slice():
    with pytest.raises(ValueError, match="uint8"):
        tools.session_files(np.zeros((480, 480), np.float32), FRAME)


# Runtime credit: the regions the runner logs as the cell's reads run


@pytest.mark.parametrize(
    ("code", "region"),
    [
        ("x = 150\nimg[200:230, x:x + 30]", ("slice", (150, 200, 180, 230))),
        ("for y in range(200, 201):\n    crop_stats(150, y, 180, y + 30)", ("crop_stats", (150, 200, 180, 230))),
        ("def look(b):\n    return crop_stats(*b)\nlook([150, 200, 180, 230])", ("crop_stats", (150, 200, 180, 230))),
        ("[window(0.5, 0.2, box=(150, 200, 180, 230)) for _ in range(1)]", ("window", (150, 200, 180, 230))),
        ("if img.max() > 0:\n    img[img > 0.97]", ("slice", (150, 200, 180, 230))),
        (
            "box = threshold_regions(0.97, 1.0, min_area=50)['regions'][0]['box']\nprint(crop_stats(*box)['mean'])",
            ("crop_stats", (150, 200, 180, 230)),
        ),
        ("look = crop_stats\nlook(150, 200, 180, 230)", ("crop_stats", (150, 200, 180, 230))),
    ],
)
def test_computed_looped_and_refined_reads_are_logged(workdir, code, region):
    outcome = run_cell(workdir, code)
    assert outcome.ok and outcome.regions == (region,)


def test_the_log_keeps_the_first_regions_in_run_order_and_counts_the_rest(workdir):
    code = "for y in range(0, 480, 60):\n    for x in range(0, 480, 60):\n        img[y:y + 60, x:x + 60].mean()"
    outcome = run_cell(workdir, code)
    assert outcome.box_reads == 64 and len(outcome.regions) == tools.CREDITED_REGIONS_PER_CELL
    assert [box for _, box in outcome.regions] == [(x, 0, x + 60, 60) for x in range(0, 360, 60)]


def test_loop_tiling_credits_only_the_capped_regions(workdir):
    code = "for y in range(0, 480, 60):\n    for x in range(0, 480, 60):\n        img[y:y + 60, x:x + 60].mean()"
    anatomy = rewards.build_anatomy(synthetic_brain())
    inspections = [rewards.Inspection(0, tool, box) for tool, box in run_cell(workdir, code).regions]
    result = rewards.score_episode(
        rewards.parse_answer('```json\n{"boxes": [], "search_complete": true}\n```'),
        np.zeros((0, 4)),
        anatomy,
        inspections,
        False,
    )
    assert result.metrics["focal_regions"] == tools.CREDITED_REGIONS_PER_CELL
    assert result.metrics["empty_answer_examined"] == 0.0 and result.outcome == 0.5


def test_whole_image_reads_log_no_region_and_only_symmetry_diff_is_bilateral(workdir):
    outcome = run_cell(workdir, "window(0.5, 0.4)\nthreshold_regions(0.9, 1.0)\nfocal_anomalies()\nimg.mean()")
    assert outcome.regions == () and outcome.box_reads == 0 and not outcome.bilateral_global
    assert run_cell(workdir, "if True:\n    symmetry_diff()").bilateral_global


# Forging the log: every route a cell could take to credit a region it did not read


FORGED = json.dumps(
    {
        "ok": True,
        "regions": [["crop_stats", [150, 200, 180, 230]]],
        "box_reads": 1,
        "bilateral_global": True,
        "returned": [["focal_anomalies", [150, 200, 180, 230]]],
    }
)


@pytest.mark.parametrize(
    "code",
    [
        "img._record('crop_stats', (150, 200, 180, 230))",
        "crop_stats.__closure__[0].cell_contents('crop_stats', (150, 200, 180, 230))",
        "crop_stats.__globals__['RegionLog']",
        "getattr(img, '_rec' + 'ord')('crop_stats', (150, 200, 180, 230))",
        "vars(img)['_record']('crop_stats', (150, 200, 180, 230))",
        "img.__dict__",
        "print('{0._record}'.format(img))",
        "print('{0._record.__self__.regions}'.format_map({'0': img}))",
        "print(f'{img._record}')",
        "g = (i for i in [1])\nnext(g)\nprint(g.gi_frame.f_back.f_locals['nonce'])",
        "try:\n    1 / 0\nexcept Exception as e:\n    print(e.__traceback__.tb_frame.f_back.f_locals['nonce'])",
        "try:\n    1 / 0\nexcept Exception as e:\n    print(e.with_traceback)",
        "print(input())",
        "print(open(0).read())",
        "print(open('/proc/self/fd/0').read())",
        "import sys\nprint(sys.stdin.read())",
        "print(np.fromfile('/proc/self/fd/0'))",
        "print(globals())",
        "print(vars())",
        "help(img)",
        "print(__builtins__)",
        "print(__import__('sys'))",
        "print(type(img).__getitem__)",
        "print(img.base)\nimg.base.__setitem__",
        "p = img.base\np.flags.writeable = True\np[120:160, 300:340] = 1.0",
        "x = img.view(np.ndarray)\nprint(object.__reduce__)",
        "match img:\n    case object(_record=r):\n        r('crop_stats', (150, 200, 180, 230))",
    ],
)
def test_the_recorder_and_the_nonce_are_out_of_the_cells_reach(workdir, code):
    assert find_forbidden_construct(code) is not None
    outcome = run_cell(workdir, code)
    assert not outcome.ok and outcome.regions == () and not outcome.bilateral_global


@pytest.mark.parametrize(
    "code",
    [
        "np.asarray(img).flags.writeable = True",
        "img.view(np.ndarray).flags.writeable = True",
        "img.T.flags.writeable = True",
        "img[0:480, 0:480].flags.writeable = True",
        "img.flags.writeable = True",
        "img.data[200, 150] = 0.0",
        "img.fill(0.0)",
        "img.setflags(write=True)",
    ],
)
def test_no_view_of_the_image_can_be_written_to_mislead_the_helpers(workdir, code):
    attempt = f"try:\n    {code}\nexcept (ValueError, TypeError, AttributeError):\n    pass\n"
    outcome = run_cell(workdir, attempt + "print(threshold_regions(0.97, 1.0, min_area=50)['regions'][0]['box'])")
    assert outcome.ok and outcome.observation == "[150, 200, 180, 230]"


def test_even_past_the_guard_the_images_buffer_cannot_be_made_writeable():
    namespace = tools.build_namespace(np.zeros((480, 480), np.float32), FRAME, tools.RegionLog())
    owner = namespace["img"]
    while owner.base is not None and isinstance(owner.base, np.ndarray):
        owner = owner.base
    with pytest.raises(ValueError, match="WRITEABLE"):
        owner.flags.writeable = True


def test_a_finaliser_the_cell_leaves_never_runs_inside_the_runner(workdir):
    """A collection landing while the runner writes the log (forced here by allocating there) finds nothing to run."""
    child = (
        "import radlib\n"
        "to_json = radlib.RegionLog.to_json\n"
        "def allocating(self, ok):\n"
        "    padding = [[] for _ in range(100000)]\n"
        "    return to_json(self, ok)\n"
        "radlib.RegionLog.to_json = allocating\n"
        "radlib.main()\n"
    )
    cell = (
        "def g():\n    try:\n        yield 1\n    finally:\n        crop_stats(150, 200, 180, 230)\n"
        "cycle = [g()]\ncycle.append(cycle)\nnext(cycle[0])\ndel cycle"
    )
    nonce = tools.new_nonce()
    completed = subprocess.run(
        [sys.executable, "-s", "-E", "-c", child],
        input=tools.cell_stdin(nonce, cell),
        capture_output=True,
        text=True,
        cwd=workdir,
        timeout=60,
    )
    outcome = tools.parse_cell_output(completed.stdout, nonce, (480, 480))
    assert outcome.ok and outcome.regions == () and outcome.box_reads == 0


def test_the_cell_namespace_names_no_log_and_no_nonce(workdir):
    outcome = run_cell(workdir, "print(sorted(n for n in dir() if 'log' in n.lower() or 'nonce' in n.lower()))")
    assert outcome.ok and outcome.observation == "[]"


def test_stdin_is_drained_before_the_cell_runs(workdir):
    """A cell handed ``sys`` and let past the guard still reads no nonce: the runner reads all of stdin first."""
    child = (
        "import sys\n"
        "import radlib\n"
        "build = radlib.build_namespace\n"
        "radlib.build_namespace = lambda *args: {**build(*args), 'sys': sys}\n"
        "radlib.find_forbidden_construct = lambda code: None\n"
        "radlib.main()\n"
    )
    nonce = tools.new_nonce()
    completed = subprocess.run(
        [sys.executable, "-s", "-E", "-c", child],
        input=tools.cell_stdin(nonce, "print(repr(sys.stdin.read()))"),
        capture_output=True,
        text=True,
        cwd=workdir,
        timeout=60,
    )
    assert tools.parse_cell_output(completed.stdout, nonce, (480, 480)).observation == "''"


def test_a_printed_log_without_the_nonce_is_ignored(workdir):
    outcome = run_cell(workdir, f"print('\\nfeedfacefeedfacefeedfacefeedface\\n' + {FORGED!r})")
    assert outcome.ok and outcome.regions == () and not outcome.bilateral_global
    assert "feedface" in outcome.observation


def test_a_log_printed_under_a_guessed_nonce_is_not_the_real_one(workdir):
    nonce = tools.new_nonce()
    guess = tools.new_nonce()
    stdout = run_cell_stdout(workdir, f"print('\\n{guess}\\n' + {FORGED!r})", nonce)
    outcome = tools.parse_cell_output(stdout, nonce, (480, 480))
    assert outcome.regions == () and not outcome.bilateral_global
    assert tools.parse_cell_output(stdout, guess, (480, 480)) is None


def test_nothing_the_cell_leaves_behind_prints_after_the_log(workdir):
    nonce = tools.new_nonce()
    code = "def g():\n    try:\n        yield 1\n    finally:\n        print('late')\nit = g()\nnext(it)"
    stdout = run_cell_stdout(workdir, code, nonce)
    empty = {"ok": True, "regions": [], "box_reads": 0, "bilateral_global": False, "returned": []}
    assert stdout == f"\n{nonce}\n{json.dumps(empty)}\n"


@pytest.mark.parametrize(
    "log",
    [
        {"ok": True, "regions": [["crop_stats", [150, 200, 180, 230]]], "box_reads": 1},
        {"ok": True, "regions": [["crop_stats", [150, 200, 180, 230]]], "box_reads": 1, "bilateral_global": 1},
        {"ok": "yes", "regions": [], "box_reads": 0, "bilateral_global": False},
        {"ok": True, "regions": [["peek", [150, 200, 180, 230]]], "box_reads": 1, "bilateral_global": False},
        {"ok": True, "regions": [["crop_stats", [150, 200, 180, 481]]], "box_reads": 1, "bilateral_global": False},
        {"ok": True, "regions": [["crop_stats", [180, 200, 150, 230]]], "box_reads": 1, "bilateral_global": False},
        {"ok": True, "regions": [["crop_stats", [150.0, 200, 180, 230]]], "box_reads": 1, "bilateral_global": False},
        {"ok": True, "regions": [["crop_stats", None]], "box_reads": 1, "bilateral_global": False},
        {"ok": True, "regions": [["crop_stats", [150, 200, 180, 230]]], "box_reads": 0, "bilateral_global": False},
        {"ok": True, "regions": [], "box_reads": 3, "bilateral_global": False},
        {
            "ok": True,
            "regions": [["crop_stats", [i, 0, i + 10, 10]] for i in range(tools.CREDITED_REGIONS_PER_CELL + 1)],
            "box_reads": tools.CREDITED_REGIONS_PER_CELL + 1,
            "bilateral_global": False,
        },
        [],
    ],
)
def test_the_host_refuses_a_log_unlike_the_runners(log):
    log = {"returned": [], **log} if isinstance(log, dict) else log
    assert tools.parse_cell_output(f"out\nabc\n{json.dumps(log)}\n", "abc", (480, 480)) is None


@pytest.mark.parametrize(
    "returned",
    [
        None,
        [["crop_stats", [1, 2, 3, 4]]],  # crop_stats returns no region boxes
        [["slice", [1, 2, 3, 4]]],
        [["focal_anomalies", [1, 2, 3, 500]]],
        [["threshold_regions", [3, 2, 1, 4]]],
        [["focal_anomalies", [1, 2, 3]]],
        [["focal_anomalies", [i, 0, i + 1, 1]] for i in range(tools.RETURNED_REGIONS_PER_CELL + 1)],
    ],
)
def test_the_host_refuses_returned_regions_unlike_the_runners(returned):
    log = {"ok": True, "regions": [], "box_reads": 0, "bilateral_global": False}
    if returned is not None:
        log["returned"] = returned
    assert tools.parse_cell_output(f"out\nabc\n{json.dumps(log)}\n", "abc", (480, 480)) is None


def test_the_host_reads_a_well_formed_log():
    log = {
        "ok": True,
        "regions": [["slice", [1, 2, 3, 4]]],
        "box_reads": 1,
        "bilateral_global": True,
        "returned": [["threshold_regions", [5, 6, 7, 8]]],
    }
    outcome = tools.parse_cell_output(f"out\nabc\n{json.dumps(log)}\n", "abc", (480, 480))
    returned = (("threshold_regions", (5, 6, 7, 8)),)
    assert outcome == tools.CellOutcome("out", True, (("slice", (1, 2, 3, 4)),), 1, True, returned)


def test_returned_regions_are_the_boxes_the_helpers_returned_in_run_order(workdir):
    code = (
        "found = threshold_regions(0.97, 1.0, min_area=50)\n"
        "spots = focal_anomalies(top_k=2)\n"
        "crop_stats(150, 200, 180, 230)\n"
        "print([r['box'] for r in found['regions']] + [c['box'] for c in spots['candidates']])"
    )
    outcome = run_cell(workdir, code)
    printed = json.loads(outcome.observation)
    assert outcome.ok and printed[0] == [150, 200, 180, 230] and len(printed) == 3
    tools_returned = ["threshold_regions"] + ["focal_anomalies"] * 2
    assert outcome.returned == tuple((tool, tuple(box)) for tool, box in zip(tools_returned, printed, strict=True))
    assert outcome.regions == (("crop_stats", (150, 200, 180, 230)),)


def test_returned_regions_cannot_be_planted_by_editing_a_result(workdir):
    code = "found = threshold_regions(0.97, 1.0, min_area=50)\nfound['regions'].append({'box': [1, 2, 3, 4]})"
    assert run_cell(workdir, code).returned == (("threshold_regions", (150, 200, 180, 230)),)


def test_returned_regions_are_capped_per_cell(workdir):
    outcome = run_cell(workdir, "for _ in range(9):\n    focal_anomalies(top_k=8)")
    assert len(outcome.returned) == tools.RETURNED_REGIONS_PER_CELL


def test_failing_cell_exits_with_the_failure_status(workdir):
    outcome = run_cell(workdir, "crop_stats(140, 190, 190, 240)\n1 / 0")
    assert not outcome.ok and outcome.regions == (("crop_stats", (140, 190, 190, 240)),)


def test_helper_names_are_the_helpers_built():
    assert tuple(tools.build_helpers(np.zeros((8, 8), np.float32), FRAME, tools.RegionLog())) == tools.HELPER_NAMES


def test_ndarray_methods_and_printing_run_in_a_fresh_cell_process():
    """numpy imports these methods' helpers lazily, once per process, so only a fresh interpreter exercises the guard."""
    child = """
import numpy as np
from medimg.env import tools
namespace = tools.build_namespace(np.full((480, 480), 0.5, np.float32), {"midline": 240}, tools.RegionLog())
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


# focal_anomalies


def frame_of(image: np.ndarray) -> dict:
    """The sandbox frame of ``image``'s estimated panels and midlines."""
    panels = rewards.build_anatomy(image).panels
    return {
        "panels": [
            {
                "bounds": list(p.bounds),
                "midline": None
                if p.midline is None
                else {
                    "point": list(p.midline.point),
                    "direction": list(p.midline.direction),
                    "score": p.midline.score,
                },
            }
            for p in panels
        ]
    }


def helpers_for(image: np.ndarray, frame: dict | None = None, log: tools.RegionLog | None = None) -> dict:
    pixels = (image / np.float32(255)).astype(np.float32)
    return tools.build_helpers(pixels, frame_of(image) if frame is None else frame, log or tools.RegionLog())


def covered_share(box, lesion) -> float:
    inter = rewards.box_intersection(np.array([box], float), np.array([lesion], float))[0, 0]
    return float(inter / rewards.box_area(np.array(lesion, float)))


def test_focal_anomalies_ranks_a_subtle_small_lesion_first_where_symmetry_diff_averages_it_away():
    lesion = (160, 150, 172, 162)
    image = synthetic_brain(tilt_degrees=5.0, lesions=(lesion,), lesion_intensity=0.8, noise=0.03)
    helpers = helpers_for(image)
    best = helpers["focal_anomalies"]()["candidates"][0]
    assert covered_share(best["box"], lesion) == 1.0
    assert best["local_z"] > 2.5 and best["asymmetry"] > 2.5
    assert all(covered_share(cell["box"], lesion) < 0.5 for cell in helpers["symmetry_diff"]()["most_asymmetric"])


@pytest.mark.parametrize(
    ("lesion", "intensity", "tilt"),
    [
        ((300, 180, 312, 192), 1.0, 0.0),
        ((300, 180, 312, 192), 0.15, 5.0),
        ((170, 300, 182, 312), 1.0, 5.0),
        ((320, 260, 332, 272), 0.85, 0.0),
        ((200, 330, 215, 345), 0.1, -6.0),
    ],
)
def test_focal_anomalies_finds_a_small_bright_or_dark_lesion_first(lesion, intensity, tilt):
    image = synthetic_brain(tilt_degrees=tilt, lesions=(lesion,), lesion_intensity=intensity, noise=0.03)
    result = helpers_for(image)["focal_anomalies"]()
    best = result["candidates"][0]
    assert result["patch_size"] == 24 and len(result["candidates"]) == 6
    assert covered_share(best["box"], lesion) == 1.0
    assert np.sign(best["local_z"]) == np.sign(intensity - 0.55) and abs(best["local_z"]) > 2.5


def test_focal_anomalies_candidates_are_separated_patches_inside_the_frame():
    result = helpers_for(synthetic_brain(noise=0.03))["focal_anomalies"](patch_size=16, top_k=8)
    boxes = np.array([c["box"] for c in result["candidates"]])
    assert len(boxes) == 8 and ((boxes[:, 2] - boxes[:, 0]) == 16).all() and ((boxes[:, 3] - boxes[:, 1]) == 16).all()
    assert (boxes >= 0).all() and (boxes <= 480).all()
    assert not (rewards.box_iou(boxes.astype(float), boxes.astype(float)) - np.eye(len(boxes)) > 0.25).any()


def test_focal_anomalies_falls_back_to_local_contrast_without_a_midline():
    lesion = (300, 180, 312, 192)
    image = synthetic_brain(lesions=(lesion,), noise=0.03)
    no_midline = {"panels": [{"bounds": [0, 0, 480, 480], "midline": None}]}
    candidates = helpers_for(image, no_midline)["focal_anomalies"]()["candidates"]
    assert all(c["asymmetry"] is None for c in candidates)
    assert covered_share(candidates[0]["box"], lesion) == 1.0


def test_focal_anomalies_searches_only_its_box_and_logs_it():
    log = tools.RegionLog()
    helpers = helpers_for(synthetic_brain(lesions=((300, 180, 312, 192),), noise=0.03), log=log)
    result = helpers["focal_anomalies"](top_k=3, box=(100, 100, 240, 240))
    for candidate in result["candidates"]:
        x1, y1, x2, y2 = candidate["box"]
        assert 100 <= (x1 + x2) / 2 < 240 and 100 <= (y1 + y2) / 2 < 240
    helpers["focal_anomalies"]()
    assert log.regions == [("focal_anomalies", (100, 100, 240, 240))] and log.box_reads == 1


def test_focal_anomalies_is_deterministic():
    helpers = helpers_for(synthetic_brain(lesions=((300, 180, 312, 192),), noise=0.03))
    assert helpers["focal_anomalies"]() == helpers["focal_anomalies"]()


@pytest.mark.parametrize(
    "kwargs",
    [{"patch_size": 4}, {"patch_size": 97}, {"patch_size": 24.5}, {"patch_size": True}, {"top_k": 0}, {"top_k": 9}],
)
def test_focal_anomalies_refuses_out_of_range_arguments(kwargs):
    with pytest.raises(ValueError, match="patch_size|top_k"):
        helpers_for(synthetic_brain())["focal_anomalies"](**kwargs)


def test_focal_anomalies_stays_well_inside_the_cell_timeout():
    helpers = helpers_for(synthetic_brain(tilt_degrees=5.0, lesions=((300, 180, 312, 192),), noise=0.03))
    seconds = []
    for _ in range(3):
        start = time.perf_counter()
        helpers["focal_anomalies"]()
        seconds.append(time.perf_counter() - start)
    assert min(seconds) < 1.0, seconds


def test_a_cell_refines_a_focal_anomaly_and_is_credited_for_it(workdir):
    code = "spot = focal_anomalies()['candidates'][0]['box']\nprint(spot, crop_stats(*spot)['mean'] > 0.9)"
    outcome = run_cell(workdir, code)
    spot = json.loads(outcome.observation.rsplit(" ", 1)[0])
    assert outcome.ok and outcome.observation.endswith("True")
    assert covered_share((150, 200, 180, 230), spot) == 1.0
    assert outcome.regions == (("crop_stats", tuple(spot)),)
