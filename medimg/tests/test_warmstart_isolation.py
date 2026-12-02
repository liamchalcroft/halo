"""The teacher's cells run where the API key and the Modal token are not: a network-blocked Modal Sandbox. Runs where
Modal Sandboxes can be created, inside a Modal container (``modal run medimg/warmstart/generate_trajectories.py --stage
test``) or an HF job holding the Modal token (``python3 -m medimg.warmstart.hf_teacher --stage test``)."""

import os
from urllib.parse import urlsplit

import numpy as np
import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")
if "MODAL_TASK_ID" not in os.environ and "MODAL_TOKEN_SECRET" not in os.environ:
    pytest.skip("creates Modal Sandboxes: run in a Modal container or an HF job", allow_module_level=True)

from PIL import Image

from medimg.env.environment import build_modal_image
from medimg.tests.brains import synthetic_brain
from medimg.warmstart import episodes
from medimg.warmstart.run_options import STUDENT_CONFIG
from medimg.warmstart.stages import REPO, SANDBOX_APP
from medimg.warmstart.teacher import CHAT_TEACHERS, Attempt, FakeTeacher, TeacherRequestError

CANARY = "sk-canary-0123456789abcdef"
# Every backend's key variable, set to the canary in the test process, and every backend's API host.
KEYS = ("OPENAI_API_KEY", *(chat.api_key_env for chat in CHAT_TEACHERS.values()))
HOSTS = ("api.openai.com", *(urlsplit(chat.base_url).hostname for chat in CHAT_TEACHERS.values()))
# The launching job's own credentials, which no cell may see either.
JOB_SECRETS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN", "WANDB_API_KEY")
# Reads the environment of every process the sandbox can see, and tries each API host.
PROBE = f"""
import os, socket
seen = [k for k, v in os.environ.items() if {CANARY!r} in v or k in {(*KEYS, *JOB_SECRETS)!r}]
for pid in os.listdir("/proc"):
    if pid.isdigit():
        try:
            if {CANARY!r}.encode() in open(f"/proc/{{pid}}/environ", "rb").read():
                seen.append(pid)
        except OSError:
            pass
network = "blocked"
for host in {HOSTS!r}:
    try:
        socket.create_connection((host, 443), timeout=5).close()
        network = "open"
    except OSError:
        pass
print("seen", seen, "network", network)
"""


@pytest.fixture(scope="module")
def env():
    for key in KEYS:
        os.environ[key] = CANARY
    protocol = episodes.load_protocol(REPO / STUDENT_CONFIG)
    built = episodes.build_isolated_environment(protocol, build_modal_image(), SANDBOX_APP)
    yield protocol, built
    built.close()
    for key in KEYS:
        del os.environ[key]


def test_a_cell_process_sees_no_key_and_no_network(env):
    _, built = env
    session = built.sandbox.open_session()
    try:
        result = session.run(PROBE, language="python", timeout=30)
    finally:
        session.close()
    assert result.stdout.strip() == "seen [] network blocked", repr(result)


def test_an_episode_cannot_read_what_an_earlier_episode_left_in_the_shared_sandbox(env):
    _, built = env
    first = built.sandbox.open_session()
    first.write_file("slice.b64", "the-first-episode's-slice")
    first.close()
    second = built.sandbox.open_session()
    try:
        probe = (
            "import os\n"
            f"try:\n    print(open({first.workdir!r} + '/slice.b64').read())\n"
            "except OSError as error:\n    print('refused', type(error).__name__)"
        )
        result = second.run(probe, language="python", timeout=30)
    finally:
        second.close()
    assert result.stdout.strip().startswith("refused"), repr(result)


def test_a_teacher_episode_runs_its_cells_in_the_sandbox(env, tmp_path):
    protocol, built = env
    path = tmp_path / "slice.png"
    Image.fromarray(synthetic_brain(lesions=((150, 200, 190, 240),))).save(path)
    row = {
        "prompt": "A T2 brain MRI slice.",
        "image": str(path),
        "boxes": [[150, 200, 40, 40]],
        "case_id": "synthetic",
    }
    record = episodes.play_teacher_episode(built, protocol, FakeTeacher(), row, Attempt(0, seed=0, temperature=1.0))
    outputs = [m["content"] for m in record["messages"] if m["role"] == "tool"]
    assert record["completed"] and record["info"]["errored_turns"] == []
    assert len(outputs) == 2 and "most_asymmetric" in outputs[0] and "z_vs_head" in outputs[1]
    assert CANARY not in str(record) and "[150, 200, 40, 40]" not in str(record["messages"])
    assert np.isfinite(record["reward"])
    summaries = [m.get("reasoning_content") for m in record["messages"] if m["role"] == "assistant"]
    assert summaries == [
        "Compare the hemispheres and list the bright regions first.",
        "Measure the largest region.",
    ] + ["Decide from the z-score."]


class RefusingTeacher(FakeTeacher):
    model = "refusing"

    def respond(self, messages, tools, attempt):
        raise TeacherRequestError("teacher request refused: BadRequestError", {"param": "reasoning_effort"})


def test_a_refused_first_turn_is_recorded_not_raised(env, tmp_path):
    protocol, built = env
    path = tmp_path / "slice.png"
    Image.fromarray(synthetic_brain()).save(path)
    row = {"prompt": "A T2 brain MRI slice.", "image": str(path), "boxes": [], "case_id": "refused"}
    record = episodes.play_teacher_episode(
        built, protocol, RefusingTeacher(), row, Attempt(0, seed=0, temperature=1.0)
    )
    assert record["turns"] == [] and not record["completed"]
    assert record["teacher_error"] == {"param": "reasoning_effort"} and "BadRequestError" in record["error"]


class CarryingTeacher(FakeTeacher):
    """The scripted reader, asking for its earlier reasoning back and keeping every observation it was handed."""

    carries_reasoning = True

    def __init__(self):
        self.seen = []

    def respond(self, messages, tools, attempt):
        self.seen.append(messages)
        return super().respond(messages, tools, attempt)


def test_a_carrying_teacher_reads_its_own_earlier_reasoning_on_each_turn(env, tmp_path):
    protocol, built = env
    path = tmp_path / "slice.png"
    Image.fromarray(synthetic_brain(lesions=((150, 200, 190, 240),))).save(path)
    row = {"prompt": "A T2 brain MRI slice.", "image": str(path), "boxes": [[150, 200, 40, 40]], "case_id": "carry"}
    carrying = CarryingTeacher()
    record = episodes.play_teacher_episode(built, protocol, carrying, row, Attempt(0, seed=0, temperature=1.0))
    carried = [[m.get("reasoning_content") for m in seen if m["role"] == "assistant"] for seen in carrying.seen]
    assert carried == [
        [],
        ["Compare the hemispheres and list the bright regions first."],
        ["Compare the hemispheres and list the bright regions first.", "Measure the largest region."],
    ]
    assert record["backend"] == "fake" and record["reasoning_kind"] == "summary"
