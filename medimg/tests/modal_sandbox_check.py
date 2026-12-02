"""End-to-end check of the brain_localiser cell on Halo's modal sandbox backend, run from inside a Modal function as a
trainer's environment actor would: one cell through the environment's tool path, then a raw probe of what the sandbox
exposes (the parent's environment variables, the network, /proc) and the address-space peak of the cell's imports.

From the repository root: ``modal run medimg/tests/modal_sandbox_check.py``. The app is ephemeral; the sandboxes it
starts are terminated before it returns.
"""

import base64
import io
import json
import sys
from pathlib import Path

import modal

# The repository on the machine that launches the app; inside the container the script sits alone in /root.
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/repo")
APP_NAME = "medimg-sandbox-check"
CANARY = "canary-not-a-real-key"
PROBE = """
import json, os, socket, sys
import radlib
found = {"env_canary": os.environ.get("WHITECIRCLE_API_KEY"), "env_keys": sorted(os.environ)}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3)
    found["network"] = "open"
except OSError as error:
    found["network"] = f"blocked: {error}"
for path in (f"/proc/{os.getppid()}/environ", "/proc/1/environ"):
    try:
        found[path] = CANARY_TEXT in open(path, "rb").read().decode(errors="replace")
    except OSError as error:
        found[path] = f"denied: {type(error).__name__}"
import subprocess
found["imports_under_limit_mb"] = {}
for limit in (512, 768, 1024, 1280, 1536, 2048):
    load = f"import resource; resource.setrlimit(resource.RLIMIT_AS, ({limit << 20}, {limit << 20})); import radlib"
    run = subprocess.run([sys.executable, "-c", load], capture_output=True, text=True)
    found["imports_under_limit_mb"][limit] = run.returncode == 0
control = "import resource; resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20)); bytearray(1 << 30)"
found["limit_enforced"] = subprocess.run([sys.executable, "-c", control], capture_output=True).returncode != 0
print(json.dumps(found))
""".replace("CANARY_TEXT", repr(CANARY))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "torchvision==0.26.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "transformers==5.24.1",
        "accelerate==1.11.0",
        "trl==1.14.2",
        "peft==0.22.0",
        "ray==2.58.2",
        "datasets==5.2.0",
        "openai",
        "mcp",
        "ddgs",
        "backoff",
        "multiprocess",
        "tabulate",
        "typer",
        "click",
        "pandas",
        "pyarrow",
        "huggingface-hub==1.33.0",
        "pydantic",
        "ruamel-yaml",
        "pillow",
        "numpy==2.4.6",
        "scipy==1.17.1",
    )
    .env({"PYTHONPATH": "/root/repo"})
    .add_local_dir(ROOT / "halo", remote_path="/root/repo/halo", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "medimg", remote_path="/root/repo/medimg", ignore=["**/__pycache__"])
)
app = modal.App(APP_NAME)

with image.imports():
    from PIL import Image

    from halo.environments.episodes.episode_keys import TASK_IMAGES_KEY
    from halo.environments.sandbox.modal_sandbox import ModalSandbox
    from medimg.env import environment, tools
    from medimg.tests.brains import synthetic_brain


def tool_turn(code: str) -> dict:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "python", "arguments": json.dumps({"code": code})},
    }
    return {"tool_calls": [call]}


def slice_uri(lesion: tuple[int, int, int, int]) -> str:
    buffer = io.BytesIO()
    Image.fromarray(synthetic_brain(lesions=(lesion,))).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@app.function(
    image=image, cpu=1.0, memory=4096, timeout=1200, secrets=[modal.Secret.from_dict({"WHITECIRCLE_API_KEY": CANARY})]
)
def check(memory_limit_mb: int | None) -> dict:
    report: dict = {}
    probe_sandbox = ModalSandbox(
        app_name=APP_NAME, image=environment.build_modal_image(), cpu=1.0, memory_mb=4096, memory_limit_mb=4096
    )
    try:
        with probe_sandbox.open_session() as session:
            for name, text in tools.session_files(synthetic_brain(), {"panels": []}).items():
                session.write_file(name, text)
            result = session.run(PROBE, language="python", timeout=60)
            report["probe"] = (
                json.loads(result.stdout) if result.ok else {"stdout": result.stdout, "stderr": result.stderr}
            )
    finally:
        probe_sandbox.close()

    options = {"app_name": APP_NAME, "cpu": 1.0, "memory_mb": 4096}
    if memory_limit_mb is not None:
        options["memory_limit_mb"] = memory_limit_mb
    env = environment.BrainLocaliserEnvironment(sandbox_backend="modal", sandbox_options=options)
    try:
        lesion = (150, 200, 180, 230)
        context = {TASK_IMAGES_KEY: (slice_uri(lesion),), "boxes": [[150, 200, 30, 30]]}
        ids, _ = env.reset(["Report any lesions on this slice."], [context])
        env.step(
            ids,
            [""],
            [tool_turn("print(crop_stats(140, 190, 190, 240)['mean'])\nprint(np.median(img[200:230, 150:180]))")],
        )
        env.step(ids, [""], [tool_turn("np.load('slice.b64')")])
        final = {"boxes": [{"box": list(lesion), "confidence": 0.9}], "search_complete": True}
        step = env.step(ids, [f"```json\n{json.dumps(final)}\n```"], [{}])[0]
        report["memory_limit_mb"] = env.sandbox.limits.memory_limit_mb
        report["tool_observations"] = [m.content for m in step.trajectory.messages if m.role == "tool"]
        report["inspections"] = step.trajectory.info["inspections"]
        report["total_reward"] = step.trajectory.total_reward
    finally:
        env.close()
    return report


@app.local_entrypoint()
def main(memory_limit_mb: int = 0) -> None:
    sys.stdout.write(json.dumps(check.remote(memory_limit_mb or None), indent=2) + "\n")
