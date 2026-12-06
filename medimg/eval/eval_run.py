"""The brain localiser's eval under its frozen contract (medimg/eval/contract.toml), credential-free, on one GPU: the
model served by vLLM, one process per sampling seed (medimg.eval.seed_pass) whose tool cells run confined on this host,
scored by medimg.eval.nova_scorer with patient-clustered intervals.

Reproduce, as root in the Halo hopper image on one GPU host with the checkout at /workspace and no credential set:

    python -m medimg.eval.eval_run --model <hub id or dir> --eval-set <hub dataset id or dir> --run-id <id> \
        [--no-tools] [--sandbox confined|bubblewrap] [--out-root <dir>]

``confined`` (the default) runs each session's cells as an unprivileged uid of their own, on a host whose inputs,
outputs, caches, checkout and world-writable directories are root's alone (medimg.env.host_lockdown, as the HF job
does); ``bubblewrap`` jails the cells where the host allows user namespaces, the choice for most hosts. Before any
episode a probe cell must reach no credential, the eval set, the outputs or the caches. It restarts itself without any
credential in its environment and deletes the credential caches before reading an input, refuses to start while a
credential, the gold boxes or the outputs are in reach of a cell, and refuses a run that differs from the contract
unless --exploratory (outputs then labelled so). A brain_v3b test set needs --final, once per model. Under
<out-root>/<run-id>/: <set>.predictions.jsonl, <set>.metrics.json (the contract inside), config.json, vllm.log and
credentials.json; the process exits 1 when the run is invalid (any generation, request or episode error, or any
request timeout). medimg/eval/hf_eval.py runs it on Hugging Face Jobs. Standard library only at module level.
"""

import argparse
import json
import logging
import multiprocessing
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from medimg import credentials, vllm_server
from medimg.eval import contract, eval_set, prompt_variants

logger = logging.getLogger(__name__)

SERVED_NAME = "student"
OUT_ROOT = "/runs/eval"
SEALS = "sealed"
# The keys of medimg.eval.seed_pass.SANDBOX_OPTIONS; the contract admits all but the unconfined ``local``.
SANDBOXES = ("confined", "bubblewrap", "local")
# Concurrent episodes per seed: on one H200 three seeds of 24 end no request on a timeout.
CONCURRENCY = 24
# medimg.env.environment.ToolObservations; the contract's is ``real``.
TOOL_OBSERVATIONS = ("real", "sham", "empty")


def resolve_model(reference: str) -> tuple[pathlib.Path, dict[str, str]]:
    """A local model directory, or a public Hub model downloaded without a token (``repo@revision`` pins one), and
    what identifies it."""
    path = pathlib.Path(reference)
    if path.is_dir():
        return path, {"model": reference}
    from huggingface_hub import snapshot_download  # noqa: PLC0415  in the training image only

    repo, _, revision = reference.partition("@")
    local = pathlib.Path(snapshot_download(repo, revision=revision or None, token=False))
    return local, {"model": repo, "revision": local.name}


def seal_path(out_root: pathlib.Path, model: str) -> pathlib.Path:
    return out_root / SEALS / (re.sub(r"[^A-Za-z0-9._-]+", "--", model.strip("/")) + ".json")


def seal(out_root: pathlib.Path, model: str, run_id: str) -> pathlib.Path:
    """Claim the one final (test) run ``model`` gets; raises ``SystemExit`` when it was claimed before."""
    path = seal_path(out_root, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as f:
            json.dump({"model": model, "run_id": run_id, "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ")}, f)
    except FileExistsError as exists:
        raise SystemExit(
            f"{model} already had its final test run ({path.read_text()}); the test split is spent"
        ) from exists
    return path


def require_seal(path: pathlib.Path, model: str, run_id: str) -> None:
    """Raises ``SystemExit`` unless ``path`` is the seal a supervisor claimed for this model's final run."""
    claimed = json.loads(path.read_text())
    if (claimed["model"], claimed["run_id"]) != (model, run_id):
        raise SystemExit(f"{path} seals {claimed}, not {model} run {run_id}")


def _require_serving(terms: dict[str, Any], server_cmd: str) -> None:
    serving = terms["serving"]
    for flag in (
        f"--chat-template /workspace/{serving['chat_template']}",
        f"--reasoning-parser {serving['reasoning_parser']}",
        f"--tool-call-parser {serving['tool_call_parser']}",
        f"--max-model-len {terms['budgets']['max_model_len']}",
    ):
        if flag not in server_cmd:
            raise RuntimeError(f"the server command lacks the contract's {flag!r}: {server_cmd}")
    if serving["engine_image"] != vllm_server.VLLM_IMAGE:
        raise RuntimeError(f"vLLM comes from {vllm_server.VLLM_IMAGE}, the contract's from {serving['engine_image']}")


def external_server(
    url: str, served_name: str, max_model_len: int, model_id: dict[str, str], timeout_s: float, api_key: str
) -> dict:
    """What can be checked of a vLLM server started outside this process (``--server-url``): it answers /health within
    ``timeout_s``, serves ``served_name`` at the contract's context length and, for a Hub model, that repository.
    Raises ``SystemExit`` otherwise. Its chat template, parsers and engine flags come from the launch line
    (``python3 -m medimg.eval.reproduce --print-server-command``) and cannot be read back."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise SystemExit(f"{url}/health did not answer in {timeout_s:.0f}s") from None
            time.sleep(5)
    request = urllib.request.Request(f"{url}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            served = json.load(response)["data"]
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise
        raise SystemExit(f"{url} refused the API key (401): set VLLM_API_KEY to the key it was started with") from None
    entry = next((m for m in served if m["id"] == served_name), None)
    if entry is None:
        raise SystemExit(
            f"{url} serves {[m['id'] for m in served]}, not {served_name!r}: start it with the launch line"
        )
    if entry.get("max_model_len") != max_model_len:
        raise SystemExit(f"{url} serves a context of {entry.get('max_model_len')}, the contract's is {max_model_len}")
    if "revision" in model_id and entry.get("root") != model_id["model"]:
        raise SystemExit(f"{url} serves {entry.get('root')}, not {model_id['model']}")
    return {
        "url": url,
        "served_model": entry.get("root"),
        "max_model_len": entry["max_model_len"],
        "unverified": "chat template, parsers and engine flags, set by the documented launch line",
    }


def read_api_key(path: pathlib.Path | None) -> str:
    """The API key in ``path`` (``EMPTY`` without one), the file deleted whatever the read does."""
    if path is None:
        return "EMPTY"
    try:
        return path.read_text().strip()
    finally:
        path.unlink(missing_ok=True)


def _server_env() -> dict[str, str]:
    """vLLM's clean environment, homed where this process's user may write, offline on a model already on disk."""
    env = {**vllm_server.server_env(), "HOME": os.environ["HOME"], "HF_HUB_OFFLINE": "1"}
    env["HF_HOME"] = os.environ.get("HF_HOME", env["HF_HOME"])
    return credentials.without_credentials(env)


def evaluate(
    *,
    model_dir: pathlib.Path,
    rows: list[dict[str, Any]],
    set_name: str,
    out: pathlib.Path,
    terms: dict[str, Any],
    mode: str,
    sandbox: str,
    seeds: list[int],
    sampler: dict[str, float],
    max_turns: int,
    concurrency: int,
    header: dict[str, Any],
    native_template: bool,
    tool_observations: str,
    box_convention: str,
    scope_instruction: bool,
    server_url: str | None = None,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    """Serve the model (or use the server already at ``server_url``) and play ``rows`` once per seed, each seed in a
    spawned process. Writes the predictions, metrics, config and any server log under ``out``; returns the metrics."""
    from medimg.eval import records, seed_pass  # noqa: PLC0415  in the training image only

    budgets, scoring = terms["budgets"], terms["scoring"]
    if server_url:
        server, server_cmd, url = None, f"external: {server_url}", server_url
    else:
        server_cmd = vllm_server.serve_command(str(model_dir), SERVED_NAME, budgets["max_model_len"], native_template)
        if not native_template:
            _require_serving(terms, server_cmd)
        server, url = vllm_server.tee(server_cmd, out / "vllm.log", "vllm", _server_env(), cwd="/tmp"), vllm_server.URL
    logger.info("server: %s", server_cmd)
    try:
        if server is not None:
            vllm_server.wait_health(url, server, 1200)
        jobs = [
            seed_pass.SeedPass(
                model=str(model_dir),
                protocol=str(contract.REPO / terms["serving"]["protocol"]),
                terms=terms,
                mode=mode,
                sandbox_backend=sandbox,
                max_turns=max_turns,
                sampler=sampler,
                server_url=url,
                served_name=SERVED_NAME,
                concurrency=concurrency,
                seed=seed,
                rows=rows,
                native_template=native_template,
                tool_observations=tool_observations,
                box_convention=box_convention,
                scope_instruction=scope_instruction,
                api_key=api_key,
            )
            for seed in seeds
        ]
        started = time.monotonic()
        logger.info("%s: %d images, seeds %s, %d episodes each at once", set_name, len(rows), seeds, concurrency)
        # Spawned, not forked: a pass must not inherit this process's threads.
        with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
            passes = list(pool.map(seed_pass.play_seed, jobs))
        wall = time.monotonic() - started
    finally:
        if server is not None:
            vllm_server.stop(server)
    run_contract, run_records = records.merge_seed_passes(
        [
            (job.seed, pass_contract, pass_records)
            for job, (pass_contract, pass_records, _) in zip(jobs, passes, strict=True)
        ]
    )
    timeouts = sum(timed_out for _, _, timed_out in passes)
    (out / "config.json").write_text(json.dumps({**header, "server_cmd": server_cmd, **run_contract}, indent=1))
    with (out / f"{set_name}.predictions.jsonl").open("w") as f:
        f.writelines(json.dumps(record, default=float) + "\n" for record in run_records)
    metrics = records.split_metrics(
        run_records,
        run_contract["sampling"],
        scoring["bootstrap_resamples"],
        scoring["confidence_level"],
        scoring["bootstrap_seed"],
    )
    tokens = sum(record["completion_tokens"] for record in run_records)
    metrics = {
        **header,
        "validity": records.validity(run_records, timeouts, terms["validity"]),
        "throughput": {
            "wall_s": round(wall),
            "concurrent_episodes": concurrency * len(seeds),
            "episodes_per_min": round(len(run_records) / wall * 60, 1),
            "completion_tokens_per_s": round(tokens / wall),
        },
        **metrics,
    }
    (out / f"{set_name}.metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[eval] %(asctime)s %(message)s", force=True)
    # Importing Halo sets the root logger to WARNING; this module's lines (the summary among them) stay at INFO.
    logger.setLevel(logging.INFO)
    credentials.reexec_without_credentials(__spec__.name)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="a public Hub model id (repo[@revision]) or a local directory")
    parser.add_argument("--eval-set", required=True, help="a public Hub dataset id (repo[@revision]) or a directory")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out-root", type=pathlib.Path, default=pathlib.Path(OUT_ROOT))
    parser.add_argument("--no-tools", action="store_true", help="one turn, no tool schema: the direct-grounding arm")
    parser.add_argument("--sandbox", choices=SANDBOXES, default="confined", help="where tool cells run")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY, help="concurrent episodes per seed")
    parser.add_argument("--final", action="store_true", help="the model's one run on the sealed brain_v3b test set")
    parser.add_argument("--exploratory", action="store_true", help="allow settings off the contract; label outputs")
    parser.add_argument("--seal-claimed", type=pathlib.Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--server-url",
        default=os.environ.get("VLLM_SERVER_URL") or None,
        help="a vLLM server already serving the model as 'student' from the launch line that "
        "`python3 -m medimg.eval.reproduce --print-server-command` prints (default: $VLLM_SERVER_URL; unset: start one)",
    )
    parser.add_argument(
        "--server-api-key-file",
        type=pathlib.Path,
        help="with --server-url: a root-only file holding the server's API key, read once and deleted",
    )
    terms = contract.load()
    sampling = terms["sampling"]
    parser.add_argument(
        "--seeds",
        default=",".join(map(str, sampling["seeds"])),
        help="with --final, the seeds of a rerun (recorded); otherwise exploratory",
    )
    parser.add_argument("--temperature", type=float, default=sampling["temperature"], help="exploratory only")
    parser.add_argument("--top-p", type=float, default=sampling["top_p"], help="exploratory only")
    parser.add_argument("--top-k", type=int, default=sampling["top_k"], help="exploratory only")
    parser.add_argument("--max-turns", type=int, help="exploratory only (default: the mode's)")
    parser.add_argument("--limit", type=int, default=0, help="exploratory only: a seeded subset of the eval set")
    parser.add_argument(
        "--native-template",
        action="store_true",
        help="exploratory, with --no-tools: serve a model outside the Qwen3.5 family on its own chat template, with "
        "no reasoning parser or thinking budget",
    )
    parser.add_argument(
        "--tool-observations",
        choices=TOOL_OBSERVATIONS,
        default="real",
        help="exploratory unless real: what the model reads of each cell it ran, its output, the output with every "
        "computed number redrawn (sham) or a fixed withheld notice (empty)",
    )
    parser.add_argument(
        "--box-convention",
        choices=prompt_variants.BOX_CONVENTIONS,
        default="pixel_xy",
        help="exploratory unless pixel_xy, with --no-tools: the box convention the prompt asks for and answers are "
        "read in",
    )
    parser.add_argument(
        "--scope-instruction",
        action="store_true",
        help="exploratory: append an instruction to report only locations and visual descriptions to the system prompt",
    )
    args = parser.parse_args()
    api_key = read_api_key(args.server_api_key_file)
    if args.box_convention != "pixel_xy" and not args.no_tools:
        parser.error(f"--box-convention {args.box_convention} rewrites the no-tools prompt: pass --no-tools")
    if args.native_template and not args.no_tools:
        parser.error("--native-template serves no tool-call parser: pass --no-tools")
    if args.tool_observations != "real" and args.no_tools:
        parser.error(f"--tool-observations {args.tool_observations} replaces tool outputs: drop --no-tools")

    mode = "no_tools" if args.no_tools else "tools"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error(f"--seeds takes distinct integers, got {args.seeds!r}")
    max_turns = args.max_turns or terms["modes"][mode]["max_turns"]
    # A final run on other seeds is a rerun of the contract run (a judge's, one seed at a time or on seeds of their
    # own): every other term holds, the seeds are recorded, and it claims a seal of its own.
    rerun = args.final and seeds != list(sampling["seeds"])
    settings = {
        "mode": mode,
        "sandbox": args.sandbox,
        "seeds": list(sampling["seeds"]) if rerun else seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_turns": max_turns,
        "limit": args.limit,
    }
    found = contract.deviations(terms, settings)
    if args.native_template:
        found.append("serving: the model's own chat template, no reasoning or tool-call parser, no thinking budget")
    if args.tool_observations != "real":
        found.append(f"tool observations: {args.tool_observations}, contract 'real'")
    if args.box_convention != "pixel_xy":
        found.append(
            f"box convention: {args.box_convention} in the prompt and the answer reading, contract 'pixel_xy'"
        )
    if args.scope_instruction:
        found.append(f"system prompt: the contract's plus the paragraph {prompt_variants.SCOPE_INSTRUCTION!r}")

    set_dir = eval_set.resolve(args.eval_set)
    set_meta, rows = eval_set.load(set_dir)
    kind, set_deviations = eval_set.split_kind(terms, rows)
    found += set_deviations
    if kind == "test" and not args.final:
        raise SystemExit("this eval set is brain_v3b's sealed test split: it runs only with --final, once per model")
    if args.final and kind != "test":
        raise SystemExit(f"--final is for the sealed brain_v3b test split; this eval set is {kind}")
    if args.final and args.exploratory:
        raise SystemExit("a --final run is under the contract; it cannot be exploratory")
    contract.require_frozen(terms, found, args.exploratory)
    rows = eval_set.subset(rows, args.limit)

    out = args.out_root / args.run_id
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty: pick another --run-id")
    model_dir, model_id = resolve_model(args.model)
    server_info = (
        external_server(args.server_url, SERVED_NAME, terms["budgets"]["max_model_len"], model_id, 1200, api_key)
        if args.server_url
        else None
    )
    if not args.server_url and not pathlib.Path(vllm_server.VENV, "bin", "python").exists():
        from medimg import hf_jobs  # noqa: PLC0415  only where the vLLM environment is not laid out yet

        hf_jobs.install_vllm_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    out.mkdir(parents=True, exist_ok=True)
    cells = "none" if mode == "no_tools" else args.sandbox
    key_files = [args.out_root / credentials.API_KEY_FILE, *filter(None, [args.server_api_key_file])]
    evidence = credentials.require_credential_free(cells_share_this_user=cells == "local", key_files=key_files)
    if cells in ("confined", "bubblewrap"):
        from medimg.eval import seed_pass  # noqa: PLC0415  in the training image only

        hf_home = os.environ.get("HF_HOME", str(pathlib.Path.home() / ".cache/huggingface"))
        paths = sorted({str(set_dir), str(args.out_root), hf_home, "/runs", "/data", "/root", "/var/run/secrets"})
        evidence["cell_probe"] = seed_pass.probe_cells(cells, paths)
        if evidence["cell_probe"]["reach"]:
            raise RuntimeError(f"a {cells} cell reaches: {'; '.join(evidence['cell_probe']['reach'])}")
    (out / "credentials.json").write_text(json.dumps(evidence, indent=1) + "\n")
    logger.info("credential-free: %s", json.dumps({k: v for k, v in evidence.items() if k != "environment_names"}))
    if args.final and args.seal_claimed:
        require_seal(args.seal_claimed, args.model, args.run_id)
    elif args.final:
        key = f"{args.model} seeds {','.join(map(str, seeds))}" if rerun else args.model
        logger.info("sealed: %s", seal(args.out_root, key, args.run_id))

    header = {
        "run_id": args.run_id,
        **model_id,
        "mode": mode,
        "sandbox": cells,
        "eval_set": {**set_meta, "reference": args.eval_set, "split": kind},
        "contract": contract.record(terms, found, args.exploratory),
        "commit": os.environ.get("HALO_EVAL_COMMIT", "unknown"),
        **({"seeds_run": seeds} if rerun else {}),
        **({"server": server_info} if server_info else {}),
    }
    metrics = evaluate(
        model_dir=model_dir,
        rows=rows,
        set_name=set_meta["name"],
        out=out,
        terms=terms,
        mode=mode,
        sandbox=args.sandbox,
        seeds=seeds,
        sampler={"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k},
        max_turns=max_turns,
        concurrency=args.concurrency,
        header=header,
        native_template=args.native_template,
        tool_observations=args.tool_observations,
        box_convention=args.box_convention,
        scope_instruction=args.scope_instruction,
        server_url=args.server_url,
        api_key=api_key,
    )
    summary = {k: metrics[k] for k in ("validity", "throughput", "metrics", "episodes")}
    logger.info("%s", json.dumps(summary, indent=1))
    if not metrics["validity"]["valid"]:
        logger.error("INVALID run: %s", metrics["validity"])
        sys.exit(1)


if __name__ == "__main__":
    main()
