"""A general-capability regression screen: one model served as the localiser eval serves it (medimg.eval.eval_run's
server, flags and budgets), played once at temperature 0 under a plain assistant system prompt over a fixed, seeded
sample of public benchmarks at pinned revisions, scored per item, with bootstrap intervals and a paired comparison of
two runs (:func:`compare`). medimg/eval/modal_capability_screen.py runs it on Modal. Standard library only at module
level; the loaders and the IFEval checkers import what only the screen's image holds.

    python -m medimg.eval.capability_screen --model <hub id[@revision] or dir> --run-id <id> --out <dir> [--limit N]
"""

import argparse
import base64
import copy
import json
import logging
import pathlib
import random
import re
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from importlib.metadata import version
from typing import Any

from medimg import vllm_server
from medimg.eval import contract, eval_run

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are a helpful assistant."
SEED = 0
CONCURRENCY = 64
REQUEST_TIMEOUT_S = 900
BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SEED = 0
# Public Hub datasets at the revisions the item sample was drawn from, each file read as it is published.
SOURCES = {
    "ifeval": {
        "repo": "google/IFEval",
        "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "files": ["ifeval_input_data.jsonl"],
    },
    "mmlu": {
        "repo": "cais/mmlu",
        "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
        "files": ["all/test-00000-of-00001.parquet"],
    },
    "gsm8k": {
        "repo": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "files": ["main/test-00000-of-00001.parquet"],
    },
    "ai2d": {
        "repo": "lmms-lab-encoder/ai2d",
        "revision": "c83a9b9692933aff8349157c88a413df9d02c4e5",
        "files": ["data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"],
    },
    "bfcl": {
        "repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "files": ["BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"],
    },
}
ITEMS = {"ifeval": 100, "mmlu": 100, "gsm8k": 100, "ai2d": 50, "bfcl": 50}
# Each reported metric: the benchmark whose records it reads and the record field it averages.
METRICS = {
    "ifeval_strict": ("ifeval", "correct"),
    "ifeval_loose": ("ifeval", "correct_loose"),
    "mmlu": ("mmlu", "correct"),
    "gsm8k": ("gsm8k", "correct"),
    "ai2d": ("ai2d", "correct"),
    "bfcl_simple": ("bfcl", "correct"),
}
MMLU_INSTRUCTION = (
    "Give your final answer on the last line as 'Answer: X', where X is the letter of the correct option."
)
GSM8K_INSTRUCTION = "Give your final answer on the last line as 'Answer: N', where N is a number."
AI2D_INSTRUCTION = "Answer with the option's letter from the given choices directly."
# BFCL's GORILLA_TO_OPENAPI for the Python categories: the gorilla type names a tool schema may carry.
OPENAPI_TYPES = {
    "integer": "integer",
    "number": "number",
    "float": "number",
    "string": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "dict": "object",
    "object": "object",
    "tuple": "array",
    "any": "string",
}
# BFCL's PYTHON_TYPE_MAPPING: the Python type a parsed argument must have for its gorilla schema type.
PYTHON_TYPES = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
_ANSWER = re.compile(r"(?i:answer)\s*(?:(?i:is)\s*)?[:：]?\s*\**\s*\(?([A-Z])\)?\**(?![A-Za-z0-9])")
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([A-Z])\s*\}?\s*\}")
_BARE = re.compile(r"\**\(?([A-Z])\)?[.:]?\**")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_BFCL_NOISE = re.compile(r"[ ,./\-_*^]")


def _hub_files(source: dict[str, Any]) -> list[pathlib.Path]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  in the image only

    return [
        pathlib.Path(
            hf_hub_download(source["repo"], name, repo_type="dataset", revision=source["revision"], token=False)
        )
        for name in source["files"]
    ]


def _read_parquet(paths: Sequence[pathlib.Path]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq  # noqa: PLC0415  in the image only

    return [row for path in paths for row in pq.read_table(path).to_pylist()]


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample_indices(total: int, count: int, benchmark: str, seed: int) -> list[int]:
    """``count`` row indices of ``total``, drawn once per (benchmark, seed) and sorted."""
    return sorted(random.Random(f"{benchmark}:{seed}").sample(range(total), count))


def stratified_indices(groups: Sequence[str], count: int, benchmark: str, seed: int) -> list[int]:
    """``count`` row indices spread as evenly as possible over the distinct values of ``groups`` (one per row): each
    group gets ``count // groups`` rows and a seeded choice of groups one more; sorted."""
    rng = random.Random(f"{benchmark}:{seed}")
    members: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    names = sorted(members)
    share, extra = divmod(count, len(names))
    bonus = set(rng.sample(names, extra))
    chosen = [i for name in names for i in rng.sample(members[name], share + (name in bonus))]
    return sorted(chosen)


def _options(options: Sequence[str]) -> tuple[str, str]:
    letters = "ABCDEFGHIJ"[: len(options)]
    return letters, "\n".join(f"{letter}. {option}" for letter, option in zip(letters, options, strict=True))


def _user(text: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def _image_uri(data: bytes) -> str:
    mime = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def ifeval_items(rows: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"ifeval/{row['key']}",
            "benchmark": "ifeval",
            "prompt": row["prompt"],
            "messages": _user(row["prompt"]),
            "gold": {k: row[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")},
        }
        for row in (rows[i] for i in sample_indices(len(rows), ITEMS["ifeval"], "ifeval", seed))
    ]


def mmlu_items(rows: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    items = []
    for index in stratified_indices([row["subject"] for row in rows], ITEMS["mmlu"], "mmlu", seed):
        row = rows[index]
        letters, listed = _options(row["choices"])
        subject = row["subject"].replace("_", " ")
        text = (
            f"The following is a multiple choice question about {subject}.\n\n{row['question']}\n\n{listed}\n\n"
            f"{MMLU_INSTRUCTION}"
        )
        items.append(
            {
                "id": f"mmlu/{index}",
                "benchmark": "mmlu",
                "prompt": text,
                "messages": _user(text),
                "letters": letters,
                "gold": letters[row["answer"]],
            }
        )
    return items


def gsm8k_items(rows: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    items = []
    for index in sample_indices(len(rows), ITEMS["gsm8k"], "gsm8k", seed):
        text = f"{rows[index]['question']}\n\n{GSM8K_INSTRUCTION}"
        gold = str(gsm8k_gold(rows[index]["answer"]))
        items.append(
            {"id": f"gsm8k/{index}", "benchmark": "gsm8k", "prompt": text, "messages": _user(text), "gold": gold}
        )
    return items


def ai2d_items(rows: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    items = []
    for index in sample_indices(len(rows), ITEMS["ai2d"], "ai2d", seed):
        row = rows[index]
        letters, listed = _options(row["options"])
        text = f"{row['question']}\n{listed}\n{AI2D_INSTRUCTION}"
        content = [
            {"type": "image_url", "image_url": {"url": _image_uri(row["image"]["bytes"])}},
            {"type": "text", "text": text},
        ]
        items.append(
            {
                "id": f"ai2d/{index}",
                "benchmark": "ai2d",
                "prompt": text,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
                "letters": letters,
                "gold": letters[int(row["answer"])],
            }
        )
    return items


def bfcl_items(
    questions: Sequence[dict[str, Any]], answers: Sequence[dict[str, Any]], seed: int
) -> list[dict[str, Any]]:
    ground_truth = {answer["id"]: answer["ground_truth"] for answer in answers}
    items = []
    for index in sample_indices(len(questions), ITEMS["bfcl"], "bfcl", seed):
        row = questions[index]
        turn = row["question"][0]
        items.append(
            {
                "id": f"bfcl/{row['id']}",
                "benchmark": "bfcl",
                "prompt": "\n".join(message["content"] for message in turn),
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *turn],
                "tools": [bfcl_tool(function) for function in row["function"]],
                "gold": {"function": row["function"][0], "ground_truth": ground_truth[row["id"]][0]},
            }
        )
    return items


def load_items(seed: int = SEED, limit: int = 0) -> list[dict[str, Any]]:
    """The screen's fixed items, downloaded without a token; ``limit`` keeps the first ``limit`` of each benchmark's
    sample, so a smoke run's items are a subset of the full run's."""
    files = {name: _hub_files(source) for name, source in SOURCES.items()}
    by_benchmark = [
        ifeval_items(_read_jsonl(files["ifeval"][0]), seed),
        mmlu_items(_read_parquet(files["mmlu"]), seed),
        gsm8k_items(_read_parquet(files["gsm8k"]), seed),
        ai2d_items(_read_parquet(files["ai2d"]), seed),
        bfcl_items(_read_jsonl(files["bfcl"][0]), _read_jsonl(files["bfcl"][1]), seed),
    ]
    return [item for items in by_benchmark for item in items[: limit or None]]


def parse_choice(text: str | None, letters: str) -> str | None:
    """The option letter a response commits to: the last ``Answer: X`` (or ``answer is X``) naming one of
    ``letters``, else the last ``\\boxed{X}``, else a last line that is the letter alone; ``None`` otherwise."""
    if not text:
        return None
    for pattern in (_ANSWER, _BOXED):
        found = [letter for letter in pattern.findall(text) if letter in letters]
        if found:
            return found[-1]
    bare = _BARE.fullmatch(text.strip().splitlines()[-1].strip()) if text.strip() else None
    return bare.group(1) if bare and bare.group(1) in letters else None


def parse_last_number(text: str | None) -> Decimal | None:
    """The last number written in ``text`` (thousands commas dropped), ``None`` when there is none."""
    found = _NUMBER.findall(text or "")
    return Decimal(found[-1].replace(",", "")) if found else None


def gsm8k_gold(answer: str) -> Decimal:
    """The number after a GSM8K solution's ``####``."""
    return Decimal(answer.rsplit("####", 1)[1].strip().replace(",", ""))


def bfcl_name(name: str) -> str:
    """A BFCL function name as the tool schema carries it: dots become underscores, as BFCL does for FC models."""
    return name.replace(".", "_")


def _openapi_type(spec: dict[str, Any]) -> None:
    spec["type"] = OPENAPI_TYPES.get(spec.get("type"), "string")
    if "properties" in spec:
        _openapi_properties(spec["properties"])
    elif "items" in spec:
        _openapi_type(spec["items"])


def _openapi_properties(properties: dict[str, Any]) -> None:
    for spec in properties.values():
        if spec.get("type") == "float":
            spec["format"] = "float"
            spec["description"] = spec.get("description", "") + " This is a float type value."
        _openapi_type(spec)


def bfcl_tool(function: dict[str, Any]) -> dict[str, Any]:
    """A BFCL function as an OpenAI ``tools`` entry, converted as BFCL's ``convert_to_tool`` does for FC models."""
    function = copy.deepcopy(function)
    function["name"] = bfcl_name(function["name"])
    function["parameters"]["type"] = "object"
    _openapi_properties(function["parameters"]["properties"])
    return {"type": "function", "function": function}


def standardize_string(text: str) -> str:
    """BFCL's string normalisation: no spaces or ``,./-_*^``, lower case, single quotes as double."""
    return _BFCL_NOISE.sub("", text).lower().replace("'", '"')


def _standard(value: Any) -> Any:
    return standardize_string(value) if isinstance(value, str) else value


def _dict_matches(value: dict[str, Any], accepted: dict[str, list[Any]]) -> bool:
    for key, item in value.items():
        if key not in accepted or _standard(item) not in [_standard(a) for a in accepted[key]]:
            return False
    return all(key in value or "" in options for key, options in accepted.items())


def _value_error(spec: dict[str, Any], value: Any, accepted: list[Any]) -> str | None:
    kind = spec["type"]
    expected = PYTHON_TYPES[kind]
    if kind == "float" and type(value) is int:
        value = float(value)
    answer_type = next((type(option) for option in accepted if option != ""), None)
    if type(value) is not expected:
        # BFCL's variable case: a value of the possible answers' own type is compared as written.
        if answer_type is not None and type(value) is answer_type:
            return None if value in accepted else "value"
        return "type"
    if answer_type not in (None, expected):
        matched = value in accepted
    elif expected is dict:
        matched = any(isinstance(option, dict) and _dict_matches(value, option) for option in accepted)
    elif expected is list and spec.get("items", {}).get("type") == "dict":
        matched = any(
            isinstance(option, list)
            and len(option) == len(value)
            and all(isinstance(v, dict) and _dict_matches(v, o) for v, o in zip(value, option, strict=True))
            for option in accepted
        )
    elif expected is list:
        matched = [_standard(v) for v in value] in [
            [_standard(o) for o in option] for option in accepted if isinstance(option, list)
        ]
    elif expected is str:
        matched = standardize_string(value) in [standardize_string(o) for o in accepted if isinstance(o, str)]
    else:
        matched = value in accepted
    return None if matched else "value"


def bfcl_check(calls: Sequence[dict[str, Any]], function: dict[str, Any], ground_truth: dict[str, Any]) -> str | None:
    """Why ``calls`` (each ``{"name", "arguments"}`` with arguments parsed, or ``None`` when unparseable) fail BFCL's
    simple-category AST check of ``function`` against ``ground_truth`` (``{name: {param: [accepted values]}}``, ``""``
    marking an optional parameter), or ``None`` when they pass."""
    if len(calls) != 1:
        return "wrong_count"
    ((gold_name, gold_args),) = ground_truth.items()
    if calls[0]["name"] != bfcl_name(gold_name):
        return "wrong_func_name"
    args = calls[0]["arguments"]
    if not isinstance(args, dict):
        return "unparsed_arguments"
    params = function["parameters"]["properties"]
    if any(name not in args for name in function["parameters"].get("required", [])):
        return "missing_required"
    for name, value in args.items():
        if name not in params or name not in gold_args:
            return "unexpected_param"
        error = _value_error(params[name], value, gold_args[name])
        if error:
            return f"{error}:{name}"
    if any(name not in args and "" not in options for name, options in gold_args.items()):
        return "missing_optional"
    return None


def ifeval_scores(gold: dict[str, Any], response: str) -> tuple[bool, bool]:
    """Prompt-level strict and loose instruction following, by lm-eval's IFEval checkers."""
    from lm_eval.tasks.ifeval import utils as ifeval  # noqa: PLC0415  in the screen's image layer only

    result = ifeval.process_results(gold, [response])
    return result["prompt_level_strict_acc"], result["prompt_level_loose_acc"]


def request_body(item: dict[str, Any], budgets: dict[str, Any]) -> dict[str, Any]:
    """Greedy, every filter and penalty off and sent, under the contract's per-turn token and thinking caps; no
    reasoning level and no template variables, as the localiser eval sends."""
    body = {
        "model": eval_run.SERVED_NAME,
        "messages": item["messages"],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "seed": SEED,
        "max_tokens": budgets["max_tokens"],
        "thinking_token_budget": budgets["max_thinking_tokens"],
    }
    if "tools" in item:
        body["tools"] = item["tools"]
    return body


def _complete(url: str, body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read())
    except OSError as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []
    for call in message.get("tool_calls") or []:
        try:
            arguments = json.loads(call["function"]["arguments"])
        except (json.JSONDecodeError, TypeError):
            arguments = None
        calls.append({"name": call["function"]["name"], "arguments": arguments})
    return calls


def score(item: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """The item's record: the response (reasoning apart from the answer), what was parsed from it and whether it is
    correct. A response that errored, or hit the token cap before an answer, is wrong."""
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content")
    record = {
        "id": item["id"],
        "benchmark": item["benchmark"],
        "prompt": item["prompt"],
        "reasoning": message.get("reasoning") or message.get("reasoning_content"),
        "content": content,
        "tool_calls": message.get("tool_calls"),
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": (response.get("usage") or {}).get("completion_tokens"),
        "gold": item["gold"],
        "error": response.get("error"),
    }
    benchmark = item["benchmark"]
    if benchmark == "ifeval":
        parsed = content if content and content.strip() else None
        strict, loose = ifeval_scores(item["gold"], content or "") if parsed else (False, False)
        record |= {"parsed": parsed, "correct": strict, "correct_loose": loose}
    elif benchmark in ("mmlu", "ai2d"):
        parsed = parse_choice(content, item["letters"])
        record |= {"parsed": parsed, "correct": parsed == item["gold"]}
    elif benchmark == "gsm8k":
        number = parse_last_number(content)
        parsed = None if number is None else str(number)
        record |= {"parsed": parsed, "correct": number is not None and number == Decimal(item["gold"])}
    else:
        parsed = _tool_calls(message) or None
        failure = bfcl_check(parsed or [], item["gold"]["function"], item["gold"]["ground_truth"])
        record |= {"parsed": parsed, "correct": failure is None, "failure": failure}
    record["capped_no_answer"] = record["finish_reason"] == "length" and parsed is None
    return record


def bootstrap_interval(values: Sequence[float]) -> tuple[float, float]:
    """The percentile interval of the mean of ``values`` over resamples of its items."""
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(BOOTSTRAP_RESAMPLES))
    tail = (1 - CONFIDENCE_LEVEL) / 2
    return means[round(tail * (BOOTSTRAP_RESAMPLES - 1))], means[round((1 - tail) * (BOOTSTRAP_RESAMPLES - 1))]


def _metric_values(records: Sequence[dict[str, Any]], metric: str) -> dict[str, float]:
    benchmark, field = METRICS[metric]
    return {record["id"]: float(record[field]) for record in records if record["benchmark"] == benchmark}


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per metric: n, accuracy and its bootstrap interval, and the benchmark's responses that errored, hit the token
    cap, or hit it with no answer."""
    summary = {}
    for metric, (benchmark, _) in METRICS.items():
        values = list(_metric_values(records, metric).values())
        if not values:
            continue
        mine = [record for record in records if record["benchmark"] == benchmark]
        summary[metric] = {
            "n": len(values),
            "accuracy": sum(values) / len(values),
            "ci": bootstrap_interval(values),
            "request_errors": sum(record["error"] is not None for record in mine),
            "length_capped": sum(record["finish_reason"] == "length" for record in mine),
            "capped_no_answer": sum(record["capped_no_answer"] for record in mine),
        }
    return summary


def compare(base_records: Sequence[dict[str, Any]], ft_records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per metric: both accuracies and their difference (fine-tuned less base) with a paired bootstrap interval,
    items paired by id. Raises ``ValueError`` when the two runs did not play the same items."""
    comparison = {}
    for metric in METRICS:
        base, ft = _metric_values(base_records, metric), _metric_values(ft_records, metric)
        if base.keys() != ft.keys():
            raise ValueError(f"{metric}: the runs played different items ({len(base)} and {len(ft)}); pair like runs")
        if not base:
            continue
        ids = sorted(base)
        differences = [ft[i] - base[i] for i in ids]
        comparison[metric] = {
            "n": len(ids),
            "base": sum(base.values()) / len(ids),
            "ft": sum(ft.values()) / len(ids),
            "delta": sum(differences) / len(ids),
            "ci": bootstrap_interval(differences),
        }
    return comparison


def format_table(names: tuple[str, str], summaries: tuple[dict, dict], comparison: dict[str, dict]) -> str:
    """The comparison as a text table: each run's accuracy with its interval and capped-without-answer count, and the
    paired difference."""
    base_name, ft_name = names
    lines = [f"{'metric':<14} {'n':>4}  {base_name:<22} {ft_name:<22} {'delta [95% CI]':<24}"]
    for metric, row in comparison.items():
        cells = []
        for summary in summaries:
            s = summary[metric]
            cells.append(f"{s['accuracy']:.3f} [{s['ci'][0]:.3f},{s['ci'][1]:.3f}] c{s['capped_no_answer']}")
        delta = f"{row['delta']:+.3f} [{row['ci'][0]:+.3f},{row['ci'][1]:+.3f}]"
        lines.append(f"{metric:<14} {row['n']:>4}  {cells[0]:<22} {cells[1]:<22} {delta:<24}")
    return "\n".join(lines)


def run(model: str, run_id: str, out: pathlib.Path, limit: int = 0, seed: int = SEED) -> tuple[list[dict], dict]:
    """Serve ``model`` and play the screen's items on it once; writes ``<out>/<run_id>.jsonl``, its summary and the
    server log, and returns the records and the summary."""
    terms = contract.load()
    budgets = terms["budgets"]
    items = load_items(seed, limit)
    model_dir, model_id = eval_run.resolve_model(model)
    server_cmd = vllm_server.serve_command(str(model_dir), eval_run.SERVED_NAME, budgets["max_model_len"])
    eval_run._require_serving(terms, server_cmd)
    out.mkdir(parents=True, exist_ok=True)
    logger.info("server: %s", server_cmd)
    server = vllm_server.tee(server_cmd, out / f"{run_id}.vllm.log", "vllm", eval_run._server_env(), cwd="/tmp")
    try:
        vllm_server.wait_health(vllm_server.URL, server, 1200)
        started = time.monotonic()
        logger.info("%d items, %d requests at once", len(items), CONCURRENCY)
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            responses = list(pool.map(lambda item: _complete(vllm_server.URL, request_body(item, budgets)), items))
        wall = time.monotonic() - started
    finally:
        vllm_server.stop(server)
    records = [score(item, response) for item, response in zip(items, responses, strict=True)]
    metrics = summarize(records)
    sampling = {k: v for k, v in request_body({"messages": []}, budgets).items() if k not in ("messages", "model")}
    summary = {
        "run_id": run_id,
        **model_id,
        "seed": seed,
        "limit": limit,
        "valid": not any(record["error"] for record in records),
        "system_prompt": SYSTEM_PROMPT,
        "sampling": sampling,
        "server_cmd": server_cmd,
        "sources": SOURCES,
        "lm_eval": version("lm_eval"),
        "item_ids": {name: [r["id"] for r in records if r["benchmark"] == name] for name in ITEMS},
        "wall_s": round(wall),
        "completion_tokens": sum(record["completion_tokens"] or 0 for record in records),
        "metrics": metrics,
    }
    with (out / f"{run_id}.jsonl").open("w") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)
    (out / f"{run_id}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return records, summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[screen] %(asctime)s %(message)s", force=True)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="a public Hub model id (repo[@revision]) or a local directory")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="the first N items of each benchmark (a smoke run)")
    parser.add_argument("--seed", type=int, default=SEED, help="the item sample's seed")
    args = parser.parse_args()
    _, summary = run(args.model, args.run_id, args.out, args.limit, args.seed)
    logger.info("%s", json.dumps({k: summary[k] for k in ("valid", "wall_s", "metrics")}, indent=1))


if __name__ == "__main__":
    main()
