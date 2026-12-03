import json
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from medimg.warmstart import export, sampling, selection, teacher
from medimg.warmstart.teacher import (
    Attempt,
    BudgetExhausted,
    FakeTeacher,
    OpenAITeacher,
    OpenRouterTeacher,
    Price,
    SpendCap,
    TeacherRequestError,
    TokenFactoryTeacher,
)


@pytest.fixture(autouse=True)
def fresh_parameter_memory():
    """Each test starts with no model known to refuse a parameter."""
    teacher.unsupported_by_model.clear()
    yield
    teacher.unsupported_by_model.clear()


CRITERIA = selection.Criteria(max_turn_tokens=2048, max_think_tokens=1024, max_episode_tokens=6144)
TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja"


def word_tokenizer() -> PreTrainedTokenizerFast:
    """A tokenizer with one token per whitespace-separated word, carrying the student's chat template."""
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = TEMPLATE.read_text()
    return tokenizer


WORDS = word_tokenizer()


def rejections(episode: dict, criteria: selection.Criteria = CRITERIA, think: str = "raw") -> dict:
    return selection.rejections(episode, criteria, WORDS, think)


def reasons(episode: dict, criteria: selection.Criteria = CRITERIA) -> list[str]:
    return list(rejections(episode, criteria))


def manifest_row(index: int, dataset: str, box_count: int, size_bin: str | None, stripped: bool, patient: str):
    return {
        "image": f"/data/{dataset}/{index}.png",
        "dataset": dataset,
        "box_count": box_count,
        "size_bin": size_bin,
        "skull_stripped": stripped,
        "patient_id": patient,
    }


def rows() -> list[dict]:
    out = []
    for i in range(400):
        out.append(manifest_row(i, "big", 1, "l", True, f"p{i % 40}"))
    for i in range(20):
        out.append(manifest_row(1000 + i, "rare", 2, "s", False, f"q{i % 5}"))
    for i in range(120):
        out.append(manifest_row(2000 + i, "normal", 0, None, i % 2 == 0, f"n{i}"))
    return out


def test_allocate_floors_every_stratum_and_sums_to_total():
    alloc = sampling.allocate({"a": 900, "b": 9, "c": 1}, 20, power=0.5)
    assert sum(alloc.values()) == 20
    assert alloc["c"] == 1 and alloc["b"] >= 1 and alloc["a"] > alloc["b"]
    assert sampling.allocate({"a": 900, "b": 100}, 10, power=1.0) == {"a": 9, "b": 1}
    assert sampling.allocate({"a": 2, "b": 1}, 10, power=0.5) == {"a": 2, "b": 1}


def test_stratified_sample_keeps_the_negative_share_and_spreads_patients():
    data = rows()
    sample = sampling.stratified_sample(data, 40, power=0.5, seed=0)
    assert len(sample) == 40 == len({r["image"] for r in sample})
    assert sum(not r["box_count"] for r in sample) == round(40 * 120 / len(data))
    strata = {sampling.stratum_of(r) for r in sample}
    assert strata == {sampling.stratum_of(r) for r in data}
    big = [r for r in sample if r["dataset"] == "big"]
    assert len({r["patient_id"] for r in big}) == len(big)
    assert len({sampling.stratum_of(r) for r in sample[: len(strata)]}) == len(strata)
    assert sample == sampling.stratified_sample(data, 40, power=0.5, seed=0)
    assert sample != sampling.stratified_sample(data, 40, power=0.5, seed=1)


def test_stratum_names_lesion_count_and_skull():
    assert sampling.stratum_of(manifest_row(0, "arc", 3, "m", False, "x")) == "arc/m/multi/skull"
    assert sampling.stratum_of(manifest_row(0, "ixi", 0, None, True, "x")) == "ixi/none/neg/stripped"


def test_numbers_must_come_from_a_source_at_the_quoted_precision():
    sources = ["{'mean': 0.6234, 'z_vs_head': 2.3127, 'inside': 0.41}", "crop_stats(140, 190, 190, 240)"]
    text = 'Mean 0.62, z 2.31, 41% inside, box at 140. ```json\n{"boxes": [{"box": [1, 2, 3, 4]}]}\n```'
    assert selection.unsupported_numbers(text, sources) == []
    assert selection.unsupported_numbers("A T2 slice; z-score 3.9 there.", sources) == ["3.9"]
    assert selection.unsupported_numbers("mean 0.63", sources) == ["0.63"]
    assert selection.unsupported_numbers("mean -0.62", sources) == ["-0.62"]
    assert selection.unsupported_numbers("a core of ~5000 px", ["{'area': 3186}"]) == ["5000"]


# Each final text is a teacher episode's (ws-tf-qwen-2), trimmed, beside the tool output that supports it.
@pytest.mark.parametrize(
    ("text", "printed"),
    [
        ("normal (mean 0.50, z \u22120.47), confirming true asymmetry", "{'mean': 0.5008, 'z_vs_head': -0.4667}"),
        ("Hemispheric symmetry is excellent (mean diffs \u2248 0.001).", "{'mean_diff': -0.0007}"),
        ("Findings:\n1. **Left focus**: bright.\n2. **Posterior right focus**: smaller.", "{'mean': 0.5}"),
        ("Core box ~[154, 222, 190, 250]; the line dips to 0.13.", "{'box': [154, 223, 188, 248], 'mean': 0.1303}"),
        ("centered around (x\u2248110\u2013175, y\u2248200\u2013270) and at ~x 288, y 311", "{'mean': 0.9}"),
        ("Peripheral dark areas (e.g., [80,338\u2026]) and box 150,307,171,330 are CSF.", "{'mean': 0.9}"),
        ("The upper-right quadrant has 7,676 bright pixels.", "{'count': 7676}"),
        ("high mirror correlation (0.87\u20130.90)", "{'correlation': 0.8754}, {'correlation': 0.8981}"),
        ("a single connected core (area \u22483200 px, mean \u22480.72)", "{'area': 3186, 'mean': 0.7237}"),
        ("central means nearly identical (0.401 vs 0.399)", "{'mean': 0.4011, 'mirror_mean': 0.3996}"),
        ("remaining tiny foci (\u2264120 px) are vessels, about 7\u00d7 its area, ~12\u00d710 px", "{'mean': 0.9}"),
    ],
)
def test_locations_estimates_and_rounded_quotes_are_supported(text, printed):
    assert selection.unsupported_numbers(text, [printed]) == []


def answer(boxes: list[list[int]]) -> str:
    payload = {"boxes": [{"box": b, "confidence": 0.7} for b in boxes], "search_complete": True}
    return f"Found it, z 2.31.\n```json\n{json.dumps(payload)}\n```"


def record(
    final: str | None = None,
    box_count: int = 1,
    outcome: float = 0.8,
    output: str = "{'z_vs_head': 2.3127}",
    visible: int = 300,
    image: str = "/a.png",
    attempt: int = 0,
    stratum: str = "s/l/single/skull",
    arguments: str | None = None,
    reasoning: str = "Check the bright region.",
) -> dict:
    final = answer([[10, 10, 50, 50]]) if final is None else final
    call = {"id": "c0", "type": "function", "function": {"name": "python"}}
    call["function"]["arguments"] = arguments or json.dumps({"code": "print(crop_stats(10, 10, 50, 50))"})
    return {
        "image": image,
        "case_id": "case",
        "attempt": attempt,
        "stratum": stratum,
        "box_count": box_count,
        "model": "m",
        "tools": [{"type": "function", "function": {"name": "python"}}],
        "messages": [
            {"role": "system", "content": "sys 480"},
            {"role": "user", "content": "A T2 slice.", "images": [image]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call],
                "thinking": reasoning,
                "reasoning_content": reasoning,
            },
            {"role": "tool", "content": output, "tool_call_id": "c0", "name": "python"},
            {"role": "assistant", "content": final},
        ],
        "final_response": final,
        "completed": True,
        "truncated": False,
        "reward": outcome,
        "info": {"errored_turns": [], "guard_refusals": 0, "localiser_metrics": {"r_out": outcome}},
        "turns": [{"visible_tokens": visible, "reasoning_chars": 24, "usage": {"completion_tokens": visible}}] * 2,
        "visible_tokens": 2 * visible,
        "cost_usd": 0.01,
        "error": None,
        "teacher_error": None,
        "crash": None,
    }


def test_a_clean_trajectory_is_accepted():
    assert reasons(record()) == []


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"outcome": 0.3}, "low_outcome"),
        ({"box_count": 0, "outcome": 0.0}, "false_positive"),
        ({"box_count": 0, "outcome": 0.5, "final": answer([])}, "negative_unexamined"),
        ({"output": "{'z_vs_head': 1.0}"}, "unsupported_number"),
        ({"reasoning": "word " * 1100}, "over_length"),
        ({"final": "word " * 2100 + answer([[10, 10, 50, 50]])}, "over_length"),
        ({"arguments": "{not json"}, "cell_failed"),
        ({"final": "no json block"}, "answer_invalid"),
    ],
)
def test_each_failed_check_is_reported(changes, reason):
    assert reason in reasons(record(**changes))


def test_a_crashed_episode_is_rejected():
    crashed = record() | {"crash": "Traceback ...", "info": {}, "completed": False}
    assert {"crashed", "no_answer"} <= set(reasons(crashed))


def test_errored_and_recovered_turns_and_episode_errors_are_rejected():
    errored = record()
    errored["info"]["errored_turns"] = [0]
    recovered = record()
    recovered["messages"][2]["truncated"] = True
    lost = record() | {"error": "BudgetExhausted: spent", "completed": False, "final_response": None}
    assert "cell_failed" in reasons(errored)
    assert "recovered_turn" in reasons(recovered)
    assert {"episode_error", "no_answer"} <= set(reasons(lost))


def test_an_examined_empty_answer_on_a_lesion_free_slice_is_accepted():
    clean = record(
        box_count=0,
        outcome=1.0,
        final="Nothing stands out.\n```json\n" + json.dumps({"boxes": [], "search_complete": True}) + "\n```",
    )
    assert reasons(clean) == []


def test_quotas_cap_each_image_and_stratum_and_take_distinct_images_first():
    accepted = [record(image=f"/{i}.png", attempt=a) for i in range(4) for a in range(3)]
    kept = selection.apply_quotas(accepted, {"s/l/single/skull": 4}, per_image_cap=2, stratum_cap_factor=1.5)
    assert len(kept) == 6
    assert {r["image"] for r in kept[:4]} == {f"/{i}.png" for i in range(4)}
    assert all(sum(r["image"] == k["image"] for r in kept) <= 2 for k in kept)
    assert all(r["attempt"] == 0 for r in kept[:4])


def test_stats_count_reasons_per_stratum():
    records = [record(), record(outcome=0.1, attempt=1)]
    why = [reasons(r) for r in records]
    stats = selection.selection_stats(records, why, records[:1], {"s/l/single/skull": 1})
    assert stats["accepted"] == 1 and stats["kept"] == 1 and stats["rejection_reasons"] == {"low_outcome": 1}
    assert stats["strata"]["s/l/single/skull"] == {
        "images_sampled": 1,
        "episodes": 2,
        "accepted": 1,
        "kept": 1,
        "reasons": {"low_outcome": 1},
    }


def test_sft_row_is_the_vision_tool_call_shape():
    row = export.sft_row(record(), "summary")
    assert set(row) == {"prompt", "tools"}
    system, user, call, tool, final = row["prompt"]
    assert system == {"role": "system", "content": "sys 480"}
    assert user["content"] == [{"type": "image", "image": "/a.png"}, {"type": "text", "text": "A T2 slice."}]
    assert call["tool_calls"][0]["function"]["arguments"] == {"code": "print(crop_stats(10, 10, 50, 50))"}
    assert call["reasoning_content"] == "Check the bright region." and "thinking" not in call
    assert tool == {"role": "tool", "content": "{'z_vs_head': 2.3127}", "tool_call_id": "c0", "name": "python"}
    assert final == {"role": "assistant", "content": record()["final_response"]}


def test_empty_think_mode_drops_the_reasoning_and_its_length_charge():
    call = export.sft_row(record(), "empty")["prompt"][2]
    assert "reasoning_content" not in call
    long = record(reasoning="word " * 1100)
    assert "over_length" in rejections(long)
    assert rejections(long, think="empty") == {}
    assert set(export.THINK_MODES) == {"summary", "raw", "empty"}


def test_raw_think_mode_keeps_the_reasoning_verbatim_and_records_its_provenance():
    raw = record() | {"backend": "tokenfactory", "sampling": {"temperature": 0.6, "top_p": 0.95}}
    assert export.sft_row(raw, "raw")["prompt"][2]["reasoning_content"] == "Check the bright region."
    meta = export.sft_meta(raw | {"run_id": "tf"}, "raw")
    assert meta["backend"] == "tokenfactory" and meta["sampling"] == {"temperature": 0.6, "top_p": 0.95}
    assert "raw reasoning" in meta["think"] and "not a summary" in meta["think"]


def test_turn_tokens_count_what_each_turn_generates_under_the_template():
    episode = record()
    lengths = selection.turn_tokens(export.sft_row(episode, "raw"), WORDS)
    call = "Check the bright region.\n</think>\n\n<tool_call>\n<function=python>\n<parameter=code>\n"
    call += "print(crop_stats(10, 10, 50, 50))\n</parameter>\n</function>\n</tool_call><|im_end|>"
    final = "\n</think>\n\n" + episode["final_response"] + "<|im_end|>"
    assert lengths == [(4, len(call.split())), (0, len(final.split()))]


def test_lengths_come_from_the_rendered_text_not_the_teachers_character_count():
    # The record's reasoning_chars (24) put 1,100 words of reasoning at 6 tokens; the rendered think block holds them.
    long = record(reasoning="word " * 1100)
    assert rejections(long)["over_length"] == {"think": [[0, 1100]]}
    short = record()
    short["turns"] = [{**turn, "reasoning_chars": 4200} for turn in short["turns"]]
    assert rejections(short) == {}


def test_over_length_names_each_budget_it_exceeds():
    tight = selection.Criteria(max_turn_tokens=16, max_think_tokens=3, max_episode_tokens=20)
    over = rejections(record(), tight)["over_length"]
    lengths = selection.turn_tokens(export.sft_row(record(), "raw"), WORDS)
    assert over == {"think": [[0, 4]], "turn": [[1, lengths[1][1]]], "episode": sum(t for _, t in lengths)}
    assert lengths[0][1] <= 16 < lengths[1][1]


def test_spend_cap_waits_for_in_flight_requests_and_never_overshoots():
    cap = SpendCap(1.0)
    cap.reserve(0.6)
    granted = threading.Event()

    def take():
        cap.reserve(0.6)
        granted.set()

    waiter = threading.Thread(target=take)
    waiter.start()
    assert not granted.wait(0.2)
    cap.settle(0.6, 0.3)
    assert granted.wait(2.0)
    waiter.join()
    assert cap.spent_usd == pytest.approx(0.3) and cap.reserved_usd == pytest.approx(0.6)
    with pytest.raises(BudgetExhausted):
        cap.reserve(0.8)
    assert cap.exhausted
    cap.settle(0.6, 0.1)
    with pytest.raises(BudgetExhausted):
        cap.reserve(0.01)


def test_spend_cap_counts_spend_carried_from_an_earlier_process():
    SpendCap(12.0).reserve(0.6)
    cap = SpendCap(12.0, spent_usd=11.5)
    with pytest.raises(BudgetExhausted):
        cap.reserve(0.6)
    assert cap.exhausted and cap.spent_usd == pytest.approx(11.5)
    assert not SpendCap(12.0, spent_usd=11.9).exhausted and SpendCap(12.0, spent_usd=12.0).exhausted


def test_usage_cost_bills_uncached_input_at_the_cache_write_price():
    price = Price(input=8.0, cached_input=0.4, output=40.0, cache_write=10.0)
    usage = {"prompt_tokens": 1_000_000, "cached_tokens": 500_000, "completion_tokens": 100_000}
    assert teacher.usage_cost(usage, price) == pytest.approx(5.0 + 0.2 + 4.0)


def test_resolve_model_prefers_the_strongest_listed_and_refuses_unpriced():
    assert teacher.resolve_model(["gpt-5.4", "gpt-6.2-sol", "gpt-4o"], None) == "gpt-6.2-sol"
    assert teacher.resolve_model(["gpt-5.4"], "gpt-5.4") == "gpt-5.4"
    with pytest.raises(ValueError, match="not in this key"):
        teacher.resolve_model(["gpt-5.4"], "gpt-6.2-astra")
    with pytest.raises(ValueError, match="no price entry"):
        teacher.resolve_model(["gpt-4o"], "gpt-4o")


def test_redact_masks_keys_and_authorization_headers():
    text = "Authorization: Bearer sk-proj-abcdefghijklmnop failed for sk-abcdefghijklmnopqrst"
    assert "abcdefgh" not in teacher.redact(text)


def test_response_input_maps_the_observation_to_responses_items():
    messages = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:x"}}, {"type": "text", "text": "t"}],
        },
        {
            "role": "assistant",
            "content": "",
            "thinking": "r",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "o", "tool_call_id": "c1", "name": "python"},
        {"role": "assistant", "content": "done"},
    ]
    assert teacher.response_input(messages) == [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "data:x", "detail": "high"},
                {"type": "input_text", "text": "t"},
            ],
        },
        {"type": "function_call", "call_id": "c1", "name": "python", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "o"},
        {"role": "assistant", "content": "done"},
    ]


def test_response_tools_keep_the_schema():
    schema = {"name": "python", "description": "d", "parameters": {"type": "object", "properties": {}}}
    assert teacher.response_tools([{"type": "function", "function": schema}]) == [
        {"type": "function", **schema, "strict": False}
    ]


def responses_output(calls: bool = True, summary: str = "Look at the left side.", status: str = "completed"):
    output = [SimpleNamespace(type="reasoning", summary=[SimpleNamespace(type="summary_text", text=summary)])]
    if calls:
        output.append(
            SimpleNamespace(type="function_call", call_id="c1", name="python", arguments='{"code": "print(1)"}')
        )
    else:
        output.append(SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="answer")]))
    usage = SimpleNamespace(
        input_tokens=1000,
        output_tokens=500,
        input_tokens_details=SimpleNamespace(cached_tokens=200),
        output_tokens_details=SimpleNamespace(reasoning_tokens=400),
    )
    incomplete = SimpleNamespace(reason="max_output_tokens") if status == "incomplete" else None
    return SimpleNamespace(
        id="resp_1", model="gpt-6.2-sol", status=status, incomplete_details=incomplete, output=output, usage=usage
    )


class FakeResponses:
    def __init__(self, refuse: str | None = None, error: Exception | None = None, **output):
        self.refuse = refuse
        self.error = error
        self.output = output
        self.requests = []

    def create(self, **params):
        self.requests.append(params)
        if self.error is not None:
            raise self.error
        if self.refuse in params:
            body = {"message": f"Unsupported parameter: {self.refuse}", "param": self.refuse}
            raise api_error(openai.BadRequestError, 400, body | {"code": "unsupported_parameter"})
        return responses_output(**self.output)


def openai_teacher(responses: FakeResponses, budget: float = 10.0, effort: str | None = "high") -> OpenAITeacher:
    client = SimpleNamespace(responses=responses)
    return OpenAITeacher(client, "gpt-6.2-sol", SpendCap(budget), max_output_tokens=4000, reasoning_effort=effort)


def test_openai_teacher_drops_a_refused_temperature_and_books_the_spend():
    responses = FakeResponses(refuse="temperature")
    model = openai_teacher(responses)
    turn = model.respond([{"role": "user", "content": "x"}], [], Attempt(0, seed=1, temperature=0.7))
    assert turn.tool_calls == [
        {"id": "c1", "type": "function", "function": {"name": "python", "arguments": '{"code": "print(1)"}'}}
    ]
    assert turn.finish_reason == "tool_calls" and turn.reasoning == "Look at the left side."
    assert turn.visible_tokens == 100 and turn.text == ""
    assert "temperature" in responses.requests[0] and "temperature" not in responses.requests[1]
    sent = responses.requests[1]
    assert sent["reasoning"] == {"effort": "high", "summary": "auto"} and sent["store"] is False
    assert sent["max_output_tokens"] == 4000 and "seed" not in sent
    model.respond([{"role": "user", "content": "x"}], [], Attempt(1, seed=2, temperature=1.0))
    assert len(responses.requests) == 3
    per_turn = (800 * 2.0 + 200 * 0.1 + 500 * 10.0) / 1e6
    assert model.spend_cap.spent_usd == pytest.approx(2 * per_turn)
    assert model.spend_cap.reserved_usd == pytest.approx(0.0)


def test_reasoning_effort_none_asks_for_no_summary_and_unset_sends_no_reasoning():
    responses = FakeResponses()
    openai_teacher(responses, effort="none").respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    openai_teacher(responses, effort=None).respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    assert responses.requests[0]["reasoning"] == {"effort": "none"}
    assert "reasoning" not in responses.requests[1]


def test_an_answer_and_a_cut_turn_map_to_chat_finish_reasons():
    answer_turn = openai_teacher(FakeResponses(calls=False)).respond(
        [{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0)
    )
    assert answer_turn.text == "answer" and answer_turn.tool_calls == [] and answer_turn.finish_reason == "stop"
    cut = openai_teacher(FakeResponses(status="incomplete")).respond(
        [{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0)
    )
    assert cut.finish_reason == "length"


def test_openai_teacher_stops_at_the_cap_before_sending():
    responses = FakeResponses()
    model = openai_teacher(responses, budget=0.01)
    with pytest.raises(BudgetExhausted):
        model.respond([{"role": "user", "content": "x"}], [], Attempt(0, seed=1, temperature=1.0))
    assert responses.requests == []


def test_fake_teacher_calls_twice_then_answers_from_the_crop():
    fake, attempt = FakeTeacher(), Attempt(0, seed=0, temperature=1.0)
    first = fake.respond([{"role": "user", "content": "x"}], [], attempt)
    assert "threshold_regions" in json.loads(first.tool_calls[0]["function"]["arguments"])["code"]
    history = [
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "{'regions': [{'box': [1, 2, 30, 40]}]}"},
    ]
    second = fake.respond(history, [], attempt)
    assert json.loads(second.tool_calls[0]["function"]["arguments"])["code"] == "print(crop_stats(1, 2, 30, 40))"
    crop = "{'box': [1, 2, 30, 40], 'z_vs_head': 2.5}"
    final = fake.respond(
        [*history, {"role": "assistant", "content": ""}, {"role": "tool", "content": crop}], [], attempt
    )
    assert final.tool_calls == [] and '"box": [1, 2, 30, 40]' in final.text and "2.5" in final.text
    assert all(turn.reasoning for turn in (first, second, final))


def api_error(cls, status: int, body: dict):
    response = httpx.Response(
        status,
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/responses"),
        headers={"x-request-id": "req_123"},
    )
    return cls(body["message"], response=response, body=body)


IMAGE_MESSAGE = {
    "role": "user",
    "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400}}],
}


def test_a_refused_request_raises_with_its_diagnostics_and_no_key():
    body = {
        "message": "Function tools with reasoning_effort are not supported; key sk-abcdefghijklmnopqrstu",
        "param": "reasoning_effort",
        "code": "unsupported_parameter",
    }
    responses = FakeResponses(error=api_error(openai.BadRequestError, 400, body))
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]
    with pytest.raises(TeacherRequestError) as caught:
        openai_teacher(responses).respond([IMAGE_MESSAGE], tools, Attempt(0, seed=3, temperature=1.0))
    details = caught.value.details
    assert details["error_class"] == "BadRequestError" and details["status_code"] == 400
    assert details["param"] == "reasoning_effort" and details["request_id"] == "req_123"
    request = details["request"]
    assert request["reasoning"] == {"effort": "high", "summary": "auto"} and request["tools"] == ["python"]
    assert request["images"] == [{"bytes": 300, "detail": "high"}] and request["input"] == ["user"]
    assert request["temperature"] == 1.0 and request["max_output_tokens"] == 4000
    assert "abcdefgh" not in json.dumps(details) + str(caught.value)
    assert len(responses.requests) == 1


def test_an_authentication_failure_is_not_retried():
    error = api_error(
        openai.AuthenticationError, 401, {"message": "Incorrect API key provided", "code": "invalid_api_key"}
    )
    responses = FakeResponses(error=error)
    with pytest.raises(TeacherRequestError, match="AuthenticationError"):
        openai_teacher(responses).respond([{"role": "user", "content": "x"}], [], Attempt(0, seed=1, temperature=1.0))
    assert len(responses.requests) == 1


def test_a_turn_records_its_request_and_response_shape():
    turn = openai_teacher(FakeResponses()).respond([IMAGE_MESSAGE], [], Attempt(0, seed=1, temperature=1.0))
    assert turn.response == {
        "id": "resp_1",
        "model": "gpt-6.2-sol",
        "status": "completed",
        "finish_reason": "tool_calls",
        "refusal": None,
        "content_chars": 0,
        "reasoning_summary_chars": len("Look at the left side."),
        "tool_calls": 1,
    }
    assert turn.request["input"] == ["user"] and turn.request["store"] is False


def test_the_responses_temperature_refusal_is_dropped_and_remembered_for_the_model():
    body = {
        "message": "Unsupported parameter: 'temperature' is not supported with this model.",
        "type": "invalid_request_error",
        "param": "temperature",
        "code": None,
    }
    responses = FakeResponses(error=api_error(openai.BadRequestError, 400, body))

    def refuse_temperature(**params):
        responses.requests.append(params)
        if "temperature" in params:
            raise responses.error
        return responses_output()

    responses.create = refuse_temperature
    turn = openai_teacher(responses).respond(
        [{"role": "user", "content": "x"}], [], Attempt(1, seed=1, temperature=0.7)
    )
    assert turn.tool_calls and [("temperature" in r) for r in responses.requests] == [True, False]
    openai_teacher(responses).respond([{"role": "user", "content": "x"}], [], Attempt(2, seed=2, temperature=1.0))
    assert "temperature" not in responses.requests[2]
    assert teacher.unsupported_by_model == {"gpt-6.2-sol": {"temperature"}}


def test_the_unsupported_parameter_is_read_from_the_message_when_param_is_missing():
    message = "Unsupported parameter: 'temperature' is not supported with this model."
    error = api_error(openai.BadRequestError, 400, {"message": message, "param": None, "code": None})
    assert teacher.find_unsupported_param(error) == "temperature"
    other = api_error(openai.BadRequestError, 400, {"message": "Invalid image", "param": "input", "code": None})
    assert teacher.find_unsupported_param(other) is None


def test_stats_say_when_attempts_differ_only_by_the_models_sampling():
    sent, unsent = record(), record(attempt=1)
    sent["turns"] = [{**t, "request": {"temperature": 1.0}} for t in sent["turns"]]
    unsent["turns"] = [{**t, "request": {}} for t in unsent["turns"]]
    stats = selection.selection_stats([sent, unsent], [[], []], [], {"s/l/single/skull": 1})
    assert stats["turns_with_temperature"] == 2 and stats["turns_without_temperature"] == 2
    assert stats["attempt_diversity"].startswith("the model's own sampling")


def test_strata_patterns_select_hard_rows():
    patterns = ["*/s/*/*", "*/*/multi/*", "mslesseg/*/single/*"]
    assert sampling.in_strata(manifest_row(0, "arc", 1, "s", False, "x"), patterns)
    assert sampling.in_strata(manifest_row(0, "soop", 3, "l", False, "x"), patterns)
    assert sampling.in_strata(manifest_row(0, "mslesseg", 1, "m", True, "x"), patterns)
    assert not sampling.in_strata(manifest_row(0, "msd_brain", 1, "l", True, "x"), patterns)
    assert not sampling.in_strata(manifest_row(0, "mslesseg", 0, None, True, "x"), patterns)
    assert sampling.in_strata(manifest_row(0, "ixi", 0, None, True, "x"), [])


def test_lesion_free_rows_are_capped_at_their_fraction_across_strata():
    lesion = [record(image=f"/l{i}.png") for i in range(7)]
    negatives = [
        record(image=f"/n{stratum}{i}.png", box_count=0, stratum=f"{stratum}/none/neg/skull")
        for stratum in ("a", "b")
        for i in range(5)
    ]
    kept = selection.cap_lesion_free(lesion + negatives, 0.22)
    kept_negatives = [r for r in kept if not r["box_count"]]
    assert len(kept_negatives) == 1 and len(kept) == 8
    two = selection.cap_lesion_free(lesion * 2 + negatives, 0.22)
    assert {r["stratum"] for r in two if not r["box_count"]} == {"a/none/neg/skull", "b/none/neg/skull"}
    assert selection.cap_lesion_free(lesion + negatives, 0.0) == lesion
    assert len(selection.cap_lesion_free(lesion + negatives, 0.99)) == 17


def test_stats_tell_runs_apart():
    first, second = record() | {"run_id": "ws-1"}, record() | {"run_id": "top-up"}
    stats = selection.selection_stats([first, second], [[], []], [second], {"s/l/single/skull": 2})
    assert stats["strata"]["s/l/single/skull"]["kept"] == 1 and stats["kept"] == 1


def test_a_lesion_free_share_overrides_the_natural_one():
    sample = sampling.stratified_sample(rows(), 40, power=0.5, seed=0, lesion_free_share=0.2)
    assert sum(not r["box_count"] for r in sample) == 8 and len(sample) == 40


def contradiction_record(
    reasoning: str, final: str, output: str = "{'box': [150, 90, 180, 120], 'mean': 0.6234, 'z_vs_head': 2.3127}"
) -> dict:
    episode = record(final=final, output=output)
    episode["messages"][2]["reasoning_content"] = "Measure the bright region first."
    episode["messages"][4]["reasoning_content"] = reasoning
    return episode


@pytest.mark.parametrize(
    ("reasoning", "final"),
    [
        ("The crop has z_vs_head 2.31 and mean 0.623.", answer([[150, 90, 180, 120]])),
        ("z is about 2.3, mean 0.62 (truncated).", answer([[150, 90, 180, 120]])),
        ("A z of 2 would be enough.", answer([[150, 90, 180, 120]])),
        ("The area at 114,213 may be bone.", answer([[150, 90, 180, 120]])),
        ("The tool returned box [150, 90, 180, 120]; I tighten it to [152, 92, 178, 118].", answer([[1, 2, 3, 4]])),
        ("I will propose [140, 80, 190, 130] around it.", answer([[140, 80, 190, 130]])),
        ("I'll output [152, 92, 178, 118]; let me crop_stats [140, 80, 190, 130] next.", answer([[1, 2, 3, 4]])),
        ("Keep regions with area 20 or more.", answer([[150, 90, 180, 120]])),
        ("Tissue median is around 0.3-0.4, so a lesion mean ~0.05\u20130.10 would stand out.", answer([[1, 2, 3, 4]])),
    ],
)
def test_quotes_that_match_the_tool_output_are_not_contradictions(reasoning, final):
    episode = contradiction_record(reasoning, final)
    assert selection.tool_contradictions(episode) == []
    assert "tool_contradiction" not in reasons(episode)


@pytest.mark.parametrize(
    ("reasoning", "final", "quantity"),
    [
        ("The crop's z-score of 3.41 stands out.", answer([[150, 90, 180, 120]]), "z"),
        (
            "Fine.",
            "Mean intensity 0.71 inside the region.\n" + answer([[150, 90, 180, 120]]).partition("\n")[2],
            "mean",
        ),
        ("crop_stats returned box [150, 95, 180, 125].", answer([[150, 90, 180, 120]]), "box"),
        ("Actually the crop mean 0.53 with median 0.45.", answer([[150, 90, 180, 120]]), "mean"),
    ],
)
def test_a_misquoted_tool_result_rejects_the_episode(reasoning, final, quantity):
    episode = contradiction_record(reasoning, final)
    found = selection.tool_contradictions(episode)
    assert [entry["quantity"] for entry in found] == [quantity] and found[0]["turn"] == 1
    assert "tool_contradiction" in reasons(episode)
    stats = selection.selection_stats([episode], [reasons(episode)], [], {})
    assert stats["tool_contradiction_rejections"] == 1


@pytest.mark.parametrize(
    ("reasoning", "output"),
    [
        (
            "The left region has mean 0.5526, and its mirror has mean only 0.3021.",
            "{'mean': 0.5526, 'mirror_mean': 0.3021, 'mean_diff': 0.2505}",
        ),
        (
            "Grid: (110,90) mean 0.242 vs (335,90) 0.145.",
            "{'mean': 0.0175}\n[(110, 90, 0.242, 0.2), (335, 90, 0.145)]",
        ),
        ("Deep white matter is symmetric (mean diff ~0.02).", "{'mean_diff': -0.0201, 'mean': 0.3275}"),
        ("Medians 0.2627 vs 0.302. The difference in median is ~0.04.", "{'median': 0.2627}, {'median': 0.302}"),
        (
            "The profile showed the bright band spanning x=150-190 at y=225. I'll give [152, 208, 198, 258].",
            "{'box': [150, 90, 180, 120], 'mean': 0.6234}",
        ),
    ],
)
def test_values_printed_under_another_label_or_worked_out_are_not_contradictions(reasoning, output):
    episode = contradiction_record(reasoning, answer([[1, 2, 3, 4]]), output)
    assert selection.tool_contradictions(episode) == []


def test_rejection_details_name_what_failed():
    found = rejections(record(output="{'z_vs_head': 1.0}", outcome=0.3))
    assert found["unsupported_number"] == ["2.31"] and found["low_outcome"] is None
    misquoted = rejections(
        contradiction_record("The crop's z-score of 3.41 stands out.", answer([[150, 90, 180, 120]]))
    )
    assert misquoted["tool_contradiction"][0]["quoted"] == "3.41"


def test_free_form_prints_and_unseen_quantities_are_read_permissively():
    free = contradiction_record(
        "The bright mean is 219.6 there.", answer([[1, 2, 3, 4]]), "gray min/max/mean: 0 255 219.6"
    )
    assert selection.tool_contradictions(free) == []
    unseen = contradiction_record("Its median is 0.55.", answer([[1, 2, 3, 4]]))
    assert selection.tool_contradictions(unseen) == []
    early = contradiction_record("ok", answer([[1, 2, 3, 4]]))
    early["messages"][2]["reasoning_content"] = "I expect a z of 9.99 here."
    assert selection.tool_contradictions(early) == []


def chat_response(message: dict, finish: str = "tool_calls", reasoning_tokens: int | None = 40):
    calls = [
        SimpleNamespace(id=c["id"], function=SimpleNamespace(name=c["name"], arguments=c["arguments"]))
        for c in message.pop("tool_calls", [])
    ]

    class Message(SimpleNamespace):
        model_extra = {key: value for key, value in message.items() if key in ("reasoning", "reasoning_content")}

        def model_dump(self):
            return dict(message)

    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=300,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
        model_extra={},
    )
    msg = Message(content=message.get("content"), tool_calls=calls or None, refusal=None)
    return SimpleNamespace(
        id="chat_1", model="m", choices=[SimpleNamespace(message=msg, finish_reason=finish)], usage=usage
    )


class FakeChat:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.completions = self

    def create(self, **params):
        self.requests.append(params)
        return self.responses.pop(0)


def tokenfactory_teacher(chat: FakeChat, model: str = "Qwen/Qwen3.8-27B") -> TokenFactoryTeacher:
    return TokenFactoryTeacher(
        SimpleNamespace(chat=chat), model, SpendCap(10.0), max_output_tokens=8000, reasoning_effort=None
    )


CALL = {"id": "c1", "name": "python", "arguments": '{"code": "print(1)"}'}


def test_tokenfactory_teacher_sends_the_image_tools_and_card_sampling_and_keeps_raw_reasoning():
    chat = FakeChat(chat_response({"reasoning_content": "Raw thought.", "content": "", "tool_calls": [CALL]}))
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]
    turn = tokenfactory_teacher(chat).respond([IMAGE_MESSAGE], tools, Attempt(0, seed=1, temperature=1.0))
    sent = chat.requests[0]
    assert sent["messages"] == [IMAGE_MESSAGE] and sent["tools"] == tools and sent["max_tokens"] == 8000
    assert sent["temperature"] == 1.0 and sent["top_p"] == 0.95 and sent["presence_penalty"] == 0.0
    assert sent["extra_body"] == {"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": True}}
    assert "reasoning_effort" not in sent
    assert turn.reasoning == "Raw thought." and turn.tool_calls[0]["function"]["arguments"] == '{"code": "print(1)"}'
    assert turn.response["reasoning_source"] == "reasoning_content" and turn.visible_tokens == 260
    assert turn.cost_usd == pytest.approx((1000 * 0.45 + 300 * 3.0) / 1e6)
    assert turn.request["images"] == [{"bytes": 300}] and turn.request["tools"] == ["python"]


@pytest.mark.parametrize(
    ("message", "reasoning", "text", "source"),
    [
        ({"reasoning": "DeepSeek thought.", "content": "Answer."}, "DeepSeek thought.", "Answer.", "reasoning"),
        ({"content": "<think>Tagged thought.</think>\n\nAnswer."}, "Tagged thought.", "Answer.", "think_tags"),
        ({"content": "Tagged thought.</think>Answer."}, "Tagged thought.", "Answer.", "think_tags"),
        ({"content": "Answer."}, "", "Answer.", "none"),
    ],
)
def test_each_reasoning_form_is_captured_verbatim(message, reasoning, text, source):
    chat = FakeChat(chat_response(message, finish="stop"))
    turn = tokenfactory_teacher(chat, "deepseek-ai/DeepSeek-V4.1-Flash-1017").respond(
        [{"role": "user", "content": "x"}], [], Attempt(0, seed=1, temperature=1.0)
    )
    assert (turn.reasoning, turn.text, turn.response["reasoning_source"]) == (reasoning, text, source)
    assert "extra_body" not in chat.requests[0] and chat.requests[0]["top_p"] == 1.0


def test_reasoning_goes_back_as_reasoning_content_and_uncounted_reasoning_is_charged_by_length():
    history = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "thinking": "Earlier thought.",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "o", "tool_call_id": "c1", "name": "python"},
    ]
    chat = FakeChat(chat_response({"reasoning_content": "x" * 400, "content": "done"}, "stop", reasoning_tokens=0))
    turn = tokenfactory_teacher(chat, "zai-org/GLM-5.3-Flash").respond(history, [], Attempt(0, 1, 1.0))
    assert chat.requests[0]["messages"][1]["reasoning_content"] == "Earlier thought."
    assert "thinking" not in chat.requests[0]["messages"][1] and turn.request["reasoning_carried"] == 1
    assert turn.usage["reasoning_tokens"] == 100 and turn.visible_tokens == 200


def test_tokenfactory_models_resolve_only_when_priced():
    priced = tuple(teacher.TOKEN_FACTORY_MODELS)
    assert teacher.resolve_model(["zai-org/GLM-5.3-Flash"], "zai-org/GLM-5.3-Flash", priced) == "zai-org/GLM-5.3-Flash"
    with pytest.raises(ValueError, match="no price entry"):
        teacher.resolve_model(["other/model"], "other/model", priced)


def test_tokenfactory_sends_a_set_reasoning_effort_in_the_body():
    chat = FakeChat(chat_response({"content": "done"}, "stop"))
    TokenFactoryTeacher(
        SimpleNamespace(chat=chat),
        "zai-org/GLM-5.3-Flash",
        SpendCap(1.0),
        max_output_tokens=10,
        reasoning_effort="low",
    ).respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    assert chat.requests[0]["extra_body"] == {"reasoning_effort": "low"}


def openrouter_reply(message: dict, usage: dict, provider: str = "Alibaba") -> dict:
    """A Chat Completions body as OpenRouter returns it: the serving provider at the top, reasoning on the message."""
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1,
        "model": "qwen/qwen3.5-122b-a10b",
        "provider": provider,
        "choices": [
            {"index": 0, "finish_reason": "tool_calls", "native_finish_reason": "tool_calls", "message": message}
        ],
        "usage": {"total_tokens": usage["prompt_tokens"] + usage["completion_tokens"], **usage},
    }


def openrouter_teacher(*replies: dict, model: str = "qwen/qwen3.5-122b-a10b", effort: str | None = None):
    """An OpenRouter teacher on the real OpenAI client, whose HTTP layer records each request and answers with
    ``replies`` in order."""
    sent, queue = [], list(replies)

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(
            {"url": str(request.url), "auth": request.headers["authorization"], "body": json.loads(request.content)}
        )
        return httpx.Response(200, json=queue.pop(0))

    client = openai.OpenAI(
        base_url=OpenRouterTeacher.base_url,
        api_key="sk-or-test-0123456789",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    return OpenRouterTeacher(client, model, SpendCap(10.0), max_output_tokens=4096, reasoning_effort=effort), sent


PYTHON_CALL = {"id": "c1", "type": "function", "function": {"name": "python", "arguments": '{"code": "print(1)"}'}}
USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 300,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 240},
}


def test_openrouter_request_pins_the_provider_and_asks_for_reasoning_at_the_card_sampling():
    reply = openrouter_reply(
        {"role": "assistant", "content": "", "reasoning": "R.", "tool_calls": [PYTHON_CALL]}, USAGE
    )
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]
    teacher_, sent = openrouter_teacher(reply)
    turn = teacher_.respond([IMAGE_MESSAGE], tools, Attempt(0, seed=1, temperature=1.0))
    assert sent[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert sent[0]["auth"] == "Bearer sk-or-test-0123456789"
    assert sent[0]["body"] == {
        "model": "qwen/qwen3.5-122b-a10b",
        "messages": [IMAGE_MESSAGE],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 4096,
        "temperature": 1.0,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "top_k": 20,
        "reasoning": {"enabled": True},
        "provider": {
            "require_parameters": True,
            "data_collection": "deny",
            "only": ["alibaba"],
            "allow_fallbacks": False,
        },
    }
    assert turn.request["extra_body"]["provider"]["only"] == ["alibaba"] and turn.request["images"] == [{"bytes": 300}]
    larger, sent = openrouter_teacher(reply, model="qwen/qwen3.5-397b-a17b", effort="low")
    larger.respond([IMAGE_MESSAGE], tools, Attempt(0, 1, 1.0))
    assert sent[0]["body"]["reasoning"] == {"effort": "low"}
    assert (sent[0]["body"]["temperature"], sent[0]["body"]["presence_penalty"]) == (0.6, 0.0)


@pytest.mark.parametrize(
    ("message", "reasoning", "source", "detail_types"),
    [
        (
            {
                "reasoning": "Raw thought.",
                "reasoning_details": [
                    {"type": "reasoning.text", "text": "Raw thought.", "format": "unknown", "index": 0}
                ],
            },
            "Raw thought.",
            "reasoning",
            ["reasoning.text"],
        ),
        (
            {
                "reasoning_details": [
                    {"type": "reasoning.summary", "summary": "Summary.", "index": 0},
                    {"type": "reasoning.text", "text": "First, ", "index": 1},
                    {"type": "reasoning.text", "text": "then.", "index": 2},
                ]
            },
            "First, then.",
            "reasoning_details",
            ["reasoning.summary", "reasoning.text"],
        ),
        (
            {"reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque", "index": 0}]},
            "",
            "none",
            ["reasoning.encrypted"],
        ),
    ],
)
def test_openrouter_reads_raw_reasoning_and_records_the_serving_provider(message, reasoning, source, detail_types):
    reply = openrouter_reply({"role": "assistant", "content": "Answer.", **message}, USAGE, provider="Alibaba")
    teacher_, _ = openrouter_teacher(reply)
    turn = teacher_.respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    assert (turn.reasoning, turn.text, turn.response["reasoning_source"]) == (reasoning, "Answer.", source)
    assert turn.response["reasoning_detail_types"] == detail_types and turn.response["provider"] == "Alibaba"


def test_openrouter_charges_the_reported_cost_else_the_model_price():
    reported = openrouter_reply({"role": "assistant", "content": "a"}, USAGE | {"cost": 0.000884})
    teacher_, _ = openrouter_teacher(reported)
    turn = teacher_.respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    assert turn.cost_usd == pytest.approx(0.000884) and teacher_.spend_cap.spent_usd == pytest.approx(0.000884)
    assert turn.visible_tokens == 60
    teacher_, _ = openrouter_teacher(openrouter_reply({"role": "assistant", "content": "a"}, USAGE))
    turn = teacher_.respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    assert turn.cost_usd == pytest.approx((1000 * 0.26 + 300 * 2.08) / 1e6)
    teacher_, _ = openrouter_teacher(
        openrouter_reply({"role": "assistant", "content": "a"}, USAGE), model="qwen/qwen3.5-397b-a17b"
    )
    turn = teacher_.respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    assert turn.cost_usd == pytest.approx((1000 * 0.50 + 300 * 3.60) / 1e6)


def test_openrouter_sends_earlier_reasoning_back_as_the_reasoning_field():
    history = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "reasoning_content": "Earlier thought.", "tool_calls": [PYTHON_CALL]},
        {"role": "tool", "content": "o", "tool_call_id": "c1", "name": "python"},
    ]
    teacher_, sent = openrouter_teacher(openrouter_reply({"role": "assistant", "content": "done"}, USAGE))
    turn = teacher_.respond(history, [], Attempt(0, 1, 1.0))
    carried = sent[0]["body"]["messages"][1]
    assert carried["reasoning"] == "Earlier thought." and "reasoning_content" not in carried
    assert turn.request["reasoning_carried"] == 1


def test_openrouter_refusal_raises_without_the_key():
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "No endpoints found matching your data policy"}})

    client = openai.OpenAI(
        base_url=OpenRouterTeacher.base_url,
        api_key="sk-or-test-0123456789",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(refuse)),
    )
    teacher_ = OpenRouterTeacher(client, "qwen/qwen3.5-122b-a10b", SpendCap(1.0), 4096, None)
    with pytest.raises(TeacherRequestError, match="No endpoints found") as raised:
        teacher_.respond([{"role": "user", "content": "x"}], [], Attempt(0, 1, 1.0))
    assert "sk-or-test" not in json.dumps(raised.value.details) and teacher_.spend_cap.spent_usd == 0.0


def test_every_chat_backend_resolves_only_its_priced_models():
    assert set(teacher.CHAT_TEACHERS) == {"tokenfactory", "openrouter"}
    for chat in teacher.CHAT_TEACHERS.values():
        model = next(iter(chat.models))
        assert teacher.resolve_model([model, "other/model"], None, tuple(chat.models)) == model
