import random
from decimal import Decimal

import pytest

from medimg.eval import capability_screen as screen

AREA = {
    "name": "geometry.area_circle",
    "description": "Area of a circle.",
    "parameters": {
        "type": "dict",
        "properties": {
            "radius": {"type": "float", "description": "The radius."},
            "sides": {"type": "integer", "description": "Polygon sides."},
            "units": {"type": "string", "description": "The unit."},
            "point": {"type": "tuple", "description": "A point.", "items": {"type": "float"}},
            "filters": {
                "type": "dict",
                "description": "Filters.",
                "properties": {"city": {"type": "string", "description": "City."}},
            },
        },
        "required": ["radius", "sides"],
    },
}
AREA_GOLD = {
    "geometry.area_circle": {
        "radius": [5.0],
        "sides": [3],
        "units": ["meters", ""],
        "point": [[1.5, 2.0], ""],
        "filters": [{"city": ["New York, NY", "NYC"]}, ""],
    }
}


def call(**arguments) -> list[dict]:
    return [{"name": "geometry_area_circle", "arguments": arguments}]


@pytest.mark.parametrize(
    ("text", "letters", "expected"),
    [
        ("Reasoning first.\nAnswer: B", "ABCD", "B"),
        ("The answer is (C).", "ABCD", "C"),
        ("**Answer:** D", "ABCD", "D"),
        ("Answer: A, wait no.\nAnswer: C", "ABCD", "C"),
        ("Answer: E\nAnswer: B", "ABCD", "B"),
        ("So the result is \\boxed{A}.", "ABCD", "A"),
        ("B", "ABCD", "B"),
        ("(C)", "ABC", "C"),
        ("Image K shows oil, so K is the choice.\n\nD", "ABCD", "D"),
        ("Step A hatches the egg.\nThe correct option is letter A.\n\n**C**", "ABCD", "C"),
        ("Label D is the root.\n\nD", "ABC", None),
        ("The answer is the second label.\nA plant needs water.", "ABCD", None),
        ("D", "ABC", None),
        ("Answer: D", "ABC", None),
        ("A plant needs water.", "ABCD", None),
        ("The answer is a mammal.", "ABCD", None),
        ("", "ABCD", None),
        (None, "ABCD", None),
    ],
)
def test_parse_choice(text, letters, expected):
    assert screen.parse_choice(text, letters) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("16 - 3 - 4 = 9 eggs, 9 * 2 = 18.\nAnswer: 18", Decimal(18)),
        ("Answer: $1,234.50", Decimal("1234.5")),
        ("It drops by 7, so -5 degrees.", Decimal(-5)),
        ("No number here.", None),
        (None, None),
    ],
)
def test_parse_last_number(text, expected):
    assert screen.parse_last_number(text) == expected


def test_gsm8k_gold_and_numeric_match():
    gold = screen.gsm8k_gold("She makes 9 * 2 = $<<9*2=18>>18.\n#### 1,018")
    assert gold == Decimal(1018)
    assert screen.parse_last_number("Answer: 1018.00") == gold
    assert screen.parse_last_number("Answer: 1017") != gold


def test_score_counts_a_capped_response_without_an_answer_as_wrong():
    item = {"id": "mmlu/0", "benchmark": "mmlu", "prompt": "q", "letters": "ABCD", "gold": "B"}
    capped = screen.score(
        item, {"choices": [{"message": {"reasoning": "hmm", "content": None}, "finish_reason": "length"}]}
    )
    assert (capped["correct"], capped["capped_no_answer"], capped["reasoning"]) == (False, True, "hmm")
    answered = screen.score(item, {"choices": [{"message": {"content": "Answer: B"}, "finish_reason": "length"}]})
    assert (answered["correct"], answered["capped_no_answer"]) == (True, False)
    errored = screen.score(item, {"error": "TimeoutError: timed out"})
    assert (errored["correct"], errored["error"]) == (False, "TimeoutError: timed out")


def test_bfcl_tool_converts_names_and_types_as_bfcl_does():
    tool = screen.bfcl_tool(AREA)["function"]
    assert tool["name"] == "geometry_area_circle"
    assert tool["parameters"]["type"] == "object"
    radius = tool["parameters"]["properties"]["radius"]
    assert (radius["type"], radius["format"]) == ("number", "float")
    assert radius["description"].endswith("This is a float type value.")
    assert tool["parameters"]["properties"]["point"] == {
        "type": "array",
        "description": "A point.",
        "items": {"type": "number"},
    }
    assert tool["parameters"]["properties"]["filters"]["type"] == "object"
    assert AREA["parameters"]["properties"]["radius"]["type"] == "float"


def test_bfcl_accepts_a_correct_call_with_bfcl_normalisation():
    assert screen.bfcl_check(call(radius=5.0, sides=3), AREA, AREA_GOLD) is None
    assert screen.bfcl_check(call(radius=5.0, sides=3, units="Meters"), AREA, AREA_GOLD) is None
    assert screen.bfcl_check(call(radius=5.0, sides=3, filters={"city": "new york ny"}), AREA, AREA_GOLD) is None
    assert screen.bfcl_check(call(radius=5.0, sides=3, point=[1.5, 2]), AREA, AREA_GOLD) is None


def test_bfcl_rejects_a_wrong_function_name():
    calls = [{"name": "geometry_area_square", "arguments": {"radius": 5.0, "sides": 3}}]
    assert screen.bfcl_check(calls, AREA, AREA_GOLD) == "wrong_func_name"
    dotted = [{"name": "geometry.area_circle", "arguments": {"radius": 5.0, "sides": 3}}]
    assert screen.bfcl_check(dotted, AREA, AREA_GOLD) == "wrong_func_name"


def test_bfcl_rejects_a_missing_required_argument():
    assert screen.bfcl_check(call(radius=5.0), AREA, AREA_GOLD) == "missing_required"


def test_bfcl_rejects_a_wrong_value():
    assert screen.bfcl_check(call(radius=6.0, sides=3), AREA, AREA_GOLD) == "value:radius"
    assert screen.bfcl_check(call(radius=5.0, sides=3, units="feet"), AREA, AREA_GOLD) == "value:units"
    assert screen.bfcl_check(call(radius=5.0, sides=3, filters={"city": "Boston"}), AREA, AREA_GOLD) == "value:filters"
    assert screen.bfcl_check(call(radius=5.0, sides=3, point=[2.0, 1.5]), AREA, AREA_GOLD) == "value:point"


def test_bfcl_int_float_equivalence_is_one_way():
    assert screen.bfcl_check(call(radius=5, sides=3), AREA, AREA_GOLD) is None
    assert screen.bfcl_check(call(radius=5.0, sides=3.0), AREA, AREA_GOLD) == "type:sides"
    assert screen.bfcl_check(call(radius=5.0, sides=True), AREA, AREA_GOLD) == "type:sides"
    assert screen.bfcl_check(call(radius="5", sides=3), AREA, AREA_GOLD) == "type:radius"


def test_bfcl_rejects_extra_arguments_missing_optionals_and_call_counts():
    assert screen.bfcl_check(call(radius=5.0, sides=3, colour="red"), AREA, AREA_GOLD) == "unexpected_param"
    strict_gold = {"geometry.area_circle": {**AREA_GOLD["geometry.area_circle"], "units": ["meters"]}}
    assert screen.bfcl_check(call(radius=5.0, sides=3), AREA, strict_gold) == "missing_optional"
    assert screen.bfcl_check([], AREA, AREA_GOLD) == "wrong_count"
    assert screen.bfcl_check(call(radius=5.0, sides=3) * 2, AREA, AREA_GOLD) == "wrong_count"
    unparsed = [{"name": "geometry_area_circle", "arguments": None}]
    assert screen.bfcl_check(unparsed, AREA, AREA_GOLD) == "unparsed_arguments"


def test_score_parses_served_tool_calls_for_bfcl():
    item = {
        "id": "bfcl/simple_0",
        "benchmark": "bfcl",
        "prompt": "q",
        "gold": {"function": AREA, "ground_truth": AREA_GOLD},
    }
    served = {"name": "geometry_area_circle", "arguments": '{"radius": 5, "sides": 3}'}
    right = screen.score(
        item, {"choices": [{"message": {"tool_calls": [{"function": served}]}, "finish_reason": "tool_calls"}]}
    )
    assert (right["correct"], right["failure"]) == (True, None)
    garbled = {"name": "geometry_area_circle", "arguments": '{"radius": 5,'}
    wrong = screen.score(
        item, {"choices": [{"message": {"tool_calls": [{"function": garbled}]}, "finish_reason": "stop"}]}
    )
    assert (wrong["correct"], wrong["failure"]) == (False, "unparsed_arguments")
    prose = screen.score(item, {"choices": [{"message": {"content": "The area is 78.5."}, "finish_reason": "stop"}]})
    assert (prose["correct"], prose["failure"], prose["capped_no_answer"]) == (False, "wrong_count", False)


def test_samples_are_fixed_by_seed_and_stratified_evenly():
    assert screen.sample_indices(1000, 10, "gsm8k", 0) == screen.sample_indices(1000, 10, "gsm8k", 0)
    assert screen.sample_indices(1000, 10, "gsm8k", 0) != screen.sample_indices(1000, 10, "gsm8k", 1)
    groups = [f"s{i % 7}" for i in range(700)]
    chosen = screen.stratified_indices(groups, 20, "mmlu", 0)
    per_group = sorted(sum(groups[i] == f"s{g}" for i in chosen) for g in range(7))
    assert per_group == [2, 3, 3, 3, 3, 3, 3]
    assert len(set(chosen)) == 20


def records(values: list[int], benchmark: str = "gsm8k") -> list[dict]:
    return [{"id": f"{benchmark}/{i}", "benchmark": benchmark, "correct": bool(v)} for i, v in enumerate(values)]


def test_paired_bootstrap_of_a_uniform_shift_is_exact():
    comparison = screen.compare(records([0] * 40), records([1] * 40))["gsm8k"]
    assert (comparison["base"], comparison["ft"], comparison["delta"], comparison["ci"]) == (0.0, 1.0, 1.0, (1.0, 1.0))
    unchanged = screen.compare(records([1, 0] * 20), records([1, 0] * 20))["gsm8k"]
    assert (unchanged["delta"], unchanged["ci"]) == (0.0, (0.0, 0.0))


def test_paired_bootstrap_pairs_items_by_id():
    rng = random.Random(1)
    base = [rng.randint(0, 1) for _ in range(100)]
    ft = [1 if i < 10 else v for i, v in enumerate(base)]
    gain = sum(ft) - sum(base)
    comparison = screen.compare(records(base), records(ft))["gsm8k"]
    assert comparison["delta"] == pytest.approx(gain / 100)
    # Every paired difference is 0 or +1, so no resample goes below zero; the same values paired at random do.
    assert comparison["ci"][0] >= 0.0
    assert comparison["ci"][1] > 0.0
    mispaired = ft[:]
    rng.shuffle(mispaired)
    assert screen.compare(records(base), records(mispaired))["gsm8k"]["ci"][0] < 0.0
    shuffled = records(ft)
    rng.shuffle(shuffled)
    assert screen.compare(records(base), shuffled)["gsm8k"] == comparison


def test_compare_refuses_runs_over_different_items():
    with pytest.raises(ValueError, match="different items"):
        screen.compare(records([1, 0, 1]), records([1, 0]))


def test_summary_interval_brackets_the_accuracy():
    summary = screen.summarize(
        [
            {**record, "error": None, "finish_reason": "stop", "capped_no_answer": False}
            for record in records([1, 0, 0, 1] * 25)
        ]
    )["gsm8k"]
    assert (summary["n"], summary["accuracy"]) == (100, 0.5)
    assert 0.35 < summary["ci"][0] < 0.5 < summary["ci"][1] < 0.65


def test_ifeval_scores_use_the_official_checkers():
    pytest.importorskip("lm_eval.tasks.ifeval.utils", reason="needs the screen image's lm-eval")
    gold = {"key": 1, "prompt": "p", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    assert screen.ifeval_scores(gold, "No commas here at all.") == (True, True)
    assert screen.ifeval_scores(gold, "One, two.") == (False, False)
    lower = {**gold, "instruction_id_list": ["change_case:english_lowercase"]}
    assert screen.ifeval_scores(lower, "**Title**\nall lower case words") == (False, True)
