import json

import pytest

pytest.importorskip("halo.environments.rollouts.episode_loop", reason="needs the Halo image")

from medimg.eval import records


def answer(boxes: list[tuple[list[int], float]], complete: bool = True) -> str:
    payload = {"boxes": [{"box": box, "confidence": c} for box, c in boxes], "search_complete": complete}
    return f"Done.\n```json\n{json.dumps(payload)}\n```"


def sample(final_response: str | None, *, tool_calls: int = 2, errored: int = 0, turns: int = 3, **extra) -> dict:
    info = {"total_tool_calls": tool_calls, "errored_turns": list(range(errored)), "guard_refusals": 0}
    if final_response is not None:
        info |= {"completed": True, "final_response": final_response}
    image_message = {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text"}],
    }
    return {
        "reward": 0.5,
        "success": False,
        "stats": {"generations": turns, "completion_tokens": 100, "length_capped": False},
        "trajectory": {"messages": [{"role": "system", "content": "s"}, image_message], "info": info},
        **extra,
    }


def row(image: str, gold: list, case: str = "p1") -> dict:
    return {"image": image, "case": case, "prompt": "p", "gold": gold}


def test_a_completed_answer_becomes_scored_boxes_and_the_image_bytes_leave_the_record():
    record = records.episode_record(row("a", [[10, 10, 20, 20]]), 0, sample(answer([([10, 10, 30, 30], 0.8)])))
    assert record["predictions"] == [{"box": [10.0, 10.0, 30.0, 30.0], "confidence": 0.8}]
    assert (record["completed"], record["parsed"], record["lesion"], record["turns"]) == (True, True, True, 3)
    assert record["messages"][1]["content"][0]["image_url"]["url"] == "a"
    assert "base64" not in json.dumps(record)


def test_an_unparseable_or_missing_answer_predicts_nothing():
    bad = records.episode_record(row("a", []), 0, sample("no json here"))
    assert (bad["completed"], bad["parsed"], bad["predictions"]) == (True, False, [])
    truncated = records.episode_record(row("a", []), 0, sample(None))
    assert (truncated["completed"], truncated["parsed"], truncated["final_response"]) == (False, False, None)


def test_a_failed_episode_without_a_trajectory_is_still_a_record():
    failed = {"reward": 0.0, "success": False, "stats": {}, "error": "boom"}
    record = records.episode_record(row("a", [[0, 0, 5, 5]]), 0, failed)
    assert (record["predictions"], record["turns"], record["tool_calls"], record["error"]) == ([], 0, 0, "boom")


def test_episode_summary_rates():
    recs = [
        records.episode_record(row("a", []), 0, sample(answer([]), tool_calls=2, errored=1, turns=2)),
        records.episode_record(row("b", []), 0, sample(answer([([0, 0, 9, 9], 0.5)]), tool_calls=2, turns=4)),
        records.episode_record(row("c", [[0, 0, 9, 9]]), 0, sample(answer([]), tool_calls=4, turns=6)),
        records.episode_record(row("d", [[0, 0, 9, 9]]), 0, sample(None, tool_calls=0, turns=8)),
    ]
    summary = records.episode_summary(recs)
    assert summary["answer_rate"] == 0.75
    assert summary["parse_rate"] == 0.75
    assert summary["mean_turns"] == 5.0
    assert summary["tool_cell_failure_rate"] == pytest.approx(1 / 8)
    assert summary["empty_answer_rate"]["lesion_free"] == {"episodes": 2, "parsed": 2, "rate": 0.5}
    assert summary["empty_answer_rate"]["lesion"] == {"episodes": 2, "parsed": 1, "rate": 1.0}
    assert summary["mean_boxes_per_answer"] == pytest.approx(1 / 3)


def test_an_episode_a_lost_request_ended_is_a_generation_error_and_the_run_is_invalid():
    lost = sample(None)
    lost["trajectory"]["info"]["error"] = "APITimeoutError: Request timed out."
    recs = [records.episode_record(row("a", []), 0, lost), records.episode_record(row("b", []), 0, sample(answer([])))]
    assert recs[0]["request_error"].startswith("APITimeoutError") and recs[1]["request_error"] is None
    assert records.episode_summary(recs)["generation_errors"] == 1
    limits = {"max_generation_errors": 0, "max_episode_errors": 0, "max_request_timeouts": 0}
    assert records.validity(recs, 0, limits) == {
        "valid": False,
        "generation_errors": 1,
        "episode_errors": 0,
        "request_timeouts": 0,
        "context_overflows": 0,
    }
    assert records.validity(recs[1:], 0, limits)["valid"]
    assert not records.validity(recs[1:], 1, limits)["valid"]


def test_an_episode_that_outgrew_the_context_ends_unanswered_and_leaves_the_run_valid():
    overflow = sample(None)
    overflow["trajectory"]["info"]["error"] = (
        "BadRequestError: Error code: 400 - {'error': {'message': \"This model's maximum context length is 16384 "
        "tokens. However, your prompt contains at least 16385 input tokens\", 'code': 400}}"
    )
    record = records.episode_record(row("a", []), 0, overflow)
    assert records.overflowed(record) and not record["parsed"]
    summary = records.episode_summary([record])
    assert (summary["context_overflows"], summary["generation_errors"]) == (1, 0)
    limits = {"max_generation_errors": 0, "max_episode_errors": 0, "max_request_timeouts": 0}
    assert records.validity([record], 0, limits)["valid"]


def test_a_driver_fault_counts_as_a_generation_error():
    faulted = {"reward": None, "success": None, "stats": {}, "generation_error": "ConnectError"}
    assert records.episode_summary([records.episode_record(row("a", []), 0, faulted)])["generation_errors"] == 1


SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}


def test_split_metrics_average_the_seeds_and_record_the_sampling_contract():
    gold = [[10, 10, 10, 10]]
    hit = sample(answer([([10, 10, 20, 20], 0.9)]))
    miss = sample(answer([([300, 300, 320, 320], 0.9)]))
    recs = [records.episode_record(row("a", gold), 0, hit), records.episode_record(row("a", gold), 1, miss)]
    result = records.split_metrics(recs, SAMPLING, resamples=20)
    assert result["images"] == 1 and result["gold_boxes"] == 1
    assert result["sampling"] == {**SAMPLING, "seeds": [0, 1]}
    assert result["metrics"]["map30"]["per_set"] == [1.0, 0.0]
    assert result["metrics"]["map30"]["value"] == 0.5
    assert result["metrics"]["fp30"]["value"] == 0.5
    assert result["episodes"]["episodes"] == 2
    assert set(result["episodes_per_seed"]) == {"0", "1"}


def test_split_metrics_pool_each_cases_episodes_across_seeds():
    hit = sample(answer([([0, 0, 10, 10], 0.9)]))
    empty = sample(answer([]))
    gold = [[0, 0, 10, 10]]
    recs = [
        records.episode_record(row("a1", gold, case="a"), 0, hit),
        records.episode_record(row("b1", gold, case="b"), 0, empty),
        records.episode_record(row("a1", gold, case="a"), 1, empty),
        records.episode_record(row("b1", gold, case="b"), 1, hit),
    ]
    acc50 = records.split_metrics(recs, SAMPLING, resamples=200)["metrics"]["acc50"]
    assert acc50["value"] == acc50["low"] == acc50["high"] == 0.5


def test_split_metrics_refuse_seeds_that_played_different_images():
    gold = [[0, 0, 10, 10]]
    recs = [
        records.episode_record(row("a", gold), 0, sample(None)),
        records.episode_record(row("b", gold), 1, sample(None)),
    ]
    with pytest.raises(ValueError, match="different images"):
        records.split_metrics(recs, SAMPLING, resamples=5)


def test_each_seed_pass_sends_its_own_seed_with_the_penalties_off():
    overlays = [json.loads(records.seed_overlay(seed)) for seed in (0, 1, 2)]
    assert [o["seed"] for o in overlays] == [0, 1, 2]
    assert all(o["presence_penalty"] == o["frequency_penalty"] == 0.0 for o in overlays)


def test_seed_passes_merge_in_seed_order_under_one_contract():
    contract = {"sampling": SAMPLING, "rollout": {"max_tokens": 2048}}
    rows = [row("a", [[0, 0, 10, 10]]), row("b", [])]

    def played(seed: int) -> tuple[int, dict, list]:
        return seed, dict(contract), [records.episode_record(r, seed, sample(None)) for r in rows]

    merged_contract, merged = records.merge_seed_passes([played(2), played(0), played(1)])
    assert merged_contract == contract
    assert [(r["seed"], r["image"]) for r in merged] == [(s, i) for s in (0, 1, 2) for i in ("a", "b")]
    assert records.split_metrics(merged, SAMPLING, resamples=5)["sampling"]["seeds"] == [0, 1, 2]


def test_seed_passes_that_disagree_are_refused():
    rows = [row("a", [])]
    one = (0, {"sampling": SAMPLING}, [records.episode_record(rows[0], 0, sample(None))])
    other = (1, {"sampling": {**SAMPLING, "top_k": 50}}, [records.episode_record(rows[0], 1, sample(None))])
    with pytest.raises(ValueError, match="different contracts"):
        records.merge_seed_passes([one, other])
    mislabelled = (1, {"sampling": SAMPLING}, [records.episode_record(rows[0], 0, sample(None))])
    with pytest.raises(ValueError, match="another seed"):
        records.merge_seed_passes([one, mislabelled])


def test_focal_anomalies_calls_are_counted_from_the_cells_an_episode_ran():
    episode = sample(answer([]))
    code = "print(focal_anomalies())\nprint(focal_anomalies (patch_size=16, box=(0, 0, 9, 9)))\nprint(crop_stats(0, 0, 9, 9))"
    calls = [{"id": "c", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}]
    episode["trajectory"]["messages"].append({"role": "assistant", "content": "", "tool_calls": calls})
    record = records.episode_record(row("a", []), 0, episode)
    assert record["focal_anomalies_calls"] == 2
    assert records.episode_summary([record])["mean_focal_anomalies_calls"] == 2.0


def test_subgroup_recall_splits_gold_boxes_by_size_and_lesion_count_and_counts_satisfaction_of_search():
    small, mid, large = [0, 0, 20, 20], [100, 100, 50, 50], [200, 200, 100, 100]  # 0.17%, 1.1%, 4.3% of the frame
    xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]  # noqa: E731
    recs = [
        # Multi-lesion slice: the large box found, the small one missed (a satisfaction-of-search miss).
        records.episode_record(row("a", [small, large]), 0, sample(answer([(xyxy(large), 0.9)]))),
        # Single-lesion slice, found.
        records.episode_record(row("b", [mid]), 0, sample(answer([(xyxy(mid), 0.8)]))),
        # Multi-lesion slice with nothing found: no satisfaction of search to miss.
        records.episode_record(row("c", [small, mid]), 0, sample(answer([]))),
    ]
    groups = records.seed_subgroups(recs)
    assert groups["recall30_small"] == {"value": 0.0, "gold_boxes": 2}
    assert groups["recall30_mid"] == {"value": 0.5, "gold_boxes": 2}
    assert groups["recall30_large"] == {"value": 1.0, "gold_boxes": 1}
    assert groups["recall30_single"] == {"value": 1.0, "gold_boxes": 1}
    assert groups["recall30_multi"] == {"value": 0.25, "gold_boxes": 4}
    assert groups["sos_miss_rate"] == {"value": 0.5, "gold_boxes": 2}
    pooled = records.subgroups(
        {0: recs, 1: [records.episode_record(row(r["image"], r["gold"]), 1, sample(None)) for r in recs]}
    )
    assert pooled["mean"]["recall30_large"]["value"] == 0.5 and pooled["mean"]["sos_miss_rate"]["value"] is None
