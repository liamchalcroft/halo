#!/usr/bin/env python
"""Per-turn advantage weights an environment writes under ``TURN_ADVANTAGE_WEIGHTS_KEY``: read one per assistant turn
onto that turn's row, a malformed list recorded on the batch fence, and applied to positive row advantages only. With
no environment writing them the step's advantages are bit-identical to the unweighted ones."""

import dataclasses
import types

import pytest
import torch

from halo.configs.grpo_environmental import TURN_ADVANTAGE_WEIGHTS_KEY
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.objective.advantages import group_relative_advantages
from tests.common.env_grpo_batch import batch_host, build, engine_view_env, episode, row
from tests.common.world_metrics import attach_world_metrics

Trainer = DistributedAsyncEnvironmentalGRPOTrainer
PROMPT = [11, 12, 13]


def _host(*, training: bool = True, per_turn: bool = True) -> Trainer:
    """A stand-in whose per-turn tokenizing is real, over a text trajectory carrying the engine's ids."""
    host = attach_world_metrics(object.__new__(Trainer))
    host.model = types.SimpleNamespace(training=training)
    host._epistemic_gate_mode = "off"
    host._vision_processor = None
    host._rollout_routing_replay = False
    host._rollout_backend = "vllm"
    host._batch_errors = BatchBuildFence()
    host._warned_once = set()
    host.async_config = types.SimpleNamespace(
        rollout_chat_template_kwargs={}, max_train_row_tokens=None, train_on_sampled_tokens=per_turn
    )
    host._rollout_env = engine_view_env()
    host._rows_over_cap = 0
    host._context_limit = lambda: 10_000
    host.pad_token_id, host.eos_token_id = 0, 2
    return host


def _result(weights: list | None, token_counts: tuple[int, ...] = (3, 0, 2), *, valid: bool = True) -> RolloutResult:
    """One episode of ``len(token_counts)`` assistant turns, each followed by a tool turn but the last."""
    messages = [Message.user("p")]
    for n in token_counts:
        messages += [
            Message.assistant("a", token_ids=list(range(20, 20 + n)), prompt_token_ids=PROMPT),
            Message.user("o"),
        ]
    trajectory = Trajectory(messages=messages[:-1])
    if weights is not None:
        trajectory.info[TURN_ADVANTAGE_WEIGHTS_KEY] = weights
    if not valid:
        trajectory.info[EPISODE_INVALID_KEY] = True
    return RolloutResult(prompt="p", trajectory=trajectory)


# --- Reading the weights onto the rows ---


def test_each_turns_row_takes_its_own_weight_counting_turns_that_made_no_row():
    host = _host()
    first, last = host._tokenize_trajectory_turns(_result([0.5, 9.0, 1.5]))
    assert host._batch_errors.reason is None, host._batch_errors.reason
    assert (first.advantage_weight, last.advantage_weight) == (0.5, 1.5)
    assert first.completion_ids.tolist() == [20, 21, 22] and last.completion_ids.tolist() == [20, 21]


def test_an_episode_without_weights_trains_every_row_at_weight_one():
    host = _host()
    assert [r.advantage_weight for r in host._tokenize_trajectory_turns(_result(None))] == [1.0, 1.0]
    assert host._batch_errors.reason is None


@pytest.mark.parametrize(
    "weights",
    [[1.2, 0.8], [1.2, 0.8, 1.0, 1.0], [1.2, 0.0, 0.8], [1.2, -1.0, 0.8], [1.2, float("nan"), 0.8], [1.2, None, 0.8]],
)
def test_a_valid_episode_without_one_finite_positive_weight_per_turn_reaches_the_fence(weights):
    host = _host()
    rows = host._tokenize_trajectory_turns(_result(weights))
    assert "one finite positive weight per assistant turn" in host._batch_errors.reason
    assert [r.advantage_weight for r in rows] == [1.0, 1.0]


def test_an_invalid_episode_or_an_eval_round_reads_no_weights_and_fails_nothing():
    for host, result in ((_host(), _result([1.0], valid=False)), (_host(training=False), _result([0.5, 1.0, 1.5]))):
        assert [r.advantage_weight for r in host._tokenize_trajectory_turns(result)] == [1.0, 1.0]
        assert host._batch_errors.reason is None


def test_weights_on_whole_trajectory_rows_are_refused_rather_than_dropped():
    host = _host(per_turn=False)
    host._tokenize_trajectory = lambda result: host._masked_trajectory_tensors()
    host._tokenize_step_rows([_result(None), _result([0.5, 1.0, 1.5])])
    assert "train_on_sampled_tokens is off" in host._batch_errors.reason
    plain = _host(per_turn=False)
    plain._tokenize_trajectory = lambda result: plain._masked_trajectory_tensors()
    plain._tokenize_step_rows([_result(None)])
    assert plain._batch_errors.reason is None


# --- Applying them to the step's advantages ---

WEIGHTS = [1.4, 0.6, 1.3, 0.7]


def _advantages(rewards: list[float], weights: list[float] | None) -> torch.Tensor:
    """The real batch build's row advantages over two groups of two one-row episodes, the rows weighted as given."""
    rows = [row([7, 8, 9]), row([7, 8]), row([7]), row([7, 8, 9, 10])]
    if weights is not None:
        rows = [r._replace(advantage_weight=w) for r, w in zip(rows, weights, strict=True)]
    host = batch_host(rows, torch.zeros(4, 4), training=True)
    return build(host, [episode(r) for r in rewards])["advantages"]


def _unweighted(rewards: list[float]) -> torch.Tensor:
    return group_relative_advantages(torch.tensor(rewards), 2, "group", valid_mask=torch.ones(4, dtype=torch.bool))


def test_absent_weights_give_bit_identical_advantages_and_no_weight_tensor():
    rewards = [1.0, 0.0, 0.0, 1.0]
    assert torch.equal(_advantages(rewards, None), _unweighted(rewards))
    host = batch_host([row([7])], torch.zeros(1, 1), training=True)
    assert host._stack_rows([row([7]), row([8])], torch.device("cpu")).advantage_weights is None


def test_positive_rows_scale_exactly_by_their_weight():
    rewards = [1.0, 0.0, 0.0, 1.0]
    reference, advantages = _unweighted(rewards), _advantages(rewards, WEIGHTS)
    positive = reference > 0
    assert positive.tolist() == [True, False, False, True]
    assert torch.equal(advantages[positive], (reference * torch.tensor(WEIGHTS))[positive])


def test_negative_and_zero_advantages_are_untouched():
    rewards = [1.0, 0.0, 0.5, 0.5]
    reference, advantages = _unweighted(rewards), _advantages(rewards, WEIGHTS)
    assert reference[1] < 0 and reference[2:].eq(0).all()
    assert torch.equal(advantages[1:], reference[1:])
    assert not torch.equal(advantages[0], reference[0])


def test_per_turn_rows_weigh_within_their_episode():
    """Under train_on_sampled_tokens an episode's advantage spreads over its turn rows before the weights apply."""
    turn_rows = [[row([7, 8]), row([7, 8, 9])], [row([7]), row([7, 8])]]
    weights = [[1.5, 0.75], [1.2, 0.8]]
    turn_rows = [
        [r._replace(advantage_weight=w) for r, w in zip(rs, ws, strict=True)]
        for rs, ws in zip(turn_rows, weights, strict=True)
    ]
    host = batch_host([r for rs in turn_rows for r in rs], torch.zeros(4, 3), training=True)
    host.async_config = dataclasses.replace(host.async_config, train_on_sampled_tokens=True)
    host._tokenize_step_rows = lambda results: turn_rows
    advantages = build(host, [episode(1.0), episode(0.0)])["advantages"]
    a = group_relative_advantages(torch.tensor([1.0, 0.0]), 2, "group", valid_mask=torch.ones(2, dtype=torch.bool))
    assert a[0] > 0 > a[1]
    expected = torch.stack([a[0] * torch.tensor(1.5), a[0] * torch.tensor(0.75), a[1], a[1]])
    assert torch.equal(advantages[:4], expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
