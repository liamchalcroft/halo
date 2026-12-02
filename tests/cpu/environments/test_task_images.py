#!/usr/bin/env python
"""Task images ride an episode's first user turn: the engine request carries them as OpenAI content parts ahead of the
text, a text turn's request stays a plain string, and an environment that does not declare ``TAKES_IMAGES``, or builds
a first user turn without them, refuses them at reset."""

import pytest

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import TASK_IMAGES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory

IMAGE = "data:image/png;base64,iVBORw0KGgo="
OTHER_IMAGE = "data:image/png;base64,R0lGODlh"


class _ImageEnv(EnvironmentBase):
    TAKES_IMAGES = True

    def _reset_single(self, prompt, context=None):
        return self._init_trajectory(prompt, context, system_prompt="Look closely.")

    def _step_single(self, trajectory, action, context=None):
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory, context=None):
        return EpisodeGrade(1.0)


class _TextEnv(_ImageEnv):
    TAKES_IMAGES = False


class _DroppingEnv(_ImageEnv):
    def _reset_single(self, prompt, context=None):
        trajectory = Trajectory()
        trajectory.add_message(Message.user(prompt))
        return trajectory


def test_a_text_turn_sends_its_content_as_a_plain_string():
    assert Message.user("What is shown?").to_dict() == {"role": "user", "content": "What is shown?"}


def test_an_image_turn_sends_its_images_ahead_of_its_text_in_order():
    message = Message.user("What is shown?", (IMAGE, OTHER_IMAGE))
    assert message.to_dict() == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": IMAGE}},
            {"type": "image_url", "image_url": {"url": OTHER_IMAGE}},
            {"type": "text", "text": "What is shown?"},
        ],
    }


def test_the_task_images_reach_the_first_user_turn_and_the_engine_request():
    _, (step,) = _ImageEnv().reset(["What is shown?"], [{TASK_IMAGES_KEY: (IMAGE,)}])
    system, user = step.trajectory.messages
    assert system.images == () and user.images == (IMAGE,)
    assert step.observation[0] == {"role": "system", "content": "Look closely."}
    assert step.observation[1]["content"][0] == {"type": "image_url", "image_url": {"url": IMAGE}}


def test_a_reset_without_task_images_builds_a_text_episode():
    _, (step,) = _ImageEnv().reset(["What is shown?"], [{"answer": "a cat"}])
    assert step.observation[1] == {"role": "user", "content": "What is shown?"}


def test_an_environment_that_does_not_take_images_refuses_them():
    with pytest.raises(ValueError, match="TAKES_IMAGES = False"):
        _TextEnv().reset(["What is shown?"], [{TASK_IMAGES_KEY: (IMAGE,)}])


def test_an_environment_that_drops_the_task_images_is_refused():
    with pytest.raises(ValueError, match="does not carry the task images"):
        _DroppingEnv().reset(["What is shown?"], [{TASK_IMAGES_KEY: (IMAGE,)}])


def test_task_images_beside_a_message_list_prompt_are_refused():
    with pytest.raises(ValueError, match="string prompt"):
        _ImageEnv().reset([[{"role": "user", "content": "What is shown?"}]], [{TASK_IMAGES_KEY: (IMAGE,)}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
