#!/usr/bin/env python
"""``jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja`` renders every text conversation exactly as
``qwen3.5-reasoning-effort.jinja`` does, under each template variable a run sets, and an image part as the Qwen3.5 hub
template does, in every spelling a request or a processor hands it; a system turn holding an image is refused."""

import pytest
from jinja2.exceptions import TemplateError

from tests.common.effort_templates import FLAGGED_RUN_CODE_TOOLS, build_run_code_call, render_template
from tests.common.repo import REPO_ROOT

TEMPLATES = REPO_ROOT / "jinja-templates" / "qwen3"
PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
CONVERSATION = [
    {"role": "system", "content": "You read radiographs."},
    {"role": "user", "content": "Describe the film."},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Run a check first.",
        "tool_calls": build_run_code_call(code="print(1)"),
    },
    {"role": "tool", "content": "1"},
    {"role": "assistant", "content": "Done.", "reasoning_content": "Output matches."},
    {"role": "user", "content": [{"type": "text", "text": "Now the lateral view."}]},
    {"role": "assistant", "content": "Testing.", "tool_calls": build_run_code_call(code="print(2)", verbose=True)},
    {"role": "tool", "content": "2"},
]
VARIABLES = [
    {},
    {"reasoning_effort": "low"},
    {"reasoning_effort": "high", "enable_thinking": False},
    {"preserve_thinking": False},
    {"enable_thinking": True, "preserve_thinking": False, "reasoning_effort": "medium"},
]
IMAGE_PARTS = {
    "image_url": {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    "engine": {"type": "image"},
    "processor": {"type": "image", "image": "file.png"},
}


@pytest.fixture(scope="module")
def vision() -> str:
    return (TEMPLATES / "qwen3.5-reasoning-effort-vision.jinja").read_text()


@pytest.mark.parametrize("variables", VARIABLES, ids=lambda v: ",".join(f"{k}={v[k]}" for k in v) or "none")
@pytest.mark.parametrize("cut", [2, 5, len(CONVERSATION)])
@pytest.mark.parametrize("tools", [None, FLAGGED_RUN_CODE_TOOLS], ids=["no-tools", "tools"])
def test_a_text_conversation_renders_as_the_text_template_does(vision, variables, cut, tools):
    text = (TEMPLATES / "qwen3.5-reasoning-effort.jinja").read_text()
    for add_generation_prompt in (False, True):
        kwargs = {"tools": tools, "add_generation_prompt": add_generation_prompt, **variables}
        assert render_template(vision, CONVERSATION[:cut], **kwargs) == render_template(
            text, CONVERSATION[:cut], **kwargs
        )


@pytest.mark.parametrize("spelling", sorted(IMAGE_PARTS))
def test_an_image_part_renders_the_hub_placeholder_ahead_of_its_text(vision, spelling):
    native = (TEMPLATES / "qwen3.5-native.jinja").read_text()
    turn = {"role": "user", "content": [IMAGE_PARTS[spelling], {"type": "text", "text": "Describe the film."}]}
    ours = render_template(vision, [CONVERSATION[0], turn], add_generation_prompt=True)
    hub = render_template(native, [CONVERSATION[0], turn], add_generation_prompt=True)
    user_block = f"<|im_start|>user\n{PLACEHOLDER}Describe the film.<|im_end|>\n"
    assert user_block in ours and user_block in hub
    assert ours.count(PLACEHOLDER) == 1


IMAGE_CONVERSATION = [
    CONVERSATION[0],
    {"role": "user", "content": [IMAGE_PARTS["engine"], {"type": "text", "text": "Describe the film."}]},
    {"role": "assistant", "content": "A chest film.", "reasoning_content": "Look at the lungs."},
    {"role": "user", "content": [{"type": "text", "text": "Any effusion?"}, IMAGE_PARTS["image_url"]]},
]


@pytest.mark.parametrize("enable_thinking", [None, True, False], ids=lambda v: f"enable_thinking={v}")
@pytest.mark.parametrize("cut", [2, len(IMAGE_CONVERSATION)])
@pytest.mark.parametrize("effort", [None, "low"], ids=lambda v: f"effort={v}")
def test_an_image_conversation_renders_as_the_native_template_does(vision, enable_thinking, cut, effort):
    """The engine's prompt ids for an image turn match an HF render under the native template, so the vision file
    renders that conversation token for token as native does; an effort level adds only its line to the system turn."""
    native = (TEMPLATES / "qwen3.5-native.jinja").read_text()
    thinking = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    native_messages = [dict(message) for message in IMAGE_CONVERSATION[:cut]]
    if effort:
        line = "Reasoning effort: low. Keep your reasoning short: take the most direct approach and act on it."
        native_messages[0]["content"] += "\n\n" + line
    ours = render_template(
        vision, IMAGE_CONVERSATION[:cut], add_generation_prompt=True, reasoning_effort=effort, **thinking
    )
    assert ours == render_template(native, native_messages, add_generation_prompt=True, **thinking)
    assert ours.count(PLACEHOLDER) == cut // 2


def test_two_images_render_two_placeholders_in_order(vision):
    turn = {
        "role": "user",
        "content": [IMAGE_PARTS["engine"], {"type": "text", "text": "and"}, IMAGE_PARTS["engine"]],
    }
    assert f"user\n{PLACEHOLDER}and{PLACEHOLDER}<|im_end|>" in render_template(vision, [turn])


def test_a_system_turn_holding_an_image_is_refused(vision):
    system = {"role": "system", "content": [IMAGE_PARTS["engine"], {"type": "text", "text": "x"}]}
    with pytest.raises(TemplateError, match="System message cannot contain images"):
        render_template(vision, [system, CONVERSATION[1]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
