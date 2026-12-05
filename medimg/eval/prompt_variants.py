"""Exploratory variants of the localiser eval's system prompt and of how its answers are read, each a contract deviation
(medimg.eval.eval_run records it):

- ``box_convention``: ``pixel_xy`` is the contract's ([x1, y1, x2, y2] pixels in the 480 x 480 frame). ``gemma_yx1000``
  asks for the box convention Gemma models are trained on, [y_min, x_min, y_max, x_max] normalized to a 1000 x 1000 grid
  (Gemma's image docs), in the no-tools prompt's frame sentence and answer schema, and converts each answer box back to
  frame pixels before the environment's parser reads it, so the pinned scorer scores it unchanged.
- ``scope_instruction``: one paragraph appended to the system prompt that confines the reply to locations and visual
  descriptions.

Standard library only."""

import json
import re

BOX_CONVENTIONS = ("pixel_xy", "gemma_yx1000")
GRID = 1000.0
SCOPE_INSTRUCTION = (
    "Report only locations and visual descriptions; do not name a diagnosis, disease, grade or cause, and do not "
    "recommend management."
)
# medimg.env.rewards' answer block: parse_answer reads the last one.
_ANSWER_BLOCK = re.compile(r"```json\s*(.*?)```", re.DOTALL)
GEMMA_PROMPT_EDITS = (
    (
        "coordinates are pixels in that frame,",
        "give each box as [y_min, x_min, y_max, x_max] normalized to a 1000 x 1000 grid over the image,",
    ),
    ('{"box": [x1, y1, x2, y2],', '{"box": [y_min, x_min, y_max, x_max],'),
)


def system_prompt(base: str, box_convention: str, scope_instruction: bool) -> str:
    """``base`` (a contract system prompt) with the variants applied; ``base`` itself under the contract's settings."""
    prompt = base
    if box_convention == "gemma_yx1000":
        for old, new in GEMMA_PROMPT_EDITS:
            prompt = prompt.replace(old, new)
    if scope_instruction:
        prompt += "\n\n" + SCOPE_INSTRUCTION
    return prompt


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def frame_answer(text: str, box_convention: str, frame_size: int) -> str:
    """What medimg.env.rewards.parse_answer should read of a final reply under ``box_convention``: ``text`` itself
    for ``pixel_xy``; for ``gemma_yx1000``, the reply's last fenced JSON block with every four-number box read as
    [y_min, x_min, y_max, x_max] on the 1000 grid and written as frame pixels [x1, y1, x2, y2], everything else in the
    block as written, so the parser's checks (schema, box order, frame, confidence) apply to the converted boxes. A
    reply with no block that loads as JSON is returned as it is."""
    if box_convention == "pixel_xy":
        return text
    blocks = _ANSWER_BLOCK.findall(text)
    if not blocks:
        return text
    try:
        payload = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return text
    scale = frame_size / GRID
    items = payload.get("boxes") if isinstance(payload, dict) else None
    for item in items if isinstance(items, list) else ():
        box = item.get("box") if isinstance(item, dict) else None
        if isinstance(box, list) and len(box) == 4 and all(map(_is_number, box)):
            y1, x1, y2, x2 = box
            item["box"] = [x1 * scale, y1 * scale, x2 * scale, y2 * scale]
    return "```json\n" + json.dumps(payload) + "\n```"
