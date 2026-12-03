#!/usr/bin/env python
"""The environmental script's image-run preflight, ahead of the model load: an adapter run freezes the whole base,
the vision tower with it, so it passes as a frozen tower without freeze_vision_tower, which adapters refuse."""

import contextlib
import sys
import types
from unittest import mock

import pytest

from tests.common.repo import load_script_module


class _Refused(Exception):
    pass


def _preflight_tower_frozen(tmp_path, body: str) -> bool:
    """What the script hands the image-run refusal as ``tower_frozen`` for a config of ``body``."""
    module = load_script_module("scripts/training/grpo/environmental.py", "halo_test_env_image_preflight")
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: stub/qwen3.5-4b\ndataset:\n- dummy/dataset\noutput_dir: {tmp_path / 'out'}\n"
        f"bf16: false\nuse_cpu: true\nenvironment_type: react_math\nimages_field: image\n{body}"
    )
    parallelism = types.SimpleNamespace(tp_size=1, expert_tp_size=1, cp_size=1)
    runtime = types.SimpleNamespace(parallelism_config=parallelism, model_source="stub/qwen3.5-4b")
    seen = {}

    def record(_env, _config, _parallelism, *, tower_frozen):
        seen["tower_frozen"] = tower_frozen
        raise _Refused

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(module, "init_training_script", return_value=runtime))
        stack.enter_context(mock.patch.object(module, "reject_unsupported_image_settings", record))
        stack.enter_context(mock.patch("halo.entrypoints.script.install_log_tee"))
        stack.enter_context(mock.patch.object(sys, "argv", ["prog", str(config)]))
        with pytest.raises(_Refused):
            module.main()
    return seen["tower_frozen"]


@pytest.mark.parametrize(
    ("body", "frozen"),
    [
        ("use_peft: true\nlora_r: 8\nlora_target_modules: [q_proj]\n", True),
        ("freeze_vision_tower: true\n", True),
        ("", False),
    ],
    ids=["adapters", "frozen-tower-flag", "full-fine-tune"],
)
def test_an_adapter_image_run_passes_the_preflight_as_a_frozen_tower(tmp_path, body, frozen):
    assert _preflight_tower_frozen(tmp_path, body) is frozen


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
