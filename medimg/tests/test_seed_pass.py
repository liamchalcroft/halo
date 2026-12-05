"""A seed pass's environment (medimg.eval.seed_pass): built on the contract's system prompt with the run's prompt
variants applied, and refused when that base is not the contract's. Needs the Halo image and Linux:
``python -m pytest medimg/tests/test_seed_pass.py -q`` from the repository root."""

import hashlib
import sys
from dataclasses import replace

import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")
if not sys.platform.startswith("linux"):
    pytest.skip("the eval runner needs Linux", allow_module_level=True)

from halo.entrypoints.eval_contract import TrainingContract
from medimg.env.environment import DIRECT_SYSTEM_PROMPT
from medimg.eval import contract, prompt_variants, seed_pass


@pytest.mark.parametrize(
    ("box_convention", "scope_instruction"), [("pixel_xy", False), ("gemma_yx1000", False), ("pixel_xy", True)]
)
def test_a_no_tools_seed_pass_builds_its_environment_on_the_variant_prompt(box_convention, scope_instruction):
    terms = contract.load()
    protocol = str(contract.REPO / terms["serving"]["protocol"])
    job = seed_pass.SeedPass(
        model="m",
        protocol=protocol,
        terms=terms,
        mode="no_tools",
        sandbox_backend="confined",
        max_turns=1,
        sampler={},
        server_url="http://127.0.0.1:1",
        served_name="student",
        concurrency=1,
        seed=0,
        rows=[],
        box_convention=box_convention,
        scope_instruction=scope_instruction,
    )
    env = seed_pass._build_environment(job, TrainingContract.load(protocol))
    try:
        expected = prompt_variants.system_prompt(DIRECT_SYSTEM_PROMPT, box_convention, scope_instruction)
        assert env.system_prompt == expected
    finally:
        env.close()
    altered = replace(job, terms={**terms, "modes": {**terms["modes"], "no_tools": {"system_prompt_sha256": "0"}}})
    with pytest.raises(RuntimeError, match="not the contract's"):
        seed_pass._build_environment(altered, TrainingContract.load(protocol))
    assert (
        hashlib.sha256(DIRECT_SYSTEM_PROMPT.encode()).hexdigest() == terms["modes"]["no_tools"]["system_prompt_sha256"]
    )
