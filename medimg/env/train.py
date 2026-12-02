"""Async GRPO with the ``brain_localiser`` environment registered in the training process, which hands its factory to
the Ray actors: ``torchrun --nproc_per_node=N -m medimg.env.train <config.yaml>`` from the repository root."""

import medimg.env.environment  # noqa: F401  registers brain_localiser
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
