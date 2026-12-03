"""The credentials a process that runs model-written code without confinement must not hold: their environment
variable names. Standard library only: launchers import it without a Halo environment."""

import re

CREDENTIAL_ENV_VARS = (
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "NEBIUS_API_KEY",
    "BASETEN_API_KEY",
    "WHITECIRCLE_API_KEY",
    "WANDB_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)
# Any other variable named like a credential is treated as one.
_CREDENTIAL_NAME = re.compile(r"TOKEN|SECRET|API_KEY|ACCESS_KEY|PASSWORD")


def is_credential(name: str) -> bool:
    return name in CREDENTIAL_ENV_VARS or bool(_CREDENTIAL_NAME.search(name.upper()))
