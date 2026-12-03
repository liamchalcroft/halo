import pytest

from medimg.credentials import CREDENTIAL_ENV_VARS, is_credential


@pytest.mark.parametrize("name", [*CREDENTIAL_ENV_VARS, "GITHUB_PERSONAL_ACCESS_TOKEN", "my_db_password", "X_SECRET"])
def test_listed_and_credential_shaped_names_are_credentials(name):
    assert is_credential(name)


@pytest.mark.parametrize("name", ["HF_HOME", "PATH", "HALO_HF_JOB_SPEC", "LANG", "CUDA_VISIBLE_DEVICES"])
def test_ordinary_names_are_not(name):
    assert not is_credential(name)
