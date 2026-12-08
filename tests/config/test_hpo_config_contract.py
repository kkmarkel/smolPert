from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"
ID44_PROFILES = (
    "scflowmatchvae_val_loss_search_weights_optuna",
    "scflowmatchvae_val_loss_fixed_weights_optuna",
    "scflowmatchvae_response_v1_val_loss_epoch_optuna",
    "scflowmatchvae_response_v1_response_v1_epoch_optuna",
)


def _compose(profile: str):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(
            config_name="train",
            overrides=[
                "data=sciplex3_10umol_24h_hvg",
                f"hpo={profile}",
                "train_run_name=contract_check",
            ],
            return_hydra_config=True,
        )


@pytest.mark.parametrize("profile", ID44_PROFILES)
def test_id44_profiles_inherit_shared_preflight_and_command_run_name(profile: str) -> None:
    profile_config = OmegaConf.load(CONFIG_DIR / "hpo" / f"{profile}.yaml")
    config = _compose(profile)
    preflight = config.hydra.callbacks.hpo_preflight

    assert "train_run_name" not in profile_config
    assert config.train_run_name == "contract_check"
    assert preflight._target_ == "smolpert.modelcore.hpo_preflight.HPOPreflightCallback"
    assert preflight.storage == config.hydra.sweeper.storage
    assert preflight.study_name == config.hydra.sweeper.study_name
    assert preflight.search_space == config.hydra.sweeper.params
    assert "model_target" not in preflight
    assert "expected_model_target" not in preflight
    assert "hpo_preflight" not in OmegaConf.select(profile_config, "hydra.callbacks", default={})
