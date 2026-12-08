from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"
PROFILE = CONFIG_DIR / "hpo/scflowmatchvae_val_loss_fixed_weights_optuna.yaml"


def test_scflowmatchvae_val_loss_profile_is_validation_only() -> None:
    config = OmegaConf.load(PROFILE)

    assert config.test is False
    assert config.validation_response_evaluation is False
    assert OmegaConf.to_container(config.metrics_to_optimize) == {"val_loss": 1.0}
    assert config.hydra.sweeper.study_name == "scflowmatchvae_val_loss_fixed_weights"

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        composed = compose(
            config_name="train",
            overrides=[
                "data=sciplex3_10umol_24h_hvg",
                "data/splitter=heldout_perturbations_chemcpa",
                "hpo=scflowmatchvae_val_loss_fixed_weights_optuna",
            ],
            return_hydra_config=True,
        )

    assert composed.test is False
    assert composed.validation_response_evaluation is False
    assert OmegaConf.to_container(composed.metrics_to_optimize) == {"val_loss": 1.0}


def test_val_loss_objective_uses_the_logged_validation_loss() -> None:
    from smolpert.modelcore.train import _combine_optimization_metrics

    assert _combine_optimization_metrics(
        {"val_loss": 0.25}, {"val_loss": 1.0}
    ) == 0.25
