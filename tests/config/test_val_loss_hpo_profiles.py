from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"

PROFILE_SPECS = {
    "scflowmatchvae_val_loss_search_weights_optuna": (
        "scFlowMatchVAE",
        {},
        {"model.lr", "model.wd", "model.latent_dim", "model.flow_dropout", "model.num_flow_steps", "model.lambda_kl", "model.lambda_flow", "model.n_layers_pert_emb", "model.n_hidden_pert_emb"},
    ),
    "scflowmatchvae_val_loss_fixed_weights_optuna": (
        "scFlowMatchVAE",
        {"model.lambda_kl": 1.0, "model.lambda_flow": 1.0},
        {"model.lr", "model.wd", "model.latent_dim", "model.flow_dropout", "model.num_flow_steps", "model.n_layers_pert_emb", "model.n_hidden_pert_emb"},
    ),
    "scdiffvaev1_val_loss_optuna": (
        "scDiffVAEV1",
        {"model.lambda_kl": 1.0, "model.lambda_diff": 1.0},
        {"model.lr", "model.wd", "model.latent_dim", "model.diffusion_dropout", "model.n_layers_pert_emb", "model.n_hidden_pert_emb"},
    ),
    "scdiffvaev2_val_loss_optuna": (
        "scDiffVAEV2",
        {"model.lambda_kl": 1.0, "model.lambda_diff": 1.0},
        {"model.lr", "model.wd", "model.latent_dim", "model.diffusion_dropout", "model.n_layers_pert_emb", "model.n_hidden_pert_emb"},
    ),
    "cpa_val_loss_optuna": (
        "CPA",
        {"model.kl_weight": 1.0, "model.adv_weight": 1.0, "model.penalty_weight": 10.0},
        {"model.lr", "model.wd", "model.n_layers_encoder", "model.n_layers_pert_emb", "model.adv_classifier_n_layers", "model.hidden_dim", "model.adv_classifier_hidden_dim", "model.adv_steps", "model.latent_dim", "model.dropout_rate_encoder", "model.dropout_rate_decoder"},
    ),
    "biolord_val_loss_optuna": (
        "Biolord",
        {"model.penalty_weight": 1.0},
        {"model.lr", "model.wd", "model.n_layers", "model.encoder_width", "model.latent_dim", "model.dropout"},
    ),
    "latent_additive_val_loss_optuna": (
        "LatentAdditive",
        {},
        {"model.lr", "model.wd", "model.n_layers", "model.encoder_width", "model.latent_dim", "model.dropout"},
    ),
}


@pytest.mark.parametrize("profile,spec", PROFILE_SPECS.items())
def test_val_loss_profile_fixes_loss_coefficients(
    profile: str, spec: tuple[str, dict[str, float], set[str]]
) -> None:
    model, fixed_parameters, search_space = spec
    config = OmegaConf.load(CONFIG_DIR / "hpo" / f"{profile}.yaml")

    assert config.test is False
    assert config.validation_response_evaluation is False
    assert OmegaConf.to_container(config.metrics_to_optimize) == {"val_loss": 1.0}
    assert config.hydra.sweeper.study_name == profile.removesuffix("_optuna")
    assert set(config.hydra.sweeper.params) == search_space

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        composed = compose(
            config_name="train",
            overrides=[
                "data=sciplex3_10umol_24h_hvg",
                "data/splitter=heldout_perturbations_chemcpa",
                f"hpo={profile}",
            ],
            return_hydra_config=True,
        )

    assert composed.model._target_ == f"smolpert.modelcore.models.{model}"
    assert OmegaConf.to_container(composed.metrics_to_optimize) == {"val_loss": 1.0}
    for key, expected in fixed_parameters.items():
        assert OmegaConf.select(composed, key) == expected
