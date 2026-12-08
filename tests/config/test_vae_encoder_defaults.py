from pathlib import Path

import pytest
from omegaconf import OmegaConf


MODEL_CONFIG_DIR = Path(__file__).resolve().parents[2] / "src/smolpert/configs/model"


@pytest.mark.parametrize("model_config", ["scdiffvaeV1", "scdiffvaeV2", "scflowmatchvae"])
def test_perturbation_vae_model_configs_default_to_vae_encoder(model_config: str) -> None:
    config = OmegaConf.load(MODEL_CONFIG_DIR / f"{model_config}.yaml")
    assert config.encoder == "VAE"
