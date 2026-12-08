import importlib.util
from pathlib import Path

import smolpert.modelcore.models as models


ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_DIR = ROOT / "src/smolpert/configs/model"


def test_scdiffvae_routes_are_versioned_only() -> None:
    assert (MODEL_CONFIG_DIR / "scdiffvaeV1.yaml").is_file()
    assert (MODEL_CONFIG_DIR / "scdiffvaeV2.yaml").is_file()
    assert not (MODEL_CONFIG_DIR / "scdiffvae.yaml").exists()
    assert not hasattr(models, "scDiffVAE")
    assert importlib.util.find_spec("smolpert.modelcore.models.scdiffvae") is None
