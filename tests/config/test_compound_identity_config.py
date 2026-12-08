from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"
DATA_PROFILES = [
    "sciplex3_10umol_24h",
    "sciplex3_10umol_24h_hvg",
    "sciplex3_10umol_24h_hvg_clean",
    "pseudobulk_dose",
]


@pytest.mark.parametrize("profile", DATA_PROFILES)
def test_compound_identity_is_configured_by_data_profile_and_can_be_disabled(profile):
    overrides = [f"data={profile}", "paths.data_dir=/tmp/data", "paths.log_dir=/tmp/logs"]
    if profile == "pseudobulk_dose":
        overrides.extend(
            [
                "data/splitter=holdout_specific_perturbations",
                "data.datapath=/tmp/data/pseudobulk.h5ad",
            ]
        )
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        default = compose(config_name="train", overrides=overrides)
        historical = compose(
            config_name="train",
            overrides=[*overrides, "data.canonicalize_perturbations=false"],
        )

    assert default.data.canonicalize_perturbations is True
    assert historical.data.canonicalize_perturbations is False
