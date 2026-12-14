from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"
FIXED_WINNERS = [
    "sciplex3_interpolation_bench1/scflowmatchvae/"
    "scflowmatchvae_response_v1_val_loss_epoch_winner",
    "sciplex3_interpolation_bench1/scflowmatchvae/ablation/"
    "scflowmatchvae_deterministic_response_v1_winner",
    "sciplex3_chemcpa_ood_bench/scflowmatchvae/"
    "scflowmatchvae_val_loss_hpo_winner",
]


@pytest.mark.parametrize("profile", FIXED_WINNERS)
def test_historical_fixed_winners_keep_identity_output(profile):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                f"experiment={profile}",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    assert config.model.output_activation == "identity"
