import inspect
from pathlib import Path

from hydra import compose, initialize_config_dir
from smolpert.data.modules import AnnDataLitModule


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"


def test_clean_data_config_instantiates_current_datamodule() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                "experiment=sciplex3_chemcpa_ood_bench/CPA/cpa",
                "data=sciplex3_10umol_24h_hvg_clean",
                "data/splitter=sciplex3_holdout_perturbation_disjoint",
                "data/transform=selformer_pipeline",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    assert "control_aliases" not in config.data
    assert "control_match_keys" not in config.data
    assert "control_balance_keys" not in config.data
    accepted = set(inspect.signature(AnnDataLitModule).parameters)
    assert set(config.data).issubset(accepted | {"_target_", "transform", "evaluation", "splitter"})
