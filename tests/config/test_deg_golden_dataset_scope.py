from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2] / "src/smolpert/configs"


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            [
                "experiment=sciplex3_interpolation_bench1/CPA/cpa_val_loss_hpo_winner",
                "data/evaluation=benchmark_full",
            ],
            "/tmp/data/deg/sciplex3_10umol_24h_hvg_golden_truth_deseq2.csv",
        ),
        (
            [
                "experiment=sciplex3_chemcpa_ood_bench/CPA/cpa",
                "data=sciplex3_10umol_24h_hvg_clean",
                "data/splitter=sciplex3_holdout_perturbation_disjoint",
            ],
            "/tmp/data/deg/sciplex3_10umol_24h_hvg_clean_golden_truth_deseq2.csv",
        ),
    ],
)
def test_deg_golden_truth_is_keyed_by_dataset_not_split(overrides, expected):
    with initialize_config_dir(config_dir=str(ROOT), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[*overrides, "paths.data_dir=/tmp/data", "paths.log_dir=/tmp/logs"],
        )

    assert config.data.evaluation.deg_evaluation.golden_truth_path == expected
