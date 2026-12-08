from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"


@pytest.mark.parametrize(
    ("experiment", "model_target", "run_name"),
    [
        (
            "biolord/biolord",
            "smolpert.modelcore.models.Biolord",
            "biolord_sciplex3_10umol_24h_hvg_molformer_chemcpa_ood",
        ),
        (
            "CPA/cpa",
            "smolpert.modelcore.models.CPA",
            "cpa_sciplex3_10umol_24h_hvg_molformer_chemcpa_ood",
        ),
        (
            "LA/LA",
            "smolpert.modelcore.models.LatentAdditive",
            "LA_sciplex3_10umol_24h_hvg_molformer_chemcpa_ood",
        ),
        (
            "scdiffvaeV1/scdiffvaeV1",
            "smolpert.modelcore.models.scDiffVAEV1",
            "scdiffvaeV1_sciplex3_10umol_24h_hvg_molformer_chemcpa_ood",
        ),
        (
            "scdiffvaeV2/scdiffvaeV2",
            "smolpert.modelcore.models.scDiffVAEV2",
            "scdiffvaeV2_sciplex3_10umol_24h_hvg_molformer_chemcpa_ood",
        ),
    ],
)
def test_chemcpa_ood_comparator_experiments_compose_with_full_budget(
    experiment: str, model_target: str, run_name: str
) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                f"experiment=sciplex3_chemcpa_ood_bench/{experiment}",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    assert config.model._target_ == model_target
    assert config.data.splitter.cache_name == "chemcpa_ood"
    assert config.data.splitter.regenerate_on_mismatch is False
    assert config.trainer.min_epochs == 5
    assert config.trainer.max_epochs == 500
    assert config.data.transform.conf.perturbation_encoding == "molformer"
    assert config.train is True
    assert config.test is True
    assert config.validation_response_evaluation is False
    assert config.train_run_name == run_name


def test_sciplex3_holdout_perturbation_disjoint_splitter_composes_with_expected_identity_and_policies() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                "data=sciplex3_10umol_24h",
                "+data/splitter=sciplex3_holdout_perturbation_disjoint",
                "hydra/hydra_logging=default",
                "hydra/job_logging=default",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    splitter = config.data.splitter
    assert splitter.task == "sciplex3_holdout_perturbation_disjoint"
    assert splitter.cache_name == "sciplex3_holdout_perturbation_disjoint"
    assert splitter.splitter_seed == 42
    assert list(splitter.covariate_keys) == ["cell_type", "batch"]
    assert splitter.train_control_fraction == 0.8
    assert splitter.control_test_fraction == 0.1
    assert splitter.stratify_controls_by_covariate is True
    assert list(splitter.outer_test_perturbations) == [
        "Dacinostat", "CUDC-907", "Givinostat", "CUDC-101", "Pirarubicin",
        "Hesperadin", "Tanespimycin", "Trametinib", "Raltitrexed",
    ]
    assert list(splitter.inner_validation_perturbations) == [
        "Panobinostat", "Belinostat", "Abexinostat",
        "Pracinostat", "Quisinostat", "Trichostatin",
    ]


def test_scflowmatchvae_chemcpa_ood_experiment_composes_with_its_splitter() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                "experiment=sciplex3_chemcpa_ood_bench/scflowmatchvae/scflowmatchvae",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    assert config.model._target_ == "smolpert.modelcore.models.scFlowMatchVAE"
    assert config.data.splitter.cache_name == "chemcpa_ood"
    assert config.data.splitter.regenerate_on_mismatch is False
    assert config.trainer.min_epochs == 5
    assert config.trainer.max_epochs == 500
    assert config.data.transform.conf.perturbation_encoding == "molformer"
    assert "evaluation_pipelines" in str(config.data.evaluation)
    assert config.train_run_name.startswith("bench2_scflowmatchvae_")
