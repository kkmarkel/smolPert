from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"


@pytest.mark.parametrize(
    ("transform", "encoding", "embedding_dim"),
    [
        ("onehot", "one_hot", None),
        ("molformer", "molformer", 768),
        ("selformer", "selformer", 768),
        ("chemberta", "chemberta", 384),
        ("morgan_fp", "morgan_fp", 2048),
        ("maccs", "maccs_fp", 167),
        ("rdkit", "rdkit_fp", 2048),
    ],
)
def test_named_perturbation_transform_configs_compose(
    transform: str, encoding: str, embedding_dim: int | None
) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                "data=sciplex3_10umol_24h",
                f"data/transform={transform}",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    assert config.data.transform.conf.perturbation_encoding == encoding
    assert config.data.transform.conf.get("pert_emb_dim") == embedding_dim


def test_legacy_transform_configs_remain_available() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                "data=sciplex3_10umol_24h",
                "data/transform=selformer_pipeline",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    assert config.data.transform.conf.perturbation_encoding == "selformer"
    assert config.data.transform.conf.pert_emb_dim == 768
