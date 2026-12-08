"""CPA width search follows the original paper, for every selection profile."""
from pathlib import Path

import pytest
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / "src/smolpert/configs"
PROFILES = tuple(sorted((CONFIG_DIR / "hpo").glob("cpa*_optuna.yaml")))


@pytest.mark.parametrize("profile", PROFILES, ids=lambda path: path.stem)
def test_cpa_hpo_hidden_dim_uses_paper_widths(profile: Path) -> None:
    config = OmegaConf.load(profile)
    expression = config.hydra.sweeper.params["model.hidden_dim"]
    override = OverridesParser.create().parse_override("model.hidden_dim=" + expression)

    assert list(override.sweep_iterator()) == [256, 512, 1024]
