from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"
HPO_PROFILES = tuple(sorted(path.stem for path in (CONFIG_DIR / "hpo").glob("*_optuna.yaml")))


def _compose(profile: str):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(
            config_name="train",
            overrides=[
                "data=sciplex3_10umol_24h_hvg",
                f"hpo={profile}",
                "train_run_name=contract_check",
            ],
            return_hydra_config=True,
        )


@pytest.mark.parametrize("profile", HPO_PROFILES)
def test_hpo_profiles_share_preflight_and_infer_the_selected_model(profile: str) -> None:
    profile_config = OmegaConf.load(CONFIG_DIR / "hpo" / f"{profile}.yaml")
    config = _compose(profile)
    preflight = config.hydra.callbacks.hpo_preflight

    assert "hpo_preflight" not in OmegaConf.select(profile_config, "hydra.callbacks", default={})
    assert preflight._target_ == "smolpert.modelcore.hpo_preflight.HPOPreflightCallback"
    assert "model_target" not in preflight
    assert "expected_model_target" not in preflight
    assert config.model._target_.startswith("smolpert.modelcore.models.")


@pytest.mark.parametrize("profile", HPO_PROFILES)
def test_hpo_search_parameters_are_accepted_by_the_selected_model(profile: str) -> None:
    config = _compose(profile)
    module_name, class_name = config.model._target_.rsplit(".", 1)
    model_class = getattr(importlib.import_module(module_name), class_name)
    accepted = set(inspect.signature(model_class.__init__).parameters)

    assert {key.removeprefix("model.") for key in config.hydra.sweeper.params} <= accepted


@pytest.mark.parametrize("profile", HPO_PROFILES)
def test_hpo_profiles_use_an_in_memory_checkpoint_for_their_selected_metric(profile: str) -> None:
    config = _compose(profile)
    checkpoint = config.callbacks.model_checkpoint

    assert checkpoint._target_ == "smolpert.modelcore.hpo_checkpoint.InMemoryModelCheckpoint"
    assert checkpoint.monitor == config.callbacks.early_stopping.monitor
    assert checkpoint.mode == "min"
    assert checkpoint.save_top_k == 1
    assert checkpoint.save_last is False
