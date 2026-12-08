"""Hydra opt-in and MACCS contracts for dose-aware pseudobulk training."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


CONFIGS = Path(__file__).resolve().parents[2] / "src/smolpert/configs"


def test_dose_film_is_disabled_in_the_existing_model_profile():
    """Ordinary model selection must preserve the dose-blind path."""
    cfg = OmegaConf.load(CONFIGS / "model/scflowmatchvae.yaml")
    assert cfg.dose_film is False


def test_pseudobulk_experiment_uses_maccs_and_atomic_checkpoints():
    """The new profile composes independently without changing the old experiment."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=scfmvae_dose_film",
                "data/splitter=sciplex3_holdout_perturbation_disjoint",
                "data.datapath=/example/pseudobulks.h5ad",
            ],
        )
    assert cfg.model.dose_film is True
    assert cfg.data.dose_key == "dose_nm"
    assert cfg.data.dose_unit == "nM"
    assert cfg.data.transform.conf.perturbation_encoding == "maccs_fp"
    assert (
        cfg.trainer.plugins[0]._target_
        == "smolpert.modelcore.checkpoint_io.AtomicLocalCheckpointIO"
    )
    assert cfg.test is False
