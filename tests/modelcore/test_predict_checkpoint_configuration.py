from __future__ import annotations

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pathlib import Path
from smolpert.modelcore.predict import _load_checkpoint_configuration


ROOT = Path(__file__).resolve().parents[2]


def test_checkpoint_configuration_recovers_training_seed_when_runtime_seed_is_null(tmp_path) -> None:
    """Assert that an omitted prediction seed is restored from the training run.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary run directory containing a checkpoint and its Hydra config.
    """
    checkpoint = tmp_path / "run" / "checkpoints" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    config_path = checkpoint.parent.parent / ".hydra" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "seed: 42\ndata:\n  _target_: training.DataModule\nmodel:\n  _target_: training.Model\n",
        encoding="utf-8",
    )
    cfg = OmegaConf.create(
        {"ckpt_path": str(checkpoint), "data": None, "model": None, "seed": None}
    )

    assert _load_checkpoint_configuration(cfg).seed == 42


def test_checkpoint_configuration_fills_missing_model_and_data_only(tmp_path) -> None:
    """Assert that recovery imports only missing data and model configuration.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary run directory containing a checkpoint and its Hydra config.
    """
    checkpoint = tmp_path / "run" / "checkpoints" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    config_path = checkpoint.parent.parent / ".hydra" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "data:\n  _target_: training.DataModule\n  batch_size: 64\nmodel:\n  _target_: training.Model\n  width: 128\ncallbacks:\n  _target_: training.Callback\n",
        encoding="utf-8",
    )
    cfg = OmegaConf.create(
        {
            "ckpt_path": str(checkpoint),
            "prediction_dataframe_path": "prediction.csv",
            "output_path": "outputs",
            "paths": {"data_dir": "runtime-data"},
            "data": None,
            "model": None,
        }
    )

    resolved = _load_checkpoint_configuration(cfg)

    assert resolved.data._target_ == "training.DataModule"
    assert resolved.data.batch_size == 64
    assert resolved.model._target_ == "training.Model"
    assert resolved.model.width == 128
    assert resolved.prediction_dataframe_path == "prediction.csv"
    assert resolved.output_path == "outputs"
    assert resolved.paths.data_dir == "runtime-data"
    assert "callbacks" not in resolved


def test_checkpoint_configuration_preserves_explicit_sections(tmp_path) -> None:
    """Assert that an explicit prediction section takes precedence over checkpoint data.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary run directory containing a checkpoint and its Hydra config.
    """
    checkpoint = tmp_path / "run" / "checkpoints" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    config_path = checkpoint.parent.parent / ".hydra" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "data:\n  _target_: training.DataModule\nmodel:\n  _target_: training.Model\n",
        encoding="utf-8",
    )
    cfg = OmegaConf.create(
        {
            "ckpt_path": str(checkpoint),
            "data": {"_target_": "explicit.DataModule", "batch_size": 8},
            "model": None,
        }
    )

    resolved = _load_checkpoint_configuration(cfg)

    assert resolved.data._target_ == "explicit.DataModule"
    assert resolved.data.batch_size == 8
    assert resolved.model._target_ == "training.Model"


def test_checkpoint_only_hydra_config_recovers_sections(tmp_path) -> None:
    """Assert that the minimal Hydra prediction config recovers both required sections.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary run directory containing a checkpoint and its Hydra config.
    """
    checkpoint = tmp_path / "run" / "checkpoints" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    config_path = checkpoint.parent.parent / ".hydra" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "data:\n  _target_: training.DataModule\nmodel:\n  _target_: training.Model\n",
        encoding="utf-8",
    )

    with initialize_config_dir(config_dir=str(ROOT / "src/smolpert/configs"), version_base="1.3"):
        cfg = compose(
            config_name="predict",
            overrides=[
                f"ckpt_path={checkpoint}",
                "prediction_dataframe_path=prediction.csv",
            ],
        )

    resolved = _load_checkpoint_configuration(cfg)

    assert cfg.data is None
    assert cfg.model is None
    assert resolved.data._target_ == "training.DataModule"
    assert resolved.model._target_ == "training.Model"


def test_missing_checkpoint_configuration_keeps_manual_settings(tmp_path) -> None:
    """Assert that complete manual configuration does not require a saved Hydra file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary checkpoint location without a saved Hydra configuration.
    """
    checkpoint = tmp_path / "run" / "checkpoints" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    cfg = OmegaConf.create(
        {
            "ckpt_path": str(checkpoint),
            "data": {"_target_": "manual.DataModule"},
            "model": {"_target_": "manual.Model"},
        }
    )

    resolved = _load_checkpoint_configuration(cfg)

    assert resolved is cfg
