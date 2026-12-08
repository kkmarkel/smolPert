from __future__ import annotations

import logging
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from lightning import LightningDataModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch import LightningModule
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from smolpert.modelcore import train as train_module
from smolpert.modelcore.response_monitor import (
    ResponseMetricCallback,
    _combine_optimization_metrics as combine_response_metrics,
)


def test_combine_optimization_metrics_uses_exact_response_objective() -> None:
    assert train_module._combine_optimization_metrics(
        {"rmse_average": 1.2, "rmse_rank_average": 0.3}
    ) == pytest.approx(1.23)


@pytest.mark.parametrize(
    "metrics,match",
    [
        ({"rmse_average": 1.0}, "rmse_rank_average"),
        ({"rmse_average": float("nan"), "rmse_rank_average": 0.1}, "finite"),
        ({"rmse_average": 1.0, "rmse_rank_average": float("inf")}, "finite"),
    ],
)
def test_combine_optimization_metrics_requires_finite_components(metrics, match) -> None:
    with pytest.raises(ValueError, match=match):
        train_module._combine_optimization_metrics(metrics)


def test_combine_optimization_metrics_is_monotonic_in_each_component() -> None:
    lower_rmse = train_module._combine_optimization_metrics(
        {"rmse_average": 1.0, "rmse_rank_average": 0.5}
    )
    higher_rmse = train_module._combine_optimization_metrics(
        {"rmse_average": 1.1, "rmse_rank_average": 0.5}
    )
    lower_rank = train_module._combine_optimization_metrics(
        {"rmse_average": 1.0, "rmse_rank_average": 0.6}
    )

    assert lower_rmse < higher_rmse
    assert lower_rmse < lower_rank


def _validation_config(**overrides):
    config = {
        "route": "default",
        "seed": None,
        "train": True,
        "test": False,
        "validation_response_evaluation": True,
        "ckpt_path": None,
        "data": {
            "_target_": "DataModule",
            "splitter": {"task": "random_stratified"},
            "evaluation": {"split_value_to_evaluate": "val"},
        },
        "model": {"_target_": "Model"},
        "callbacks": None,
        "logger": None,
        "trainer": {"_target_": "Trainer"},
    }
    config.update(overrides)
    return OmegaConf.create(config)


def test_train_adds_fit_time_response_monitor(monkeypatch) -> None:
    datamodule = object()
    model = SimpleNamespace(summary_metrics=pd.DataFrame({"model": [1.0]}, index=["rmse_average"]))
    trainer = SimpleNamespace(
        fit=lambda **kwargs: None,
        test=lambda **kwargs: None,
        callback_metrics={},
        checkpoint_callback=None,
    )
    trainer_kwargs = {}

    def instantiate(config, **kwargs):
        if config._target_ == "Trainer":
            trainer_kwargs.update(kwargs)
            return trainer
        return {"DataModule": datamodule, "Model": model}[config._target_]

    monkeypatch.setattr(train_module.hydra.utils, "instantiate", instantiate)
    monkeypatch.setattr(train_module, "multi_instantiate", lambda config: [])

    train_module.train({"cfg": _validation_config()})

    assert len(trainer_kwargs["callbacks"]) == 1
    assert isinstance(trainer_kwargs["callbacks"][0], ResponseMetricCallback)


def test_train_routes_validation_response_evaluation_through_trainer_test(monkeypatch) -> None:
    datamodule = object()
    model = SimpleNamespace(
        summary_metrics=pd.DataFrame(
            {"model": [1.2, 0.3]},
            index=["rmse_average", "rmse_rank_average"],
        )
    )
    trainer = SimpleNamespace(
        callback_metrics={"val_loss": 0.5},
        checkpoint_callback=SimpleNamespace(best_model_path="/best.ckpt"),
        fit=lambda **kwargs: None,
        test=lambda **kwargs: test_calls.append(kwargs),
    )
    test_calls = []

    def instantiate(config, **kwargs):
        target = config._target_
        if target == "DataModule":
            return datamodule
        if target == "Model":
            return model
        if target == "Trainer":
            return trainer
        raise AssertionError(target)

    monkeypatch.setattr(train_module.hydra.utils, "instantiate", instantiate)
    monkeypatch.setattr(train_module, "multi_instantiate", lambda config: [])

    metrics = train_module.train({"cfg": _validation_config()})

    assert test_calls == [
        {
            "model": model,
            "datamodule": datamodule,
            "ckpt_path": "best",
            "weights_only": False,
        }
    ]
    assert metrics["rmse_average"] == 1.2
    assert metrics["rmse_rank_average"] == 0.3


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"test": True}, "test: false"),
        (
            {"data": {"evaluation": {"split_value_to_evaluate": "test"}}},
            "split_value_to_evaluate: val",
        ),
    ],
)
def test_train_rejects_invalid_validation_response_configuration(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        train_module.train({"cfg": _validation_config(**overrides)})


def test_train_rejects_validation_response_evaluation_without_splitter() -> None:
    config = _validation_config(
        data={
            "_target_": "DataModule",
            "splitter": None,
            "evaluation": {"split_value_to_evaluate": "val"},
        }
    )

    with pytest.raises(ValueError, match="data.splitter"):
        train_module.train({"cfg": config})


def test_main_returns_and_logs_response_objective(monkeypatch, caplog) -> None:
    config = OmegaConf.create(
        {
            "metrics_to_optimize": {
                "rmse_average": 1.0,
                "rmse_rank_average": 0.1,
            }
        }
    )
    monkeypatch.setattr(
        train_module,
        "train",
        lambda runtime_context: {
            "rmse_average": 1.2,
            "rmse_rank_average": 0.3,
        },
    )
    monkeypatch.setattr(
        train_module.HydraConfig,
        "get",
        lambda: SimpleNamespace(job={"num": "0"}),
    )
    caplog.set_level(logging.INFO)

    objective = train_module.main.__wrapped__(config)

    assert objective == pytest.approx(1.23)
    assert "hpo_objective=1.23" in caplog.text


class _SnapshotModel(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def training_step(self, batch, batch_idx):
        return -self.weight

    def validation_step(self, batch, batch_idx):
        self.log("val_loss", (0.5, 1.0)[self.current_epoch])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=1.0)


def test_in_memory_checkpoint_restores_best_monitored_weights_without_files(tmp_path) -> None:
    from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint

    callback = InMemoryModelCheckpoint(monitor="val_loss", mode="min")
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[callback],
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        logger=False,
        max_epochs=2,
        num_sanity_val_steps=0,
    )
    model = _SnapshotModel()
    dataloader = DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)

    trainer.fit(model, train_dataloaders=dataloader, val_dataloaders=dataloader)
    callback.restore_best_model(model)

    assert model.weight.item() == pytest.approx(1.0)
    assert callback.best_model_score == pytest.approx(0.5)
    assert not list(tmp_path.rglob("*.ckpt"))


class _ResponseDataModule(LightningDataModule):
    evaluation = SimpleNamespace(split_value_to_evaluate="val")

    def __init__(self) -> None:
        super().__init__()
        self.loader = DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)

    def train_dataloader(self):
        return self.loader

    def val_dataloader(self):
        return self.loader

    def test_dataloader(self):
        return self.loader


class _ValidationResponseDataModule(_ResponseDataModule):
    def __init__(self) -> None:
        super().__init__()
        self.response_loader_calls = 0

    def test_dataloader(self):
        self.response_loader_calls += 1
        return self.loader


class _EarlyStopResponseDataModule(_ResponseDataModule):
    def __init__(self) -> None:
        super().__init__()
        self.epochs = []


class _ResponseSnapshotModel(_SnapshotModel):
    def evaluate_response(self, trainer, dataloader):
        assert dataloader is trainer.datamodule.loader
        assert self.training is False
        return {
            "rmse_average": (0.25, 0.75)[self.current_epoch],
            "rmse_rank_average": 0.0,
        }


class _EarlyStopResponseModel(_ResponseSnapshotModel):
    def evaluate_response(self, trainer, dataloader):
        trainer.datamodule.epochs.append(self.current_epoch)
        return {
            "rmse_average": 0.25,
            "rmse_rank_average": 0.0,
        }


class _UnavailableResponseModel(_SnapshotModel):
    def evaluate_response(self, trainer, dataloader):
        return {"rmse_average": 0.25}


def test_response_monitor_rejects_missing_required_metric() -> None:
    callback = ResponseMetricCallback()
    trainer = SimpleNamespace(datamodule=_ResponseDataModule())

    with pytest.raises(ValueError, match="rmse_rank_average"):
        callback.on_validation_epoch_end(trainer, _UnavailableResponseModel())


def test_response_monitor_rejects_non_finite_objective_weight() -> None:
    with pytest.raises(ValueError, match="weight"):
        combine_response_metrics({"rmse_average": 1.0}, {"rmse_average": float("nan")})


def test_response_monitor_skips_sanity_validation() -> None:
    callback = ResponseMetricCallback()
    model = _UnavailableResponseModel()
    trainer = SimpleNamespace(sanity_checking=True, datamodule=_ResponseDataModule())

    callback.on_validation_epoch_end(trainer, model)


def test_response_monitor_uses_validation_response_loader_during_fit(tmp_path) -> None:
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[ResponseMetricCallback()],
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        logger=False,
        max_epochs=1,
        num_sanity_val_steps=0,
    )

    datamodule = _ValidationResponseDataModule()
    trainer.fit(_ResponseSnapshotModel(), datamodule=datamodule)

    assert datamodule.response_loader_calls == 1


def test_response_monitor_precedes_early_stopping(tmp_path) -> None:
    datamodule = _EarlyStopResponseDataModule()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[
            ResponseMetricCallback(),
            EarlyStopping(monitor="response_v1", mode="min", patience=0),
        ],
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        logger=False,
        max_epochs=3,
        num_sanity_val_steps=0,
    )

    trainer.fit(_EarlyStopResponseModel(), datamodule=datamodule)

    assert datamodule.epochs == [0, 1]


def _fit_response_snapshot(tmp_path, callback):
    from smolpert.modelcore.response_monitor import ResponseMetricCallback

    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[ResponseMetricCallback(), callback],
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        logger=False,
        max_epochs=2,
        num_sanity_val_steps=0,
    )
    model = _ResponseSnapshotModel()
    trainer.fit(model, datamodule=_ResponseDataModule())
    return model, callback, trainer


def test_response_checkpoint_memory_and_disk_restore_the_same_selected_state(tmp_path) -> None:
    from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint
    from smolpert.modelcore.response_monitor import ResponseMetricCallback

    disk_model, disk_checkpoint, _ = _fit_response_snapshot(
        tmp_path / "disk", ModelCheckpoint(monitor="response_v1", mode="min")
    )
    disk_model.load_state_dict(
        torch.load(disk_checkpoint.best_model_path, weights_only=True)["state_dict"]
    )
    memory_model, memory_checkpoint, trainer = _fit_response_snapshot(
        tmp_path / "memory", InMemoryModelCheckpoint(monitor="response_v1", mode="min")
    )
    memory_checkpoint.restore_best_model(memory_model)

    assert memory_checkpoint.best_model_score == pytest.approx(0.25)
    assert memory_checkpoint.best_model_score == pytest.approx(disk_checkpoint.best_model_score)
    assert memory_model.weight.item() == pytest.approx(1.0)
    assert memory_model.weight.item() == pytest.approx(disk_model.weight.item())
    assert trainer.callback_metrics["response_v1"] == pytest.approx(0.75)
    assert not list((tmp_path / "memory").rglob("*.ckpt"))


def test_in_memory_checkpoint_requires_a_captured_best_model() -> None:
    from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint

    with pytest.raises(RuntimeError, match="No best model state"):
        InMemoryModelCheckpoint(monitor="val_loss").restore_best_model(_SnapshotModel())



def _fit_snapshot_model(tmp_path, callback):
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[callback],
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        logger=False,
        max_epochs=2,
        num_sanity_val_steps=0,
    )
    model = _SnapshotModel()
    dataloader = DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)
    trainer.fit(model, train_dataloaders=dataloader, val_dataloaders=dataloader)
    return model, callback


def test_in_memory_checkpoint_matches_disk_checkpoint_selection(tmp_path) -> None:
    from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint

    disk_model, disk_callback = _fit_snapshot_model(
        tmp_path / "disk", ModelCheckpoint(monitor="val_loss", mode="min")
    )
    disk_model.load_state_dict(torch.load(disk_callback.best_model_path, weights_only=True)["state_dict"])
    memory_model, memory_callback = _fit_snapshot_model(
        tmp_path / "memory", InMemoryModelCheckpoint(monitor="val_loss", mode="min")
    )
    memory_callback.restore_best_model(memory_model)

    assert memory_callback.best_model_score == pytest.approx(disk_callback.best_model_score)
    assert memory_model.weight.item() == pytest.approx(disk_model.weight.item())
    assert not list((tmp_path / "memory").rglob("*.ckpt"))


def test_train_rejects_in_memory_checkpoint_not_selected_by_val_loss(monkeypatch) -> None:
    from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint

    datamodule = object()
    model = SimpleNamespace(
        summary_metrics=pd.DataFrame({"model": [1.2]}, index=["rmse_average"])
    )
    callback = InMemoryModelCheckpoint(monitor="response_v1", mode="min")
    trainer = SimpleNamespace(
        callback_metrics={"val_loss": 0.5},
        callbacks=[callback],
        checkpoint_callback=callback,
        fit=lambda **kwargs: None,
        test=lambda **kwargs: None,
    )

    def instantiate(config, **kwargs):
        return {"DataModule": datamodule, "Model": model, "Trainer": trainer}[config._target_]

    monkeypatch.setattr(train_module.hydra.utils, "instantiate", instantiate)
    monkeypatch.setattr(train_module, "multi_instantiate", lambda config: [])

    with pytest.raises(ValueError, match="val_loss"):
        train_module.train({"cfg": _validation_config()})


def test_train_restores_in_memory_checkpoint_before_response_evaluation(monkeypatch) -> None:
    from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint

    datamodule = object()
    model = SimpleNamespace(
        summary_metrics=pd.DataFrame({"model": [1.2]}, index=["rmse_average"])
    )
    callback = InMemoryModelCheckpoint(monitor="val_loss")
    restored = []
    test_calls = []
    monkeypatch.setattr(callback, "restore_best_model", lambda candidate: restored.append(candidate))
    trainer = SimpleNamespace(
        callback_metrics={"val_loss": 0.5},
        callbacks=[callback],
        checkpoint_callback=callback,
        fit=lambda **kwargs: None,
        test=lambda **kwargs: test_calls.append(kwargs),
    )

    def instantiate(config, **kwargs):
        return {"DataModule": datamodule, "Model": model, "Trainer": trainer}[config._target_]

    monkeypatch.setattr(train_module.hydra.utils, "instantiate", instantiate)
    monkeypatch.setattr(train_module, "multi_instantiate", lambda config: [])

    train_module.train({"cfg": _validation_config()})

    assert restored == [model]
    assert test_calls[0]["ckpt_path"] is None


@pytest.mark.parametrize(
    "trainer,match",
    [
        (SimpleNamespace(world_size=2, ckpt_path=None), "single-device"),
        (SimpleNamespace(world_size=1, ckpt_path="resume.ckpt"), "resume"),
    ],
)
def test_in_memory_checkpoint_rejects_unsupported_fit_modes(trainer, match) -> None:
    from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint

    with pytest.raises(NotImplementedError, match=match):
        InMemoryModelCheckpoint(monitor="val_loss").on_fit_start(trainer, _SnapshotModel())
