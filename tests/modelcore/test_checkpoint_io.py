from __future__ import annotations

import errno
import io
import os
from pathlib import Path
import stat
from concurrent.futures import ThreadPoolExecutor

import hydra
import lightning as L
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.plugins.io import TorchCheckpointIO
from torch.utils.data import DataLoader, TensorDataset

from smolpert.modelcore import checkpoint_io as checkpoint_io_module
from smolpert.modelcore.checkpoint_io import AtomicLocalCheckpointIO

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"


def test_local_checkpoint_save_serializes_to_same_directory_file(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "model.ckpt"
    save = torch.save
    streams = []
    temporary_paths = []
    mkstemp = checkpoint_io_module.tempfile.mkstemp

    def capture_temp_path(*args, **kwargs):
        fd, path = mkstemp(*args, **kwargs)
        temporary_paths.append(Path(path))
        return fd, path

    def capture_stream(checkpoint, stream, **kwargs):
        streams.append(isinstance(stream, io.BytesIO))
        return save(checkpoint, stream, **kwargs)

    monkeypatch.setattr(checkpoint_io_module.tempfile, "mkstemp", capture_temp_path)
    monkeypatch.setattr(torch, "save", capture_stream)
    AtomicLocalCheckpointIO().save_checkpoint({"weights": torch.tensor([1.0])}, checkpoint_path)

    assert streams == [False]
    assert len(temporary_paths) == 1
    assert temporary_paths[0].parent == tmp_path


def test_local_checkpoint_accepts_maximum_length_basename(tmp_path):
    destination = tmp_path / f"{'x' * 250}.ckpt"

    AtomicLocalCheckpointIO().save_checkpoint({"value": torch.tensor(59)}, destination)

    assert AtomicLocalCheckpointIO().load_checkpoint(
        destination, map_location="cpu", weights_only=False
    )["value"].item() == 59


@pytest.mark.parametrize("representation", ["path", "string", "file_uri"])
def test_local_checkpoint_roundtrips_fsspec_path_representations(tmp_path, representation):
    destination = tmp_path / "literal%2F and space.ckpt"
    path = {
        "path": destination,
        "string": str(destination),
        "file_uri": f"file://{destination}",
    }[representation]
    checkpoint = {
        "state_dict": {"weight": torch.arange(4, dtype=torch.float32)},
        "optimizer_states": [{"step": 5, "momentum": torch.tensor([2.0])}],
        "custom_state": {"label": "full checkpoint"},
    }

    io = AtomicLocalCheckpointIO()
    io.save_checkpoint(checkpoint, path)
    loaded = io.load_checkpoint(path, map_location="cpu", weights_only=False)

    assert destination.is_file()
    assert torch.equal(loaded["state_dict"]["weight"], checkpoint["state_dict"]["weight"])
    assert torch.equal(
        loaded["optimizer_states"][0]["momentum"],
        checkpoint["optimizer_states"][0]["momentum"],
    )
    assert loaded["custom_state"] == checkpoint["custom_state"]


def test_atomic_backend_loads_checkpoints_written_by_native_backend(tmp_path):
    destination = tmp_path / "native.ckpt"
    TorchCheckpointIO().save_checkpoint({"state_dict": {"value": torch.tensor(7)}}, destination)

    loaded = AtomicLocalCheckpointIO().load_checkpoint(
        destination, map_location="cpu", weights_only=False
    )

    assert loaded["state_dict"]["value"].item() == 7


def test_nonlocal_memory_url_uses_native_backend():
    destination = f"memory://id59/{os.getpid()}-checkpoint.ckpt"
    io = AtomicLocalCheckpointIO()
    io.save_checkpoint({"state_dict": {"value": torch.tensor(3)}}, destination)

    loaded = io.load_checkpoint(destination, map_location="cpu", weights_only=False)
    io.remove_checkpoint(destination)

    assert loaded["state_dict"]["value"].item() == 3


def test_storage_options_are_rejected_like_native_backend(tmp_path):
    with pytest.raises(TypeError, match="storage_options"):
        AtomicLocalCheckpointIO().save_checkpoint({}, tmp_path / "model.ckpt", {})


def test_new_file_is_private_and_existing_file_permissions_are_preserved(tmp_path):
    io = AtomicLocalCheckpointIO()
    new_path = tmp_path / "new.ckpt"
    io.save_checkpoint({"value": torch.tensor(1)}, new_path)
    assert stat.S_IMODE(new_path.stat().st_mode) == 0o600

    existing_path = tmp_path / "existing.ckpt"
    existing_path.write_bytes(b"old")
    existing_path.chmod(0o640)
    io.save_checkpoint({"value": torch.tensor(2)}, existing_path)
    assert stat.S_IMODE(existing_path.stat().st_mode) == 0o640


def test_replace_breaks_hardlink_without_changing_old_link_contents(tmp_path):
    destination = tmp_path / "checkpoint.ckpt"
    hardlink = tmp_path / "checkpoint-alias.ckpt"
    destination.write_bytes(b"old")
    os.link(destination, hardlink)

    AtomicLocalCheckpointIO().save_checkpoint({"value": torch.tensor(9)}, destination)

    assert hardlink.read_bytes() == b"old"
    assert AtomicLocalCheckpointIO().load_checkpoint(
        destination, map_location="cpu", weights_only=False
    )["value"].item() == 9


def test_replace_replaces_symlink_not_its_target(tmp_path):
    target = tmp_path / "target.ckpt"
    destination = tmp_path / "checkpoint.ckpt"
    target.write_bytes(b"target")
    destination.symlink_to(target)

    AtomicLocalCheckpointIO().save_checkpoint({"value": torch.tensor(4)}, destination)

    assert not destination.is_symlink()
    assert target.read_bytes() == b"target"


def test_concurrent_saves_to_distinct_destinations_do_not_collide(tmp_path):
    io = AtomicLocalCheckpointIO()
    destinations = [tmp_path / f"model-{index}.ckpt" for index in range(4)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda item: io.save_checkpoint({"value": torch.tensor(item[0])}, item[1]),
                enumerate(destinations),
            )
        )

    assert [
        io.load_checkpoint(path, map_location="cpu", weights_only=False)["value"].item()
        for path in destinations
    ] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("serialize failed"), OSError(errno.ENOSPC, "disk full")],
    ids=["serialization", "disk-full-after-partial-write"],
)
def test_failed_serialization_preserves_existing_checkpoint_and_cleans_temp(
    tmp_path, monkeypatch, failure
):
    io = AtomicLocalCheckpointIO()
    destination = tmp_path / "model.ckpt"
    io.save_checkpoint({"value": torch.tensor(1)}, destination)
    old_bytes = destination.read_bytes()

    def fail_after_partial_write(checkpoint, stream, **kwargs):
        stream.write(b"partial checkpoint")
        raise failure

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(type(failure)):
        io.save_checkpoint({"value": torch.tensor(2)}, destination)

    assert destination.read_bytes() == old_bytes
    loaded = io.load_checkpoint(destination, map_location="cpu", weights_only=False)
    assert loaded["value"].item() == 1
    assert list(tmp_path.glob(".checkpoint-*.tmp")) == []


def test_flush_failure_preserves_existing_checkpoint_and_cleans_temp(tmp_path, monkeypatch):
    io = AtomicLocalCheckpointIO()
    destination = tmp_path / "model.ckpt"
    io.save_checkpoint({"value": torch.tensor(1)}, destination)
    old_bytes = destination.read_bytes()
    fdopen = checkpoint_io_module.os.fdopen

    class FlushFailure:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def flush(self):
            raise OSError(errno.EIO, "flush failed")

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def fail_flush_fdopen(*args, **kwargs):
        return FlushFailure(fdopen(*args, **kwargs))

    monkeypatch.setattr(checkpoint_io_module.os, "fdopen", fail_flush_fdopen)
    with pytest.raises(OSError, match="flush failed"):
        io.save_checkpoint({"value": torch.tensor(2)}, destination)

    assert destination.read_bytes() == old_bytes
    assert list(tmp_path.glob(".checkpoint-*.tmp")) == []


def test_file_fsync_failure_preserves_existing_checkpoint_and_cleans_temp(tmp_path, monkeypatch):
    io = AtomicLocalCheckpointIO()
    destination = tmp_path / "model.ckpt"
    io.save_checkpoint({"value": torch.tensor(1)}, destination)
    old_bytes = destination.read_bytes()
    fsync = checkpoint_io_module.os.fsync

    def fail_file_fsync(fd):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "file fsync failed")
        return fsync(fd)

    monkeypatch.setattr(checkpoint_io_module.os, "fsync", fail_file_fsync)
    with pytest.raises(OSError, match="file fsync failed"):
        io.save_checkpoint({"value": torch.tensor(2)}, destination)

    assert destination.read_bytes() == old_bytes
    assert list(tmp_path.glob(".checkpoint-*.tmp")) == []


def test_replace_failure_preserves_existing_checkpoint_and_cleans_temp(tmp_path, monkeypatch):
    io = AtomicLocalCheckpointIO()
    destination = tmp_path / "model.ckpt"
    io.save_checkpoint({"value": torch.tensor(1)}, destination)
    old_bytes = destination.read_bytes()

    def fail_replace(source, target):
        raise OSError(errno.EIO, "replace failed")

    monkeypatch.setattr(checkpoint_io_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        io.save_checkpoint({"value": torch.tensor(2)}, destination)

    assert destination.read_bytes() == old_bytes
    assert list(tmp_path.glob(".checkpoint-*.tmp")) == []


def test_directory_fsync_failure_is_reported_after_atomic_commit(tmp_path, monkeypatch):
    io = AtomicLocalCheckpointIO()
    destination = tmp_path / "model.ckpt"
    io.save_checkpoint({"value": torch.tensor(1)}, destination)
    fsync = checkpoint_io_module.os.fsync

    def fail_directory_fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "directory fsync failed")
        return fsync(fd)

    monkeypatch.setattr(checkpoint_io_module.os, "fsync", fail_directory_fsync)
    with pytest.raises(OSError, match="directory fsync failed"):
        io.save_checkpoint({"value": torch.tensor(2)}, destination)

    loaded = io.load_checkpoint(destination, map_location="cpu", weights_only=False)
    assert loaded["value"].item() == 2


def _compose_train(overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(
            config_name="train",
            overrides=["data=sciplex3_10umol_24h_hvg_clean", *overrides],
        )


def test_atomic_io_is_opt_in_and_hydra_instantiates_trainer_plugin():
    default_cfg = _compose_train()
    assert default_cfg.trainer.get("plugins") is None

    cfg = _compose_train(
        [
            "trainer=atomic_local",
            "trainer.accelerator=cpu",
            "trainer.devices=1",
            "trainer.precision=32-true",
            "trainer.default_root_dir=/tmp",
            "+trainer.enable_checkpointing=false",
            "+trainer.enable_model_summary=false",
        ]
    )
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=[], logger=False)
    try:
        assert isinstance(trainer.strategy.checkpoint_io, AtomicLocalCheckpointIO)
    finally:
        trainer.strategy.teardown()


class _TinyCheckpointModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)
        self.custom_state = {"steps": 0}

    def training_step(self, batch, batch_idx):
        features, targets = batch
        return torch.nn.functional.mse_loss(self.layer(features), targets)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.05, momentum=0.8)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.custom_state["steps"] += 1

    def on_save_checkpoint(self, checkpoint):
        checkpoint["custom_state"] = dict(self.custom_state)

    def on_load_checkpoint(self, checkpoint):
        self.custom_state = dict(checkpoint["custom_state"])


class _TinyStateCallback(Callback):
    def __init__(self):
        self.batch_count = 0

    def state_dict(self):
        return {"batch_count": self.batch_count}

    def load_state_dict(self, state_dict):
        self.batch_count = state_dict["batch_count"]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.batch_count += 1


def _tiny_trainer(backend, max_steps, callback):
    cfg = _compose_train(
        [
            f"trainer={backend}",
            "trainer.accelerator=cpu",
            "trainer.devices=1",
            "trainer.precision=32-true",
            "trainer.default_root_dir=/tmp",
            "trainer.max_epochs=3",
            f"+trainer.max_steps={max_steps}",
            "trainer.limit_train_batches=2",
            "+trainer.enable_checkpointing=false",
            "+trainer.enable_model_summary=false",
            "+trainer.num_sanity_val_steps=0",
        ]
    )
    return hydra.utils.instantiate(cfg.trainer, callbacks=[callback], logger=False)


def test_lightning_resume_matches_uninterrupted_next_optimizer_step(tmp_path):
    torch.manual_seed(59)
    control_model = _TinyCheckpointModel()
    initial_state = {key: value.clone() for key, value in control_model.state_dict().items()}
    control_callback = _TinyStateCallback()
    control_trainer = _tiny_trainer("default", 2, control_callback)
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0]]), torch.tensor([[0.5]])),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    control_trainer.fit(control_model, train_dataloaders=loader)

    partial_model = _TinyCheckpointModel()
    partial_model.load_state_dict(initial_state)
    partial_callback = _TinyStateCallback()
    partial_trainer = _tiny_trainer("atomic_local", 1, partial_callback)
    partial_trainer.fit(partial_model, train_dataloaders=loader)
    checkpoint_path = tmp_path / "resume.ckpt"
    partial_trainer.save_checkpoint(checkpoint_path)
    partial_trainer.strategy.teardown()

    resumed_model = _TinyCheckpointModel()
    resumed_callback = _TinyStateCallback()
    resumed_trainer = _tiny_trainer("atomic_local", 2, resumed_callback)
    resumed_trainer.fit(resumed_model, train_dataloaders=loader, ckpt_path=checkpoint_path)

    for key, expected in control_model.state_dict().items():
        torch.testing.assert_close(resumed_model.state_dict()[key], expected)
    control_optimizer = control_trainer.optimizers[0].state_dict()
    resumed_optimizer = resumed_trainer.optimizers[0].state_dict()
    assert control_optimizer["param_groups"] == resumed_optimizer["param_groups"]
    for index, expected_state in control_optimizer["state"].items():
        actual_state = resumed_optimizer["state"][index]
        assert actual_state.keys() == expected_state.keys()
        for key, expected in expected_state.items():
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(actual_state[key], expected)
            else:
                assert actual_state[key] == expected
    assert (
        resumed_trainer.lr_scheduler_configs[0].scheduler.state_dict()
        == control_trainer.lr_scheduler_configs[0].scheduler.state_dict()
    )
    assert resumed_callback.batch_count == control_callback.batch_count == 2
    assert resumed_model.custom_state == control_model.custom_state == {"steps": 2}

    control_trainer.strategy.teardown()
    resumed_trainer.strategy.teardown()
