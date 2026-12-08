from pathlib import Path
from types import SimpleNamespace

import pytest


hydra = pytest.importorskip("hydra")
lightning = pytest.importorskip("lightning")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from omegaconf import OmegaConf

from smolpert.modelcore.checkpoint_family import validate_legacy_checkpoint
from smolpert.modelcore.models.scflowmatchvaeV3 import scFlowMatchVAEV3, V3PopulationDataModule, _stage_callbacks
from smolpert.modelcore.models.scflowmatchvaeV3_core import FlowConfig, scFlowMatchVAE


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src" / "smolpert" / "configs"


def _compose(config_name, overrides):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=config_name, overrides=overrides)


@pytest.mark.parametrize(
    "experiment",
    ["scflowmatchvae_v3_sciplex3_10umol_24h", "fast_test/fast_test_scflowmatchvae_v3"],
)
def test_v3_train_experiment_composes_explicit_route_and_invariants(experiment):
    cfg = _compose("train", [f"experiment={experiment}"])

    assert cfg.model._target_ == "smolpert.modelcore.models.scflowmatchvaeV3.scFlowMatchVAEV3"
    assert cfg.data._target_ == "smolpert.data.modules.V3PopulationDataModule"
    assert cfg.data.split_path.endswith(
        "sciplex3_10umol_24h_hvg_clean_sciplex3_holdout_perturbation_disjoint_42.npz"
    )
    assert cfg.model.target_sum == 10000.0
    assert cfg.v3.patience == 20
    assert cfg.trainer.precision == "32-true"
    assert cfg.trainer.gradient_clip_val == 10.0


def test_v3_predict_experiment_composes_the_same_explicit_route():
    cfg = _compose(
        "predict",
        [
            "experiment=predict_scflowmatchvae_v3",
            "ckpt_path=model.pt",
            "v3.controls=controls.h5ad",
            "v3.requests=requests.csv",
        ],
    )

    assert cfg.model._target_ == "smolpert.modelcore.models.scflowmatchvaeV3.scFlowMatchVAEV3"
    assert cfg.data._target_ == "smolpert.data.modules.V3PopulationDataModule"


@pytest.mark.parametrize("model", ["scdiffvaeV1", "scdiffvaeV2", "scflowmatchvae"])
def test_existing_model_selectors_remain_on_lightning_route(model):
    cfg = _compose(
        "train", ["data=sciplex3_10umol_24h_hvg", f"model={model}"]
    )

    assert "population.hydra" not in cfg.model._target_


def test_population_model_accepts_flow_config_and_fixes_normalization_scale():
    config = FlowConfig(
        latent_dim=2, hidden_dim=4, attention_heads=2, num_flow_steps=1
    )
    model = scFlowMatchVAE(3, 2, 1, config)

    assert model.config is config
    with pytest.raises(ValueError, match="target_sum=10000"):
        FlowConfig(target_sum=1)


def test_flow_stage_freezes_autoencoder():
    model = scFlowMatchVAEV3(
        3,
        2,
        1,
        latent_dim=2,
        hidden_dim=4,
        attention_heads=2,
        num_flow_steps=1,
    )

    model.set_stage("flow")

    assert not any(parameter.requires_grad for parameter in model.core.encoder.parameters())
    assert not any(parameter.requires_grad for parameter in model.core.decoder.parameters())
    assert model.core.log_dispersion.requires_grad is False


def test_validation_controls_and_torch_noise_reset_each_epoch():
    class Data:
        rows = {name: np.arange(4) for name in ("train", "val", "test")}

        def batch(self, rows, rng, device):
            return {"controls": torch.tensor(rng.integers(0, 1000, size=len(rows)))}

        def close(self):
            pass

    data_module = V3PopulationDataModule("unused", batch_size=4, seed=7)
    data_module.data = Data()
    model = scFlowMatchVAEV3(
        3,
        2,
        1,
        latent_dim=2,
        hidden_dim=4,
        attention_heads=2,
        num_flow_steps=1,
        seed=7,
    )
    model._trainer = SimpleNamespace(datamodule=data_module)
    loader = data_module.val_dataloader()

    model.on_validation_epoch_start()
    first_controls = next(iter(loader))["controls"]
    first_noise = torch.randn(3, generator=model._validation_generator)
    model.on_validation_epoch_start()
    second_controls = next(iter(loader))["controls"]
    second_noise = torch.randn(3, generator=model._validation_generator)

    torch.testing.assert_close(first_controls, second_controls)
    torch.testing.assert_close(first_noise, second_noise)
    assert next(iter(data_module.test_dataloader()))["controls"].shape == (4,)


def test_train_v3_reloads_each_stage_best_and_freezes_before_flow(tmp_path, monkeypatch):
    import smolpert.modelcore.models.scflowmatchvaeV3 as module

    events = []

    class Data:
        genes = ["gene"]
        cells = ["cell"]
        contract = {"drug_encoding": {"dimension": 1}}

        def close(self):
            events.append("data-close")

    class DataModule:
        def __init__(self, **kwargs):
            self.data = None

        def setup(self, stage):
            self.data = Data()
            events.append("setup")

        @property
        def dimensions(self):
            return {"n_genes": 1, "drug_dim": 1, "n_covariates": 1}

        def close(self):
            if self.data is not None:
                self.data.close()
                self.data = None

    class Core:
        def freeze_autoencoder(self):
            events.append("freeze")

    class Model:
        def __init__(self, **kwargs):
            self.core = Core()

        def set_stage(self, stage):
            events.append(f"stage:{stage}")
            if stage == "flow":
                self.core.freeze_autoencoder()

        def load_state_dict(self, state, strict):
            events.append(f"load:{state['stage']}")

    class Checkpoint:
        def __init__(self, stage):
            self.stage = stage
            self.best_model_path = f"{stage}.ckpt"
            self.best_model_score = 1

    class Trainer:
        def __init__(self, callbacks, **kwargs):
            self.checkpoint = callbacks[0]

        def fit(self, model, datamodule):
            events.append(f"fit:{self.checkpoint.stage}")

    monkeypatch.setattr(module, "V3PopulationDataModule", DataModule)
    monkeypatch.setattr(module, "scFlowMatchVAEV3", Model)
    monkeypatch.setattr(module, "_stage_callbacks", lambda path, stage, patience: [Checkpoint(stage)])
    monkeypatch.setattr(module.L, "Trainer", Trainer)
    monkeypatch.setattr(module.L, "seed_everything", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_trainer_kwargs", lambda *args: {})
    monkeypatch.setattr(module, "_save", lambda path, model, data, settings, stage, score, epoch: events.append(f"save:{stage}"))
    monkeypatch.setattr(module.torch, "load", lambda path, **kwargs: {"state_dict": {"stage": path.split(".")[0]}, "epoch": 1})
    monkeypatch.setattr(
        "hydra.core.hydra_config.HydraConfig.get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(tmp_path))),
    )
    cfg = OmegaConf.create(
        {
            "train": True,
            "test": False,
            "ckpt_path": None,
            "seed": 1,
            "data": {"data_path": "data", "split_path": "split.npz", "control_set_size": 2, "drug_encoding": "morgan", "batch_size": 2, "num_workers": 0},
            "model": {"_target_": "adapter"},
            "trainer": {"_target_": "trainer"},
            "v3": {"device": "cpu", "patience": 20, "stages": {"autoencoder": {"max_epochs": 1}, "flow": {"max_epochs": 1}}, "evaluation": {}},
        }
    )

    result = module.train_v3(cfg)

    assert events.index("load:autoencoder") < events.index("stage:flow")
    assert events.index("freeze") < events.index("fit:flow")
    assert events.index("load:flow") < events.index("save:flow")
    assert result["v3_flow_checkpoint"].endswith("flow_best.pt")


@pytest.mark.parametrize("failure", [RuntimeError("model"), KeyboardInterrupt()])
def test_train_v3_closes_data_when_model_construction_fails(tmp_path, monkeypatch, failure):
    import smolpert.modelcore.models.scflowmatchvaeV3 as module

    closed = []

    class DataModule:
        data = SimpleNamespace(close=lambda: None)

        def __init__(self, **kwargs):
            pass

        def setup(self, stage):
            pass

        @property
        def dimensions(self):
            return {"n_genes": 1, "drug_dim": 1, "n_covariates": 1}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(module, "V3PopulationDataModule", DataModule)
    monkeypatch.setattr(module, "scFlowMatchVAEV3", lambda **kwargs: (_ for _ in ()).throw(failure))
    monkeypatch.setattr(module.L, "seed_everything", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "hydra.core.hydra_config.HydraConfig.get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(tmp_path))),
    )
    cfg = OmegaConf.create(
        {
            "train": True,
            "test": False,
            "ckpt_path": None,
            "seed": 1,
            "data": {"data_path": "data", "split_path": "split.npz", "control_set_size": 2, "drug_encoding": "morgan", "batch_size": 2, "num_workers": 0},
            "model": {"_target_": "adapter"},
            "v3": {},
        }
    )

    with pytest.raises(type(failure), match="model" if isinstance(failure, RuntimeError) else None):
        module.train_v3(cfg)

    assert closed == [True]


def test_train_v3_test_only_uses_requested_checkpoint_without_training(tmp_path, monkeypatch):
    import smolpert.modelcore.models.scflowmatchvaeV3 as module

    events = []

    class DataModule:
        def __init__(self, **kwargs):
            pass

        def close(self):
            events.append("close")

    monkeypatch.setattr(module, "V3PopulationDataModule", DataModule)
    monkeypatch.setattr(module.L, "seed_everything", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "population_evaluate", lambda args: events.append(args))
    monkeypatch.setattr(
        "hydra.core.hydra_config.HydraConfig.get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(tmp_path))),
    )
    cfg = OmegaConf.create(
        {
            "train": False,
            "test": True,
            "ckpt_path": "chosen.pt",
            "seed": 1,
            "data": {"data_path": "data", "split_path": "split.npz", "control_set_size": 2, "drug_encoding": "morgan", "batch_size": 2, "num_workers": 0},
            "v3": {"device": "cpu", "evaluation": {"split": "test", "max_cells": 2, "save_predictions": False}},
        }
    )

    result = module.train_v3(cfg)

    assert events[0].checkpoint == "chosen.pt"
    assert events[0].device == "cpu"
    assert result == {"v3_flow_checkpoint": "chosen.pt"}


def test_train_v3_rejects_resume_and_missing_test_checkpoint():
    import smolpert.modelcore.models.scflowmatchvaeV3 as module

    for values, message in (
        ({"train": True, "test": False, "ckpt_path": "resume.pt"}, "resume"),
        ({"train": False, "test": True, "ckpt_path": None}, "require ckpt_path"),
    ):
        with pytest.raises(ValueError, match=message):
            module.train_v3(OmegaConf.create(values))
    assert module.train_v3(OmegaConf.create({"train": False, "test": False, "ckpt_path": None})) == {}


def test_predict_v3_preserves_zero_seed(monkeypatch):
    import smolpert.modelcore.models.scflowmatchvaeV3 as module

    captured = []
    monkeypatch.setattr(module, "population_predict", captured.append)
    cfg = OmegaConf.create(
        {"ckpt_path": "model.pt", "output_path": "out", "seed": 0, "v3": {"controls": "controls", "requests": "requests", "device": "cpu", "n_cells": 1, "batch_size": 1}}
    )

    module.predict_v3(cfg)

    assert captured[0].seed == 0


@pytest.mark.parametrize(
    "device,accelerator,devices",
    [("cpu", "cpu", 1), ("cuda", "gpu", 1), ("cuda:3", "gpu", [3])],
)
def test_trainer_kwargs_follow_v3_device(tmp_path, device, accelerator, devices):
    import smolpert.modelcore.models.scflowmatchvaeV3 as module

    cfg = OmegaConf.create(
        {
            "trainer": {"_target_": "lightning.Trainer", "accelerator": "gpu", "devices": 8},
            "v3": {"device": device},
        }
    )

    kwargs = module._trainer_kwargs(cfg, tmp_path, 2)

    assert kwargs["accelerator"] == accelerator
    assert kwargs["devices"] == devices


def test_each_stage_has_independent_best_checkpoint_and_patience_20(tmp_path):
    autoencoder = _stage_callbacks(tmp_path, "autoencoder")
    flow = _stage_callbacks(tmp_path, "flow")

    for callbacks in (autoencoder, flow):
        checkpoint = next(x for x in callbacks if isinstance(x, ModelCheckpoint))
        stopping = next(x for x in callbacks if isinstance(x, EarlyStopping))
        assert checkpoint.monitor == "val_loss"
        assert checkpoint.mode == "min"
        assert stopping.monitor == "val_loss"
        assert stopping.patience == 20
    assert autoencoder[0].dirpath != flow[0].dirpath


def test_checkpoint_families_are_rejected_across_routes():
    with pytest.raises(ValueError, match="V3-native checkpoint"):
        validate_legacy_checkpoint(
            {"checkpoint_family": "smolpert.population.v3"}
        )

    from smolpert.modelcore.v3_io import _validate_checkpoint

    with pytest.raises(ValueError, match="Lightning checkpoint"):
        _validate_checkpoint(
            {"pytorch-lightning_version": "2.5", "state_dict": {}}
        )
