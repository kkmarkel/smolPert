"""Hydra/Lightning bridge for the V3 population algorithm.

The bridge owns orchestration only. The population core, data contract,
chemistry, and native checkpoint format remain the Denis-derived V3 code.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from omegaconf import OmegaConf


from ..v3_io import _save, evaluate as population_evaluate, predict as population_predict
from smolpert.data.modules import V3PopulationDataModule
from .scflowmatchvaeV3_core import FlowConfig, scFlowMatchVAE as PopulationModel
from smolpert.modelcore.models.population_base import PopulationPerturbationModel


class scFlowMatchVAEV3(PopulationPerturbationModel):
    """Lightning lifecycle adapter; it does not redefine V3 model semantics."""

    def __init__(
        self,
        n_genes: int,
        drug_dim: int,
        n_covariates: int,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        attention_heads: int = 4,
        beta_kl: float = 0.01,
        num_flow_steps: int = 32,
        target_sum: float = 10000.0,
        lr: float = 1e-4,
        wd: float = 1e-5,
        seed: int = 42,
        stage: str = "autoencoder",
    ):
        super().__init__()
        self.save_hyperparameters()
        self.stage = stage
        self.seed = int(seed)
        self.lr = float(lr)
        self.weight_decay = float(wd)
        self.core = PopulationModel(
            n_genes,
            drug_dim,
            n_covariates,
            FlowConfig(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                attention_heads=attention_heads,
                beta_kl=beta_kl,
                num_flow_steps=num_flow_steps,
                target_sum=target_sum,
            ),
        )
        self._validation_generator = None

    def set_stage(self, stage: str):
        if stage not in {"autoencoder", "flow"}:
            raise ValueError("V3 stage must be autoencoder or flow")
        self.stage = stage
        if stage == "flow":
            self.core.freeze_autoencoder()

    def _batch(self, batch):
        return {key: value.to(self.device) for key, value in batch.items()}

    def _flow_args(self, batch):
        return {key: value for key, value in batch.items() if key != "reference_depth"}

    def _loss(self, batch, stochastic: bool, generator=None):
        batch = self._batch(batch)
        if self.stage == "autoencoder":
            return self.core.autoencoder_loss(
                batch["counts"], batch["covariates"], stochastic=stochastic
            )
        return self.core.flow_loss(
            **self._flow_args(batch), generator=generator
        )

    def on_validation_epoch_start(self):
        self.trainer.datamodule.reset_validation_rng()
        self._validation_generator = torch.Generator(device=self.device.type)
        self._validation_generator.manual_seed(self.seed + 1)

    def training_step(self, batch, batch_idx):
        loss = self._loss(batch, stochastic=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite V3 training loss")
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._loss(
            batch,
            stochastic=False,
            generator=self._validation_generator,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite V3 validation loss")
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return torch.optim.AdamW(
            parameters, lr=self.lr, weight_decay=self.weight_decay
        )


def _stage_callbacks(output_dir: Path, stage: str, patience: int = 20):
    checkpoint = ModelCheckpoint(
        dirpath=str(output_dir / stage),
        filename="{epoch}-{val_loss:.6f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
    )
    stopping = EarlyStopping(
        monitor="val_loss", mode="min", patience=int(patience)
    )
    return [checkpoint, stopping]


def _trainer_kwargs(cfg, output_dir: Path, max_epochs: int):
    kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    kwargs.pop("_target_", None)
    device = str(cfg.v3.device)
    if device == "cpu":
        kwargs.update(accelerator="cpu", devices=1)
    elif device == "cuda":
        kwargs.update(accelerator="gpu", devices=1)
    elif device.startswith("cuda:"):
        kwargs.update(accelerator="gpu", devices=[int(device.split(":", 1)[1])])
    else:
        raise ValueError("V3 device must be cpu, cuda, or cuda:N")
    kwargs["default_root_dir"] = str(output_dir)
    kwargs["max_epochs"] = int(max_epochs)
    kwargs["enable_checkpointing"] = True
    kwargs["logger"] = False
    return kwargs


def train_v3(cfg):
    """Run V3's two stages under Hydra using native V3 checkpoints."""
    from hydra.core.hydra_config import HydraConfig

    if bool(cfg.get("train", False)) and cfg.get("ckpt_path"):
        raise ValueError("V3 training does not support checkpoint resume")
    if not cfg.get("train", False) and not cfg.get("test", False):
        return {}
    if not cfg.get("train", False) and not cfg.get("ckpt_path"):
        raise ValueError("V3 test-only runs require ckpt_path")

    L.seed_everything(cfg.seed, workers=True)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    flow_checkpoint = str(cfg.get("ckpt_path"))
    data_module = V3PopulationDataModule(
        data_path=cfg.data.data_path,
        split_path=cfg.data.get("split_path"),
        control_set_size=cfg.data.control_set_size,
        seed=cfg.seed,
        drug_encoding=cfg.data.get("drug_encoding", "molformer"),
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
    )
    flow_score = None
    try:
        if cfg.get("train", False):
            data_module.setup("fit")
            model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
            model_cfg.pop("_target_", None)
            model_cfg.update(data_module.dimensions)
            model_cfg["seed"] = cfg.seed
            model = scFlowMatchVAEV3(**model_cfg)
            stage_dir = output_dir / "v3_lightning_stages"
            stage_dir.mkdir(parents=True, exist_ok=True)
            settings = OmegaConf.to_container(cfg.v3, resolve=True)
            settings["training"] = {
                "batch_size": int(cfg.data.batch_size),
                "control_set_size": int(cfg.data.control_set_size),
                "ae_epochs": int(cfg.v3.stages.autoencoder.max_epochs),
                "flow_epochs": int(cfg.v3.stages.flow.max_epochs),
                "patience": int(cfg.v3.patience),
                "seed": int(cfg.seed),
                "lr": float(cfg.model.lr),
                "wd": float(cfg.model.wd),
            }
            settings["model"] = OmegaConf.to_container(cfg.model, resolve=True)
            settings["data"] = OmegaConf.to_container(cfg.data, resolve=True)

            for stage in ("autoencoder", "flow"):
                native_path = output_dir / f"{stage}_best.pt"
                if native_path.exists():
                    raise ValueError(f"V3 checkpoint output already exists: {native_path}")
                model.set_stage(stage)
                stage_cfg = cfg.v3.stages[stage]
                callbacks = _stage_callbacks(stage_dir, stage, cfg.v3.patience)
                checkpoint = callbacks[0]
                trainer = L.Trainer(
                    **_trainer_kwargs(cfg, output_dir, stage_cfg.max_epochs),
                    callbacks=callbacks,
                )
                trainer.fit(model, datamodule=data_module)
                if not checkpoint.best_model_path:
                    raise RuntimeError(f"No best V3 {stage} checkpoint was produced")
                state = torch.load(
                    checkpoint.best_model_path, map_location="cpu", weights_only=False
                )
                model.load_state_dict(state["state_dict"], strict=True)
                score = float(checkpoint.best_model_score)
                assert data_module.data is not None
                flow_score = score
                _save(
                    output_dir / f"{stage}_best.pt",
                    model.core,
                    data_module.data,
                    settings,
                    stage,
                    score,
                    int(state["epoch"]),
                )
            flow_checkpoint = str(output_dir / "flow_best.pt")

        if cfg.get("test", False):
            if not isinstance(cfg.v3.evaluation.max_cells, int) or isinstance(cfg.v3.evaluation.max_cells, bool) or cfg.v3.evaluation.max_cells < 2:
                raise ValueError("V3 max_cells must be an integer of at least two")
            if cfg.get("train", False):
                data_module.close()
            population_evaluate(
                SimpleNamespace(
                    data=cfg.data.data_path,
                    split_path=cfg.data.get("split_path"),
                    checkpoint=flow_checkpoint,
                    output=str(output_dir / "v3_evaluation"),
                    device=str(cfg.v3.device),
                    split=cfg.v3.evaluation.split,
                    seed=cfg.seed,
                    max_cells=cfg.v3.evaluation.max_cells,
                    save_predictions=cfg.v3.evaluation.save_predictions,
                )
            )
    finally:
        data_module.close()

    if flow_score is None:
        return {"v3_flow_checkpoint": flow_checkpoint}
    return {"v3_flow_checkpoint": flow_checkpoint, "v3_flow_val_loss": float(flow_score)}


def predict_v3(cfg):
    """Route Hydra prediction to the native V3 population output contract."""
    n_cells = int(cfg.v3.n_cells)
    batch_size = int(cfg.v3.batch_size)
    if n_cells < 1:
        raise ValueError("V3 n_cells must be positive")
    if batch_size < 1:
        raise ValueError("V3 batch_size must be positive")
    args = SimpleNamespace(
        checkpoint=str(cfg.ckpt_path),
        controls=str(cfg.v3.controls),
        requests=str(cfg.v3.requests),
        output=str(cfg.output_path),
        device=str(cfg.v3.device),
        seed=42 if cfg.seed is None else int(cfg.seed),
        n_cells=n_cells,
        batch_size=batch_size,
    )
    population_predict(args)
