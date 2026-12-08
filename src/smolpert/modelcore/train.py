import logging
import math
from typing import List

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

from smolpert.assets.logo import logo
from smolpert.modelcore.checkpoint_family import V3_MODEL_TARGET, validate_legacy_checkpoint_path
from smolpert.modelcore.hpo_checkpoint import InMemoryModelCheckpoint
from smolpert.modelcore.hydra_resolvers import register_hydra_resolvers
from smolpert.modelcore.models.base import PerturbationModel
from smolpert.modelcore.response_monitor import ResponseMetricCallback
from smolpert.modelcore.utils import multi_instantiate

log = logging.getLogger(__name__)


register_hydra_resolvers()


def _combine_optimization_metrics(
    metric_dict: dict, metrics_to_optimize: dict | None = None
) -> float:
    metrics_to_optimize = metrics_to_optimize or {
        "rmse_average": 1.0,
        "rmse_rank_average": 0.1,
    }
    missing = [metric for metric in metrics_to_optimize if metric not in metric_dict]
    if missing:
        raise ValueError(
            "Missing optimization metrics: " + ", ".join(missing)
        )

    objective = 0.0
    for metric, weight in metrics_to_optimize.items():
        try:
            value = float(metric_dict[metric])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Optimization metric {metric!r} must be finite") from exc
        if not math.isfinite(value):
            raise ValueError(f"Optimization metric {metric!r} must be finite")
        objective += value * float(weight)

    return objective


def train(runtime_context: dict):
    cfg = runtime_context["cfg"]

    if cfg.model.get("_target_") == V3_MODEL_TARGET:
        from smolpert.modelcore.models.scflowmatchvaeV3 import train_v3

        return train_v3(cfg)

    validation_response_evaluation = bool(
        cfg.get("validation_response_evaluation", False)
    )
    if cfg.get("ckpt_path") and (
        cfg.get("train") or cfg.get("test") or validation_response_evaluation
    ):
        validate_legacy_checkpoint_path(cfg.ckpt_path)
    if validation_response_evaluation:
        if bool(cfg.get("test", False)):
            raise ValueError("validation_response_evaluation requires test: false")
        data_config = cfg.get("data")
        evaluation_config = (
            data_config.get("evaluation") if data_config is not None else None
        )
        split_value = (
            evaluation_config.get("split_value_to_evaluate")
            if evaluation_config is not None
            else None
        )
        if split_value != "val":
            raise ValueError(
                "validation_response_evaluation requires "
                "data.evaluation.split_value_to_evaluate: val"
            )
        if data_config is None or data_config.get("splitter") is None:
            raise ValueError(
                "validation_response_evaluation requires data.splitter"
            )

    # Set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info("Instantiating datamodule <%s>", cfg.data._target_)
    datamodule: L.LightningDataModule = hydra.utils.instantiate(
        cfg.data,
        seed=cfg.seed,
    )

    log.info("Instantiating model <%s>", cfg.model._target_)
    model: PerturbationModel = hydra.utils.instantiate(cfg.model, datamodule=datamodule)

    log.info("Instantiating callbacks...")
    callbacks: List[L.Callback] = multi_instantiate(cfg.get("callbacks"))
    if validation_response_evaluation:
        callbacks.insert(0, ResponseMetricCallback(cfg.get("metrics_to_optimize")))

    log.info("Instantiating loggers...")
    loggers: List[Logger] = multi_instantiate(cfg.get("logger"))

    log.info("Instantiating trainer <%s>", cfg.trainer._target_)
    trainer: L.Trainer = hydra.utils.instantiate(
        cfg.trainer, callbacks=callbacks, logger=loggers
    )

    in_memory_checkpoint = next(
        (
            callback
            for callback in getattr(trainer, "callbacks", [])
            if isinstance(callback, InMemoryModelCheckpoint)
        ),
        None,
    )
    if in_memory_checkpoint is not None and (
        in_memory_checkpoint.monitor != "val_loss" or in_memory_checkpoint.mode != "min"
    ):
        raise ValueError(
            "InMemoryModelCheckpoint must select the minimum val_loss checkpoint"
        )

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    if in_memory_checkpoint is not None and (
        cfg.get("test") or validation_response_evaluation
    ):
        in_memory_checkpoint.restore_best_model(model)

    train_metrics = trainer.callback_metrics

    summary_metrics_dict = {}
    if cfg.get("test") or validation_response_evaluation:
        log.info("Starting testing!")
        if cfg.get("train"):
            if in_memory_checkpoint is not None:
                ckpt_path = None
            elif (
                trainer.checkpoint_callback is None
                or trainer.checkpoint_callback.best_model_path == ""
            ):
                ckpt_path = None
            else:
                ckpt_path = "best"
        else:
            ckpt_path = cfg.get("ckpt_path")
        trainer.test(
            model=model,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
            weights_only=False,
        )
        summary_metrics_dict = model.summary_metrics.to_dict()[
            model.summary_metrics.columns[0]
        ]

    test_metrics = trainer.callback_metrics
    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics, **summary_metrics_dict}

    if cfg.get("metrics_to_optimize"):
        hpo_objective = _combine_optimization_metrics(
            metric_dict, cfg.metrics_to_optimize
        )
        metric_dict["hpo_objective"] = hpo_objective
        for logger in loggers:
            logger.log_metrics(
                {"hpo_objective": hpo_objective},
                step=getattr(trainer, "global_step", None),
            )

    return metric_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    print("\033[35m" + logo + "\033[0m")
    print("~~ Starting the training script.")
    runtime_context = {"cfg": cfg, "trial_number": HydraConfig.get().job.get("num")}

    ## Train the model
    global metric_dict
    metric_dict = train(runtime_context)

    ## Combined metric
    if cfg.get("metrics_to_optimize"):
        hpo_objective = metric_dict.get("hpo_objective")
        if hpo_objective is None:
            hpo_objective = _combine_optimization_metrics(
                metric_dict, cfg.metrics_to_optimize
            )
        log.info("hpo_objective=%s", hpo_objective)
        return hpo_objective


if __name__ == "__main__":
    main()
