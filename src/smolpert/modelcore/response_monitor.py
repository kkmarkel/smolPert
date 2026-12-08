from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from lightning import Callback


def _combine_optimization_metrics(
    metric_dict: Mapping[str, Any], metrics_to_optimize: Mapping[str, float] | None = None
) -> float:
    weights = metrics_to_optimize or {"rmse_average": 1.0, "rmse_rank_average": 0.1}
    missing = [metric for metric in weights if metric not in metric_dict]
    if missing:
        raise ValueError("Missing optimization metrics: " + ", ".join(missing))

    objective = 0.0
    for metric, weight in weights.items():
        try:
            value = float(metric_dict[metric])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Optimization metric {metric!r} must be finite") from exc
        if not math.isfinite(value):
            raise ValueError(f"Optimization metric {metric!r} must be finite")
        try:
            numeric_weight = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Optimization metric {metric!r} weight must be finite") from exc
        if not math.isfinite(numeric_weight):
            raise ValueError(f"Optimization metric {metric!r} weight must be finite")
        objective += value * numeric_weight
    if not math.isfinite(objective):
        raise ValueError("Combined response_v1 objective must be finite")
    return objective


class ResponseMetricCallback(Callback):
    """Log validation response_v1 before checkpoint and early-stop callbacks."""

    def __init__(self, metrics_to_optimize: Mapping[str, float] | None = None) -> None:
        self.metrics_to_optimize = metrics_to_optimize

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        datamodule = trainer.datamodule
        if getattr(datamodule.evaluation, "split_value_to_evaluate", None) != "val":
            raise RuntimeError("response_v1 requires validation response evaluation")
        was_training = pl_module.training
        try:
            pl_module.eval()
            metrics = pl_module.evaluate_response(trainer, datamodule.test_dataloader())
        finally:
            pl_module.train(was_training)
        pl_module.log(
            "response_v1",
            _combine_optimization_metrics(metrics, self.metrics_to_optimize),
            on_epoch=True,
            prog_bar=True,
        )
