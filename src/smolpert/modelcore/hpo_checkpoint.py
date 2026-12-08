from __future__ import annotations

from collections import OrderedDict
from copy import copy
from typing import Any

import torch
from lightning.pytorch.callbacks import ModelCheckpoint


class InMemoryModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that stores the current best weights in CPU memory."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("save_top_k", 1)
        kwargs.setdefault("save_last", False)
        super().__init__(*args, **kwargs)
        if self.save_top_k != 1 or self.save_last:
            raise ValueError(
                "InMemoryModelCheckpoint requires save_top_k=1 and save_last=false"
            )
        self._best_model_state: OrderedDict[str, Any] | None = None

    def on_fit_start(self, trainer, pl_module) -> None:
        if trainer.world_size != 1:
            raise NotImplementedError(
                "InMemoryModelCheckpoint supports single-device training only"
            )
        if trainer.ckpt_path is not None:
            raise NotImplementedError(
                "InMemoryModelCheckpoint does not support resume checkpoints"
            )

    def _save_checkpoint(self, trainer, filepath: str) -> None:
        state_dict = trainer.strategy.lightning_module_state_dict()
        snapshot = OrderedDict(
            (
                name,
                value.detach().cpu().clone()
                if isinstance(value, torch.Tensor)
                else copy(value),
            )
            for name, value in state_dict.items()
        )
        if hasattr(state_dict, "_metadata"):
            snapshot._metadata = copy(state_dict._metadata)
        self._best_model_state = snapshot
        self._last_global_step_saved = trainer.global_step
        self._last_checkpoint_saved = filepath

    def _remove_checkpoint(self, trainer, filepath: str) -> None:
        """Keep the synthetic path only for ModelCheckpoint bookkeeping."""

    def restore_best_model(self, model) -> None:
        if self._best_model_state is None:
            raise RuntimeError("No best model state was captured")
        model.load_state_dict(self._best_model_state, strict=True)
        self._best_model_state = None
