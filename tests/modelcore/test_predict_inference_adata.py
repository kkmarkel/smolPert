from __future__ import annotations

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

from smolpert.modelcore.predict import _load_inference_adata


def _adata() -> ad.AnnData:
    obs = pd.DataFrame(
        {"perturbation": ["treated", "vehicle"], "cell_type": ["A549", "A549"]},
        index=["treated-cell", "control-cell"],
    )
    return ad.AnnData(X=np.ones((2, 3)), obs=obs, var=pd.DataFrame(index=["g1", "g2", "g3"]))


def _cfg(use_all_cells: bool) -> SimpleNamespace:
    return SimpleNamespace(
        inference_dataset_path=None,
        predict_metadata=SimpleNamespace(use_all_cells=use_all_cells),
        data=SimpleNamespace(
            perturbation_key="perturbation",
            perturbation_control_value="vehicle",
        ),
    )


def _datamodule(reference_adata: ad.AnnData) -> SimpleNamespace:
    return SimpleNamespace(test_dataset=SimpleNamespace(reference_adata=reference_adata))


def test_default_inference_fallback_keeps_all_cells_when_enabled() -> None:
    inference = _load_inference_adata(_cfg(use_all_cells=True), _datamodule(_adata()))

    assert inference.obs_names.tolist() == ["treated-cell", "control-cell"]


def test_default_inference_fallback_filters_controls_by_default() -> None:
    inference = _load_inference_adata(_cfg(use_all_cells=False), _datamodule(_adata()))

    assert inference.obs_names.tolist() == ["control-cell"]
