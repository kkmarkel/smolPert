from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scripts.run_baselines import _split_arrays


def test_split_arrays_loads_npz_and_requires_train_val_test(tmp_path):
    path = tmp_path / "split.npz"
    np.savez(path, train=np.array([0]), val=np.array([1]), test=np.array([2]))
    result = _split_arrays(path)
    assert set(result) == {"train", "val", "test"}
    assert result["test"].tolist() == [2]


def test_split_arrays_rejects_incomplete_cache(tmp_path):
    path = tmp_path / "split.npz"
    np.savez(path, train=np.array([0]), test=np.array([1]))
    with pytest.raises(ValueError, match="missing arrays"):
        _split_arrays(path)
