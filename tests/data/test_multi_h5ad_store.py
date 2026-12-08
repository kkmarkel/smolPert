from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from smolpert.data.h5ad_metadata import H5adMetadataReader
from smolpert.data.multi_h5ad_store import MultiH5adMatrixStore
from smolpert.data.source_manifest import build_source_manifest


def _write_fixture(path: Path, start: int) -> ad.AnnData:
    x = sparse.csr_matrix(np.arange(start, start + 6, dtype=np.float32).reshape(3, 2))
    obs = pd.DataFrame(
        {"perturbation": pd.Categorical(["drug", "control", "drug"])},
        index=[f"cell_{i}" for i in range(3)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=["g0", "g1"]))
    adata.write_h5ad(path)
    return adata


def test_multi_h5ad_matrix_store_restores_global_request_order(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"
    adata_a = _write_fixture(first, 0)
    adata_b = _write_fixture(second, 100)
    metadata = [
        H5adMetadataReader(first).read(categorical_obs_keys=["perturbation"]),
        H5adMetadataReader(second).read(categorical_obs_keys=["perturbation"]),
    ]
    manifest = build_source_manifest([first, second], metadata)
    store = MultiH5adMatrixStore(manifest)

    rows = np.array([4, 0, 5, 2], dtype=np.int64)
    fetched = store.fetch_rows(rows)

    expected = np.vstack(
        [
            adata_b.X[1, :].toarray(),
            adata_a.X[0, :].toarray(),
            adata_b.X[2, :].toarray(),
            adata_a.X[2, :].toarray(),
        ]
    )
    np.testing.assert_array_equal(fetched.toarray(), expected)
    store.close()


@pytest.mark.parametrize(
    "row_indices",
    [np.array([0.5, 1.5], dtype=np.float64), np.array([True, False], dtype=np.bool_)],
)
def test_multi_h5ad_matrix_store_rejects_non_integer_row_indices(
    tmp_path: Path, row_indices: np.ndarray
) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"
    _write_fixture(first, 0)
    _write_fixture(second, 100)
    metadata = [
        H5adMetadataReader(first).read(categorical_obs_keys=["perturbation"]),
        H5adMetadataReader(second).read(categorical_obs_keys=["perturbation"]),
    ]
    manifest = build_source_manifest([first, second], metadata)
    store = MultiH5adMatrixStore(manifest)

    with pytest.raises(TypeError, match="row_ids must contain integer indices"):
        store.fetch_rows(row_indices)

    store.close()
