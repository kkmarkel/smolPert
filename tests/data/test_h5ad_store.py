from __future__ import annotations

from pathlib import Path

import os

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from smolpert.data.loading_profiler import LoadingProfiler
from smolpert.data.h5ad_store import H5adMatrixStore


def _write_sparse_fixture(path: Path) -> ad.AnnData:
    matrix = sparse.csr_matrix(
        np.array(
            [
                [0, 1, 0, 2],
                [3, 0, 0, 0],
                [0, 4, 5, 0],
                [6, 0, 0, 7],
                [0, 0, 8, 0],
            ],
            dtype=np.float32,
        )
    )
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(
                ["drug", "control", "drug", "control", "drug"]
            )
        },
        index=[f"cell_{i}" for i in range(matrix.shape[0])],
    )
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(matrix.shape[1])])
    adata = ad.AnnData(X=matrix, obs=obs, var=var)
    adata.write_h5ad(path)
    return adata


def test_h5ad_matrix_store_fetches_sparse_rows_in_requested_order(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_sparse_fixture(path)
    store = H5adMatrixStore(path)

    rows = np.array([3, 0, 4], dtype=np.int64)
    fetched = store.fetch_rows(rows)

    assert sparse.isspmatrix_csr(fetched)
    np.testing.assert_array_equal(fetched.toarray(), adata.X[rows, :].toarray())
    store.close()


def test_h5ad_matrix_store_fetches_dense_float32_rows(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_sparse_fixture(path)
    store = H5adMatrixStore(path)

    dense = store.fetch_rows_dense([2, 1])

    assert dense.dtype == np.float32
    np.testing.assert_array_equal(
        dense, adata.X[[2, 1], :].toarray().astype(np.float32)
    )
    store.close()


def test_h5ad_matrix_store_reopens_when_process_id_changes(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_sparse_fixture(path)
    store = H5adMatrixStore(path)
    first = store._handle_for_process()
    store._pid = os.getpid() + 1000
    second = store._handle_for_process()

    assert first is not second
    store.close()


def test_h5ad_matrix_store_rejects_negative_row_indices(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_sparse_fixture(path)
    store = H5adMatrixStore(path)

    with pytest.raises(IndexError, match="row index"):
        store.fetch_rows([-1])

    store.close()


def test_h5ad_matrix_store_rejects_out_of_range_row_indices(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_sparse_fixture(path)
    store = H5adMatrixStore(path)

    with pytest.raises(IndexError, match="row index"):
        store.fetch_rows([adata.n_obs])

    store.close()


def test_loading_profiler_records_limited_batch_events() -> None:
    profiler = LoadingProfiler(enabled=True, max_batches=1)

    profiler.record_batch(
        split="train",
        batch_index=0,
        n_rows=4,
        n_genes=3,
        fetch_seconds=0.25,
        densify_seconds=0.5,
        controls=True,
    )
    profiler.record_batch(
        split="train",
        batch_index=1,
        n_rows=4,
        n_genes=3,
        fetch_seconds=0.25,
        densify_seconds=0.5,
        controls=True,
    )

    assert len(profiler.events) == 1
    event = profiler.events[0]
    assert event["split"] == "train"
    assert event["dense_mb_estimate"] == 4 * 3 * 4 * 2 / 1_000_000


def test_h5ad_matrix_store_records_profiler_event_for_fetch(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_sparse_fixture(path)
    profiler = LoadingProfiler(enabled=True, max_batches=1)
    store = H5adMatrixStore(path, profiler=profiler, split_name="train")

    store.fetch_rows([3, 0, 4])

    assert len(profiler.events) == 1
    event = profiler.events[0]
    assert event["event_type"] == "fetch"
    assert event["split"] == "train"
    assert event["batch_index"] == 0
    assert event["n_rows"] == 3
    assert event["n_genes"] == 4
    assert "densify_seconds" not in event
    assert "controls" not in event
    assert "dense_mb_estimate" not in event
    store.close()
