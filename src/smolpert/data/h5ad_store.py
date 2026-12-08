from __future__ import annotations

import logging
import os
from time import perf_counter
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
from scipy import sparse

from smolpert.data.loading_profiler import LoadingProfiler

log = logging.getLogger(__name__)


class UnsupportedH5adXLayoutError(TypeError):
    """Raised when lazy mode cannot read the stored `X` layout."""


class H5adMatrixStore:
    """Worker-local direct HDF5 reader for AnnData sparse CSR `X`."""

    def __init__(
        self,
        path: str | Path,
        profiler: LoadingProfiler | None = None,
        split_name: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.profiler = profiler
        self.split_name = split_name or "unknown"
        self._handle: h5py.File | None = None
        self._pid: int | None = None
        self._batch_index = 0

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._pid = None

    def _handle_for_process(self) -> h5py.File:
        pid = os.getpid()
        if self._handle is None or self._pid != pid:
            self.close()
            self._handle = h5py.File(self.path, "r")
            self._pid = pid
            log.debug("Opened h5ad matrix store path=%s pid=%s", self.path, pid)
        return self._handle

    def _x_group(self) -> h5py.Group:
        return self._matrix_group("X")

    def _matrix_group(self, path: str) -> h5py.Group:
        handle = self._handle_for_process()
        if path not in handle:
            raise KeyError(f"AnnData file does not contain {path!r}")
        x = handle[path]
        if not isinstance(x, h5py.Group):
            raise UnsupportedH5adXLayoutError(
                f"Lazy reader supports sparse CSR matrices only, not {path!r}"
            )
        encoding = x.attrs.get("encoding-type", b"")
        if isinstance(encoding, bytes):
            encoding = encoding.decode("utf-8")
        if encoding not in {"csr_matrix", "csr_array"}:
            raise UnsupportedH5adXLayoutError(
                f"Lazy reader supports CSR matrices only, got {encoding!r} at {path!r}"
            )
        for key in ("data", "indices", "indptr"):
            if key not in x:
                raise UnsupportedH5adXLayoutError(
                    f"Sparse X is missing required dataset {key!r}"
                )
        return x

    def matrix_shape(self, path: str) -> tuple[int, int]:
        matrix = self._matrix_group(path)
        shape = matrix.attrs.get("shape")
        if shape is None:
            raise UnsupportedH5adXLayoutError(
                f"Sparse matrix at {path!r} is missing shape attribute"
            )
        return int(shape[0]), int(shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix_shape("X")

    def fetch_rows(self, row_indices: Sequence[int] | np.ndarray) -> sparse.csr_matrix:
        return self._fetch_rows(row_indices, "X")

    def fetch_layer_rows(
        self, layer: str, row_indices: Sequence[int] | np.ndarray
    ) -> sparse.csr_matrix:
        """Fetch rows from a sparse AnnData layer without materializing it."""
        return self._fetch_rows(row_indices, f"layers/{layer}")

    def _fetch_rows(
        self, row_indices: Sequence[int] | np.ndarray, matrix_path: str
    ) -> sparse.csr_matrix:
        requested = np.asarray(row_indices, dtype=np.int64)
        if requested.ndim != 1:
            raise ValueError("row_indices must be one-dimensional")
        n_rows, n_vars = self.matrix_shape(matrix_path)
        if len(requested) == 0:
            return sparse.csr_matrix((0, n_vars), dtype=np.float32)

        if np.any(requested < 0) or np.any(requested >= n_rows):
            raise IndexError(f"row index out of range for matrix with {n_rows} rows")

        order = np.argsort(requested, kind="stable")
        sorted_rows = requested[order]
        started_at = perf_counter()
        sorted_matrix = self._fetch_sorted_rows(sorted_rows, matrix_path)
        fetch_seconds = perf_counter() - started_at
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        fetched = sorted_matrix[inverse, :]

        if self.profiler is not None and self.profiler.enabled:
            self.profiler.record_fetch(
                split=self.split_name,
                batch_index=self._batch_index,
                n_rows=len(requested),
                n_genes=fetched.shape[1],
                fetch_seconds=fetch_seconds,
            )
            self._batch_index += 1

        return fetched

    def fetch_rows_dense(
        self, row_indices: Sequence[int] | np.ndarray, dtype=np.float32
    ) -> np.ndarray:
        return self.fetch_rows(row_indices).toarray().astype(dtype, copy=False)

    def _fetch_sorted_rows(
        self, sorted_rows: np.ndarray, matrix_path: str
    ) -> sparse.csr_matrix:
        x = self._matrix_group(matrix_path)
        data_ds = x["data"]
        indices_ds = x["indices"]
        indptr_ds = x["indptr"]
        n_vars = self.matrix_shape(matrix_path)[1]
        data_parts = []
        index_parts = []
        indptr = [0]
        for row in sorted_rows:
            row_int = int(row)
            start = int(indptr_ds[row_int])
            stop = int(indptr_ds[row_int + 1])
            data = np.asarray(data_ds[start:stop])
            indices = np.asarray(indices_ds[start:stop], dtype=np.int32)
            data_parts.append(data)
            index_parts.append(indices)
            indptr.append(indptr[-1] + len(data))
        if data_parts:
            data_out = np.concatenate(data_parts).astype(data_ds.dtype, copy=False)
            indices_out = np.concatenate(index_parts).astype(np.int32, copy=False)
        else:
            data_out = np.array([], dtype=np.float32)
            indices_out = np.array([], dtype=np.int32)
        return sparse.csr_matrix(
            (data_out, indices_out, np.asarray(indptr, dtype=np.int64)),
            shape=(len(sorted_rows), n_vars),
        )
