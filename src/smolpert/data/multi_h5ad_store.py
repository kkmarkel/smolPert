from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from smolpert.data.h5ad_store import H5adMatrixStore
from smolpert.data.loading_profiler import LoadingProfiler
from smolpert.data.source_manifest import SourceManifest, global_to_local_rows


class MultiH5adMatrixStore:
    def __init__(
        self,
        manifest: SourceManifest,
        profiler: LoadingProfiler | None = None,
        split_name: str | None = None,
    ) -> None:
        self.manifest = manifest
        self.stores = {
            source.source_id: H5adMatrixStore(
                source.path,
                profiler=profiler,
                split_name=split_name,
            )
            for source in manifest.sources
        }

    @property
    def shape(self) -> tuple[int, int]:
        return self.manifest.n_obs, self.manifest.n_vars

    def close(self) -> None:
        for store in self.stores.values():
            store.close()

    def fetch_rows(self, row_indices: Sequence[int] | np.ndarray) -> sparse.csr_matrix:
        return self._fetch_rows(row_indices, layer=None)

    def fetch_layer_rows(
        self, layer: str, row_indices: Sequence[int] | np.ndarray
    ) -> sparse.csr_matrix:
        return self._fetch_rows(row_indices, layer=layer)

    def _fetch_rows(
        self, row_indices: Sequence[int] | np.ndarray, layer: str | None
    ) -> sparse.csr_matrix:
        requested = np.asarray(row_indices)
        if requested.ndim != 1:
            raise ValueError("row_indices must be one-dimensional")
        if len(requested) == 0:
            return sparse.csr_matrix((0, self.manifest.n_vars), dtype=np.float32)
        if requested.dtype.kind not in {"i", "u"}:
            raise TypeError("row_ids must contain integer indices")

        requested = requested.astype(np.int64, copy=False)

        source_ids, local_rows = global_to_local_rows(requested, self.manifest)
        output_parts: list[sparse.csr_matrix | None] = [None] * len(requested)
        for source_id in np.unique(source_ids):
            positions = np.where(source_ids == source_id)[0]
            store = self.stores[int(source_id)]
            fetched = (
                store.fetch_rows(local_rows[positions])
                if layer is None
                else store.fetch_layer_rows(layer, local_rows[positions])
            )
            for part_idx, position in enumerate(positions):
                output_parts[int(position)] = fetched[part_idx, :]
        return sparse.vstack(output_parts, format="csr")

    def fetch_rows_dense(
        self, row_indices: Sequence[int] | np.ndarray, dtype=np.float32
    ) -> np.ndarray:
        return self.fetch_rows(row_indices).toarray().astype(dtype, copy=False)
