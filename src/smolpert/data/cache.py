"""Caching utilities for AnnData metadata."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pandas.api.types import CategoricalDtype

import anndata as ad


@dataclass(frozen=True)
class AnnDataFileFingerprint:
    """Stable identity fields for a single `.h5ad` file."""

    path: str
    size_bytes: int
    mtime_ns: int
    n_obs: int
    n_vars: int
    var_names_hash: str


@dataclass
class AnnDataMetadata:
    """Metadata container for AnnData obs/var values used by data loading.

    Stores pre-extracted categorical data from `AnnData.obs` in numpy format
    for fast access without repeated pandas operations.

    Attributes
    ----------
    categorical_codes : dict[str, np.ndarray]
        Mapping from column name to categorical codes array.
        Values are `(n_cells,)` int32 arrays.
    categorical_categories : dict[str, np.ndarray]
        Mapping from column name to category labels.
        Values are category string arrays.

    See Also
    --------
    build_perturbation_structure : Build precomputed perturbation structure.
    """

    categorical_codes: dict[str, np.ndarray] = field(default_factory=dict)
    categorical_categories: dict[str, np.ndarray] = field(default_factory=dict)
    non_categorical_values: dict[str, np.ndarray] = field(default_factory=dict)
    obs_names: np.ndarray | None = None
    var_names: np.ndarray | None = None
    n_obs: int | None = None
    n_vars: int | None = None
    fingerprint: AnnDataFileFingerprint | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class GlobalAnnDataMetadataCache:
    """Thread-safe global cache for AnnData metadata.

    Provides centralized caching of categorical metadata from AnnData objects
    to avoid repeated reads and pandas operations. The cache is keyed by
    datapath and stores metadata as numpy arrays.

    See Also
    --------
    build_perturbation_structure : Build precomputed perturbation structure.
    """

    _cache: dict[str, AnnDataMetadata] = {}
    _lock: threading.RLock = threading.RLock()

    @staticmethod
    def get_cache(datapath: str) -> AnnDataMetadata:
        """Retrieve cached metadata for a given datapath.

        Parameters
        ----------
        datapath : str
            Path to the AnnData file.

        Returns
        -------
        AnnDataMetadata
            Cached metadata for the file.

        Raises
        ------
        KeyError
            If no cached metadata exists for the datapath.
        """
        with GlobalAnnDataMetadataCache._lock:
            if datapath not in GlobalAnnDataMetadataCache._cache:
                raise KeyError(f"No cached metadata found for datapath: {datapath}")
            return GlobalAnnDataMetadataCache._cache[datapath]

    @staticmethod
    def build_cache_from_anndata(adata: ad.AnnData, datapath: str) -> AnnDataMetadata:
        """Extract and cache categorical metadata from an AnnData object.

        Iterates over all categorical columns in `adata.obs` and stores
        the codes and categories as numpy arrays. The metadata is stored
        in the global cache and returned.

        Parameters
        ----------
        adata : ad.AnnData
            AnnData object to extract metadata from.
        datapath : str
            Path string to store the metadata under.

        Returns
        -------
        AnnDataMetadata
            The extracted metadata object.
        """
        metadata = AnnDataMetadata(
            categorical_codes={},
            categorical_categories={},
        )

        for col in adata.obs.columns:
            if isinstance(adata.obs[col].dtype, CategoricalDtype):
                codes = (
                    adata.obs[col].cat.codes.to_numpy(copy=False)
                    .astype(np.int32, copy=False)
                )
                categories = np.array(adata.obs[col].cat.categories)
                metadata.categorical_codes[col] = codes
                metadata.categorical_categories[col] = categories

        with GlobalAnnDataMetadataCache._lock:
            GlobalAnnDataMetadataCache._cache[datapath] = metadata

        return metadata


def get_covariate_structure(
    metadata: AnnDataMetadata,
    covariate_keys: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute merged covariate codes for grouping operations.

    Creates a unified representation of multiple covariates by:
    1. Stacking covariate codes into a 2D array
    2. Finding unique combinations
    3. Returning inverse indices for per-cell lookup

    Parameters
    ----------
    metadata : AnnDataMetadata
        AnnDataMetadata containing covariate columns.
    covariate_keys : list[str]
        List of covariate column names. Empty list returns a dummy covariate.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Tuple of:
        - covariate_codes_merged: `(n_cells,)` int32 array mapping each
          cell to a merged covariate index
        - unique_covariates: `(n_unique_covs, n_keys)` array of unique
          covariate combinations
    """
    if not covariate_keys:
        n_cells = len(next(iter(metadata.categorical_codes.values())))
        return np.zeros(n_cells, dtype=np.int32), np.array([[0]], dtype=np.int32)

    cov_arrays = [metadata.categorical_codes[k] for k in covariate_keys]
    cov_stack = np.stack(cov_arrays, axis=1)
    unique_covs, inverse = np.unique(cov_stack, axis=0, return_inverse=True)

    return inverse.astype(np.int32), unique_covs.astype(np.int32)
