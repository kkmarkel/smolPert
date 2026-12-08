from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np

from smolpert.data.cache import AnnDataFileFingerprint, AnnDataMetadata


def _decode_array(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "O"}:
        return np.array(
            [
                item.decode("utf-8")
                if isinstance(item, bytes)
                else "" if item is None else str(item)
                for item in arr
            ],
            dtype=object,
        )
    return arr


def _read_index(group: h5py.Group, label: str) -> np.ndarray:
    index_key = group.attrs.get("_index", "_index")
    if isinstance(index_key, bytes):
        index_key = index_key.decode("utf-8")
    if index_key not in group:
        raise KeyError(f"{label} index dataset '{index_key}' not found")
    index_node = group[index_key]
    if isinstance(index_node, h5py.Group) and "values" in index_node:
        values = _decode_array(index_node["values"][()])
        mask_node = index_node.get("mask")
        if mask_node is not None:
            mask = np.asarray(mask_node[()], dtype=bool)
            values = values.copy()
            values[mask] = ""
        return values
    return _decode_array(index_node[()])


def _hash_strings(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _normalize_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str) and value in {"nan", "None"}:
        return ""
    if isinstance(value, np.floating) and np.isnan(value):
        return ""
    return str(value)


class H5adMetadataReader:
    """Read AnnData metadata from `.h5ad` without reading expression matrix `X`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read(
        self,
        categorical_obs_keys: list[str],
        value_obs_keys: list[str] | None = None,
        numeric_obs_keys: list[str] | None = None,
    ) -> AnnDataMetadata:
        value_obs_keys = value_obs_keys or []
        with h5py.File(self.path, "r") as handle:
            if "obs" not in handle or "var" not in handle:
                raise KeyError("Expected AnnData groups 'obs' and 'var' in .h5ad file")
            obs_group = handle["obs"]
            var_group = handle["var"]
            obs_names = _read_index(obs_group, "obs")
            var_names = _read_index(var_group, "var")

            categorical_codes: dict[str, np.ndarray] = {}
            categorical_categories: dict[str, np.ndarray] = {}
            for key in categorical_obs_keys:
                if key not in obs_group:
                    raise KeyError(f"Required obs column '{key}' not found in .h5ad")
                column = obs_group[key]
                if (
                    not isinstance(column, h5py.Group)
                    or "codes" not in column
                    or "categories" not in column
                ):
                    raise TypeError(
                        f"Required obs column '{key}' is not stored as categorical "
                        "codes/categories"
                    )
                categorical_codes[key] = np.asarray(column["codes"][()], dtype=np.int32)
                categorical_categories[key] = _decode_array(column["categories"][()])

            non_categorical_values: dict[str, np.ndarray] = {}
            for key in value_obs_keys:
                if key not in obs_group:
                    raise KeyError(f"Required obs column '{key}' not found in .h5ad")
                column = obs_group[key]
                if key in (numeric_obs_keys or []):
                    # Explicit numeric values must not lose precision through str().
                    from anndata.io import read_elem

                    values = np.asarray(read_elem(column))
                elif (
                    isinstance(column, h5py.Group)
                    and "codes" in column
                    and "categories" in column
                ):
                    codes = np.asarray(column["codes"][()], dtype=np.int64)
                    categories = _decode_array(column["categories"][()])
                    values = np.array(
                        ["" if code < 0 else str(categories[code]) for code in codes],
                        dtype=object,
                    )
                elif isinstance(column, h5py.Dataset):
                    raw_values = _decode_array(column[()])
                    values = np.array(
                        [_normalize_value(value) for value in raw_values],
                        dtype=object,
                    )
                else:
                    raise TypeError(f"Required obs column '{key}' has unsupported HDF5 layout")
                non_categorical_values[key] = values

        stat = self.path.stat()
        fingerprint = AnnDataFileFingerprint(
            path=str(self.path),
            size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            n_obs=int(len(obs_names)),
            n_vars=int(len(var_names)),
            var_names_hash=_hash_strings(var_names),
        )
        return AnnDataMetadata(
            categorical_codes=categorical_codes,
            categorical_categories=categorical_categories,
            non_categorical_values=non_categorical_values,
            obs_names=obs_names,
            var_names=var_names,
            n_obs=int(len(obs_names)),
            n_vars=int(len(var_names)),
            fingerprint=fingerprint,
        )
