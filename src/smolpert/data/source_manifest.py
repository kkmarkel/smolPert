from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from smolpert.data.cache import AnnDataFileFingerprint, AnnDataMetadata


@dataclass(frozen=True)
class H5adSource:
    source_id: int
    path: str
    fingerprint: AnnDataFileFingerprint
    n_obs: int
    n_vars: int
    var_names: list[str]
    row_offset: int
    provenance: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fingerprint"] = asdict(self.fingerprint)
        return data


@dataclass(frozen=True)
class SourceManifest:
    sources: list[H5adSource]
    n_obs: int
    n_vars: int
    var_names: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sources": [source.to_dict() for source in self.sources],
            "n_obs": self.n_obs,
            "n_vars": self.n_vars,
            "var_names": self.var_names,
        }


def normalize_datapaths(datapath: str | Path | Sequence[str | Path]) -> list[Path]:
    def _normalize_path(path: str | Path) -> Path:
        return Path(path).resolve()

    if isinstance(datapath, (str, Path)):
        return [_normalize_path(datapath)]
    return [_normalize_path(path) for path in datapath]


def _require_metadata_field(
    metadata: AnnDataMetadata, field_name: str, source_id: int
) -> object:
    value = getattr(metadata, field_name)
    if value is None:
        raise ValueError(
            f"source metadata for source_id={source_id} is missing required field "
            f"'{field_name}'"
        )
    return value


def _validate_n_vars(var_names: list[str], n_vars: int, source_id: int) -> None:
    if n_vars != len(var_names):
        raise ValueError(
            f"source metadata for source_id={source_id} has n_vars={n_vars}, "
            f"but var_names has length {len(var_names)}"
        )


def build_source_manifest(
    paths: Sequence[str | Path], metadata_by_source: Sequence[AnnDataMetadata]
) -> SourceManifest:
    if len(paths) != len(metadata_by_source):
        raise ValueError("paths and metadata_by_source must have the same length")
    if not paths:
        raise ValueError("at least one .h5ad path is required")

    first_var_names = [
        str(name)
        for name in _require_metadata_field(metadata_by_source[0], "var_names", 0)
    ]
    sources: list[H5adSource] = []
    row_offset = 0
    for source_id, (path, metadata) in enumerate(zip(paths, metadata_by_source)):
        var_names = [str(name) for name in _require_metadata_field(metadata, "var_names", source_id)]
        n_obs = int(_require_metadata_field(metadata, "n_obs", source_id))
        n_vars = int(_require_metadata_field(metadata, "n_vars", source_id))
        fingerprint = _require_metadata_field(metadata, "fingerprint", source_id)
        _validate_n_vars(var_names, n_vars, source_id)
        if var_names != first_var_names:
            raise ValueError(
                "All .h5ad sources must have identical var_names in identical order"
            )

        normalized_path = normalize_datapaths(path)[0]
        sources.append(
            H5adSource(
                source_id=source_id,
                path=str(normalized_path),
                fingerprint=fingerprint,
                n_obs=n_obs,
                n_vars=n_vars,
                var_names=var_names,
                row_offset=row_offset,
                provenance={"kind": "local_h5ad", "path": str(normalized_path)},
            )
        )
        row_offset += n_obs

    return SourceManifest(
        sources=sources,
        n_obs=row_offset,
        n_vars=int(_require_metadata_field(metadata_by_source[0], "n_vars", 0)),
        var_names=first_var_names,
    )


def global_to_local_rows(
    row_ids: np.ndarray, manifest: SourceManifest
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.asarray(row_ids)
    if rows.ndim != 1:
        raise ValueError("row_ids must be one-dimensional")
    if rows.dtype.kind not in {"i", "u"}:
        raise TypeError("row_ids must contain integer indices")
    if np.any(rows < 0) or np.any(rows >= manifest.n_obs):
        raise IndexError(f"global row index out of range for {manifest.n_obs} rows")

    offsets = np.asarray([source.row_offset for source in manifest.sources], dtype=np.int64)
    source_ids = np.searchsorted(offsets, rows, side="right") - 1
    local_rows = rows - offsets[source_ids]
    return source_ids.astype(np.int64), local_rows.astype(np.int64)
