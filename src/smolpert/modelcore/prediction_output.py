from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd


def build_prediction_adata(
    predicted_expression: np.ndarray,
    obs: pd.DataFrame,
    *,
    gene_names: Sequence[str] | None,
    expected_var_names: Sequence[str] | None,
) -> ad.AnnData:
    """Create gene-space prediction AnnData with validated var names."""
    matrix = np.asarray(predicted_expression, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)

    if gene_names is None:
        gene_names = [str(i) for i in range(matrix.shape[1])]
    if len(gene_names) != matrix.shape[1]:
        raise ValueError(
            f"Prediction width {matrix.shape[1]} does not match gene_names width {len(gene_names)}"
        )
    if expected_var_names is not None:
        expected = list(expected_var_names)
        actual = list(gene_names)
        if len(expected) != matrix.shape[1]:
            raise ValueError(
                f"Prediction width {matrix.shape[1]} does not match expected var_names width {len(expected)}"
            )
        if actual != expected:
            raise ValueError(f"Prediction var_names {actual!r} do not match expected var_names {expected!r}")

    adata = ad.AnnData(X=matrix, obs=obs.copy(), var=pd.DataFrame(index=list(gene_names)))
    return adata


def validate_combined_filename(combined_filename: str) -> None:
    """Require an extensionless filename that cannot escape the output directory."""
    path = Path(combined_filename)
    if (
        not combined_filename
        or combined_filename != path.name
        or combined_filename.endswith(".")
        or path.suffix
    ):
        raise ValueError(
            f"Prediction output name {combined_filename!r} must be a nonempty extensionless basename"
        )


class PredictionOutputWriter:
    """Write prediction batches without retaining every AnnData object in RAM."""

    _FORMATS = {"h5ad", "zarr"}

    def __init__(
        self,
        output_path: str | Path,
        *,
        chunked_output: bool,
        output_format: str,
        combined_filename: str,
        config_flags: Mapping[str, Any],
    ) -> None:
        if output_format not in self._FORMATS:
            raise ValueError(f"Unsupported prediction output format {output_format!r}")
        validate_combined_filename(combined_filename)

        self.output_path = Path(output_path)
        self.chunks_dir = self.output_path / ".prediction-chunks"
        self.manifest_path = self.output_path / "prediction_manifest.json"
        self.temporary_manifest_path = self.output_path / ".prediction_manifest.json.tmp"
        self.combined_path = self.output_path / f"{combined_filename}.{output_format}"
        self.temporary_combined_path = self.output_path / f".{combined_filename}.tmp.h5ad"
        self.temporary_zarr_path = self.output_path / f".{combined_filename}.tmp.zarr"
        self.chunked_output = chunked_output
        self.output_format = output_format
        self.combined_filename = combined_filename
        self.config_flags = dict(config_flags)
        self.chunk_paths: list[Path] = []
        self.row_count = 0
        self._preflight_targets()
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    def _preflight_targets(self) -> None:
        if self.chunks_dir.exists() and any(self.chunks_dir.iterdir()):
            raise ValueError(f"Prediction chunks directory {self.chunks_dir} already contains files")
        for path in (
            self.combined_path,
            self.manifest_path,
            self.temporary_combined_path,
            self.temporary_zarr_path,
            self.temporary_manifest_path,
        ):
            if path.exists():
                raise ValueError(f"Prediction output target {path} already exists")

    @staticmethod
    def _write(adata: ad.AnnData, path: Path, output_format: str) -> None:
        if output_format == "h5ad":
            adata.write_h5ad(path)
        else:
            adata.write_zarr(path, chunks=(min(adata.n_obs, 1024), adata.n_vars))

    def write_chunk(self, adata: ad.AnnData, batch_idx: int) -> Path:
        self.row_count += adata.n_obs
        # Temporary H5AD chunks keep the staging area compact even for Zarr output.
        chunk_suffix = f".{self.output_format}" if self.chunked_output else ".h5ad"
        chunk_path = self.chunks_dir / f"prediction_chunk_{batch_idx}{chunk_suffix}"
        if chunk_path.exists():
            raise ValueError(f"Prediction chunk target {chunk_path} already exists")
        self._write(adata, chunk_path, self.output_format if self.chunked_output else "h5ad")
        self.chunk_paths.append(chunk_path)
        return chunk_path

    def finalize(self) -> Path:
        combined_output = {"status": "not_requested", "path": None}
        combined_published = False
        try:
            if not self.chunked_output and self.chunk_paths:
                ad.experimental.concat_on_disk(self.chunk_paths, self.temporary_combined_path, join="outer")
                if self.output_format == "zarr":
                    combined_adata = ad.read_h5ad(self.temporary_combined_path)
                    combined_adata.write_zarr(self.temporary_zarr_path)
                    self.temporary_combined_path.unlink()
                    self.temporary_zarr_path.replace(self.combined_path)
                else:
                    self.temporary_combined_path.replace(self.combined_path)
                combined_published = True
                combined_output = {"status": "written", "path": str(self.combined_path)}
            elif not self.chunked_output:
                combined_output = {"status": "empty", "path": None}

            manifest = {
                "chunk_count": len(self.chunk_paths),
                "chunks": [str(path) for path in self.chunk_paths] if self.chunked_output else [],
                "row_count": self.row_count,
                "combined_output": combined_output,
                "config_flags": self.config_flags,
            }
            self.temporary_manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            self.temporary_manifest_path.replace(self.manifest_path)
        except Exception:
            if combined_published and self.combined_path.exists():
                _remove_path(self.combined_path)
            if self.temporary_combined_path.exists():
                _remove_path(self.temporary_combined_path)
            if self.temporary_zarr_path.exists():
                _remove_path(self.temporary_zarr_path)
            if self.temporary_manifest_path.exists():
                self.temporary_manifest_path.unlink()
            raise

        if not self.chunked_output:
            shutil.rmtree(self.chunks_dir)
        return self.manifest_path


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
