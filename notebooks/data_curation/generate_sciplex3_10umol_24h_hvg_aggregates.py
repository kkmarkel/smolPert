from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import scanpy as sc
from scipy.sparse import issparse

from smolpert.data import create_metacells, create_pseudobulks


DATA_DIR = Path(os.environ.get("SMOLPERT_DATA_DIR", "smolpert_data"))
DEFAULT_INPUT = DATA_DIR / "sciplex3_10umol_24h_hvg/sciplex3_10umol_24h_hvg.h5ad"
DEFAULT_OUTPUT_DIR = DATA_DIR / "sciplex3_10umol_24h_hvg_aggregates"
GROUPBY = ("cell_type", "perturbation", "dose")
REQUIRED_OBS = ("batch", *GROUPBY, "time")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate sci-Plex3 10 uM 24h HVG pseudobulk and metacell AnnData files."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cells-per-metacell", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _as_array(matrix):
    return matrix.toarray() if issparse(matrix) else np.asarray(matrix)


def _validate_output(adata, kind: str) -> None:
    assert "counts" in adata.layers, f"{kind} output is missing layers['counts']"
    assert set(("batch", *GROUPBY)) <= set(adata.obs.columns), (
        f"{kind} output is missing stratum columns"
    )
    np.testing.assert_allclose(
        _as_array(adata.X), np.log1p(_as_array(adata.layers["counts"])), rtol=1e-6
    )

    if kind == "pseudobulk":
        assert {"psbulk_n_cells", "psbulk_counts"} <= set(adata.obs.columns)
        assert "psbulk_props" in adata.layers
    else:
        assert {"metacell_n_cells", "metacell_counts"} <= set(adata.obs.columns)


def main() -> None:
    args = _parse_args()
    if args.cells_per_metacell < 1:
        raise ValueError("--cells-per-metacell must be a positive integer")

    print(f"Reading {args.input}")
    adata = sc.read_h5ad(args.input)
    print(f"Input shape: {adata.shape}")

    missing = [column for column in REQUIRED_OBS if column not in adata.obs.columns]
    if missing:
        raise ValueError(f"Missing required obs columns: {missing}")
    if "counts" not in adata.layers:
        raise ValueError("Input is missing layers['counts']")

    keep = adata.obs["dose"].isin((0, 10)) & adata.obs["time"].eq(24)
    adata = adata[keep].copy()
    if adata.n_obs == 0:
        raise ValueError("No observations remain after filtering to dose {0, 10} and time 24")
    print(f"Filtered input shape: {adata.shape}")

    print("Generating pseudobulks")
    pseudobulks = create_pseudobulks(
        adata,
        sample_key="batch",
        groupby=GROUPBY,
        min_cells=1,
        random_state=args.random_state,
    )
    print(f"Pseudobulk shape: {pseudobulks.shape}")

    print("Generating metacells")
    metacells = create_metacells(
        adata,
        sample_key="batch",
        groupby=GROUPBY,
        cells_per_metacell=args.cells_per_metacell,
        allow_small=True,
        random_state=args.random_state,
    )
    print(f"Metacell shape: {metacells.shape}")

    _validate_output(pseudobulks, "pseudobulk")
    _validate_output(metacells, "metacell")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pseudobulk_path = args.output_dir / "sciplex3_10umol_24h_hvg_pseudobulks.h5ad"
    metacell_path = args.output_dir / "sciplex3_10umol_24h_hvg_metacells.h5ad"
    pseudobulks.write_h5ad(pseudobulk_path)
    metacells.write_h5ad(metacell_path)
    print(f"Wrote {pseudobulk_path}")
    print(f"Wrote {metacell_path}")

    pseudobulks = sc.read_h5ad(pseudobulk_path)
    metacells = sc.read_h5ad(metacell_path)
    _validate_output(pseudobulks, "pseudobulk")
    _validate_output(metacells, "metacell")
    print(f"Reloaded pseudobulk shape: {pseudobulks.shape}")
    print(f"Reloaded metacell shape: {metacells.shape}")
    print("All checks passed")


if __name__ == "__main__":
    main()
