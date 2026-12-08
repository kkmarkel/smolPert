#!/usr/bin/env python3
"""Prepare an exact smolPert split for the unmodified original STATE loader.

STATE accepts train/val/test assignments only through cell-type groups in a
TOML file, whereas smolPert stores exact row indices in a split-cache ``.npz``.
This script materializes the same cells in an h5ad and creates a private
split-aware cell-type column plus a STATE TOML.  It intentionally does not
import or modify the STATE codebase.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tomllib

import anndata as ad
import numpy as np
import pandas as pd


SPLITS = ("train", "val", "test")
PROJECT_SRC = Path(__file__).parents[1] / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, required=True, help="Source smolPert .h5ad")
    split_source = parser.add_mutually_exclusive_group(required=True)
    split_source.add_argument("--split-npz", type=Path, help="Existing smolPert split-cache .npz")
    split_source.add_argument(
        "--splitter-config",
        type=Path,
        help="smolPert splitter YAML; computes the split using the same PerturbationDataSplitter",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output STATE dataset directory")
    parser.add_argument("--name", default="smolpert", help="Dataset name in generated STATE TOML")
    parser.add_argument("--pert-col", default="perturbation", help="Perturbation column in adata.obs")
    parser.add_argument("--cell-type-col", default="cell_type", help="Original cell-type column in adata.obs")
    parser.add_argument("--batch-col", default="batch", help="Batch column in adata.obs")
    parser.add_argument("--control-pert", default="control", help="Control value in --pert-col")
    parser.add_argument(
        "--state-cell-type-col",
        default="state_split_cell_type",
        help="Private obs column through which STATE receives the split",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory")
    return parser.parse_args()


def _validate_split(split: dict[str, np.ndarray], n_obs: int) -> None:
    if set(split) != set(SPLITS):
        raise ValueError(f"Split NPZ must contain exactly {SPLITS}; found {sorted(split)}")
    pieces = []
    for name in SPLITS:
        indices = np.asarray(split[name])
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"Split {name!r} must be a 1-D integer array")
        if np.any(indices < 0) or np.any(indices >= n_obs):
            raise ValueError(f"Split {name!r} contains indices outside [0, {n_obs})")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Split {name!r} contains duplicate indices")
        pieces.append(indices)
    all_indices = np.concatenate(pieces)
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError("train/val/test arrays overlap")
    if len(all_indices) != n_obs:
        raise ValueError(f"Split covers {len(all_indices)} of {n_obs} cells; a complete split is required")


def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _load_split(
    adata: ad.AnnData,
    *,
    split_path: Path | None,
    splitter_config_path: Path | None,
    pert_col: str,
    control_pert: str,
) -> dict[str, np.ndarray]:
    if split_path is not None:
        with np.load(split_path) as archive:
            return {key: np.asarray(archive[key], dtype=np.int64) for key in archive.files}

    if splitter_config_path is None:
        raise ValueError("Provide exactly one of split_path or splitter_config_path")
    if not splitter_config_path.is_file():
        raise FileNotFoundError(splitter_config_path)

    from omegaconf import OmegaConf
    from smolpert.data.cache import GlobalAnnDataMetadataCache, get_covariate_structure
    from smolpert.data.datasplitter import PerturbationDataSplitter
    from smolpert.data.perturbation_structure import build_perturbation_structure

    splitter = OmegaConf.load(splitter_config_path)
    metadata = GlobalAnnDataMetadataCache.build_cache_from_anndata(adata, str(splitter_config_path))
    perturbation_structure = build_perturbation_structure(
        metadata,
        perturbation_key=pert_col,
        control_value=control_pert,
        combination_delimiter="|",
    )
    covariate_keys = list(splitter.get("covariate_keys", []))
    covariate_codes, unique_covariates = get_covariate_structure(metadata, covariate_keys)
    return PerturbationDataSplitter.split_dataset(
        splitter_config=splitter,
        perturbation_structure=perturbation_structure,
        covariate_codes_merged=covariate_codes,
        unique_covariates=unique_covariates,
        covariate_keys=covariate_keys,
        perturbation_combination_delimiter="|",
        metadata=metadata,
    )


def export_state_split(
    adata_path: Path,
    split_path: Path | None,
    output_dir: Path,
    *,
    name: str = "smolpert",
    pert_col: str = "perturbation",
    cell_type_col: str = "cell_type",
    batch_col: str = "batch",
    control_pert: str = "control",
    state_cell_type_col: str = "state_split_cell_type",
    overwrite: bool = False,
    splitter_config_path: Path | None = None,
) -> pd.DataFrame:
    """Export a smolPert split and return its row-count audit dataframe."""
    adata = ad.read_h5ad(adata_path)
    missing = [key for key in (pert_col, cell_type_col, batch_col) if key not in adata.obs]
    if missing:
        raise KeyError(f"Missing required adata.obs columns: {missing}; available: {list(adata.obs.columns)}")
    split = _load_split(
        adata,
        split_path=split_path,
        splitter_config_path=splitter_config_path,
        pert_col=pert_col,
        control_pert=control_pert,
    )
    _validate_split(split, adata.n_obs)

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{output_dir} already exists (pass --overwrite to replace it)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    exported = adata.copy()
    original_cell_types = exported.obs[cell_type_col].astype(str).to_numpy()
    perturbations = exported.obs[pert_col].astype(str).to_numpy()
    labels = np.empty(adata.n_obs, dtype=object)
    for split_name in SPLITS:
        indices = split[split_name]
        candidate_labels = np.asarray(
            [f"{ct}__smolpert_{split_name}" for ct in original_cell_types[indices]], dtype=object
        )
        is_control = perturbations[indices] == control_pert
        valid = []
        for label in np.unique(candidate_labels):
            in_group = candidate_labels == label
            if is_control[in_group].any() and (~is_control[in_group]).any():
                valid.append(label)
        if not valid:
            raise ValueError(
                f"Split {split_name!r} has no group containing both control ({control_pert!r}) "
                "and perturbed cells; original STATE cannot map controls for this split."
            )
        labels_for_split = candidate_labels.copy()
        labels_for_split[~np.isin(labels_for_split, valid)] = valid[0]
        labels[indices] = labels_for_split

    exported.obs[state_cell_type_col] = pd.Categorical(labels)
    exported.obs[pert_col] = pd.Categorical(exported.obs[pert_col].astype(str))
    exported.obs[batch_col] = pd.Categorical(exported.obs[batch_col].astype(str))

    # cell-load (and therefore original STATE) needs an explicit var/gene_name
    # HDF5 dataset.  Some AnnData writers persist an empty ``var`` frame
    # without its index, so relying on var/_index is not portable.  Preserve
    # the source gene order exactly and leave the source AnnData untouched.
    exported.var["gene_name"] = exported.var_names.astype(str).to_numpy()

    h5ad_path = output_dir / "smolpert_split.h5ad"
    exported.write_h5ad(h5ad_path)

    lines = [
        "# Generated by smolPert/scripts/prepare_state_splits.py.",
        "[datasets]",
        f"{name} = {_toml_string(str(output_dir.resolve()))}",
        "",
        "[training]",
        f"{name} = \"train\"",
        "",
        "[zeroshot]",
    ]
    for split_name in ("val", "test"):
        for label in np.unique(labels[split[split_name]]):
            lines.append(f"{_toml_string(f'{name}.{label}')} = {_toml_string(split_name)}")
    lines.extend(["", "[fewshot]", ""])
    toml_path = output_dir / "state_smolpert.toml"
    toml_path.write_text("\n".join(lines))
    with toml_path.open("rb") as handle:
        tomllib.load(handle)

    summary = pd.DataFrame(
        {
            "split": list(SPLITS),
            "n_cells": [len(split[split_name]) for split_name in SPLITS],
            "n_state_groups": [len(np.unique(labels[split[split_name]])) for split_name in SPLITS],
        }
    )
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    return summary


def main() -> None:
    args = _args()
    summary = export_state_split(
        args.adata,
        args.split_npz,
        args.output_dir,
        name=args.name,
        pert_col=args.pert_col,
        cell_type_col=args.cell_type_col,
        batch_col=args.batch_col,
        control_pert=args.control_pert,
        state_cell_type_col=args.state_cell_type_col,
        overwrite=args.overwrite,
        splitter_config_path=args.splitter_config,
    )
    print(summary.to_string(index=False))
    print(f"Wrote {args.output_dir / 'smolpert_split.h5ad'}")
    print(f"Wrote {args.output_dir / 'state_smolpert.toml'}")


if __name__ == "__main__":
    main()
