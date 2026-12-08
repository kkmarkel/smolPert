from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from smolpert.data.transforms.prediction_extension import extend_prediction_transform


DATASET_RELATIVE_PATH = "sciplex3_10umol_24h_hvg/sciplex3_10umol_24h_hvg.h5ad"
KNOWN_PERTURBATION = "Thiotepa"
KNOWN_SMILES = "S=P(N1CC1)(N1CC1)N1CC1"
OOD_PERTURBATION = "Formaldehyde"
OOD_SMILES = "C=O"


def _hydra_override(key: str, value: Path | str) -> str:
    text = str(value).replace("\\", "\\\\").replace("'", "\\'")
    return f"{key}='{text}'"


def _checkpoint_transform(ckpt_path: Path):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return checkpoint["training_record"]["transform"]


def _known_checkpoint_perturbation(transform, control_value: str) -> tuple[str, str]:
    if KNOWN_PERTURBATION not in transform.perturbation_uniques:
        raise RuntimeError(
            f"expected known perturbation {KNOWN_PERTURBATION!r} in checkpoint transform"
        )
    if KNOWN_PERTURBATION == control_value:
        raise RuntimeError(f"known perturbation {KNOWN_PERTURBATION!r} matches control value")
    return KNOWN_PERTURBATION, KNOWN_SMILES


def _prediction_request(transform, control_value: str) -> tuple[str, str | None]:
    encoding = getattr(transform, "perturbation_encoding", "one_hot")
    if encoding != "one_hot":
        print(f"INFO OOD prediction request: {OOD_PERTURBATION} with SMILES {OOD_SMILES}")
        return OOD_PERTURBATION, OOD_SMILES

    perturbation, smiles = _known_checkpoint_perturbation(transform, control_value)
    print(
        "INFO one_hot checkpoint: using known perturbation "
        f"{perturbation!r} for artifact smoke; OOD {OOD_PERTURBATION!r} must be rejected."
    )
    return perturbation, smiles


def _check_ood_policy(transform, control_value: str) -> None:
    encoding = getattr(transform, "perturbation_encoding", "one_hot")
    if encoding == "one_hot":
        try:
            extend_prediction_transform(
                transform,
                prediction_smiles_map={OOD_PERTURBATION: OOD_SMILES},
                requested_perturbations=[OOD_PERTURBATION],
                perturbation_control_value=control_value,
            )
        except ValueError as exc:
            if "Unknown one_hot perturbations" not in str(exc):
                raise
            print("PASS one_hot unknown perturbation strictness")
            return
        raise RuntimeError("one_hot transform accepted an unknown OOD perturbation")

    extended = extend_prediction_transform(
        transform,
        prediction_smiles_map={OOD_PERTURBATION: OOD_SMILES},
        requested_perturbations=[OOD_PERTURBATION],
        perturbation_control_value=control_value,
    )
    if OOD_PERTURBATION not in extended.perturbation_uniques:
        raise RuntimeError(f"OOD perturbation {OOD_PERTURBATION!r} was not added to runtime transform")
    if extended.pert_smiles_map.get(OOD_PERTURBATION) != OOD_SMILES:
        raise RuntimeError(f"OOD SMILES for {OOD_PERTURBATION!r} was not preserved")
    print("PASS non-one_hot OOD transform extension")


def _write_inputs(
    output_dir: Path,
    data_dir: Path,
    ckpt_path: Path,
) -> tuple[Path, Path, list[str], str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    control_value = "control"
    cell_type = "MCF7"
    transform = _checkpoint_transform(ckpt_path)
    _check_ood_policy(transform, control_value)
    perturbation, smiles = _prediction_request(transform, control_value)

    source_path = data_dir / DATASET_RELATIVE_PATH
    source = ad.read_h5ad(source_path)
    control_mask = (source.obs["perturbation"] == control_value) & (
        source.obs["cell_type"] == cell_type
    )
    control_indexes = np.flatnonzero(control_mask.to_numpy())[:2]
    if len(control_indexes) < 2:
        raise RuntimeError(f"expected at least two {cell_type} control cells in {source_path}")
    adata = source[control_indexes, :].copy()
    genes = adata.var_names.tolist()
    inference_path = output_dir / "smoke_inference.h5ad"
    adata.write_h5ad(inference_path)

    prediction_df = pd.DataFrame({"perturbation": [perturbation], "smiles": [smiles]})
    prediction_path = output_dir / "smoke_predictions.csv"
    prediction_df.to_csv(prediction_path, index=False)
    return inference_path, prediction_path, genes, perturbation


def _run_predict(args, mode: str, inference_path: Path, prediction_path: Path) -> Path:
    run_dir = args.output_dir / mode
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"Refusing to reuse non-empty smoke output directory {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "predict",
        "experiment=fast_test_scdiffvaeV2",
        _hydra_override("ckpt_path", args.ckpt_path),
        _hydra_override("paths.data_dir", args.data_dir),
        _hydra_override("prediction_dataframe_path", prediction_path),
        _hydra_override("inference_dataset_path", inference_path),
        _hydra_override("output_path", run_dir),
        f"predict_metadata.use_all_cells={mode == 'use_all_cells_true'}".lower(),
    ]
    print("running:", " ".join(command))
    subprocess.run(command, check=True)
    return run_dir


def _check_outputs(run_dir: Path, genes: list[str], expected_perturbation: str) -> None:
    chunks_dir = run_dir / "chunks"
    chunk_files = sorted(chunks_dir.glob("prediction_chunk_*.h5ad"))
    if not chunk_files:
        raise RuntimeError(f"chunk files missing under {chunks_dir}")
    print(f"PASS chunk files: {len(chunk_files)} found")

    combined_path = run_dir / "predictions.h5ad"
    if not combined_path.exists():
        raise RuntimeError(f"predictions.h5ad missing at {combined_path}")
    print("PASS predictions.h5ad found")

    adata = ad.read_h5ad(combined_path)
    required_obs = {"perturbation", "cell_type"}
    missing_obs = required_obs - set(adata.obs.columns)
    if missing_obs:
        raise RuntimeError(f"required obs columns missing: {sorted(missing_obs)}")
    print("PASS required obs columns present")
    if "source_cell_type" in adata.obs.columns:
        raise RuntimeError("source_cell_type should only be emitted for explicit covariate overrides")
    print("PASS source covariate provenance policy")
    if set(adata.obs["perturbation"]) != {expected_perturbation}:
        raise RuntimeError(
            f"unexpected perturbation values: {sorted(adata.obs['perturbation'].unique())}"
        )
    print("PASS perturbation request preserved")
    if not adata.obs_names.is_unique:
        raise RuntimeError("composite indexes are not unique")
    print("PASS composite indexes unique")
    if adata.var_names.tolist() != genes:
        raise RuntimeError(f"var_names mismatch: {adata.var_names.tolist()} != {genes}")
    print("PASS var_names match")
    if adata.n_obs == 0 or adata.n_vars != len(genes):
        raise RuntimeError(f"unexpected X shape: {adata.X.shape}")
    print(f"PASS X shape: {adata.X.shape}")
    if adata.X.dtype != np.float32:
        raise RuntimeError(f"expected float32 dtype, got {adata.X.dtype}")
    print("PASS float32 dtype")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 scDiffVAEV2 train->predict smoke checks.")
    parser.add_argument("--ckpt-path", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--clean", action="store_true", help="Remove output dir before running.")
    args = parser.parse_args()

    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inference_path, prediction_path, genes, expected_perturbation = _write_inputs(
        args.output_dir,
        args.data_dir,
        args.ckpt_path,
    )

    for mode in ("use_all_cells=true", "use_all_cells=false"):
        run_mode = mode.replace("=", "_")
        run_dir = _run_predict(args, run_mode, inference_path, prediction_path)
        _check_outputs(run_dir, genes, expected_perturbation)


if __name__ == "__main__":
    main()
