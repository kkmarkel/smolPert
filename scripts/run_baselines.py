"""Run the three leakage-safe baselines on one persisted split.

Usage::

    python scripts/run_baselines.py --split-path /path/to/split.npz

The split file may be either the validated ``.npz`` cache or its paired
``.json`` metadata file.  For the standard SciPlex3 HVG benchmark, the dataset
and output location are inferred automatically; optional overrides exist for
non-standard datasets.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from smolpert.analysis.baselines import build_naive_baselines
from smolpert.analysis.evaluation import Evaluation

DEFAULT_DATASET = Path(
    "sciplex3_10umol_24h_hvg/sciplex3_10umol_24h_hvg.h5ad"
)
METRICS = ("pearson", "r2_score", "mse", "rmse", "mae", "cosine")


def _split_arrays(split_path: Path) -> dict[str, np.ndarray]:
    """Load train/val/test indices from a split cache or its metadata path."""
    array_path = split_path.with_suffix(".npz") if split_path.suffix == ".json" else split_path
    if not array_path.exists():
        raise FileNotFoundError(f"Split array cache not found: {array_path}")
    with np.load(array_path) as arrays:
        required = {"train", "val", "test"}
        missing = required - set(arrays.files)
        if missing:
            raise ValueError(f"Split cache is missing arrays: {sorted(missing)}")
        return {name: np.asarray(arrays[name], dtype=np.int64) for name in required}


def _data_path(split_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override
    data_root = os.environ.get("SMOLPERT_DATA_DIR")
    if data_root:
        return Path(data_root) / DEFAULT_DATASET
    for parent in (split_path, *split_path.parents):
        if parent.name == "smolpert_data":
            return parent / DEFAULT_DATASET
    return Path("smolpert_data") / DEFAULT_DATASET


def _evaluate_one(
    name: str,
    prediction: ad.AnnData,
    target: ad.AnnData,
    output_dir: Path,
) -> dict[str, float]:
    """Save one prediction and its native smolPert metric/rank tables."""
    model_dir = output_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    prediction.write_h5ad(model_dir / "prediction.h5ad")

    perturbations = prediction.obs["perturbation"].astype(str)
    has_control = "control" in set(perturbations)
    has_treatment = (perturbations != "control").any()
    if prediction.n_obs == 0 or not (has_control and has_treatment):
        (model_dir / "status.txt").write_text(
            "skipped: requires at least one eligible control and treatment\n"
        )
        return {}

    reference = target[prediction.obs_names].copy()
    evaluation = Evaluation(
        model_adatas={name: prediction},
        ref_adata=reference,
        pert_col="perturbation",
        cov_cols=["cell_type"],
        ctrl="control",
    )
    summary: dict[str, float] = {}
    for aggregation in ("average", "logfc"):
        evaluation.aggregate(aggr_method=aggregation)
        for metric in METRICS:
            evaluation.evaluate(
                aggr_method=aggregation,
                metric=metric,
                missing_conditions="warn",
            )
            frame = evaluation.evals[aggregation][metric]
            frame.to_csv(model_dir / f"{aggregation}_{metric}.csv", index=False)
            value = frame.loc[frame["model"].eq(name), "metric"].mean()
            summary[f"{metric}_{aggregation}"] = float(value)

            evaluation.evaluate_pairwise(aggr_method=aggregation, metric=metric)
            evaluation.evaluate_rank(aggr_method=aggregation, metric=metric)
            evaluation.rank_evals[aggregation][metric].to_csv(
                model_dir / f"{aggregation}_{metric}_rank.csv", index=False
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run context_mean, perturbation_mean, and random_train on a persisted split."
    )
    parser.add_argument("--split-path", required=True, type=Path)
    parser.add_argument("--data-path", type=Path, help="Override the standard SciPlex3 HVG dataset path.")
    parser.add_argument("--output-dir", type=Path, help="Override the inferred results directory.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_path = args.split_path.expanduser().resolve()
    arrays = _split_arrays(split_path)
    data_path = _data_path(split_path, args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Set SMOLPERT_DATA_DIR or pass --data-path."
        )

    output_dir = args.output_dir or split_path.with_suffix("").parent / f"{split_path.stem}_baselines"
    output_dir.mkdir(parents=True, exist_ok=True)

    source = sc.read_h5ad(data_path)
    train = source[arrays["train"]].copy()
    target = source[arrays["test"]].copy()
    result = build_naive_baselines(
        train=train,
        target=target,
        perturbation_key="perturbation",
        context_keys=["cell_type"],
        random_seed=args.seed,
    )
    result.availability.to_csv(output_dir / "availability.csv", index=False)

    summaries = []
    for name, prediction in result.predictions.items():
        summary = _evaluate_one(name, prediction, target, output_dir)
        summaries.append({"baseline": name, **summary})

    pd.DataFrame(summaries).to_csv(output_dir / "summary.csv", index=False)
    provenance = {
        "split_path": str(split_path),
        "data_path": str(data_path.resolve()),
        "train_cells": int(len(arrays["train"])),
        "validation_cells": int(len(arrays["val"])),
        "test_cells": int(len(arrays["test"])),
        "training_partition": "train only",
        "context_keys": ["cell_type"],
        "perturbation_key": "perturbation",
        "random_seed": args.seed,
        "random_draw_policy": "one independent uniform training-row draw per test row",
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Results: {output_dir}")
    print(result.availability.groupby(["baseline", "status"]).size().to_string())


if __name__ == "__main__":
    main()
