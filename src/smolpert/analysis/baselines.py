"""Training-only naive predictors for the shared perturbation evaluator.

The baselines in this module deliberately learn no parameters.  They turn a
training AnnData and target-condition metadata into ordinary prediction AnnData
objects, so :class:`smolpert.analysis.evaluation.Evaluation` can aggregate and
score them exactly like learned-model outputs.  Unsupported target conditions
are omitted from a predictor and described explicitly in ``availability``;
they are never filled from validation or test expression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse


@dataclass(frozen=True)
class NaiveBaselineResult:
    """Predictions plus one auditable eligibility row per baseline/target pair.

    ``predictions`` contains only rows supported by the relevant training-only
    statistic.  ``availability`` has ``baseline``, ``target_id``, and ``status``
    columns, where status is ``available``, ``missing_context``, or
    ``missing_perturbation``.  This makes an ineligible split visible instead of
    silently using a fallback that could change the scientific comparison.
    """

    predictions: dict[str, ad.AnnData]
    availability: pd.DataFrame


def _require_columns(
    adata: ad.AnnData, columns: Sequence[str], *, label: str
) -> None:
    missing = [column for column in columns if column not in adata.obs]
    if missing:
        raise ValueError(f"{label} is missing required obs columns: {missing!r}")


def _group_key(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Return collision-safe tuple keys for one or more grouping columns."""
    if not columns:
        return pd.Series([()] * len(frame), index=frame.index, dtype=object)
    return frame.loc[:, columns].apply(tuple, axis=1)


def _mean_profiles(train: ad.AnnData, keys: pd.Series) -> dict[tuple, np.ndarray]:
    """Compute group means exclusively from the supplied training matrix."""
    profiles: dict[tuple, np.ndarray] = {}
    for key in keys.drop_duplicates():
        # pandas treats a tuple passed to Series.eq as a sequence to broadcast,
        # so compare object keys one-by-one to preserve composite contexts.
        mask = keys.map(lambda observed: observed == key).to_numpy()
        mean = train.X[mask].mean(axis=0)
        profiles[key] = np.asarray(mean, dtype=np.float32).reshape(-1)
    return profiles


def _prediction_adata(
    target: ad.AnnData, row_positions: list[int], profiles: list[np.ndarray]
) -> ad.AnnData:
    """Keep target metadata and gene order while replacing expression profiles."""
    matrix = (
        np.asarray(profiles, dtype=np.float32)
        if profiles
        else np.empty((0, target.n_vars), dtype=np.float32)
    )
    return ad.AnnData(
        X=matrix,
        obs=target.obs.iloc[row_positions].copy(),
        var=target.var.copy(),
    )


def _group_mean_baseline(
    train: ad.AnnData,
    target: ad.AnnData,
    *,
    name: str,
    columns: Sequence[str],
    missing_status: str,
) -> tuple[ad.AnnData, list[dict[str, str]]]:
    train_keys = _group_key(train.obs, columns)
    target_keys = _group_key(target.obs, columns)
    profiles_by_key = _mean_profiles(train, train_keys)
    row_positions: list[int] = []
    profiles: list[np.ndarray] = []
    availability: list[dict[str, str]] = []

    for position, (target_id, key) in enumerate(target_keys.items()):
        profile = profiles_by_key.get(key)
        status = "available" if profile is not None else missing_status
        availability.append({"baseline": name, "target_id": str(target_id), "status": status})
        if profile is not None:
            row_positions.append(position)
            profiles.append(profile)

    return _prediction_adata(target, row_positions, profiles), availability


def build_naive_baselines(
    train: ad.AnnData,
    target: ad.AnnData,
    *,
    perturbation_key: str,
    context_keys: Sequence[str] = (),
    random_seed: int,
) -> NaiveBaselineResult:
    """Build leakage-safe context, perturbation, and seeded-random predictors.

    Args:
        train: Expression profiles from the training partition only.  This is
            the sole source for every mean and every random draw.
        target: Rows whose obs metadata defines the conditions to predict.
            Their expression values are intentionally never read.
        perturbation_key: Target and training obs column identifying a
            perturbation or perturbation combination.
        context_keys: One or more obs columns defining cellular context.  An
            empty sequence gives one global context mean, which is useful for
            datasets without a cellular-context annotation.
        random_seed: Seed recorded by the caller for one reproducible uniform
            draw from the training rows per target row.

    Returns:
        ``NaiveBaselineResult`` whose prediction AnnData objects can be passed
        to ``Evaluation`` with the matching target reference.  Context and
        perturbation predictors omit unsupported target conditions; inspect
        ``availability`` to report them as unavailable rather than scoring a
        test-derived or ad-hoc fallback.
    """
    context_keys = tuple(context_keys)
    if train.n_obs == 0:
        raise ValueError("train must contain at least one observation")
    if train.n_vars != target.n_vars or not train.var_names.equals(target.var_names):
        raise ValueError("train and target must have identical var_names in the same order")
    _require_columns(train, [perturbation_key, *context_keys], label="train.obs")
    _require_columns(target, [perturbation_key, *context_keys], label="target.obs")

    context_mean, context_availability = _group_mean_baseline(
        train,
        target,
        name="context_mean",
        columns=context_keys,
        missing_status="missing_context",
    )
    perturbation_mean, perturbation_availability = _group_mean_baseline(
        train,
        target,
        name="perturbation_mean",
        columns=(perturbation_key,),
        missing_status="missing_perturbation",
    )

    rng = np.random.default_rng(random_seed)
    sampled_positions = rng.integers(train.n_obs, size=target.n_obs)
    sampled_profiles = train.X[sampled_positions]
    if issparse(sampled_profiles):
        sampled_profiles = sampled_profiles.toarray()
    random_train = _prediction_adata(
        target,
        list(range(target.n_obs)),
        list(np.asarray(sampled_profiles, dtype=np.float32)),
    )
    random_availability = [
        {"baseline": "random_train", "target_id": str(target_id), "status": "available"}
        for target_id in target.obs_names
    ]

    return NaiveBaselineResult(
        predictions={
            "context_mean": context_mean,
            "perturbation_mean": perturbation_mean,
            "random_train": random_train,
        },
        availability=pd.DataFrame(
            [*context_availability, *perturbation_availability, *random_availability]
        ),
    )
