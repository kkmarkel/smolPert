from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from smolpert.analysis.baselines import build_naive_baselines


def _adata(
    rows: list[tuple[str, str, list[float]]], *, prefix: str
) -> ad.AnnData:
    """Create a tiny expression fixture with explicit context and perturbation labels."""
    return ad.AnnData(
        X=np.asarray([expression for _, _, expression in rows], dtype=np.float32),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical([context for context, _, _ in rows]),
                "perturbation": pd.Categorical([perturbation for _, perturbation, _ in rows]),
            },
            index=[f"{prefix}_{index}" for index in range(len(rows))],
        ),
        var=pd.DataFrame(index=["gene_1", "gene_2"]),
    )


def test_naive_baselines_use_only_training_profiles_and_record_eligibility() -> None:
    """Held-out expression must not affect means or seeded random predictions."""
    train = _adata(
        [
            ("A", "control", [1.0, 1.0]),
            ("A", "drug_a", [3.0, 3.0]),
            ("B", "control", [5.0, 5.0]),
            ("B", "drug_a", [7.0, 7.0]),
        ],
        prefix="train",
    )
    target = _adata(
        [
            ("A", "control", [10.0, 10.0]),
            ("A", "drug_a", [20.0, 20.0]),
            ("C", "drug_a", [30.0, 30.0]),
            ("A", "drug_b", [40.0, 40.0]),
        ],
        prefix="target",
    )
    mutated_target = target.copy()
    mutated_target.X[:] = -999.0

    result = build_naive_baselines(
        train,
        target,
        perturbation_key="perturbation",
        context_keys=["cell_type"],
        random_seed=7,
    )
    mutated_result = build_naive_baselines(
        train,
        mutated_target,
        perturbation_key="perturbation",
        context_keys=["cell_type"],
        random_seed=7,
    )

    np.testing.assert_allclose(
        result.predictions["context_mean"].X,
        mutated_result.predictions["context_mean"].X,
    )
    np.testing.assert_allclose(
        result.predictions["perturbation_mean"].X,
        mutated_result.predictions["perturbation_mean"].X,
    )
    np.testing.assert_allclose(
        result.predictions["random_train"].X,
        mutated_result.predictions["random_train"].X,
    )
    np.testing.assert_allclose(
        result.predictions["context_mean"]["target_0"].X,
        [[2.0, 2.0]],
    )
    np.testing.assert_allclose(
        result.predictions["perturbation_mean"]["target_1"].X,
        [[5.0, 5.0]],
    )

    availability = result.availability.set_index(["baseline", "target_id"])["status"]
    assert availability.loc[("context_mean", "target_2")] == "missing_context"
    assert availability.loc[("perturbation_mean", "target_3")] == "missing_perturbation"
    assert set(result.predictions["context_mean"].obs_names) == {
        "target_0",
        "target_1",
        "target_3",
    }
    assert set(result.predictions["perturbation_mean"].obs_names) == {
        "target_0",
        "target_1",
        "target_2",
    }
    assert set(result.predictions["random_train"].obs_names) == set(target.obs_names)


def test_naive_baselines_support_sparse_training_and_empty_eligible_groups() -> None:
    """Sparse input and entirely unsupported targets still yield auditable output."""
    train = _adata([("A", "control", [1.0, 2.0])], prefix="train")
    train.X = csr_matrix(train.X)
    target = _adata([("B", "drug_b", [99.0, 99.0])], prefix="target")

    result = build_naive_baselines(
        train,
        target,
        perturbation_key="perturbation",
        context_keys=["cell_type"],
        random_seed=3,
    )

    assert result.predictions["context_mean"].shape == (0, 2)
    assert result.predictions["perturbation_mean"].shape == (0, 2)
    np.testing.assert_allclose(result.predictions["random_train"].X, [[1.0, 2.0]])
    availability = result.availability.set_index(["baseline", "target_id"])["status"]
    assert availability.loc[("context_mean", "target_0")] == "missing_context"
    assert availability.loc[("perturbation_mean", "target_0")] == "missing_perturbation"
