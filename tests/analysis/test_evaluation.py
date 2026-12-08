from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from smolpert.analysis.evaluation import Evaluation


def _adata(conditions: list[str], values: list[float]) -> ad.AnnData:
    perturbations = ["control", *conditions]
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(perturbations),
            "cell_type": pd.Categorical(["A"] * len(perturbations)),
        }
    )
    return ad.AnnData(
        X=np.asarray([[0.0], *[[value] for value in values]], dtype=float),
        obs=obs,
        var=pd.DataFrame(index=["gene"]),
    )


def _evaluation(model: ad.AnnData, reference: ad.AnnData) -> Evaluation:
    return Evaluation(
        model_adatas=[model],
        model_names=["model"],
        ref_adata=reference,
        pert_col="perturbation",
        cov_cols=["cell_type"],
        ctrl="control",
    )


def _tuple_adata(conditions: list[tuple[str, str]], values: list[float]) -> ad.AnnData:
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(["control", *[pert for _, pert in conditions]]),
            "cell_type": pd.Categorical(["control", *[cov for cov, _ in conditions]]),
        }
    )
    return ad.AnnData(
        X=np.asarray([[0.0], *[[value] for value in values]], dtype=float),
        obs=obs,
        var=pd.DataFrame(index=["gene"]),
    )


def test_evaluation_error_policy_rejects_missing_conditions() -> None:
    evaluation = _evaluation(
        _adata(["drug_a"], [1.0]),
        _adata(["drug_a", "drug_b"], [1.0, 2.0]),
    )

    with pytest.raises(ValueError, match="missing conditions"):
        evaluation.evaluate(
            aggr_method="average",
            metric="rmse",
            missing_conditions="error",
        )


def test_evaluation_error_policy_rejects_extra_conditions() -> None:
    evaluation = _evaluation(
        _adata(["drug_a", "drug_b"], [1.0, 2.0]),
        _adata(["drug_a"], [1.0]),
    )

    with pytest.raises(ValueError, match="extra conditions"):
        evaluation.evaluate(
            aggr_method="average",
            metric="rmse",
            missing_conditions="error",
        )


def test_evaluation_error_policy_rejects_empty_condition_sets() -> None:
    evaluation = _evaluation(_adata([], []), _adata([], []))

    with pytest.raises(ValueError, match="empty condition set"):
        evaluation.evaluate(
            aggr_method="average",
            metric="rmse",
            missing_conditions="error",
        )


def test_evaluation_error_policy_rejects_non_finite_values() -> None:
    evaluation = _evaluation(
        _adata(["drug_a"], [np.nan]),
        _adata(["drug_a"], [1.0]),
    )

    with pytest.raises(ValueError, match="non-finite"):
        evaluation.evaluate(
            aggr_method="average",
            metric="rmse",
            missing_conditions="error",
        )


def test_evaluation_warn_policy_preserves_partial_evaluation() -> None:
    evaluation = _evaluation(
        _adata(["drug_a"], [1.0]),
        _adata(["drug_a", "drug_b"], [1.0, 2.0]),
    )

    with pytest.warns(UserWarning, match="missing conditions"):
        result = evaluation.evaluate(
            aggr_method="average",
            metric="rmse",
            missing_conditions="warn",
            return_df=True,
        )

    assert list(result["cov_pert"]) == ["A_drug_a"]


def test_evaluation_preserves_underscored_condition_tuples_for_ranks() -> None:
    conditions = [("A_B", "drug"), ("A", "B_drug")]
    evaluation = _evaluation(
        _tuple_adata(conditions, [1.0, 2.0]),
        _tuple_adata(conditions, [1.0, 2.0]),
    )

    evaluation.aggregate(aggr_method="average")
    reference = evaluation.aggr["average"]["ref"]
    assert set(
        zip(reference.obs["cell_type"], reference.obs["perturbation"])
    ) == set(conditions)

    evaluation.evaluate_pairwise(aggr_method="average", metric="rmse")
    evaluation.evaluate_rank(aggr_method="average", metric="rmse")

    assert len(evaluation.pairwise_evals["average"]["rmse"]["model"]) == 2
    assert len(evaluation.rank_evals["average"]["rmse"]) == 2


def test_evaluation_resolves_legacy_joined_condition_filter() -> None:
    evaluation = _evaluation(
        _tuple_adata([("A_B", "drug")], [1.0]),
        _tuple_adata([("A_B", "drug")], [1.0]),
    )

    result = evaluation.evaluate(
        aggr_method="average",
        metric="rmse",
        perts=["A_B_drug"],
        missing_conditions="error",
        return_df=True,
    )

    assert list(result["cov_pert"]) == ["A_B_drug"]
