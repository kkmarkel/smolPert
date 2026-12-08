import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from smolpert.analysis.metrics import (
    compare_perts,
    compute_metric,
    pairwise_metric_helper,
    rank_helper,
)


def test_r2_uses_observed_expression_as_reference() -> None:
    predicted = np.array([1.0, 2.0, 4.0])
    observed = np.array([1.0, 2.0, 3.0])

    np.testing.assert_allclose(compute_metric(predicted, observed, "r2_score"), 0.5)


@pytest.mark.parametrize(
    ("predicted", "observed"),
    [([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
     ([8.0, 9.0, 10.0], [1.0, 2.0, 3.0]),
     ([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]),
     ([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]),
     ([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])],
)
def test_r2_preserves_sklearn_reference_and_constant_target_semantics(
    predicted: list[float], observed: list[float]
) -> None:
    np.testing.assert_allclose(
        compute_metric(np.array(predicted), np.array(observed), "r2_score"),
        r2_score(y_true=observed, y_pred=predicted),
    )


def test_compare_perts_aligns_conditions_and_uses_observed_variance() -> None:
    predicted = pd.DataFrame([[1.0, 2.0, 4.0], [8.0, 9.0, 10.0]], index=["a", "b"])
    observed = pd.DataFrame([[1.0, 2.0, 3.0], [0.0, 2.0, 4.0]], index=["a", "b"])

    actual = compare_perts(predicted, observed.iloc[::-1], perts=["a", "b"], metric="r2_score")
    expected = [r2_score(observed.loc[k], predicted.loc[k]) for k in ["a", "b"]]

    np.testing.assert_allclose(actual.to_numpy(), expected)


def test_pairwise_r2_keeps_prediction_rows_and_reference_candidate_ranks() -> None:
    predicted = pd.DataFrame([[0.0, 1.0, 2.0], [0.0, 1.0, 4.0]], index=["a", "b"])
    observed = pd.DataFrame([[0.9, 1.0, 1.1], [0.0, 1.0, 5.0]], index=["a", "b"])

    actual = pairwise_metric_helper(predicted, observed, metric="r2_score")
    expected = pd.DataFrame(
        [[r2_score(observed.loc[j], predicted.loc[i]) for j in observed.index]
         for i in predicted.index],
        index=predicted.index, columns=observed.index,
    )
    pd.testing.assert_frame_equal(actual, expected)
    ranks = rank_helper(actual, metric_type="similarity")
    assert ranks.to_dict() == {"a": 0.5, "b": 0.0}
    # Unequal reference variances make corrected R² ranks differ from RMSE ranks.
    rmse = pairwise_metric_helper(predicted, observed, metric="rmse")
    assert rank_helper(rmse, metric_type="distance").loc["a"] == 0.0


@pytest.mark.parametrize("metric", ["pearson", "mse", "rmse", "mae", "cosine"])
def test_other_metrics_remain_symmetric(metric: str) -> None:
    predicted = np.array([1.0, 2.0, 4.0])
    observed = np.array([1.0, 2.0, 3.0])

    np.testing.assert_allclose(
        compute_metric(predicted, observed, metric),
        compute_metric(observed, predicted, metric),
    )
