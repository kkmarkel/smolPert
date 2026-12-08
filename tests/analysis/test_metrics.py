import numpy as np
import pandas as pd

from smolpert.analysis.metrics import compute_metric, rank_helper


def test_cosine_metric_returns_nan_for_zero_norm_without_warning() -> None:
    with np.errstate(all="raise"):
        score = compute_metric(np.zeros(3), np.ones(3), "cosine")

    assert np.isnan(score)


def test_rank_helper_ranks_reference_candidates_within_each_prediction() -> None:
    matrix = pd.DataFrame(
        [
            [2.0, 1.0, 3.0],
            [4.0, 2.0, 2.0],
            [0.0, 3.0, 1.0],
        ],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )

    expected = pd.Series(
        [1 / 3, 1 / 6, 1 / 3],
        index=["a", "b", "c"],
    )
    first = rank_helper(matrix, metric_type="distance")
    second = rank_helper(matrix, metric_type="distance")

    pd.testing.assert_series_equal(first, expected)
    pd.testing.assert_series_equal(first, second)


def test_rank_helper_returns_zero_for_a_single_candidate() -> None:
    matrix = pd.DataFrame([[2.0]], index=["condition"], columns=["condition"])

    result = rank_helper(matrix, metric_type="distance")

    assert result.to_dict() == {"condition": 0.0}
