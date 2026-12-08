from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import smolpert.data.datasplitter as datasplitter
from smolpert.data.datasplitter import PerturbationDataSplitter


def test_random_stratified_split_handles_controls() -> None:
    ps = SimpleNamespace(
        n_cells=30,
        n_unique_perts=2,
        control_indices=np.arange(20, 30),
        cell_to_idx=np.array([0] * 10 + [1] * 10 + [0] * 5 + [1] * 5),
    )
    splitter = PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.array([0] * 10 + [1] * 10 + [0] * 5 + [1] * 5),
        unique_covariates=np.array([[0], [1]]),
        covariate_keys=["cell_type"],
    )

    split = splitter.split_random_stratified(
        print_split=False,
        seed=42,
        train_fraction=0.7,
        val_fraction=0.1,
        train_control_fraction=0.8,
    )

    assert set(split) == {"train", "val", "test"}
    assert np.sum(split[ps.control_indices] == "train") == 8


def test_random_stratified_uses_sklearn_returned_remaining_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    ps = SimpleNamespace(
        n_cells=20,
        n_unique_perts=2,
        control_indices=np.arange(16, 20),
        cell_to_idx=np.array([0] * 8 + [1] * 8 + [0] * 2 + [1] * 2),
    )
    splitter = PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.array([0] * 8 + [1] * 8 + [0] * 2 + [1] * 2),
        unique_covariates=np.array([[0], [1]]),
        covariate_keys=["cell_type"],
    )

    expected_remaining_strat = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    calls = []

    def fake_train_test_split(values, labels=None, **kwargs):
        calls.append((np.asarray(values), None if labels is None else np.asarray(labels), kwargs))
        if len(calls) == 1:
            remaining_idx = np.array([8, 0, 9, 1, 10, 2, 11, 3])
            test_idx = np.array([4, 5, 6, 7, 12, 13, 14, 15])
            test_strat = np.array([0, 0, 0, 0, 1, 1, 1, 1])
            return remaining_idx, test_idx, expected_remaining_strat, test_strat

        assert np.array_equal(values, np.array([8, 0, 9, 1, 10, 2, 11, 3]))
        assert np.array_equal(labels, expected_remaining_strat)
        assert np.array_equal(kwargs["stratify"], expected_remaining_strat)
        return values[:6], values[6:], labels[:6], labels[6:]

    monkeypatch.setattr(datasplitter, "train_test_split", fake_train_test_split)

    split = splitter.split_random_stratified(
        print_split=False,
        seed=42,
        train_fraction=0.6,
        val_fraction=0.2,
        train_control_fraction=0.5,
    )

    assert len(calls) == 2
    assert set(split) == {"train", "val", "test"}
    assert np.sum(split[ps.control_indices] == "train") == 2
    assert np.sum(split[ps.control_indices] == "val") == 1
    assert np.sum(split[ps.control_indices] == "test") == 1


def test_summarize_split_uses_readable_multi_covariate_names() -> None:
    ps = SimpleNamespace(
        n_cells=6,
        n_unique_perts=2,
        control_indices=np.array([], dtype=int),
        cell_to_idx=np.array([0, 0, 0, 1, 1, 1]),
    )
    splitter = PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.array([0, 0, 0, 1, 1, 1]),
        unique_covariates=np.array([[0, 0], [1, 1]]),
        covariate_keys=["cell_type", "perturbation"],
        metadata=SimpleNamespace(
            categorical_categories={
                "cell_type": np.array(["cellA", "cellB"]),
                "perturbation": np.array(["drugX", "drugY"]),
            }
        ),
    )
    splitter.split_arrays["summary"] = np.array(["train", "val", "test", "train", "train", "test"])

    summary = splitter._summarize_split("summary", use_names=True)

    assert set(summary) == {"cellA+drugX", "cellB+drugY"}
    assert summary["cellA+drugX"] == {"train": 1, "val": 1, "test": 1}
    assert isinstance(summary["cellA+drugX"]["train"], int)


def test_random_stratified_prints_readable_summary_when_metadata_available(capsys) -> None:
    ps = SimpleNamespace(
        n_cells=24,
        n_unique_perts=2,
        control_indices=np.array([], dtype=int),
        cell_to_idx=np.array([0] * 6 + [1] * 6 + [0] * 6 + [1] * 6),
    )
    splitter = PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.array([0] * 12 + [1] * 12),
        unique_covariates=np.array([[0, 0], [1, 1]]),
        covariate_keys=["cell_type", "perturbation"],
        metadata=SimpleNamespace(
            categorical_categories={
                "cell_type": np.array(["cellA", "cellB"]),
                "perturbation": np.array(["drugX", "drugY"]),
            }
        ),
    )

    splitter.split_random_stratified(
        print_split=True,
        seed=42,
        train_fraction=0.6,
        val_fraction=0.2,
        train_control_fraction=0.8,
    )

    printed = capsys.readouterr().out
    assert "Split summary:" in printed
    assert "cellA+drugX:" in printed
    assert "np.int64" not in printed
    assert splitter.summary_dataframes["random_stratified_seed42"].keys() == {
        "cellA+drugX",
        "cellB+drugY",
    }


def test_holdout_specific_perturbations_initializes_split_before_controls() -> None:
    ps = SimpleNamespace(
        n_cells=8,
        n_unique_perts=3,
        control_indices=np.arange(4, 8),
        cell_to_idx=np.array([0, 0, 1, 1, 2, 2, 2, 2]),
        idx_to_category=np.array(["drug_train", "drug_heldout", "control"], dtype=object),
    )
    splitter = PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.zeros(8, dtype=int),
        unique_covariates=np.array([[0]]),
        covariate_keys=["cell_type"],
    )

    split = splitter.split_holdout_perturbations(
        heldout_perturbations=["drug_heldout"],
        print_split=False,
        seed=42,
        val_fraction=0.5,
        train_control_fraction=0.5,
    )

    assert split.tolist().count("train") == 4
    assert split.tolist().count("val") == 1
    assert split.tolist().count("test") == 3
    assert split[2] == "test"
    assert split[3] == "test"
    assert splitter.summary_dataframes["heldout_perts_seed42"][0] == {
        "train": 4,
        "val": 1,
        "test": 3,
    }


def _sciplex3_holdout_perturbation_disjoint_splitter() -> PerturbationDataSplitter:
    """Build a representative SciPlex3 perturbation splitter."""
    ps = SimpleNamespace(
        n_cells=32,
        n_unique_perts=4,
        control_indices=np.array([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]),
        cell_to_idx=np.array(
            [0, 0, 1, 1, 2, 2] + [3] * 10 + [0, 0, 1, 1, 2, 2] + [3] * 10
        ),
        idx_to_category=np.array(["outer", "inner", "train", "control"], dtype=object),
    )
    return PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.array([0] * 16 + [1] * 16),
        unique_covariates=np.array([[0], [1]]),
        covariate_keys=["cell_type"],
    )


def test_sciplex3_holdout_perturbation_disjoint_assigns_outer_test_inner_validation_and_stratified_controls() -> None:
    """Assign outer test, inner validation, and stratified control splits."""
    splitter = _sciplex3_holdout_perturbation_disjoint_splitter()

    split = splitter.split_sciplex3_holdout_perturbation_disjoint(
        outer_test_perturbations=["outer"],
        inner_validation_perturbations=["inner"],
        seed=42,
        train_control_fraction=0.8,
        control_test_fraction=0.1,
        stratify_controls_by_covariate=True,
        print_split=False,
    )

    assert np.all(split[[0, 1, 16, 17]] == "test")
    assert np.all(split[[2, 3, 18, 19]] == "val")
    assert np.all(split[[4, 5, 20, 21]] == "train")
    for control_indices in (np.arange(6, 16), np.arange(22, 32)):
        assert np.sum(split[control_indices] == "train") == 8
        assert np.sum(split[control_indices] == "val") == 1
        assert np.sum(split[control_indices] == "test") == 1


def test_sciplex3_holdout_perturbation_disjoint_rejects_unknown_perturbations() -> None:
    """Reject perturbations absent from the SciPlex3 splitter categories."""
    with pytest.raises(ValueError, match="Unknown outer test perturbations: missing"):
        _sciplex3_holdout_perturbation_disjoint_splitter().split_sciplex3_holdout_perturbation_disjoint(
            outer_test_perturbations=["missing"],
            inner_validation_perturbations=[],
            print_split=False,
        )


def test_sciplex3_holdout_perturbation_disjoint_rejects_overlapping_perturbations() -> None:
    """Reject perturbations assigned to both outer and inner holdout sets."""
    with pytest.raises(ValueError, match="overlap.*outer"):
        _sciplex3_holdout_perturbation_disjoint_splitter().split_sciplex3_holdout_perturbation_disjoint(
            outer_test_perturbations=["outer"],
            inner_validation_perturbations=["outer"],
            print_split=False,
        )


def test_holdout_specific_perturbations_keeps_small_treated_strata_in_train() -> None:
    # Strata with fewer than ten cells are train-only; viable treated strata
    # retain both training and validation cells.
    ps = SimpleNamespace(
        n_cells=36,
        n_unique_perts=3,
        control_indices=np.arange(32, 36),
        cell_to_idx=np.array([0] * 20 + [1] * 12 + [2] * 4),
        idx_to_category=np.array(["drug_a", "drug_b", "control"], dtype=object),
    )
    splitter = PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.array([0] * 8 + [1] * 12 + [0] * 12 + [0] * 4),
        unique_covariates=np.array([[0], [1]]),
        covariate_keys=["cell_type"],
    )

    split = splitter.split_holdout_perturbations(
        heldout_perturbations=[],
        print_split=False,
        seed=2,
        val_fraction=0.2,
        train_control_fraction=1.0,
    )

    assert np.all(split[:8] == "train")
    for start, stop in ((8, 20), (20, 32)):
        labels = split[start:stop]
        assert np.any(labels == "train")
        assert np.any(labels == "val")


def test_holdout_specific_perturbations_splits_controls_by_cell_type_without_test_controls() -> None:
    ps = SimpleNamespace(
        n_cells=24,
        n_unique_perts=2,
        control_indices=np.arange(4, 24),
        cell_to_idx=np.array([0] * 4 + [1] * 20),
        idx_to_category=np.array(["drug_a", "control"], dtype=object),
    )
    splitter = PerturbationDataSplitter(
        perturbation_structure=ps,
        covariate_codes_merged=np.array([0] * 2 + [1] * 2 + [0] * 10 + [1] * 10),
        unique_covariates=np.array([[0], [1]]),
        covariate_keys=["cell_type"],
    )

    split = splitter.split_holdout_perturbations(
        heldout_perturbations=[],
        print_split=False,
        val_fraction=0.0,
        train_control_fraction=0.8,
        control_test_fraction=0.0,
        stratify_controls_by_covariate=True,
    )

    controls = split[ps.control_indices]
    assert not np.any(controls == "test")
    for covariate_code in (0, 1):
        labels = split[(splitter.covariate_codes_merged == covariate_code) & (splitter.ps.cell_to_idx == 1)]
        assert np.sum(labels == "train") == 8
        assert np.sum(labels == "val") == 2
