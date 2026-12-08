from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

import smolpert.data.datasets.lazy_singlecell as lazy_singlecell
from smolpert.data.datasets.lazy_singlecell import (
    build_perturbation_smiles_map_from_metadata,
    canonical_perturbation_names,
    LazySingleCellPerturbation,
    LazySingleCellPerturbationWithControls,
)
from smolpert.data.cache import AnnDataMetadata
from smolpert.data.h5ad_metadata import H5adMetadataReader
from smolpert.data.h5ad_store import H5adMatrixStore


def _write_fixture(path: Path) -> ad.AnnData:
    x = sparse.csr_matrix(
        np.array(
            [
                [1, 0, 0],
                [0, 2, 0],
                [0, 0, 3],
                [4, 0, 0],
                [0, 5, 0],
                [0, 0, 6],
            ],
            dtype=np.float32,
        )
    )
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(
                ["drug_a", "control", "drug_b", "control", "drug_a", "control"]
            ),
            "cell_type": pd.Categorical(["A", "A", "B", "B", "A", "A"]),
            "smiles": ["CC", None, "CCC", None, "CC", None],
        },
        index=[f"cell_{i}" for i in range(6)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=["g0", "g1", "g2"]))
    adata.write_h5ad(path)
    return adata


def test_lazy_dataset_with_controls_matches_batch_contract(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_fixture(path)
    metadata = H5adMetadataReader(path).read(
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles"],
    )
    dataset, info = LazySingleCellPerturbationWithControls.from_metadata(
        row_ids=np.arange(adata.n_obs),
        metadata=metadata,
        store=H5adMatrixStore(path),
        perturbation_key="perturbation",
        perturbation_combination_delimiter="+",
        perturbation_control_value="control",
        covariate_keys=["cell_type"],
        smiles_key=None,
        split_name="train",
    )

    assert len(dataset) == 3
    assert info["perturbation_uniques"] == ["drug_a", "drug_b"]
    assert info["covariate_uniques"] == {"cell_type": ["A", "B"]}
    assert info["pert_smiles_map"] is None

    batch = dataset[[0, 1]]

    assert batch.gene_expression.shape == (2, 3)
    assert sparse.isspmatrix_csr(batch.gene_expression)
    assert batch.perturbations == [["drug_a"], ["drug_b"]]
    assert list(batch.covariates) == ["cell_type"]
    np.testing.assert_array_equal(
        batch.covariates["cell_type"], np.array(["A", "B"], dtype=object)
    )
    assert batch.id == ["cell_0", "cell_2"]
    assert batch.gene_names == ["g0", "g1", "g2"]
    assert isinstance(batch.controls, torch.Tensor)
    assert batch.controls.shape == (2, 3)
    assert batch.perturbation_labels.tolist() == [0, 1]


def test_lazy_dataset_single_item_includes_matching_controls(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_fixture(path)
    metadata = H5adMetadataReader(path).read(
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles"],
    )
    dataset, _ = LazySingleCellPerturbationWithControls.from_metadata(
        row_ids=np.arange(adata.n_obs),
        metadata=metadata,
        store=H5adMatrixStore(path),
        perturbation_key="perturbation",
        perturbation_combination_delimiter="+",
        perturbation_control_value="control",
        covariate_keys=["cell_type"],
        smiles_key=None,
        split_name="train",
    )

    example = dataset[0]

    assert sparse.isspmatrix_csr(example.gene_expression)
    assert example.perturbations == ["drug_a"]
    assert example.covariates == {"cell_type": "A"}
    assert example.id == "cell_0"
    assert example.gene_names == ["g0", "g1", "g2"]
    assert isinstance(example.controls, torch.Tensor)
    assert example.controls.shape == (1, 3)


def test_lazy_dataset_without_controls_includes_control_rows(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_fixture(path)
    metadata = H5adMetadataReader(path).read(
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles"],
    )
    dataset, info = LazySingleCellPerturbation.from_metadata(
        row_ids=np.arange(adata.n_obs),
        metadata=metadata,
        store=H5adMatrixStore(path),
        perturbation_key="perturbation",
        perturbation_combination_delimiter="+",
        perturbation_control_value="control",
        covariate_keys=["cell_type"],
        smiles_key=None,
        split_name="train",
    )

    assert len(dataset) == adata.n_obs
    assert dataset.perturbations[1] == []
    assert info["perturbation_uniques"] == ["drug_a", "drug_b"]
    assert info["covariate_uniques"] == {"cell_type": ["A", "B"]}
    assert info["pert_smiles_map"] is None

    batch = dataset[[0, 1, 2]]

    assert batch.gene_expression.shape == (3, 3)
    assert sparse.isspmatrix_csr(batch.gene_expression)
    assert batch.perturbations == [["drug_a"], [], ["drug_b"]]
    assert batch.controls is None
    assert batch.perturbation_labels.tolist() == [0, -1, 1]


def test_lazy_dataset_from_anndata_raises_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_fixture(path)

    try:
        LazySingleCellPerturbationWithControls.from_anndata(adata)
    except NotImplementedError as exc:
        assert "from_metadata" in str(exc)
        assert "lazy mode" in str(exc)
    else:
        raise AssertionError("Expected from_anndata to raise NotImplementedError")


def test_lazy_dataset_raises_when_controls_are_missing(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_fixture(path)
    subset = adata[[0, 2, 4], :].copy()
    subset.write_h5ad(path)
    metadata = H5adMetadataReader(path).read(
        categorical_obs_keys=["perturbation", "cell_type"]
    )

    try:
        LazySingleCellPerturbationWithControls.from_metadata(
            row_ids=np.arange(subset.n_obs),
            metadata=metadata,
            store=H5adMatrixStore(path),
            perturbation_key="perturbation",
            perturbation_combination_delimiter="+",
            perturbation_control_value="control",
            covariate_keys=["cell_type"],
            split_name="train",
        )
    except ValueError as exc:
        assert "No controls found" in str(exc)
    else:
        raise AssertionError("Expected missing controls to raise ValueError")


def test_lazy_dataset_preserves_missing_categorical_covariates(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_fixture(path)
    adata.obs["cell_type"] = pd.Categorical([None, None, "B", "B", "A", "A"])
    adata.write_h5ad(path)
    metadata = H5adMetadataReader(path).read(
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles"],
    )

    dataset, info = LazySingleCellPerturbationWithControls.from_metadata(
        row_ids=np.arange(adata.n_obs),
        metadata=metadata,
        store=H5adMatrixStore(path),
        perturbation_key="perturbation",
        perturbation_combination_delimiter="+",
        perturbation_control_value="control",
        covariate_keys=["cell_type"],
        smiles_key=None,
        split_name="train",
    )

    assert info["covariate_uniques"] == {"cell_type": ["", "B", "A"]}

    example = dataset[0]
    assert example.covariates == {"cell_type": ""}

    batch = dataset[[0, 1, 2]]
    np.testing.assert_array_equal(
        batch.covariates["cell_type"], np.array(["", "B", "A"], dtype=object)
    )


def test_lazy_controls_prefer_same_source_with_global_fallback() -> None:
    metadata = AnnDataMetadata(
        categorical_codes={
            "perturbation": np.array([1, 0, 2, 0, 0], dtype=np.int32),
            "cell_type": np.array([0, 0, 1, 1, 0], dtype=np.int32),
        },
        categorical_categories={
            "perturbation": np.array(["control", "drug_a", "drug_b"], dtype=object),
            "cell_type": np.array(["A", "B"], dtype=object),
        },
        obs_names=np.array(
            ["cell_0", "cell_1", "cell_2", "cell_3", "cell_4"],
            dtype=object,
        ),
        var_names=np.array(["g0", "g1"], dtype=object),
        n_obs=5,
        n_vars=2,
        extra={"source_ids": np.array([0, 0, 1, 0, 1], dtype=np.int64)},
    )

    dataset, _ = LazySingleCellPerturbationWithControls.from_metadata(
        row_ids=np.arange(5),
        metadata=metadata,
        store=None,  # type: ignore[arg-type]
        perturbation_key="perturbation",
        perturbation_combination_delimiter="+",
        perturbation_control_value="control",
        covariate_keys=["cell_type"],
        prefer_same_source_controls=True,
    )

    assert dataset._sample_control_index(0) == 0
    assert dataset._sample_control_index(1) == 1


def test_lazy_controls_reject_misaligned_source_ids() -> None:
    metadata = AnnDataMetadata(
        categorical_codes={
            "perturbation": np.array([1, 0], dtype=np.int32),
        },
        categorical_categories={
            "perturbation": np.array(["control", "drug_a"], dtype=object),
        },
        obs_names=np.array(["cell_0", "cell_1"], dtype=object),
        var_names=np.array(["g0", "g1"], dtype=object),
        n_obs=2,
        n_vars=2,
        extra={"source_ids": np.array([0], dtype=np.int64)},
    )

    try:
        LazySingleCellPerturbationWithControls.from_metadata(
            row_ids=np.arange(2),
            metadata=metadata,
            store=None,  # type: ignore[arg-type]
            perturbation_key="perturbation",
            perturbation_combination_delimiter="+",
            perturbation_control_value="control",
            prefer_same_source_controls=True,
        )
    except ValueError as exc:
        assert "metadata.extra['source_ids']" in str(exc)
    else:
        raise AssertionError("Expected misaligned source_ids to raise ValueError")


def test_metadata_table_is_the_only_smiles_source_and_aliases_resolve_to_canonical_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = AnnDataMetadata(
        categorical_codes={"perturbation": np.array([1, 0], dtype=np.int32)},
        categorical_categories={
            "perturbation": np.array(["control", "raw_dataset_label"], dtype=object)
        },
        non_categorical_values={"smiles": np.array([None, "WRONG"], dtype=object)},
        n_obs=2,
    )
    metadata_table = tmp_path / "drug_metadata_2.0.tsv"
    metadata_table.write_text(
        "name\taliases\tSMILES\n"
        "Canonical Drug\traw_dataset_label;secondary alias\tCO\n"
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", metadata_table)

    smiles_map = build_perturbation_smiles_map_from_metadata(
        metadata=metadata,
        perturbation_key="perturbation",
        smiles_key=None,
        delimiter="+",
        control_value="control",
    )

    assert smiles_map == {"raw_dataset_label": "CO"}


def test_metadata_aliases_return_the_table_index_as_canonical_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata_table = tmp_path / "drug_metadata_2.0.tsv"
    metadata_table.write_text(
        "name\taliases\tSMILES\n"
        "Canonical Drug\traw_dataset_label\tCO\n"
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", metadata_table)

    assert canonical_perturbation_names(["raw_dataset_label"]) == {
        "raw_dataset_label": "Canonical Drug"
    }


def test_metadata_table_prefers_exact_label_before_casefold_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata_table = tmp_path / "drug_metadata_2.0.tsv"
    metadata_table.write_text(
        "name\taliases\tSMILES\n"
        "Crizotinib\t\tRACEMIC\n"
        "crizotinib\t\t(R)-ENANTIOMER\n"
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", metadata_table)

    assert canonical_perturbation_names(["Crizotinib"]) == {
        "Crizotinib": "Crizotinib"
    }


def test_metadata_table_rejects_ambiguous_aliases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = AnnDataMetadata(
        categorical_codes={"perturbation": np.array([1], dtype=np.int32)},
        categorical_categories={"perturbation": np.array(["control", "shared alias"], dtype=object)},
        n_obs=1,
    )
    metadata_table = tmp_path / "drug_metadata_2.0.tsv"
    metadata_table.write_text(
        "name\taliases\tSMILES\n"
        "First Drug\tshared alias\tCO\n"
        "Second Drug\tshared alias\tCN\n"
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", metadata_table)

    with pytest.raises(ValueError, match="Ambiguous"):
        build_perturbation_smiles_map_from_metadata(
            metadata=metadata,
            perturbation_key="perturbation",
            smiles_key=None,
            delimiter="+",
            control_value="control",
        )


def test_build_perturbation_smiles_map_from_metadata_raises_when_both_sources_are_missing(
) -> None:
    metadata = AnnDataMetadata(
        categorical_codes={"perturbation": np.array([2, 0, 3, 1, 0], dtype=np.int32)},
        categorical_categories={
            "perturbation": np.array(
                ["control", "drug_heldout", "drug_train", "drug_missing"],
                dtype=object,
            )
        },
        non_categorical_values={
            "smiles": np.array(["CC", None, np.nan, "CCC", pd.NA], dtype=object)
        },
        n_obs=5,
    )

    with pytest.raises(ValueError, match="Unmatched perturbation"):
        build_perturbation_smiles_map_from_metadata(
            metadata=metadata,
            perturbation_key="perturbation",
            smiles_key="smiles",
            delimiter="+",
            control_value="control",
        )


def test_build_perturbation_smiles_map_uses_metadata_table_for_missing_obs_smiles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    metadata = AnnDataMetadata(
        categorical_codes={"perturbation": np.array([1, 0], dtype=np.int32)},
        categorical_categories={
            "perturbation": np.array(["control", "drug_missing"], dtype=object)
        },
        non_categorical_values={"smiles": np.array([None, None], dtype=object)},
        n_obs=2,
    )
    metadata_table = tmp_path / "drug_metadata_2.0.tsv"
    metadata_table.write_text(
        "name\taliases\tSMILES\n"
        "canonical_drug\tdrug_missing\tCO\n"
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", metadata_table)
    caplog.set_level("INFO", logger="smolpert.data.datasets.lazy_singlecell")

    smiles_map = build_perturbation_smiles_map_from_metadata(
        metadata=metadata,
        perturbation_key="perturbation",
        smiles_key="smiles",
        delimiter="+",
        control_value="control",
    )

    assert smiles_map == {"drug_missing": "CO"}


def test_build_perturbation_smiles_map_uses_metadata_table_when_obs_smiles_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = AnnDataMetadata(
        categorical_codes={"perturbation": np.array([1, 0], dtype=np.int32)},
        categorical_categories={
            "perturbation": np.array(["control", "drug_missing"], dtype=object)
        },
        n_obs=2,
    )
    metadata_table = tmp_path / "drug_metadata_2.0.tsv"
    metadata_table.write_text(
        "name\taliases\tSMILES\n"
        "drug_missing\t\tCO\n"
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", metadata_table)

    smiles_map = build_perturbation_smiles_map_from_metadata(
        metadata=metadata,
        perturbation_key="perturbation",
        smiles_key="smiles",
        delimiter="+",
        control_value="control",
    )

    assert smiles_map == {"drug_missing": "CO"}
