from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from smolpert.data.datasets.prediction_metadata import (
    build_prediction_obs,
    prepare_prediction_metadata,
    validate_prediction_smiles_map,
)


def _adata(obs: pd.DataFrame) -> ad.AnnData:
    return ad.AnnData(X=np.ones((len(obs), 3)), obs=obs, var=pd.DataFrame(index=["g1", "g2", "g3"]))


def test_non_default_metadata_is_preserved_without_hardcoded_labels() -> None:
    inference = _adata(pd.DataFrame({"perturbation": ["vehicle"], "cell_type": ["A549"]}, index=["cell-a"]))
    pred = pd.DataFrame({"perturbation": ["drug-a"], "cell_type": ["A549"]})

    control, pred_out = prepare_prediction_metadata(
        inference,
        pred,
        perturbation_key="perturbation",
        perturbation_control_value="vehicle",
        covariate_keys=["cell_type"],
        use_all_cells=False,
        inference_dataset_path="input.h5ad",
    )

    assert control.obs["perturbation"].tolist() == ["vehicle"]
    assert control.obs["cell_type"].tolist() == ["A549"]
    assert pred_out["cell_type"].tolist() == ["A549"]


def test_use_all_cells_false_requires_matching_control() -> None:
    inference = _adata(pd.DataFrame({"perturbation": ["treated"], "cell_type": ["A549"]}))
    pred = pd.DataFrame({"perturbation": ["drug-a"], "cell_type": ["A549"]})

    with pytest.raises(ValueError, match="perturbation.*vehicle.*input.h5ad"):
        prepare_prediction_metadata(
            inference,
            pred,
            perturbation_key="perturbation",
            perturbation_control_value="vehicle",
            covariate_keys=["cell_type"],
            use_all_cells=False,
            inference_dataset_path="input.h5ad",
        )


def test_use_all_cells_true_keeps_all_inference_rows() -> None:
    inference = _adata(pd.DataFrame({"perturbation": ["treated", "vehicle"], "cell_type": ["A549", "A549"]}))
    pred = pd.DataFrame({"perturbation": ["drug-a"], "cell_type": ["A549"]})

    control, _ = prepare_prediction_metadata(
        inference,
        pred,
        perturbation_key="perturbation",
        perturbation_control_value="vehicle",
        covariate_keys=["cell_type"],
        use_all_cells=True,
        inference_dataset_path=None,
    )

    assert control.n_obs == 2


def test_d05_omitted_prediction_covariate_expands_from_inference_obs() -> None:
    inference = _adata(
        pd.DataFrame(
            {"perturbation": ["vehicle", "vehicle"], "cell_type": ["A549", "MCF10A"]},
            index=["cell-a", "cell-b"],
        )
    )
    pred = pd.DataFrame({"perturbation": ["drug-a"]})

    control, pred_out = prepare_prediction_metadata(
        inference,
        pred,
        perturbation_key="perturbation",
        perturbation_control_value="vehicle",
        covariate_keys=["cell_type"],
        use_all_cells=False,
        inference_dataset_path="input.h5ad",
    )

    assert control.obs["cell_type"].tolist() == ["A549", "MCF10A"]
    assert pred_out[["perturbation", "cell_type"]].to_dict("records") == [
        {"perturbation": "drug-a", "cell_type": "A549"},
        {"perturbation": "drug-a", "cell_type": "MCF10A"},
    ]


def test_missing_covariate_fills_from_single_prediction_value() -> None:
    inference = _adata(pd.DataFrame({"perturbation": ["vehicle"]}, index=["cell-a"]))
    pred = pd.DataFrame({"perturbation": ["drug-a", "drug-b"], "cell_type": ["A549", "A549"]})

    control, _ = prepare_prediction_metadata(
        inference,
        pred,
        perturbation_key="perturbation",
        perturbation_control_value="vehicle",
        covariate_keys=["cell_type"],
        use_all_cells=False,
        inference_dataset_path=None,
    )

    assert control.obs["cell_type"].tolist() == ["A549"]


def test_missing_covariate_with_multiple_prediction_values_fails() -> None:
    inference = _adata(pd.DataFrame({"perturbation": ["vehicle"]}))
    pred = pd.DataFrame({"perturbation": ["drug-a", "drug-b"], "cell_type": ["A549", "MCF10A"]})

    with pytest.raises(ValueError, match="cell_type.*A549.*MCF10A"):
        prepare_prediction_metadata(
            inference,
            pred,
            perturbation_key="perturbation",
            perturbation_control_value="vehicle",
            covariate_keys=["cell_type"],
            use_all_cells=False,
            inference_dataset_path=None,
        )


def test_d05_build_prediction_obs_preserves_omitted_covariate_from_source() -> None:
    source = pd.DataFrame({"cell_type": ["A549"], "batch": ["b1"]}, index=["cell-a"])
    pred = pd.DataFrame({"perturbation": ["drug-a"]})

    obs = build_prediction_obs(source, pred, perturbation_key="perturbation", covariate_keys=["cell_type"])

    assert obs.index.tolist() == ["cell-a|drug-a|cell_type=A549"]
    assert "source_cell_type" not in obs
    assert obs.loc[obs.index[0], "cell_type"] == "A549"
    assert obs.loc[obs.index[0], "perturbation"] == "drug-a"
    assert "prediction_request_id" not in obs


def test_d06_build_prediction_obs_preserves_source_when_covariate_overrides() -> None:
    source = pd.DataFrame({"cell_type": ["A549"], "batch": ["b1"]}, index=["cell-a"])
    pred = pd.DataFrame({"perturbation": ["drug-a"], "cell_type": ["MCF10A"]})

    obs = build_prediction_obs(source, pred, perturbation_key="perturbation", covariate_keys=["cell_type"])

    assert obs.index.tolist() == ["cell-a|drug-a|cell_type=MCF10A"]
    assert obs.loc[obs.index[0], "source_cell_type"] == "A549"
    assert obs.loc[obs.index[0], "cell_type"] == "MCF10A"


def test_duplicate_composite_indexes_get_deterministic_suffixes() -> None:
    source = pd.DataFrame({"cell_type": ["A549", "A549"]}, index=["cell-a", "cell-a"])
    pred = pd.DataFrame({"perturbation": ["drug-a", "drug-a"], "cell_type": ["A549", "A549"]})

    obs = build_prediction_obs(source, pred, perturbation_key="perturbation", covariate_keys=["cell_type"])

    assert obs.index.tolist() == [
        "cell-a|drug-a|cell_type=A549",
        "cell-a|drug-a|cell_type=A549__1",
    ]


def test_requested_covariate_without_matching_controls_fails() -> None:
    inference = _adata(pd.DataFrame({"perturbation": ["vehicle"], "cell_type": ["A549"]}))
    pred = pd.DataFrame({"perturbation": ["drug-a"], "cell_type": ["MCF10A"]})

    with pytest.raises(ValueError, match="cell_type=MCF10A"):
        prepare_prediction_metadata(
            inference,
            pred,
            perturbation_key="perturbation",
            perturbation_control_value="vehicle",
            covariate_keys=["cell_type"],
            use_all_cells=False,
            inference_dataset_path=None,
        )


def test_conflicting_smiles_are_disambiguated_with_stars() -> None:
    pred = pd.DataFrame({"perturbation": ["drug-a", "drug-a", "drug-a"], "smiles": ["CCO", "CCC", "CCC"]})

    assert validate_prediction_smiles_map(
        pred,
        perturbation_key="perturbation",
        smiles_key="smiles",
        perturbation_control_value="vehicle",
        delimiter="|",
    ) == {"drug-a": "CCO", "drug-a*": "CCC"}
    assert pred["perturbation"].tolist() == ["drug-a", "drug-a*", "drug-a*"]


def test_checkpoint_smiles_conflict_is_disambiguated_with_star() -> None:
    pred = pd.DataFrame({"perturbation": ["Valproic"], "smiles": ["CCCC(CCC)C(=O)[O-].[Na+]" ]})

    assert validate_prediction_smiles_map(
        pred,
        perturbation_key="perturbation",
        smiles_key="smiles",
        perturbation_control_value="vehicle",
        delimiter="|",
        known_smiles_map={"Valproic": "CCCC(CCC)C(=O)[O-].[Na"},
    ) == {"Valproic*": "CCCC(CCC)C(=O)[O-].[Na+]"}
    assert pred["perturbation"].tolist() == ["Valproic*"]


def test_matching_duplicate_smiles_pass() -> None:
    pred = pd.DataFrame({"perturbation": ["drug-a", "drug-a"], "smiles": ["CCO", "CCO"]})

    assert validate_prediction_smiles_map(
        pred,
        perturbation_key="perturbation",
        smiles_key="smiles",
        perturbation_control_value="vehicle",
        delimiter="+",
    ) == {"drug-a": "CCO"}


def test_single_perturbation_smiles_may_contain_delimiter() -> None:
    smiles = "CC[N+](C)(C)C"
    pred = pd.DataFrame({"perturbation": ["Venetoclax"], "smiles": [smiles]})

    assert validate_prediction_smiles_map(
        pred,
        perturbation_key="perturbation",
        smiles_key="smiles",
        perturbation_control_value="vehicle",
        delimiter="+",
    ) == {"Venetoclax": smiles}
