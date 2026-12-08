from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy import sparse
import pytest

from smolpert.data.modules import AnnDataLitModule


def test_compound_identity_compatibility_warns_for_changed_metadata_hash() -> None:
    from smolpert.data.compound_identity import warn_on_drug_metadata_mismatch

    trained = {"version": 1, "drug_metadata_sha256": "trained"}
    matching = {"version": 1, "drug_metadata_sha256": "trained"}
    changed = {"version": 1, "drug_metadata_sha256": "runtime"}
    before = (dict(trained), dict(matching), dict(changed))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_on_drug_metadata_mismatch(trained, matching)
    assert not caught

    with pytest.warns(UserWarning, match="runtime annotations may differ"):
        assert warn_on_drug_metadata_mismatch(trained, changed) is None
    assert (trained, matching, changed) == before


def test_compound_identity_compatibility_accepts_historical_missing_hash() -> None:
    from smolpert.data.compound_identity import warn_on_drug_metadata_mismatch

    historical = {"version": 1}
    runtime = {"version": 1, "drug_metadata_sha256": "runtime"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_on_drug_metadata_mismatch(historical, runtime)
    assert not caught


def test_compound_identity_compatibility_ignores_mode_mismatch() -> None:
    from smolpert.data.compound_identity import warn_on_drug_metadata_mismatch

    canonical = {"version": 1, "drug_metadata_sha256": "same"}
    for trained, runtime in [(canonical, {}), ({}, canonical)]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_on_drug_metadata_mismatch(trained, runtime)
        assert not caught


@pytest.mark.parametrize(
    ("trained", "runtime"),
    [
        (
            {"version": 1, "drug_metadata_sha256": "trained"},
            {"version": 2, "drug_metadata_sha256": "runtime"},
        ),
        (
            {
                "version": 1,
                "identity_policy": "strict",
                "drug_metadata_sha256": "trained",
            },
            {
                "version": 1,
                "identity_policy": "permissive",
                "drug_metadata_sha256": "runtime",
            },
        ),
    ],
)
def test_compound_identity_compatibility_ignores_historical_schema_fields(
    trained, runtime
) -> None:
    from smolpert.data.compound_identity import warn_on_drug_metadata_mismatch

    with pytest.warns(UserWarning, match="runtime annotations may differ"):
        warn_on_drug_metadata_mismatch(trained, runtime)


def test_compound_identity_schema_contains_only_metadata_hash() -> None:
    from smolpert.data.compound_identity import compound_identity_schema

    enabled = compound_identity_schema(True)
    assert set(enabled) == {"drug_metadata_sha256"}
    assert enabled["drug_metadata_sha256"]
    assert compound_identity_schema(False) == {}


def _write_source(path: Path, trametinib_label: str) -> list[str]:
    labels = [trametinib_label, trametinib_label, "Gefitinib", "Gefitinib"]
    doses = [10.0, 100.0, 10.0, 100.0]
    labels.extend(["control"] * 20)
    doses.extend([0.0] * 20)
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(labels),
            "cell_type": pd.Categorical(["A"] * len(labels)),
            "dose": doses,
        },
        index=[f"cell_{index}" for index in range(len(labels))],
    )
    ad.AnnData(
        X=sparse.csr_matrix(np.ones((len(labels), 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["g0", "g1"]),
    ).write_h5ad(path)
    return labels


def test_compound_aliases_are_one_heldout_identity_across_h5ads_and_doses(
    tmp_path: Path,
) -> None:
    alias = "Trametinib (GSK1120212)"
    first = tmp_path / "alias.h5ad"
    second = tmp_path / "canonical.h5ad"
    first_labels = _write_source(first, alias)
    second_labels = _write_source(second, "Trametinib")
    heldout_rows = np.asarray(
        [index for index, label in enumerate(first_labels) if label == alias]
        + [len(first_labels) + index for index, label in enumerate(second_labels) if label == "Trametinib"],
        dtype=np.int64,
    )
    splitter = OmegaConf.create(
        {
            "task": "holdout_specific_perturbations",
            "cache_name": "chemcpa_ood",
            "splitter_seed": 42,
            "covariate_keys": ["cell_type"],
            "heldout_perturbations": ["Trametinib"],
            "val_fraction": 0.1,
            "train_control_fraction": 0.8,
            "control_test_fraction": 0.1,
            "stratify_controls_by_covariate": True,
            "save": True,
            "output_path": str(tmp_path / "splits"),
        }
    )

    module = AnnDataLitModule(
        datapath=[first, second],
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        covariate_keys=["cell_type"],
        splitter=splitter,
        batch_size=2,
        evaluation=OmegaConf.create(
            {
                "split_value_to_evaluate": "test",
                "max_control_cells_per_covariate": 50,
                "allow_unseen_perturbations": True,
            }
        ),
        loading_mode="lazy",
        dose_key="dose",
        dose_unit="nM",
        canonicalize_perturbations=True,
    )

    np.testing.assert_array_equal(
        np.intersect1d(heldout_rows, module.test_dataset.row_ids), heldout_rows
    )
    assert not np.intersect1d(heldout_rows, module.train_dataset.row_ids).size
    if module.val_dataset is not None:
        assert not np.intersect1d(heldout_rows, module.val_dataset.row_ids).size
    requests = module.test_dataset.prediction_dataframe
    treated_requests = requests[requests["perturbation"] != "control"]
    assert treated_requests["perturbation"].astype(str).tolist() == [
        "Trametinib",
        "Trametinib",
    ]
    assert treated_requests["dose"].tolist() == [10.0, 100.0]
    assert "Trametinib" in module.train_context["pert_smiles_map"]
    assert alias not in module.train_context["pert_smiles_map"]


@pytest.fixture
def joint_inputs(tmp_path):
    paths = [tmp_path / "first.h5ad", tmp_path / "second.h5ad"]
    _write_source(paths[0], "Trametinib (GSK1120212)")
    _write_source(paths[1], "Trametinib")
    return {
        "datapath": paths,
        "add_controls": True,
        "perturbation_key": "perturbation",
        "perturbation_control_value": "control",
        "perturbation_combination_delimiter": "|",
        "covariate_keys": ["cell_type"],
        "splitter": OmegaConf.create({
            "task": "holdout_specific_perturbations", "cache_name": "chemcpa_ood",
            "splitter_seed": 42, "covariate_keys": ["cell_type"],
            "heldout_perturbations": ["Trametinib"], "val_fraction": 0.1,
            "train_control_fraction": 0.8, "control_test_fraction": 0.1,
            "stratify_controls_by_covariate": True, "save": True,
            "output_path": str(tmp_path / "splits"),
        }),
        "evaluation": OmegaConf.create({
            "split_value_to_evaluate": "test", "max_control_cells_per_covariate": 50,
            "allow_unseen_perturbations": True,
        }),
        "loading_mode": "lazy", "dose_key": "dose", "dose_unit": "nM",
        "canonicalize_perturbations": True, "profile_loading": True,
    }


def test_configured_holdout_alias_is_canonical_without_mutating_config(joint_inputs):
    splitter = joint_inputs["splitter"]
    splitter.heldout_perturbations = ["Trametinib (GSK1120212)"]
    before = OmegaConf.to_container(splitter, resolve=True)
    inputs = {key: value for key, value in joint_inputs.items() if key != "canonicalize_perturbations"}
    module = AnnDataLitModule(**inputs)
    np.testing.assert_array_equal(
        np.intersect1d(module.test_dataset.row_ids, [0, 1, 24, 25]), [0, 1, 24, 25]
    )
    assert OmegaConf.to_container(splitter, resolve=True) == before


@pytest.mark.parametrize("source_kind", ["multi", "single", "single.dotted"])
def test_canonical_cache_is_separate_and_changes_with_metadata(joint_inputs, monkeypatch, tmp_path, source_kind):
    import smolpert.data.datasets.lazy_singlecell as resolver
    if source_kind != "multi":
        path = joint_inputs["datapath"][0]
        if source_kind == "single.dotted":
            dotted = path.with_name("source.v1.h5ad")
            path.rename(dotted)
            path = dotted
        joint_inputs["datapath"] = [path]
    original_table = resolver.DRUG_METADATA_PATH.read_bytes()
    table = tmp_path / "metadata.tsv"
    table.write_bytes(original_table)
    monkeypatch.setattr(resolver, "DRUG_METADATA_PATH", table)
    split_dir = Path(joint_inputs["splitter"].output_path)
    legacy = dict(joint_inputs, canonicalize_perturbations=False)
    AnnDataLitModule(**legacy)
    old_bytes = {path: path.read_bytes() for path in split_dir.iterdir()}
    first = AnnDataLitModule(**joint_inputs)
    assert first.loading_profiler.cache_hit is False
    canonical_files = set(split_dir.iterdir()) - old_bytes.keys()
    assert canonical_files
    assert all("_canonical_" in path.name for path in canonical_files)
    assert all("_canonical_v1_" not in path.name for path in canonical_files)
    second = AnnDataLitModule(**joint_inputs)
    assert second.loading_profiler.cache_hit is True
    table.write_bytes(original_table + b"\n")
    third = AnnDataLitModule(**joint_inputs)
    assert third.loading_profiler.cache_hit is False
    assert set(split_dir.iterdir()) - old_bytes.keys() - canonical_files
    for path, contents in old_bytes.items():
        assert path.read_bytes() == contents


def test_original_labels_and_existing_provenance_survive_without_rewriting_inputs(joint_inputs):
    import hashlib
    paths = joint_inputs["datapath"]
    second = ad.read_h5ad(paths[1])
    original_second = second.obs["perturbation"].astype(str).to_numpy()
    existing = np.where(original_second == "control", "DMSO", original_second)
    second.obs["source_perturbation"] = pd.Categorical(existing)
    second.write_h5ad(paths[1])
    original_first = ad.read_h5ad(paths[0]).obs["perturbation"].astype(str).to_numpy()
    expected = np.concatenate([original_first, existing])
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    module = AnnDataLitModule(**joint_inputs)
    np.testing.assert_array_equal(
        module.test_dataset.metadata.non_categorical_values["source_perturbation"], expected
    )
    reference = module.test_dataset.reference_adata
    np.testing.assert_array_equal(
        reference.obs["source_perturbation"], expected[module.test_dataset.row_ids]
    )
    after = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    assert before == after


@pytest.mark.parametrize("mode", ["lazy", "eager"])
def test_default_mode_canonicalizes_alias_and_preserves_source_and_dose(joint_inputs, mode):
    alias = "Trametinib (GSK1120212)"
    joint_inputs["splitter"].heldout_perturbations = [alias]
    inputs = {
        key: value
        for key, value in joint_inputs.items()
        if key != "canonicalize_perturbations"
    }
    inputs.update(datapath=joint_inputs["datapath"][0], loading_mode=mode)
    module = AnnDataLitModule(**inputs)
    reference = module.test_dataset.reference_adata
    treated = reference.obs[reference.obs["perturbation"] != "control"]
    assert len(treated) == 2
    assert set(treated["perturbation"]) == {"Trametinib"}
    assert set(treated["source_perturbation"]) == {alias}
    assert set(treated["dose"]) == {10.0, 100.0}


@pytest.mark.parametrize("mode", ["lazy", "eager"])
def test_canonical_mode_uses_same_table_smiles_even_with_observation_column(joint_inputs, mode):
    from smolpert.data.datasets.lazy_singlecell import perturbation_smiles_from_metadata
    path = joint_inputs["datapath"][0]
    source = ad.read_h5ad(path)
    source.obs["smiles"] = "CC"
    source.write_h5ad(path)
    inputs = dict(joint_inputs, datapath=path, loading_mode=mode, smiles_key="smiles")
    module = AnnDataLitModule(**inputs)
    assert module.train_context["pert_smiles_map"] == perturbation_smiles_from_metadata(
        ["Trametinib", "Gefitinib"]
    )


@pytest.mark.parametrize("mode", ["lazy", "eager"])
def test_canonical_mode_rejects_combinations_before_splitting(joint_inputs, mode):
    path = joint_inputs["datapath"][0]
    _write_source(path, "Trametinib|Gefitinib")
    with pytest.raises(ValueError):
        AnnDataLitModule(**dict(joint_inputs, datapath=path, loading_mode=mode))


def test_native_prediction_preserves_requested_alias_and_control_provenance():
    from smolpert.modelcore.predict import _metadata_prediction_smiles_map
    from smolpert.data.datasets.population import Counterfactual
    requests = pd.DataFrame({
        "perturbation": ["Trametinib (GSK1120212)"], "cell_type": ["A"], "dose": [10.0],
    })
    smiles = _metadata_prediction_smiles_map(
        requests, perturbation_key="perturbation", perturbation_control_value="control",
        delimiter="|", preserve_source_names=True,
    )
    assert set(smiles) == {"Trametinib"}
    controls = ad.AnnData(
        X=sparse.csr_matrix(np.ones((2, 2), dtype=np.float32)),
        obs=pd.DataFrame({
            "perturbation": ["control", "control"], "cell_type": ["A", "A"],
            "dose": [0.0, 0.0], "source_perturbation": ["DMSO", "DMSO"],
        }, index=["c1", "c2"]),
    )
    dataset, _ = Counterfactual.from_anndata(
        controls, requests, "perturbation", perturbation_control_value="control",
        perturbation_combination_delimiter="|", covariate_keys=["cell_type"],
        dose_key="dose", dose_unit="nM",
    )
    batch, obs = dataset[0]
    assert batch.perturbations == [["Trametinib"], ["Trametinib"]]
    assert batch.doses_nm.tolist() == [10.0, 10.0]
    assert set(obs["requested_perturbation"]) == {"Trametinib (GSK1120212)"}
    assert set(obs["source_perturbation"]) == {"DMSO"}


@pytest.mark.parametrize("mode", ["lazy", "eager"])
@pytest.mark.parametrize("problem", ["unknown", "ambiguous", "missing_smiles"])
def test_canonical_loader_fails_closed_on_invalid_table_identity(joint_inputs, monkeypatch, tmp_path, mode, problem):
    import smolpert.data.datasets.lazy_singlecell as resolver
    path = joint_inputs["datapath"][0]
    labels = {"unknown": "Verteporfin", "ambiguous": "shared", "missing_smiles": "Trametinib"}
    _write_source(path, labels[problem])
    table = tmp_path / "resolver.tsv"
    smiles = "" if problem == "missing_smiles" else "CCC"
    table.write_text(
        "name\taliases\tSMILES\n"
        f"Trametinib\tTrametinib (GSK1120212);shared\t{smiles}\n"
        "Gefitinib\tshared\tCC\n"
    )
    monkeypatch.setattr(resolver, "DRUG_METADATA_PATH", table)
    messages = {"unknown": "Unmatched.*Verteporfin", "ambiguous": "Ambiguous.*shared", "missing_smiles": "Missing SMILES"}
    with pytest.raises(ValueError, match=messages[problem]):
        AnnDataLitModule(**dict(joint_inputs, datapath=path, loading_mode=mode))


def test_explicit_legacy_mode_keeps_historical_source_label_split(joint_inputs):
    module = AnnDataLitModule(**dict(joint_inputs, canonicalize_perturbations=False))
    assert {0, 1}.issubset(set(module.train_dataset.row_ids))
    assert {24, 25}.issubset(set(module.test_dataset.row_ids))
    assert not {0, 1}.intersection(module.test_dataset.row_ids)


@pytest.mark.parametrize("dose_aware", [False, True])
@pytest.mark.parametrize("canonical", [False, True])
@pytest.mark.parametrize("golden_label", ["Trametinib", "Trametinib (GSK1120212)"])
def test_deg_reference_identity_matches_default_canonical_mode(
    joint_inputs, tmp_path, dose_aware, canonical, golden_label,
):
    from smolpert.data.dose import _dose_condition_label
    from smolpert.modelcore.models.base import PerturbationModel

    class EvaluationModel(PerturbationModel):
        def predict(self, counterfactual_batch):
            return counterfactual_batch.gene_expression

    inputs = dict(joint_inputs)
    inputs.pop("canonicalize_perturbations")
    if not canonical:
        inputs["canonicalize_perturbations"] = False
    if not dose_aware:
        inputs.pop("dose_key")
        inputs.pop("dose_unit")
    module = AnnDataLitModule(**inputs)
    group = _dose_condition_label(golden_label, 10.0) if dose_aware else golden_label
    golden = tmp_path / "golden.csv"
    pd.DataFrame({
        "group": [group], "names": ["g0"], "rank": [1], "log2FoldChange": [1.0],
    }).to_csv(golden, index=False)
    assert module.evaluation is not None
    module.evaluation.evaluation_pipelines = []
    module.evaluation.save_dir = str(tmp_path / "eval")
    module.evaluation.deg_evaluation = {
        "enabled": True, "golden_truth_path": str(golden), "n_genes": 1, "top_ns": [1],
        **({"dose_key": "dose", "dose_unit": "nM"} if dose_aware else {}),
    }
    model = EvaluationModel(datamodule=module)
    if canonical and golden_label != "Trametinib":
        with pytest.raises(ValueError, match="canonical.*DEG|DEG.*canonical"):
            model.on_test_start()
        assert not (tmp_path / "eval/deg/metrics.csv").exists()
    else:
        model.on_test_start()
        assert model.deg_evaluator is not None and model.deg_evaluator.golden is not None
        assert model.deg_evaluator.golden["group"].tolist() == [group]


def test_canonical_mode_preserves_chemcpa_validation_policy_when_names_are_canonical(joint_inputs):
    _write_source(joint_inputs["datapath"][0], "Trametinib")
    legacy = AnnDataLitModule(**dict(joint_inputs, canonicalize_perturbations=False))
    canonical = AnnDataLitModule(**joint_inputs)
    for key in ["train_dataset", "val_dataset", "test_dataset"]:
        np.testing.assert_array_equal(getattr(legacy, key).row_ids, getattr(canonical, key).row_ids)


def test_lazy_counterfactual_output_keeps_control_source_provenance(joint_inputs):
    for path in joint_inputs["datapath"]:
        source = ad.read_h5ad(path)
        source.obs["source_perturbation"] = source.obs["perturbation"].astype(str).replace({"control": "DMSO"})
        source.write_h5ad(path)
    module = AnnDataLitModule(**joint_inputs)
    requests = module.test_dataset.prediction_dataframe
    index = requests.index[requests["perturbation"] == "Trametinib"][0]
    _, obs, reference = module.test_dataset[[int(index)]]
    assert set(obs["source_perturbation"]) == {"DMSO"}
    assert "source_perturbation" in reference.obs


@pytest.mark.parametrize("overlap", [False, True])
def test_disjoint_outer_inner_alias_lists_and_canonical_overlap(joint_inputs, overlap):
    path = joint_inputs["datapath"][0]
    source = ad.read_h5ad(path)
    extra = source[[2, 3]].copy()
    extra.obs["perturbation"] = pd.Categorical(["Dacinostat (LAQ824)"] * 2)
    extra.obs_names = ["extra_1", "extra_2"]
    ad.concat([source, extra], merge="same").write_h5ad(path)
    splitter = joint_inputs["splitter"]
    splitter.task = "sciplex3_holdout_perturbation_disjoint"
    splitter.outer_test_perturbations = ["Trametinib (GSK1120212)"]
    splitter.inner_validation_perturbations = ["Trametinib" if overlap else "Dacinostat (LAQ824)"]
    before = OmegaConf.to_container(splitter, resolve=True)
    inputs = dict(joint_inputs, datapath=path)
    if overlap:
        with pytest.raises(ValueError, match="overlap"):
            AnnDataLitModule(**inputs)
    else:
        module = AnnDataLitModule(**inputs)
        assert set(module.train_context["perturbation_uniques"]) == {"Gefitinib"}
        assert set(module.val_dataset.perturbation_uniques) == {"Dacinostat"}
        assert set(module.test_dataset.reference_adata.obs["perturbation"]) == {"Trametinib", "control"}
    assert OmegaConf.to_container(splitter, resolve=True) == before
