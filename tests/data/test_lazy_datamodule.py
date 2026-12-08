from __future__ import annotations

import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy import sparse

import smolpert.data.datasets.lazy_singlecell as lazy_singlecell
from smolpert.data.datasets.lazy_singlecell import LazyCounterfactualWithReference
from smolpert.data.datasets.lazy_singlecell import LazySingleCellPerturbation
from smolpert.data.datasets.population import unique_perturbation_dataframe
from smolpert.data.split_cache import SplitCacheMismatchError
from smolpert.data.types import Batch

from smolpert.data.modules import AnnDataLitModule


@pytest.fixture(autouse=True)
def _authoritative_drug_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata_table = tmp_path / "drug_metadata_2.0.tsv"
    metadata_table.write_text(
        "name\taliases\tSMILES\tdataset\n"
        "drug_a\t\tCC\tsciplex3\n"
        "drug_b\t\tCCC\tsciplex3\n"
        "drug_train\t\tCC\tsciplex3\n"
        "drug_heldout\t\tCCC\tsciplex3\n"
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", metadata_table)


def _write_fixture(path: Path) -> None:
    perturbations = ["drug_a"] * 6 + ["drug_b"] * 6 + ["control"] * 12
    cell_types = ["A"] * 6 + ["B"] * 6 + ["A"] * 6 + ["B"] * 6
    smiles = ["CC"] * 6 + ["CCC"] * 6 + [None] * 12
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(perturbations),
            "cell_type": pd.Categorical(cell_types),
            "replicate": pd.Categorical(["r1"] * 24),
            "smiles": smiles,
        },
        index=[f"cell_{i}" for i in range(24)],
    )
    x = sparse.csr_matrix(np.arange(24 * 4, dtype=np.float32).reshape(24, 4))
    ad.AnnData(
        X=x,
        obs=obs,
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(4)]),
    ).write_h5ad(path)


def _splitter(tmp_path: Path):
    return OmegaConf.create(
        {
            "task": "random_stratified",
            "splitter_seed": 42,
            "covariate_keys": ["perturbation"],
            "train_fraction": 0.5,
            "val_fraction": 0.25,
            "train_control_fraction": 0.8,
            "save": True,
            "output_path": str(tmp_path / "splits"),
        }
    )


def _evaluation():
    return OmegaConf.create(
        {
            "split_value_to_evaluate": "val",
            "max_control_cells_per_covariate": 10,
            "chunk_size": 2,
            "allow_unseen_perturbations": True,
        }
    )


def test_lazy_datamodule_does_not_call_full_scanpy_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=_splitter(tmp_path),
        batch_size=2,
        num_workers=0,
        transform=None,
        collate=None,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
        profile_loading=True,
        profile_loading_batches=1,
    )

    batch = next(iter(datamodule.train_dataloader()))
    assert batch.gene_expression.shape[0] == 2
    assert datamodule.loading_profiler.cache_hit is False
    assert (tmp_path / "splits").exists()


def test_lazy_datamodule_uses_observation_smiles_without_metadata_table(
    tmp_path: Path,
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=_splitter(tmp_path),
        batch_size=2,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert datamodule.train_context["pert_smiles_map"] == {"drug_a": "CC", "drug_b": "CCC"}


def test_unique_perturbation_dataframe_accepts_missing_smiles_column() -> None:
    dataframe = unique_perturbation_dataframe(
        ad.AnnData(
            X=sparse.csr_matrix((2, 1)),
            obs=pd.DataFrame({"perturbation": ["drug_a", "control"], "cell_type": ["A", "A"]}),
        ),
        perturbation_key="perturbation",
        smiles_key=None,
        covariate_keys=["cell_type"],
    )

    assert dataframe.columns.tolist() == ["perturbation", "cell_type"]


def test_lazy_datamodule_uses_observation_smiles_instead_of_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    def fail_metadata_hydration(*args, **kwargs):
        raise AssertionError("observation SMILES must not trigger metadata hydration")

    monkeypatch.setattr(
        "smolpert.data.modules.build_perturbation_smiles_map_from_metadata",
        fail_metadata_hydration,
    )
    AnnDataLitModule(
        canonicalize_perturbations=False,
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=_splitter(tmp_path),
        batch_size=2,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )


def test_lazy_datamodule_uses_authoritative_metadata_when_smiles_are_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)
    captured = {}

    def hydrate(*args, **kwargs):
        captured["called"] = True
        return {"drug_a": "CC", "drug_b": "CCC"}

    monkeypatch.setattr(
        "smolpert.data.modules.build_perturbation_smiles_map_from_metadata", hydrate
    )
    AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key=None,
        covariate_keys=[],
        splitter=_splitter(tmp_path),
        batch_size=2,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert captured == {"called": True}


def test_lazy_datamodule_test_dataset_preserves_counterfactual_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=_splitter(tmp_path),
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert isinstance(datamodule.test_dataset.reference_adata, ad.AnnData)

    batch_tuple = next(iter(datamodule.test_dataloader()))

    assert isinstance(batch_tuple, tuple)
    assert len(batch_tuple) == 3
    assert isinstance(batch_tuple[0], Batch)
    assert isinstance(batch_tuple[1], pd.DataFrame)
    assert isinstance(batch_tuple[2], ad.AnnData)


def test_lazy_datamodule_without_splitter_still_provides_test_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=None,
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert datamodule.test_dataset is not None
    assert isinstance(datamodule.test_dataset.reference_adata, ad.AnnData)


def test_lazy_datamodule_supports_add_controls_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=False,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=None,
        batch_size=24,
        num_workers=0,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert isinstance(datamodule.train_dataset, LazySingleCellPerturbation)
    assert len(datamodule.train_dataset) == 24

    batch = datamodule.train_dataset[np.arange(len(datamodule.train_dataset))]

    assert batch.controls is None
    assert [] in batch.perturbations


def test_lazy_datamodule_supports_add_controls_false_with_splitter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=False,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=_splitter(tmp_path),
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert isinstance(datamodule.val_dataset, LazySingleCellPerturbation)
    assert isinstance(datamodule.test_dataset, LazyCounterfactualWithReference)
    assert np.array_equal(
        datamodule.test_dataset.row_ids,
        datamodule.val_dataset.row_ids,
    )

    batch_tuple = next(iter(datamodule.test_dataloader()))

    assert isinstance(batch_tuple, tuple)
    assert len(batch_tuple) == 3
    assert isinstance(batch_tuple[0], Batch)
    assert isinstance(batch_tuple[1], pd.DataFrame)
    assert isinstance(batch_tuple[2], ad.AnnData)


def test_lazy_datamodule_embedding_width_is_none_without_embeddings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=False,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=None,
        batch_size=24,
        num_workers=0,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert datamodule.embedding_width is None


def test_lazy_deg_evaluation_does_not_require_counts_layer(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)
    evaluation = _evaluation()
    evaluation.deg_evaluation = {"enabled": True, "sample_key": "replicate"}

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=_splitter(tmp_path),
        batch_size=2,
        evaluation=evaluation,
        loading_mode="lazy",
    )

    assert datamodule.test_dataset is not None
    assert datamodule.test_dataset.raw_counts_layer is None


def test_lazy_datamodule_rejects_unsupported_use_counts(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    with pytest.raises(ValueError, match="use_counts=True"):
        AnnDataLitModule(
            datapath=path,
            add_controls=True,
            perturbation_key="perturbation",
            perturbation_control_value="control",
            covariate_keys=[],
            splitter=_splitter(tmp_path),
            batch_size=2,
            evaluation=_evaluation(),
            use_counts=True,
            loading_mode="lazy",
        )


def test_lazy_datamodule_rejects_embedding_key(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    with pytest.raises(ValueError, match="embedding_key"):
        AnnDataLitModule(
            datapath=path,
            add_controls=True,
            perturbation_key="perturbation",
            perturbation_control_value="control",
            covariate_keys=[],
            splitter=_splitter(tmp_path),
            batch_size=2,
            evaluation=_evaluation(),
            embedding_key="X_embedding",
            loading_mode="lazy",
        )


def test_lazy_datamodule_regenerates_stale_split_cache(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)
    splitter = _splitter(tmp_path)
    evaluation = _evaluation()

    first = AnnDataLitModule(
        canonicalize_perturbations=False,
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=splitter,
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=evaluation,
        loading_mode="lazy",
        profile_loading=True,
        profile_loading_batches=1,
    )

    cache_base = tmp_path / "splits" / "fixture_random_stratified_42"
    assert first.loading_profiler.cache_hit is False
    assert cache_base.with_suffix(".npz").exists()
    assert cache_base.with_suffix(".json").exists()

    original_train_rows = first.train_dataset.row_ids.copy()
    path.touch()

    second = AnnDataLitModule(
        canonicalize_perturbations=False,
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=splitter,
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=evaluation,
        loading_mode="lazy",
        profile_loading=True,
        profile_loading_batches=1,
    )

    assert second.loading_profiler.cache_hit is False
    np.testing.assert_array_equal(second.train_dataset.row_ids, original_train_rows)


def test_lazy_datamodule_cache_identity_ignores_regeneration_policy(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)
    splitter = _splitter(tmp_path)
    evaluation = _evaluation()

    first = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=splitter,
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=evaluation,
        loading_mode="lazy",
    )

    splitter.regenerate_on_mismatch = False
    second = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=splitter,
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=evaluation,
        loading_mode="lazy",
    )

    assert first.loading_profiler.cache_hit is False
    assert second.loading_profiler.cache_hit is True


def test_lazy_datamodule_can_reject_stale_split_cache(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)
    splitter = _splitter(tmp_path)
    splitter.regenerate_on_mismatch = False
    evaluation = _evaluation()

    AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=splitter,
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=evaluation,
        loading_mode="lazy",
    )

    path.touch()

    with pytest.raises(SplitCacheMismatchError, match="split cache metadata mismatch"):
        AnnDataLitModule(
            datapath=path,
            add_controls=True,
            perturbation_key="perturbation",
            perturbation_control_value="control",
            smiles_key="smiles",
            covariate_keys=[],
            splitter=splitter,
            batch_size=2,
            num_workers=0,
            batch_sample=True,
            evaluation=evaluation,
            loading_mode="lazy",
        )


def test_lazy_datamodule_uses_observation_smiles_for_heldout_perturbations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.h5ad"
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(
                ["drug_train", "control", "drug_heldout", "control"]
            ),
            "cell_type": pd.Categorical(["A", "A", "A", "A"]),
            "smiles": ["CC", None, "CCC", None],
        },
        index=[f"cell_{i}" for i in range(4)],
    )
    x = sparse.csr_matrix(np.arange(4 * 4, dtype=np.float32).reshape(4, 4))
    ad.AnnData(
        X=x,
        obs=obs,
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(4)]),
    ).write_h5ad(path)

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    def split_dataset(**kwargs):
        return {
            "train": np.array([0, 1], dtype=np.int64),
            "val": np.array([], dtype=np.int64),
            "test": np.array([2, 3], dtype=np.int64),
        }

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)
    monkeypatch.setattr(
        "smolpert.data.modules.datasplitter.PerturbationDataSplitter.split_dataset",
        split_dataset,
    )

    datamodule = AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=["cell_type"],
        splitter=_splitter(tmp_path),
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert datamodule.train_context["perturbation_uniques"] == ["drug_train"]
    assert datamodule.train_context["pert_smiles_map"] == {
        "drug_train": "CC",
        "drug_heldout": "CCC",
    }


def test_lazy_datamodule_accepts_multiple_h5ad_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"

    def write_source(path: Path, _source_label: str) -> None:
        obs = pd.DataFrame(
            {
                "perturbation": pd.Categorical(["drug_a", "control"]),
                "cell_type": pd.Categorical(["A", "A"]),
                "smiles": ["CC", None],
            },
            index=["duplicate", "duplicate"],
        )
        x = sparse.csr_matrix(np.arange(8, dtype=np.float32).reshape(2, 4))
        ad.AnnData(
            X=x,
            obs=obs,
            var=pd.DataFrame(index=[f"gene_{i}" for i in range(4)]),
        ).write_h5ad(path)

    write_source(first, "a")
    write_source(second, "b")

    def fail_read_h5ad(*args, **kwargs):
        raise AssertionError("lazy setup must not call scanpy.read_h5ad")

    monkeypatch.setattr("smolpert.data.modules.sc.read_h5ad", fail_read_h5ad)

    datamodule = AnnDataLitModule(
        datapath=[first, second],
        add_controls=True,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=["cell_type"],
        splitter=None,
        batch_size=2,
        num_workers=0,
        batch_sample=True,
        evaluation=_evaluation(),
        loading_mode="lazy",
    )

    assert len(datamodule.train_dataset) == 2
    assert datamodule.train_dataset.cell_ids == [
        "source_0:duplicate",
        "source_1:duplicate",
    ]
    batch = datamodule.train_dataset[[0, 1]]
    assert batch.gene_expression.shape == (2, 4)
    assert batch.controls.shape == (2, 4)


def test_lazy_split_cache_base_uses_deterministic_multi_file_stem(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"
    splitter = _splitter(tmp_path)
    module = AnnDataLitModule.__new__(AnnDataLitModule)

    expected_digest = hashlib.sha256()
    for path in [first, second]:
        expected_digest.update(str(path).encode("utf-8"))
        expected_digest.update(b"\0")
    expected_base = (
        tmp_path
        / "splits"
        / f"multi_{expected_digest.hexdigest()[:12]}_random_stratified_42"
    )

    assert module._lazy_split_cache_base([first, second], splitter) == expected_base
    assert module._lazy_split_cache_base([first, second], splitter).name.startswith(
        "multi_"
    )
    assert module._lazy_split_cache_base([second, first], splitter) != expected_base


def test_lazy_multifile_split_cache_preserves_all_global_rows(tmp_path: Path) -> None:
    paths = [tmp_path / "a.h5ad", tmp_path / "b.h5ad"]
    for path in paths:
        _write_fixture(path)
    splitter = _splitter(tmp_path)
    splitter.train_fraction = 0.5
    splitter.val_fraction = 0.25
    splitter.save = True
    evaluation = _evaluation()
    evaluation.split_value_to_evaluate = "test"

    datamodule = AnnDataLitModule(
        datapath=paths,
        add_controls=False,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=splitter,
        batch_size=4,
        num_workers=0,
        batch_sample=True,
        evaluation=evaluation,
        loading_mode="lazy",
        profile_loading=True,
        profile_loading_batches=1,
    )

    train_rows = datamodule.train_dataset.row_ids
    val_rows = (
        np.array([], dtype=np.int64)
        if datamodule.val_dataset is None
        else datamodule.val_dataset.row_ids
    )
    test_rows = datamodule.test_dataset.row_ids
    split_row_ids = [train_rows, val_rows, test_rows]
    all_split_rows = np.concatenate(split_row_ids)
    observed_rows = np.unique(all_split_rows)

    assert len(all_split_rows) == 48
    np.testing.assert_array_equal(observed_rows, np.arange(48, dtype=np.int64))
    assert datamodule.loading_profiler.cache_hit is False

    first_train_rows = datamodule.train_dataset.row_ids.copy()
    first_val_rows = (
        None if datamodule.val_dataset is None else datamodule.val_dataset.row_ids.copy()
    )
    first_test_rows = datamodule.test_dataset.row_ids.copy()

    second = AnnDataLitModule(
        datapath=paths,
        add_controls=False,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        smiles_key="smiles",
        covariate_keys=[],
        splitter=splitter,
        batch_size=4,
        num_workers=0,
        batch_sample=True,
        evaluation=evaluation,
        loading_mode="lazy",
        profile_loading=True,
        profile_loading_batches=1,
    )

    assert second.loading_profiler.cache_hit is True
    np.testing.assert_array_equal(second.train_dataset.row_ids, first_train_rows)
    if first_val_rows is None:
        assert second.val_dataset is None
    else:
        assert second.val_dataset is not None
        np.testing.assert_array_equal(second.val_dataset.row_ids, first_val_rows)
    np.testing.assert_array_equal(second.test_dataset.row_ids, first_test_rows)


def test_lazy_split_cache_base_uses_explicit_cache_name(tmp_path: Path) -> None:
    module = object.__new__(AnnDataLitModule)
    splitter = OmegaConf.create(
        {
            "task": "holdout_specific_perturbations",
            "cache_name": "chemcpa_ood",
            "splitter_seed": 42,
            "save": True,
            "output_path": str(tmp_path / "splits"),
        }
    )

    assert module._lazy_split_cache_base(tmp_path / "sciplex.h5ad", splitter).name == (
        "sciplex_chemcpa_ood_42"
    )
