from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from smolpert.data.cache import AnnDataFileFingerprint
from smolpert.data.multi_h5ad_metadata import _manifest_fingerprint
from smolpert.data.multi_h5ad_metadata import read_multi_h5ad_metadata
from smolpert.data.source_manifest import H5adSource, SourceManifest


def _write_fixture(
    path: Path,
    perturbation_categories: list[str],
    values: list[str | None],
) -> None:
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(values, categories=perturbation_categories),
            "cell_type": pd.Categorical(["A", "B"]),
            "smiles": ["CC" if values[0] != "control" else None, None],
        },
        index=["duplicate_cell", "duplicate_cell"],
    )
    x = sparse.csr_matrix(np.arange(4, dtype=np.float32).reshape(2, 2))
    ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=["g0", "g1"])).write_h5ad(path)


def test_multi_h5ad_metadata_recodes_categories_and_preserves_sources(
    tmp_path: Path,
) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"
    _write_fixture(first, ["control", "drug_a", "drug_b"], ["drug_a", "control"])
    _write_fixture(second, ["drug_b", "control", "drug_a"], ["drug_b", "control"])

    metadata, manifest = read_multi_h5ad_metadata(
        [first, second],
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles"],
    )

    assert manifest.n_obs == 4
    assert metadata.n_obs == 4
    assert metadata.var_names.tolist() == ["g0", "g1"]
    assert metadata.obs_names.tolist() == [
        "source_0:duplicate_cell",
        "source_0:duplicate_cell",
        "source_1:duplicate_cell",
        "source_1:duplicate_cell",
    ]
    assert metadata.categorical_categories["perturbation"].tolist() == [
        "control",
        "drug_a",
        "drug_b",
    ]
    labels = [
        metadata.categorical_categories["perturbation"][code]
        for code in metadata.categorical_codes["perturbation"]
    ]
    assert labels == ["drug_a", "control", "drug_b", "control"]
    assert metadata.extra["source_manifest"] == manifest.to_dict()
    assert metadata.extra["source_ids"].tolist() == [0, 0, 1, 1]
    assert metadata.extra["local_row_ids"].tolist() == [0, 1, 0, 1]


def test_multi_h5ad_metadata_preserves_missing_categorical_codes(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"
    _write_fixture(first, ["control", "drug_a", "drug_b"], ["drug_a", None])
    _write_fixture(second, ["control", "drug_a", "drug_b"], ["drug_b", "control"])

    metadata, _ = read_multi_h5ad_metadata(
        [first, second],
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles"],
    )

    assert metadata.categorical_categories["perturbation"].tolist() == [
        "control",
        "drug_a",
        "drug_b",
    ]
    assert metadata.categorical_codes["perturbation"].tolist() == [1, -1, 2, 0]


def test_multi_h5ad_metadata_preserves_single_source_obs_names(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    _write_fixture(first, ["control", "drug_a", "drug_b"], ["drug_a", "control"])

    metadata, manifest = read_multi_h5ad_metadata(
        first,
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles"],
    )

    assert manifest.n_obs == 2
    assert len(manifest.sources) == 1
    assert metadata.obs_names.tolist() == ["duplicate_cell", "duplicate_cell"]
    assert metadata.extra["source_manifest"] == manifest.to_dict()
    assert metadata.extra["source_ids"].tolist() == [0, 0]
    assert metadata.extra["local_row_ids"].tolist() == [0, 1]


def test_manifest_fingerprint_distinguishes_source_metadata_states() -> None:
    fingerprint_a0 = AnnDataFileFingerprint(
        path="a.h5ad",
        size_bytes=1,
        mtime_ns=5,
        n_obs=2,
        n_vars=2,
        var_names_hash="shared-hash",
    )
    fingerprint_a1 = AnnDataFileFingerprint(
        path="b.h5ad",
        size_bytes=3,
        mtime_ns=7,
        n_obs=2,
        n_vars=2,
        var_names_hash="shared-hash",
    )
    fingerprint_b0 = AnnDataFileFingerprint(
        path="a.h5ad",
        size_bytes=2,
        mtime_ns=6,
        n_obs=2,
        n_vars=2,
        var_names_hash="shared-hash",
    )
    fingerprint_b1 = AnnDataFileFingerprint(
        path="b.h5ad",
        size_bytes=2,
        mtime_ns=7,
        n_obs=2,
        n_vars=2,
        var_names_hash="shared-hash",
    )

    manifest_a = SourceManifest(
        sources=[
            H5adSource(0, "a.h5ad", fingerprint_a0, 2, 2, ["g0", "g1"], 0, {}),
            H5adSource(1, "b.h5ad", fingerprint_a1, 2, 2, ["g0", "g1"], 2, {}),
        ],
        n_obs=4,
        n_vars=2,
        var_names=["g0", "g1"],
    )
    manifest_b = SourceManifest(
        sources=[
            H5adSource(0, "a.h5ad", fingerprint_b0, 2, 2, ["g0", "g1"], 0, {}),
            H5adSource(1, "b.h5ad", fingerprint_b1, 2, 2, ["g0", "g1"], 2, {}),
        ],
        n_obs=4,
        n_vars=2,
        var_names=["g0", "g1"],
    )

    assert _manifest_fingerprint(manifest_a) != _manifest_fingerprint(manifest_b)
