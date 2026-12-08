from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from smolpert.data.cache import GlobalAnnDataMetadataCache
from smolpert.data.h5ad_metadata import H5adMetadataReader


def _write_fixture(path: Path) -> ad.AnnData:
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(["drug_a", "control", "drug_b", "control"]),
            "cell_type": pd.Categorical(["A", "A", None, "B"]),
            "smiles": ["CC", None, "CCC", None],
            "dose": [1.0, 0.0, 2.0, 0.0],
            "numeric_value": [1.0, np.nan, 2.5, 0.0],
        },
        index=["cell_0", "cell_1", "cell_2", "cell_3"],
    )
    var = pd.DataFrame(index=["gene_0", "gene_1", "gene_2"])
    adata = ad.AnnData(X=sparse.csr_matrix(np.arange(12).reshape(4, 3)), obs=obs, var=var)
    adata.write_h5ad(path)
    return adata


def test_h5ad_metadata_reader_matches_eager_metadata(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    adata = _write_fixture(path)

    metadata = H5adMetadataReader(path).read(
        categorical_obs_keys=["perturbation", "cell_type"],
        value_obs_keys=["smiles", "numeric_value"],
    )
    eager_metadata = GlobalAnnDataMetadataCache.build_cache_from_anndata(adata, str(path))

    assert metadata.obs_names.tolist() == adata.obs_names.tolist()
    assert metadata.var_names.tolist() == adata.var_names.tolist()
    assert metadata.n_obs == 4
    assert metadata.n_vars == 3
    for key in ["perturbation", "cell_type"]:
        assert metadata.categorical_categories[key].tolist() == eager_metadata.categorical_categories[
            key
        ].tolist()
        assert metadata.categorical_codes[key].tolist() == eager_metadata.categorical_codes[
            key
        ].tolist()
    assert metadata.non_categorical_values["smiles"].tolist() == ["CC", "", "CCC", ""]
    assert metadata.non_categorical_values["numeric_value"].tolist() == [
        "1.0",
        "",
        "2.5",
        "0.0",
    ]
    assert metadata.fingerprint.path == str(path)
    assert metadata.fingerprint.n_obs == 4
    assert metadata.fingerprint.n_vars == 3
    assert len(metadata.fingerprint.var_names_hash) == 64


def test_h5ad_metadata_reader_supports_nullable_string_indices(tmp_path: Path) -> None:
    path = tmp_path / "nullable-index.h5ad"
    obs = pd.DataFrame(index=pd.Index(pd.array(["cell_0", "cell_1"], dtype="string")))
    var = pd.DataFrame(index=pd.Index(pd.array(["gene_0", "gene_1"], dtype="string")))
    ad.AnnData(X=sparse.csr_matrix(np.ones((2, 2))), obs=obs, var=var).write_h5ad(path)

    metadata = H5adMetadataReader(path).read(categorical_obs_keys=[])

    assert metadata.obs_names is not None
    assert metadata.var_names is not None
    assert metadata.obs_names.tolist() == ["cell_0", "cell_1"]
    assert metadata.var_names.tolist() == ["gene_0", "gene_1"]


def test_h5ad_metadata_reader_rejects_missing_obs_key(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    try:
        H5adMetadataReader(path).read(categorical_obs_keys=["missing"])
    except KeyError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("Expected missing obs key to raise KeyError")


def test_h5ad_metadata_reader_rejects_non_categorical_required_key(tmp_path: Path) -> None:
    path = tmp_path / "fixture.h5ad"
    _write_fixture(path)

    try:
        H5adMetadataReader(path).read(categorical_obs_keys=["dose"])
    except TypeError as exc:
        assert "dose" in str(exc)
        assert "categorical" in str(exc)
    else:
        raise AssertionError("Expected non-categorical obs key to raise TypeError")
