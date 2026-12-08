from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from smolpert.data.cache import AnnDataMetadata
from smolpert.data.h5ad_metadata import H5adMetadataReader
from smolpert.data.source_manifest import (
    build_source_manifest,
    global_to_local_rows,
    normalize_datapaths,
)


def _write_fixture(path: Path, var_names: list[str], n_obs: int = 3) -> None:
    obs = pd.DataFrame(
        {"perturbation": pd.Categorical(["drug", "control", "drug"][:n_obs])},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    x = sparse.csr_matrix(
        np.arange(n_obs * len(var_names), dtype=np.float32).reshape(n_obs, len(var_names))
    )
    ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=var_names)).write_h5ad(path)


def test_normalize_datapaths_accepts_one_path_or_many(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"

    assert normalize_datapaths(first) == [first.resolve()]
    assert normalize_datapaths(str(first)) == [first.resolve()]
    assert normalize_datapaths([first, str(second)]) == [first.resolve(), second.resolve()]


def test_normalize_datapaths_canonicalizes_equivalent_spellings() -> None:
    relative_path = Path("tests") / "fixtures" / "a.h5ad"

    assert normalize_datapaths(relative_path) == [relative_path.resolve()]
    assert normalize_datapaths(f"./{relative_path.as_posix()}") == [relative_path.resolve()]


def test_source_manifest_assigns_stable_ids_and_offsets(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"
    _write_fixture(first, ["g0", "g1"], n_obs=3)
    _write_fixture(second, ["g0", "g1"], n_obs=3)
    metadata = [
        H5adMetadataReader(first).read(categorical_obs_keys=["perturbation"]),
        H5adMetadataReader(second).read(categorical_obs_keys=["perturbation"]),
    ]

    manifest = build_source_manifest([first, second], metadata)

    assert [source.source_id for source in manifest.sources] == [0, 1]
    assert [source.row_offset for source in manifest.sources] == [0, 3]
    assert manifest.n_obs == 6
    assert manifest.n_vars == 2
    assert manifest.var_names == ["g0", "g1"]

    source_ids, local_rows = global_to_local_rows(np.array([0, 2, 3, 5]), manifest)
    assert source_ids.tolist() == [0, 0, 1, 1]
    assert local_rows.tolist() == [0, 2, 0, 2]


def test_source_manifest_rejects_gene_mismatch(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    second = tmp_path / "b.h5ad"
    _write_fixture(first, ["g0", "g1"])
    _write_fixture(second, ["g1", "g0"])
    metadata = [
        H5adMetadataReader(first).read(categorical_obs_keys=["perturbation"]),
        H5adMetadataReader(second).read(categorical_obs_keys=["perturbation"]),
    ]

    with pytest.raises(ValueError, match="identical var_names"):
        build_source_manifest([first, second], metadata)


def test_source_manifest_rejects_missing_required_metadata_fields() -> None:
    metadata = AnnDataMetadata(n_obs=3, n_vars=2)

    with pytest.raises(ValueError, match="var_names"):
        build_source_manifest([Path("fixture.h5ad")], [metadata])


def test_global_to_local_rows_rejects_non_integer_indices(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    _write_fixture(first, ["g0", "g1"], n_obs=3)
    metadata = [H5adMetadataReader(first).read(categorical_obs_keys=["perturbation"])]
    manifest = build_source_manifest([first], metadata)

    with pytest.raises(TypeError, match="integer"):
        global_to_local_rows(np.array([0.0, 1.5]), manifest)


def test_source_manifest_rejects_n_vars_mismatch(tmp_path: Path) -> None:
    first = tmp_path / "a.h5ad"
    _write_fixture(first, ["g0", "g1"], n_obs=3)
    metadata = H5adMetadataReader(first).read(categorical_obs_keys=["perturbation"])
    metadata.n_vars = 3

    with pytest.raises(ValueError, match="n_vars"):
        build_source_manifest([first], [metadata])
