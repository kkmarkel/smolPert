from __future__ import annotations

from pathlib import Path

import numpy as np

from smolpert.data.cache import AnnDataFileFingerprint
from smolpert.data.split_cache import SplitCache, SplitCacheMetadata, SplitCacheMismatchError


def _fingerprint(path: Path, n_obs: int = 6) -> AnnDataFileFingerprint:
    return AnnDataFileFingerprint(
        path=str(path),
        size_bytes=123,
        mtime_ns=456,
        n_obs=n_obs,
        n_vars=3,
        var_names_hash="a" * 64,
    )


def test_split_cache_round_trips_arrays_and_metadata(tmp_path: Path) -> None:
    cache = SplitCache(tmp_path / "split_cache")
    fingerprint = _fingerprint(tmp_path / "fixture.h5ad")
    metadata = SplitCacheMetadata.from_inputs(
        fingerprint=fingerprint,
        splitter_config={"task": "random_stratified", "splitter_seed": 42},
        obs_keys=["perturbation", "cell_type"],
    )
    splits = {
        "train": np.array([0, 1, 2], dtype=np.int64),
        "val": np.array([3], dtype=np.int64),
        "test": np.array([4, 5], dtype=np.int64),
    }

    cache.save(splits, metadata)
    loaded = cache.load(metadata)

    assert loaded is not None
    assert loaded.cache_hit is True
    assert loaded.splits["train"].tolist() == [0, 1, 2]
    assert loaded.splits["val"].tolist() == [3]
    assert loaded.splits["test"].tolist() == [4, 5]



def test_split_cache_returns_none_when_files_do_not_exist(tmp_path: Path) -> None:
    cache = SplitCache(tmp_path / "missing_cache")
    metadata = SplitCacheMetadata.from_inputs(
        fingerprint=_fingerprint(tmp_path / "fixture.h5ad"),
        splitter_config={"task": "random_stratified"},
        obs_keys=["perturbation"],
    )

    assert cache.load(metadata) is None


def test_split_cache_rejects_mismatched_metadata(tmp_path: Path) -> None:
    cache = SplitCache(tmp_path / "split_cache")
    fingerprint = _fingerprint(tmp_path / "fixture.h5ad")
    metadata = SplitCacheMetadata.from_inputs(
        fingerprint=fingerprint,
        splitter_config={"task": "random_stratified", "splitter_seed": 42},
        obs_keys=["perturbation"],
    )
    cache.save(
        {"train": np.array([0]), "val": np.array([1]), "test": np.array([2])},
        metadata,
    )
    changed = SplitCacheMetadata.from_inputs(
        fingerprint=_fingerprint(tmp_path / "fixture.h5ad", n_obs=7),
        splitter_config={"task": "random_stratified", "splitter_seed": 42},
        obs_keys=["perturbation"],
    )

    try:
        cache.load(changed)
    except SplitCacheMismatchError as exc:
        assert "metadata mismatch" in str(exc)
    else:
        raise AssertionError("Expected stale split cache to raise SplitCacheMismatchError")


def test_split_cache_rejects_reversed_obs_key_order(tmp_path: Path) -> None:
    cache = SplitCache(tmp_path / "split_cache")
    fingerprint = _fingerprint(tmp_path / "fixture.h5ad")
    metadata = SplitCacheMetadata.from_inputs(
        fingerprint=fingerprint,
        splitter_config={"task": "random_stratified", "splitter_seed": 42},
        obs_keys=["perturbation", "cell_type"],
    )
    cache.save(
        {"train": np.array([0]), "val": np.array([1]), "test": np.array([2])},
        metadata,
    )
    reversed_obs_keys = SplitCacheMetadata.from_inputs(
        fingerprint=fingerprint,
        splitter_config={"task": "random_stratified", "splitter_seed": 42},
        obs_keys=["cell_type", "perturbation"],
    )

    try:
        cache.load(reversed_obs_keys)
    except SplitCacheMismatchError as exc:
        assert "metadata mismatch" in str(exc)
    else:
        raise AssertionError("Expected reversed obs key order to invalidate split cache")
