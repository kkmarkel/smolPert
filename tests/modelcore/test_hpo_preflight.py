from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from smolpert.modelcore import hpo_preflight


def _callback(database: Path, **kwargs):
    return hpo_preflight.HPOPreflightCallback(
        storage=f"sqlite:///{database}",
        study_name="response_v1",
        direction="minimize",
        search_space={"model.lr": "tag(log, interval(1e-5, 1e-2))"},
        **kwargs,
    )


def _fake_optuna(monkeypatch, attrs=None, trials=None):
    study = SimpleNamespace(user_attrs=attrs or {}, trials=trials or [])
    study.set_user_attr = lambda name, value: study.user_attrs.__setitem__(name, value)
    monkeypatch.setitem(sys.modules, "optuna", SimpleNamespace(create_study=lambda **kwargs: study))
    return study


def test_search_space_fingerprint_resolves_values_and_sorts_keys() -> None:
    first = OmegaConf.create({"bounds": {"low": 1e-5}, "model.lr": "${bounds.low}"})
    second = OmegaConf.create({"model.lr": 1e-5, "bounds": {"low": 1e-5}})

    assert hpo_preflight.search_space_fingerprint(first) == hpo_preflight.search_space_fingerprint(second)


def test_preflight_creates_storage_artifacts_and_persists_contract(tmp_path, monkeypatch) -> None:
    database = tmp_path / "nested" / "study.db"
    study = _fake_optuna(monkeypatch)
    callback = _callback(database, objective_contract={"metric": "response_v1"})

    callback.on_multirun_start(config=OmegaConf.create({}))

    assert database.parent.is_dir()
    assert (database.parent / "artifacts" / "command.txt").is_file()
    assert study.user_attrs["search_space_fingerprint"] == hpo_preflight.search_space_fingerprint(callback.search_space)
    assert study.user_attrs["objective_contract"] == {"metric": "response_v1"}


def test_preflight_rejects_incompatible_search_space_resume_without_overwriting_artifacts(tmp_path, monkeypatch) -> None:
    database = tmp_path / "study.db"
    artifacts = database.parent / "artifacts"
    artifacts.mkdir()
    command = artifacts / "command.txt"
    command.write_text("original-command\n", encoding="utf-8")
    callback = _callback(database)
    _fake_optuna(monkeypatch, {"search_space_fingerprint": "old"})

    with pytest.raises(SystemExit, match="search-space fingerprint"):
        callback.on_multirun_start(config=OmegaConf.create({}))

    assert command.read_text(encoding="utf-8") == "original-command\n"


def test_preflight_rejects_incompatible_objective_resume(tmp_path, monkeypatch) -> None:
    callback = _callback(tmp_path / "study.db", objective_contract={"metric": "response_v1"})
    _fake_optuna(monkeypatch, {"objective_contract": {"metric": "val_loss"}, "objective_fingerprint": "old"})

    with pytest.raises(SystemExit, match="objective contract"):
        callback.on_multirun_start(config=OmegaConf.create({}))


def test_preflight_rejects_split_resume_without_overwriting_artifacts(tmp_path, monkeypatch) -> None:
    database = tmp_path / "study.db"
    artifacts = database.parent / "artifacts"
    artifacts.mkdir()
    split_sha256 = artifacts / "split_sha256.txt"
    split_sha256.write_text("old split\n", encoding="utf-8")
    callback = _callback(database)
    _fake_optuna(monkeypatch, {"split_fingerprint": "old"}, trials=[object()])

    with pytest.raises(SystemExit, match="split fingerprint"):
        callback.on_multirun_start(config=OmegaConf.create({"data": {}}))

    assert split_sha256.read_text(encoding="utf-8") == "old split\n"


def test_explicit_missing_split_fails_before_persisting_fingerprint(tmp_path, monkeypatch) -> None:
    missing = tmp_path / "missing.npz"
    study = _fake_optuna(monkeypatch)
    callback = _callback(tmp_path / "study.db")

    with pytest.raises(FileNotFoundError, match=str(missing)):
        callback.on_multirun_start(
            config=OmegaConf.create({"data": {"split_path": str(missing)}})
        )

    assert "split_fingerprint" not in study.user_attrs


def test_explicit_split_fingerprint_hashes_content_not_path(tmp_path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "nested" / "second.npz"
    second.parent.mkdir()
    first.write_bytes(b"same split")
    second.write_bytes(b"same split")

    first_checksums = hpo_preflight._split_checksums(
        OmegaConf.create({"data": {"split_path": str(first)}})
    )
    second_checksums = hpo_preflight._split_checksums(
        OmegaConf.create({"data": {"split_path": str(second)}})
    )

    assert first_checksums == second_checksums == f"{hashlib.sha256(b'same split').hexdigest()}\n"
    assert hpo_preflight.split_fingerprint(first_checksums) == hpo_preflight.split_fingerprint(second_checksums)


def test_split_checksums_hashes_generated_lazy_cache_paths(tmp_path) -> None:
    cache_base = tmp_path / "splits" / "sciplex3_chemcpa_ood_42"
    cache_base.parent.mkdir()
    array_path = cache_base.with_suffix(".npz")
    metadata_path = cache_base.with_suffix(".json")
    array_path.write_bytes(b"arrays")
    metadata_path.write_bytes(b"metadata")
    config = OmegaConf.create(
        {
            "data": {
                "datapath": "/data/sciplex3.h5ad",
                "splitter": {
                    "output_path": str(cache_base.parent),
                    "cache_name": "chemcpa_ood",
                    "splitter_seed": 42,
                },
            }
        }
    )

    assert hpo_preflight._split_checksums(config) == (
        f"{hashlib.sha256(b'arrays').hexdigest()}  {array_path}\n"
        f"{hashlib.sha256(b'metadata').hexdigest()}  {metadata_path}\n"
    )
