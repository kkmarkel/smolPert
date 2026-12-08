from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from hydra.experimental.callback import Callback
from omegaconf import OmegaConf

def _resolve_container(value: Mapping[str, Any]) -> dict[str, Any]:
    config = value if OmegaConf.is_config(value) else OmegaConf.create(value)
    return OmegaConf.to_container(config, resolve=True)

def _fingerprint(value: Mapping[str, Any]) -> str:
    resolved = _resolve_container(value)
    payload = json.dumps(resolved, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def search_space_fingerprint(search_space: Mapping[str, Any]) -> str:
    return _fingerprint(search_space)

def resolve_objective_contract(objective_contract: Mapping[str, Any]) -> dict[str, Any]:
    return _resolve_container(objective_contract)

def objective_fingerprint(objective_contract: Mapping[str, Any]) -> str:
    return _fingerprint(objective_contract)

def _sqlite_database_path(storage: str) -> Path | None:
    prefix = "sqlite:///"
    if not storage.startswith(prefix):
        return None
    database = storage[len(prefix) :].split("?", 1)[0]
    if not database or database == ":memory:":
        return None
    return Path(database).expanduser()

def _git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return "unavailable" + chr(10)

def _split_checksums(config: Any) -> str:
    explicit = config.get("data", {}).get("split_path")
    if explicit:
        values = explicit if OmegaConf.is_list(explicit) or isinstance(explicit, (list, tuple)) else [explicit]
        lines = []
        for value in values:
            path = Path(str(value)).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Configured split path does not exist: {path}")
            lines.append(hashlib.sha256(path.read_bytes()).hexdigest())
        return "\n".join(lines) + "\n"
    data = config.get("data", {})
    splitter = data.get("splitter", {})
    output_path = splitter.get("output_path")
    if not output_path:
        return "unavailable: data.splitter.output_path is not configured" + chr(10)
    task = splitter.get("cache_name", splitter.get("task", "split"))
    seed = splitter.get("splitter_seed", "seed")
    datapath = data.get("datapath")
    if not datapath:
        return "unavailable: data.datapath is not configured" + chr(10)
    paths = [Path(str(value)) for value in datapath] if isinstance(datapath, (list, tuple)) else [Path(str(datapath))]
    if len(paths) == 1:
        stem = paths[0].stem
    else:
        digest = hashlib.sha256()
        for path in paths:
            digest.update(str(path).encode("utf-8"))
            digest.update(bytes([0]))
        stem = f"multi_{digest.hexdigest()[:12]}"
    base = Path(str(output_path)).expanduser() / f"{stem}_{task}_{seed}"
    candidates = (base.with_suffix(".npz"), base.with_suffix(".json"))
    lines = []
    for candidate in candidates:
        if candidate.is_file():
            lines.append(f"{hashlib.sha256(candidate.read_bytes()).hexdigest()}  {candidate}")
    return chr(10).join(lines) + (chr(10) if lines else "unavailable: split files not found" + chr(10))

def _materialize_split_checksums(config: Any) -> str:
    checksums = _split_checksums(config)
    if not checksums.startswith("unavailable: split files not found"):
        return checksums

    data = config.get("data")
    splitter = data.get("splitter") if data is not None else None
    if data is None or splitter is None or not splitter.get("output_path") or not data.get("datapath"):
        return checksums

    import hydra

    hydra.utils.instantiate(data, seed=config.get("seed"))
    checksums = _split_checksums(config)
    if checksums.startswith("unavailable:"):
        raise RuntimeError("Split cache was not created before HPO preflight")
    return checksums


def split_fingerprint(checksums: str) -> str:
    content_checksums = "\n".join(line.partition("  ")[0] for line in checksums.splitlines())
    return hashlib.sha256(content_checksums.encode("utf-8")).hexdigest()


def _prepare_hpo_artifacts(storage: str, split_checksums: str) -> None:
    database = _sqlite_database_path(storage)
    if database is None:
        return
    root = database.parent
    artifacts = root / "artifacts"
    (root / "multiruns").mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(exist_ok=True)
    command = shlex.join(sys.argv)
    (artifacts / "command.txt").write_text(command + chr(10), encoding="utf-8")
    (artifacts / "launch.sh").write_text("#!/usr/bin/env bash" + chr(10) + "set -euo pipefail" + chr(10) + "exec " + command + chr(10), encoding="utf-8")
    (artifacts / "launch.sh").chmod(0o755)
    (artifacts / "launcher.log").touch()
    (artifacts / "source_revision.txt").write_text(_git_revision(), encoding="utf-8")
    (artifacts / "split_sha256.txt").write_text(split_checksums, encoding="utf-8")

class HPOPreflightCallback(Callback):
    def __init__(
        self,
        storage: str,
        study_name: str,
        direction: str,
        search_space: Mapping[str, Any],
        objective_contract: Mapping[str, Any] | None = None,
    ) -> None:
        self.storage = storage
        self.study_name = study_name
        self.direction = direction
        self.search_space = search_space
        self.objective_contract = objective_contract

    def on_multirun_start(self, config: Any, **kwargs: Any) -> None:
        try:
            import optuna
        except ModuleNotFoundError as error:
            raise RuntimeError("Optuna is required for HPO; install the package with the [hpo] extra.") from error
        database = _sqlite_database_path(self.storage)
        if database is not None:
            database.parent.mkdir(parents=True, exist_ok=True)
        study = optuna.create_study(storage=self.storage, study_name=self.study_name, direction=self.direction, load_if_exists=True)
        fingerprint = search_space_fingerprint(self.search_space)
        existing = study.user_attrs.get("search_space_fingerprint")
        if existing is not None and existing != fingerprint:
            raise SystemExit(f"Refusing to resume study {self.study_name!r}: search-space fingerprint mismatch (existing {existing!r}, current {fingerprint!r})")
        split_checksums = _materialize_split_checksums(config)
        split = split_fingerprint(split_checksums)
        existing_split = study.user_attrs.get("split_fingerprint")
        if existing_split is not None and existing_split != split:
            raise SystemExit(f"Refusing to resume study {self.study_name!r}: split fingerprint mismatch (existing {existing_split!r}, current {split!r})")
        if self.objective_contract is None:
            if existing is None:
                study.set_user_attr("search_space_fingerprint", fingerprint)
            if existing_split is None:
                study.set_user_attr("split_fingerprint", split)
            _prepare_hpo_artifacts(self.storage, split_checksums)
            return
        resolved_contract = resolve_objective_contract(self.objective_contract)
        contract_fingerprint = objective_fingerprint(self.objective_contract)
        existing_contract = study.user_attrs.get("objective_contract")
        existing_contract_fingerprint = study.user_attrs.get("objective_fingerprint")
        if (existing_contract is not None or existing_contract_fingerprint is not None) and (
            existing_contract != resolved_contract
            or existing_contract_fingerprint != contract_fingerprint
        ):
            raise SystemExit(f"Refusing to resume study {self.study_name!r}: objective contract mismatch (existing {existing_contract!r}, current {resolved_contract!r})")
        if existing is None:
            study.set_user_attr("search_space_fingerprint", fingerprint)
        if existing_split is None:
            study.set_user_attr("split_fingerprint", split)
        if existing_contract is None:
            study.set_user_attr("objective_contract", resolved_contract)
            study.set_user_attr("objective_fingerprint", contract_fingerprint)
        _prepare_hpo_artifacts(self.storage, split_checksums)
