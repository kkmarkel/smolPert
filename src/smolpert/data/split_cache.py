from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from smolpert.data.cache import AnnDataFileFingerprint


class SplitCacheMismatchError(RuntimeError):
    """Raised when a split cache exists but does not match current inputs."""


@dataclass(frozen=True)
class SplitCacheMetadata:
    dataset: dict[str, Any]
    splitter_config: dict[str, Any]
    obs_keys: list[str]
    format_version: int = 1

    @classmethod
    def from_inputs(
        cls,
        fingerprint: AnnDataFileFingerprint,
        splitter_config: dict[str, Any] | DictConfig,
        obs_keys: list[str],
    ) -> "SplitCacheMetadata":
        if isinstance(splitter_config, DictConfig):
            config = OmegaConf.to_container(splitter_config, resolve=True)
        else:
            config = dict(splitter_config)
        return cls(
            dataset=asdict(fingerprint),
            splitter_config=config,
            obs_keys=list(obs_keys),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SplitCacheLoadResult:
    splits: dict[str, np.ndarray]
    cache_hit: bool


class SplitCache:
    """Validated `.npz` plus JSON split cache."""

    def __init__(self, base_path: str | Path) -> None:
        base = Path(base_path)
        # The complete base name is a namespace, not a filename extension.
        self.array_path = base.with_name(base.name + ".npz")
        self.metadata_path = base.with_name(base.name + ".json")

    def load(self, expected_metadata: SplitCacheMetadata) -> SplitCacheLoadResult | None:
        if not self.array_path.exists() and not self.metadata_path.exists():
            return None
        if not self.array_path.exists() or not self.metadata_path.exists():
            raise SplitCacheMismatchError(
                "split cache metadata mismatch: cache is incomplete"
            )
        actual = json.loads(self.metadata_path.read_text())
        expected = expected_metadata.to_dict()
        if actual != expected:
            raise SplitCacheMismatchError("split cache metadata mismatch")
        with np.load(self.array_path) as arrays:
            splits = {
                name: np.asarray(arrays[name], dtype=np.int64)
                for name in ("train", "val", "test")
            }
        return SplitCacheLoadResult(splits=splits, cache_hit=True)

    def save(self, splits: dict[str, np.ndarray], metadata: SplitCacheMetadata) -> None:
        self.array_path.parent.mkdir(parents=True, exist_ok=True)
        required = {"train", "val", "test"}
        if set(splits) != required:
            raise ValueError(f"split cache requires exactly {sorted(required)} arrays")
        np.savez_compressed(
            self.array_path,
            train=np.asarray(splits["train"], dtype=np.int64),
            val=np.asarray(splits["val"], dtype=np.int64),
            test=np.asarray(splits["test"], dtype=np.int64),
        )
        self.metadata_path.write_text(
            json.dumps(metadata.to_dict(), indent=2, sort_keys=True)
        )
