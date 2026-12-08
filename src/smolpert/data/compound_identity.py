"""In-memory compound-identity preparation; source H5AD files stay read-only."""
from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

from smolpert.data.cache import AnnDataMetadata
from smolpert.data.source_manifest import normalize_datapaths


def compound_identity_schema(enabled: bool) -> dict[str, Any]:
    """Identify the compound-identity contract without constructing a datamodule or split."""
    if not enabled:
        return {}
    from smolpert.data.datasets import lazy_singlecell

    return {
        "drug_metadata_sha256": hashlib.sha256(
            lazy_singlecell.DRUG_METADATA_PATH.read_bytes()
        ).hexdigest(),
    }


def warn_on_drug_metadata_mismatch(
    trained: dict[str, Any] | None, runtime: dict[str, Any] | None
) -> None:
    """Warn when known training/runtime metadata hashes differ; never block loading."""
    hash_key = "drug_metadata_sha256"
    trained_hash = (trained or {}).get(hash_key)
    runtime_hash = (runtime or {}).get(hash_key)
    if (
        trained_hash is not None
        and runtime_hash is not None
        and trained_hash != runtime_hash
    ):
        warnings.warn(
            "Checkpoint drug metadata hash differs from runtime; continuing, "
            "but runtime annotations may differ.",
            UserWarning,
            stacklevel=2,
        )


def validate_canonical_golden(
    golden: pd.DataFrame, control_value: str, *, dose_aware: bool = False,
) -> None:
    """Reject alias-labelled rankings; merging identities requires recomputing DEGs."""
    from smolpert.data.datasets.lazy_singlecell import canonical_perturbation_names

    if "group" not in golden:
        raise ValueError("A canonical DEG reference requires treatment groups")
    labels = [
        json.loads(group)[0] if dose_aware else group
        for group in golden["group"].drop_duplicates()
        if group != control_value
    ]
    try:
        names = canonical_perturbation_names(labels)
    except ValueError as exc:
        raise ValueError("DEG reference contains identities absent from canonical metadata") from exc
    aliases = [label for label in labels if names[label] != label]
    if aliases:
        raise ValueError(
            "DEG reference must use canonical compound names; recompute from canonicalized "
            f"observations instead of renaming existing rankings: {sorted(set(aliases))}"
        )


def canonicalize_observations(obs: pd.DataFrame, key: str, control_value: str) -> pd.DataFrame:
    """Copy observation metadata and canonicalize treated labels, preserving provenance."""
    from smolpert.data.datasets.lazy_singlecell import canonical_perturbation_names

    obs = obs.copy()
    labels = obs[key].astype(str)
    names = canonical_perturbation_names(label for label in labels.unique() if label != control_value)
    if "source_perturbation" not in obs:
        obs["source_perturbation"] = labels
    obs[key] = pd.Categorical(
        [control_value if label == control_value else names[label] for label in labels]
    )
    return obs


def preserve_source_perturbations(
    metadata: AnnDataMetadata,
    datapath: str | Path | Sequence[str | Path],
    perturbation_key: str,
) -> None:
    """Retain existing provenance, falling back to the original labels per source."""
    codes = metadata.categorical_codes[perturbation_key]
    categories = metadata.categorical_categories[perturbation_key]
    original = np.asarray(
        ["" if code < 0 else str(categories[code]) for code in codes], dtype=object,
    )
    chunks = []
    offset = 0
    for path in normalize_datapaths(datapath):
        with h5py.File(path, "r") as handle:
            obs = handle["obs"]
            index_key = obs.attrs.get("_index", "_index")
            if isinstance(index_key, bytes):
                index_key = index_key.decode("utf-8")
            n_rows = len(read_elem(obs[index_key]))
            values = (
                np.asarray(read_elem(obs["source_perturbation"]), dtype=object)
                if "source_perturbation" in obs
                else original[offset:offset + n_rows]
            )
            chunks.append(values)
            offset += n_rows
    metadata.non_categorical_values["source_perturbation"] = np.concatenate(chunks)
