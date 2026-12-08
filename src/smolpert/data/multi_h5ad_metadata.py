from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from smolpert.data.cache import AnnDataFileFingerprint, AnnDataMetadata
from smolpert.data.h5ad_metadata import H5adMetadataReader
from smolpert.data.source_manifest import (
    SourceManifest,
    build_source_manifest,
    normalize_datapaths,
)


def _recode_categorical(
    key: str, metadata_by_source: Sequence[AnnDataMetadata]
) -> tuple[np.ndarray, np.ndarray]:
    global_categories: dict[str, int] = {}
    recoded_by_source: list[np.ndarray] = []
    for metadata in metadata_by_source:
        categories = metadata.categorical_categories[key]
        codes = metadata.categorical_codes[key]
        global_codes_by_local = np.empty(len(categories), dtype=np.int32)
        for category in categories:
            label = str(category)
            if label not in global_categories:
                global_categories[label] = len(global_categories)
        for index, category in enumerate(categories):
            global_codes_by_local[index] = global_categories[str(category)]

        recoded = np.asarray(codes, dtype=np.int32).copy()
        present_mask = recoded >= 0
        recoded[present_mask] = global_codes_by_local[recoded[present_mask]]
        recoded_by_source.append(recoded)

    categories_array = np.asarray(list(global_categories.keys()), dtype=object)
    codes_array = np.concatenate(recoded_by_source, dtype=np.int32)
    return codes_array, categories_array


def _manifest_fingerprint(manifest: SourceManifest) -> AnnDataFileFingerprint:
    manifest_state = json.dumps(
        manifest.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    manifest_hash = hashlib.sha256(manifest_state).hexdigest()
    return AnnDataFileFingerprint(
        path=";".join(source.path for source in manifest.sources),
        size_bytes=sum(source.fingerprint.size_bytes for source in manifest.sources),
        mtime_ns=max(source.fingerprint.mtime_ns for source in manifest.sources),
        n_obs=manifest.n_obs,
        n_vars=manifest.n_vars,
        var_names_hash=manifest_hash,
    )


def read_multi_h5ad_metadata(
    datapath: str | Path | Sequence[str | Path],
    categorical_obs_keys: list[str],
    value_obs_keys: list[str] | None = None,
    numeric_obs_keys: list[str] | None = None,
) -> tuple[AnnDataMetadata, SourceManifest]:
    paths = normalize_datapaths(datapath)
    metadata_by_source = [
        H5adMetadataReader(path).read(
            categorical_obs_keys=categorical_obs_keys,
            value_obs_keys=value_obs_keys,
            numeric_obs_keys=numeric_obs_keys,
        )
        for path in paths
    ]
    manifest = build_source_manifest(paths, metadata_by_source)

    categorical_codes: dict[str, np.ndarray] = {}
    categorical_categories: dict[str, np.ndarray] = {}
    for key in categorical_obs_keys:
        codes, categories = _recode_categorical(key, metadata_by_source)
        categorical_codes[key] = codes
        categorical_categories[key] = categories

    non_categorical_values: dict[str, np.ndarray] = {}
    for key in value_obs_keys or []:
        non_categorical_values[key] = np.concatenate(
            [metadata.non_categorical_values[key] for metadata in metadata_by_source]
        )

    if len(manifest.sources) == 1:
        obs_names = np.asarray(metadata_by_source[0].obs_names, dtype=object)
    else:
        obs_names = np.concatenate(
            [
                np.asarray(
                    [f"source_{source.source_id}:{name}" for name in metadata.obs_names],
                    dtype=object,
                )
                for source, metadata in zip(manifest.sources, metadata_by_source)
            ]
        )
    source_ids = np.concatenate(
        [np.full(source.n_obs, source.source_id, dtype=np.int64) for source in manifest.sources]
    )
    local_row_ids = np.concatenate(
        [np.arange(source.n_obs, dtype=np.int64) for source in manifest.sources]
    )

    return (
        AnnDataMetadata(
            categorical_codes=categorical_codes,
            categorical_categories=categorical_categories,
            non_categorical_values=non_categorical_values,
            obs_names=obs_names,
            var_names=np.asarray(manifest.var_names, dtype=object),
            n_obs=manifest.n_obs,
            n_vars=manifest.n_vars,
            fingerprint=_manifest_fingerprint(manifest),
            extra={
                "source_manifest": manifest.to_dict(),
                "source_ids": source_ids,
                "local_row_ids": local_row_ids,
            },
        ),
        manifest,
    )
