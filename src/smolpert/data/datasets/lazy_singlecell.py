from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, Callable, Iterable, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from smolpert.data.cache import AnnDataMetadata
from smolpert.data.datasets.prediction_metadata import build_prediction_obs
from smolpert.data.h5ad_store import H5adMatrixStore
from smolpert.data.loading_profiler import LoadingProfiler
from smolpert.data.dose import dose_schema, doses_from_obs
from smolpert.data.transforms.base import Compose
from smolpert.data.types import Batch, Example, FrozenDictKeyMap


log = logging.getLogger(__name__)
DRUG_METADATA_PATH = files("smolpert.data").joinpath("drug_metadata_2.0.tsv")


def _labels_from_codes(
    metadata: AnnDataMetadata, key: str, row_ids: np.ndarray
) -> np.ndarray:
    codes = metadata.categorical_codes[key][row_ids]
    categories = metadata.categorical_categories[key]
    return np.asarray(
        ["" if int(code) < 0 else str(categories[int(code)]) for code in codes],
        dtype=object,
    )


def _parse_perturbations(
    labels: Sequence[str], delimiter: str, control_value: str
) -> tuple[list[list[str]], list[str]]:
    parsed: list[list[str]] = []
    uniques: dict[str, None] = {}
    for label in labels:
        perturbation_list = []
        for perturbation in str(label).split(delimiter):
            if perturbation != control_value:
                perturbation_list.append(perturbation)
                uniques[perturbation] = None
        parsed.append(perturbation_list)
    return parsed, list(uniques.keys())


def _covariates_from_metadata(
    metadata: AnnDataMetadata,
    covariate_keys: list[str],
    row_ids: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    covariates: dict[str, np.ndarray] = {}
    covariate_uniques: dict[str, list[str]] = {}
    for key in covariate_keys:
        values = _labels_from_codes(metadata, key, row_ids)
        covariates[key] = values
        covariate_uniques[key] = list(dict.fromkeys(values.tolist()))
    return covariates, covariate_uniques


def _build_control_dict_from_arrays(
    covariates: dict[str, np.ndarray], n_rows: int
) -> FrozenDictKeyMap:
    control_indexes = FrozenDictKeyMap()
    if not covariates:
        control_indexes[{}] = np.arange(n_rows, dtype=np.int64)
        return control_indexes

    for idx in range(n_rows):
        key = {covariate: values[idx] for covariate, values in covariates.items()}
        try:
            existing = control_indexes[key]
        except KeyError:
            existing = np.array([], dtype=np.int64)
        control_indexes[key] = np.append(existing, idx)
    return control_indexes


def _metadata_aliases(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return [alias.strip() for alias in str(value).split(";") if alias.strip()]


def _drug_metadata_records(
    perturbations: Iterable[str],
) -> dict[str, tuple[str, str]]:
    """Resolve dataset labels to (canonical metadata name, SMILES), fail-closed."""
    metadata = pd.read_csv(DRUG_METADATA_PATH, sep="\t")
    required = {"name", "aliases", "SMILES"}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(
            f"{DRUG_METADATA_PATH} is missing required columns: {', '.join(missing)}"
        )

    candidates: dict[str, set[tuple[str, str]]] = {}
    exact_candidates: dict[str, set[tuple[str, str]]] = {}
    for name, aliases, smiles in metadata[["name", "aliases", "SMILES"]].itertuples(
        index=False, name=None
    ):
        canonical_name = str(name).strip()
        canonical_smiles = "" if pd.isna(smiles) else str(smiles).strip()
        for label in [canonical_name, *_metadata_aliases(aliases)]:
            record = (canonical_name, canonical_smiles)
            exact_candidates.setdefault(label, set()).add(record)
            candidates.setdefault(label.casefold(), set()).add(record)

    resolved: dict[str, tuple[str, str]] = {}
    for perturbation in dict.fromkeys(map(str, perturbations)):
        label = perturbation.strip()
        matches = exact_candidates.get(label)
        if matches is None:
            matches = candidates.get(label.casefold(), set())
        if not matches:
            raise ValueError(
                f"Unmatched perturbation {perturbation!r} in {DRUG_METADATA_PATH}"
            )
        if len(matches) != 1:
            names = ", ".join(sorted({name for name, _ in matches}))
            raise ValueError(
                f"Ambiguous perturbation {perturbation!r} in {DRUG_METADATA_PATH}: {names}"
            )
        canonical_name, smiles = next(iter(matches))
        if not smiles:
            raise ValueError(
                f"Missing SMILES for perturbation {perturbation!r} in {DRUG_METADATA_PATH}"
            )
        resolved[perturbation] = (canonical_name, smiles)
    return resolved


def canonical_perturbation_names(perturbations: Iterable[str]) -> dict[str, str]:
    """Map source labels to the authoritative ``drug_metadata_2.0.tsv`` index."""
    return {
        label: canonical_name
        for label, (canonical_name, _) in _drug_metadata_records(perturbations).items()
    }


def perturbation_smiles_from_metadata(perturbations: Iterable[str]) -> dict[str, str]:
    return {
        label: smiles
        for label, (_, smiles) in _drug_metadata_records(perturbations).items()
    }


def _build_perturbation_smiles_map(
    perturbation_labels: Sequence[str],
    delimiter: str,
    control_value: str,
) -> dict[str, str]:
    _, observed_perturbations = _parse_perturbations(
        perturbation_labels, delimiter, control_value
    )
    return perturbation_smiles_from_metadata(observed_perturbations)


def _observation_smiles_map(
    perturbation_labels: Iterable[str],
    smiles_values: Iterable[Any],
    delimiter: str,
    control_value: str,
) -> dict[str, str]:
    """Build the legacy observation-level map for non-metadata datasets."""
    resolved: dict[str, str] = {}
    for label, smiles in zip(perturbation_labels, smiles_values):
        perturbations = str(label).split(delimiter)
        values = [""] * len(perturbations) if pd.isna(smiles) else str(smiles).split(delimiter)
        if len(values) != len(perturbations):
            raise ValueError(f"SMILES do not match perturbation combination {label!r}")
        for perturbation, value in zip(perturbations, values):
            if perturbation != control_value and value.strip():
                existing = resolved.setdefault(perturbation, value.strip())
                if existing != value.strip():
                    raise ValueError(f"Conflicting observation SMILES for perturbation {perturbation!r}")
    return resolved


def build_perturbation_smiles_map_from_metadata(
    metadata: AnnDataMetadata,
    perturbation_key: str,
    smiles_key: str | None,
    delimiter: str,
    control_value: str,
) -> dict[str, str]:
    if metadata.n_obs is None:
        raise ValueError("metadata.n_obs is required to resolve SMILES")
    row_ids = np.arange(metadata.n_obs, dtype=np.int64)
    perturbation_labels = _labels_from_codes(metadata, perturbation_key, row_ids)
    return _build_perturbation_smiles_map(perturbation_labels, delimiter, control_value)


def _metadata_obs_frame(
    metadata: AnnDataMetadata,
    row_ids: np.ndarray,
    *,
    categorical_keys: Sequence[str],
    value_keys: Sequence[str],
) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {}
    for key in categorical_keys:
        data[key] = _labels_from_codes(metadata, key, row_ids)
    for key in value_keys:
        data[key] = np.asarray(metadata.non_categorical_values[key][row_ids], dtype=object)
    return pd.DataFrame(
        data,
        index=[str(metadata.obs_names[int(row_id)]) for row_id in row_ids],
    )


def _append_index_map(
    index_map: FrozenDictKeyMap,
    key: dict[str, Any],
    row_id: int,
) -> None:
    try:
        existing = index_map[key]
    except KeyError:
        existing = np.array([], dtype=np.int64)
    index_map[key] = np.append(existing, np.int64(row_id))


def _doses_from_metadata(
    metadata, row_ids, perturbation_key, control_value, dose_key, dose_unit, delimiter
):
    """Load numeric dose values without placing concentration in control covariates."""
    if dose_key is None:
        return None
    obs = _metadata_obs_frame(
        metadata, row_ids, categorical_keys=[perturbation_key], value_keys=[dose_key]
    )
    return doses_from_obs(
        obs,
        dose_key=dose_key,
        dose_unit=dose_unit,
        perturbation_key=perturbation_key,
        control_value=control_value,
        delimiter=delimiter,
    )


@dataclass
class LazySingleCellPerturbation(Dataset):
    row_ids: np.ndarray
    store: H5adMatrixStore
    perturbations: Sequence[list[str]]
    covariates: dict[str, np.ndarray] | None
    cell_ids: Sequence[str]
    gene_names: Sequence[str]
    split_name: str = "train"
    transforms: Callable | Sequence[Callable] | None = None
    perturbation_uniques: Sequence[str] | None = None
    profiler: LoadingProfiler | None = None
    doses_nm: np.ndarray | None = None
    _transform: Callable | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        transforms = self.transforms
        if isinstance(transforms, Sequence) and not callable(transforms):
            self._transform = Compose(transforms) if len(transforms) > 1 else transforms[0]
        else:
            self._transform = transforms

    @property
    def transform(self) -> Callable | None:
        return self._transform

    @transform.setter
    def transform(self, transform: Callable | None) -> None:
        self._transform = transform

    def __len__(self) -> int:
        return len(self.row_ids)

    @classmethod
    def from_anndata(cls, *args, **kwargs):
        raise NotImplementedError(
            "Lazy single-cell datasets do not support from_anndata() in lazy mode; "
            "use from_metadata() instead."
        )

    @classmethod
    def from_metadata(
        cls,
        row_ids: np.ndarray,
        metadata: AnnDataMetadata,
        store: H5adMatrixStore,
        perturbation_key: str,
        perturbation_combination_delimiter: str,
        perturbation_control_value: str,
        covariate_keys: list[str] | None = None,
        smiles_key: str | None = None,
        split_name: str = "train",
        profiler: LoadingProfiler | None = None,
        dose_key: str | None = None,
        dose_unit: str | None = None,
    ) -> tuple["LazySingleCellPerturbation", dict[str, Any]]:
        covariate_keys = covariate_keys or []
        row_ids = np.asarray(row_ids, dtype=np.int64)
        perturbation_labels = _labels_from_codes(metadata, perturbation_key, row_ids)
        perturbations, perturbation_uniques = _parse_perturbations(
            perturbation_labels,
            perturbation_combination_delimiter,
            perturbation_control_value,
        )
        covariates, covariate_uniques = _covariates_from_metadata(
            metadata, covariate_keys, row_ids
        )

        perturbation_smiles_map = None
        if smiles_key is not None:
            perturbation_smiles_map = _observation_smiles_map(
                perturbation_labels,
                metadata.non_categorical_values[smiles_key][row_ids],
                perturbation_combination_delimiter,
                perturbation_control_value,
            )

        dataset = cls(
            row_ids=row_ids,
            store=store,
            perturbations=perturbations,
            covariates=covariates,
            cell_ids=[str(metadata.obs_names[row]) for row in row_ids],
            gene_names=[str(gene_name) for gene_name in metadata.var_names],
            split_name=split_name,
            perturbation_uniques=perturbation_uniques,
            profiler=profiler,
            doses_nm=_doses_from_metadata(
                metadata,
                row_ids,
                perturbation_key,
                perturbation_control_value,
                dose_key,
                dose_unit,
                perturbation_combination_delimiter,
            ),
        )
        info = {
            "perturbation_uniques": perturbation_uniques,
            "covariate_uniques": covariate_uniques,
            "pert_smiles_map": perturbation_smiles_map,
            "perturbation_key": perturbation_key,
            "covariate_keys": covariate_keys,
            "smiles_key": smiles_key,
            "perturbation_combination_delimiter": perturbation_combination_delimiter,
            "perturbation_control_value": perturbation_control_value,
            **dose_schema(dose_key, dose_unit, covariate_keys),
        }
        return dataset, info

    def _perturbation_labels(self, idx_list: Sequence[int]) -> torch.Tensor | None:
        if self.perturbation_uniques is None:
            return None

        perturbation_to_index = {
            perturbation: idx
            for idx, perturbation in enumerate(sorted(self.perturbation_uniques))
        }
        labels = []
        for idx in idx_list:
            perturbations = self.perturbations[int(idx)]
            labels.append(perturbation_to_index[perturbations[0]] if perturbations else -1)
        return torch.tensor(labels, dtype=torch.long)

    def _get_example(self, idx: int) -> Example:
        row_id = int(self.row_ids[idx])
        return Example(
            gene_expression=self.store.fetch_rows([row_id])[0, :],
            perturbations=self.perturbations[idx],
            covariates=(
                {
                    covariate: values[idx]
                    for covariate, values in self.covariates.items()
                }
                if self.covariates is not None
                else None
            ),
            id=self.cell_ids[idx],
            gene_names=self.gene_names,
            doses_nm=self.doses_nm[idx] if self.doses_nm is not None else None,
        )

    def _get_batch(self, idx_list: Sequence[int]) -> Batch:
        idx_array = np.asarray(idx_list, dtype=np.int64)
        fetch_start = time.perf_counter()
        expression = self.store.fetch_rows(self.row_ids[idx_array])
        fetch_seconds = time.perf_counter() - fetch_start
        batch = Batch(
            gene_expression=expression,
            perturbations=[self.perturbations[int(idx)] for idx in idx_array],
            covariates=(
                {
                    covariate: values[idx_array]
                    for covariate, values in self.covariates.items()
                }
                if self.covariates is not None
                else None
            ),
            id=[self.cell_ids[int(idx)] for idx in idx_array],
            gene_names=self.gene_names,
            perturbation_labels=self._perturbation_labels(idx_array),
            doses_nm=torch.tensor(self.doses_nm[idx_array], dtype=torch.float32)
            if self.doses_nm is not None
            else None,
        )
        if self.profiler is not None:
            self.profiler.record_batch(
                split=self.split_name,
                batch_index=len(self.profiler.events),
                n_rows=len(idx_array),
                n_genes=expression.shape[1],
                fetch_seconds=fetch_seconds,
                densify_seconds=0.0,
                controls=False,
            )
        return batch

    def __getitem__(self, idx):
        item = self._get_example(idx) if isinstance(idx, int) else self._get_batch(idx)
        if self.transform is not None:
            item = self.transform(item)
        return item


@dataclass
class LazySingleCellPerturbationWithControls(LazySingleCellPerturbation):
    control_row_ids: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.int64)
    )
    control_covariates: dict[str, np.ndarray] | None = None
    control_indexes: FrozenDictKeyMap | None = None
    source_ids: np.ndarray | None = None
    control_source_ids: np.ndarray | None = None
    prefer_same_source_controls: bool = False

    @classmethod
    def from_anndata(cls, *args, **kwargs):
        raise NotImplementedError(
            "Lazy single-cell datasets do not support from_anndata() in lazy mode; "
            "use from_metadata() instead."
        )

    def _sample_control_index(self, idx: int) -> int:
        covariate_key = (
            {
                covariate: values[idx]
                for covariate, values in self.covariates.items()
            }
            if self.covariates is not None
            else {}
        )
        candidate_indexes = self.control_indexes[covariate_key]
        if (
            self.prefer_same_source_controls
            and self.source_ids is not None
            and self.control_source_ids is not None
        ):
            same_source_indexes = candidate_indexes[
                self.control_source_ids[candidate_indexes] == self.source_ids[idx]
            ]
            if len(same_source_indexes) > 0:
                candidate_indexes = same_source_indexes
        return int(np.random.choice(candidate_indexes, size=1)[0])

    @classmethod
    def from_metadata(
        cls,
        row_ids: np.ndarray,
        metadata: AnnDataMetadata,
        store: H5adMatrixStore,
        perturbation_key: str,
        perturbation_combination_delimiter: str,
        perturbation_control_value: str,
        covariate_keys: list[str] | None = None,
        smiles_key: str | None = None,
        prefer_same_source_controls: bool = False,
        split_name: str = "train",
        profiler: LoadingProfiler | None = None,
        dose_key: str | None = None,
        dose_unit: str | None = None,
    ) -> tuple["LazySingleCellPerturbationWithControls", dict[str, Any]]:
        covariate_keys = covariate_keys or []
        row_ids = np.asarray(row_ids, dtype=np.int64)
        perturbation_labels = _labels_from_codes(metadata, perturbation_key, row_ids)
        is_control = perturbation_labels == perturbation_control_value
        perturbed_rows = row_ids[~is_control]
        control_rows = row_ids[is_control]
        if len(control_rows) == 0:
            raise ValueError("No controls found for this split")

        perturbed_labels = perturbation_labels[~is_control]
        perturbations, perturbation_uniques = _parse_perturbations(
            perturbed_labels,
            perturbation_combination_delimiter,
            perturbation_control_value,
        )
        covariates, covariate_uniques = _covariates_from_metadata(
            metadata, covariate_keys, perturbed_rows
        )
        control_covariates, _ = _covariates_from_metadata(
            metadata, covariate_keys, control_rows
        )
        control_indexes = _build_control_dict_from_arrays(
            control_covariates, len(control_rows)
        )
        source_ids = metadata.extra.get("source_ids")
        perturbed_source_ids = None
        control_source_ids = None
        if source_ids is not None:
            source_ids = np.asarray(source_ids, dtype=np.int64)
            expected_source_id_count = metadata.n_obs
            if expected_source_id_count is None and metadata.obs_names is not None:
                expected_source_id_count = len(metadata.obs_names)
            if source_ids.ndim != 1 or len(source_ids) != expected_source_id_count:
                raise ValueError(
                    "metadata.extra['source_ids'] must be a 1D array aligned with "
                    "the metadata rows"
                )
            perturbed_source_ids = source_ids[perturbed_rows]
            control_source_ids = source_ids[control_rows]

        for idx in range(len(perturbed_rows)):
            key = (
                {covariate: values[idx] for covariate, values in covariates.items()}
                if covariates
                else {}
            )
            try:
                control_indexes[key]
            except KeyError as exc:
                raise ValueError(
                    f"No controls found for covariate condition {key}."
                ) from exc

        perturbation_smiles_map = None
        if smiles_key is not None:
            perturbation_smiles_map = _observation_smiles_map(
                perturbed_labels,
                metadata.non_categorical_values[smiles_key][perturbed_rows],
                perturbation_combination_delimiter,
                perturbation_control_value,
            )

        dataset = cls(
            row_ids=perturbed_rows,
            store=store,
            perturbations=perturbations,
            covariates=covariates,
            cell_ids=[str(metadata.obs_names[row]) for row in perturbed_rows],
            gene_names=[str(gene_name) for gene_name in metadata.var_names],
            split_name=split_name,
            perturbation_uniques=perturbation_uniques,
            profiler=profiler,
            control_row_ids=control_rows,
            control_covariates=control_covariates,
            control_indexes=control_indexes,
            source_ids=perturbed_source_ids,
            control_source_ids=control_source_ids,
            prefer_same_source_controls=prefer_same_source_controls,
            doses_nm=_doses_from_metadata(
                metadata,
                row_ids,
                perturbation_key,
                perturbation_control_value,
                dose_key,
                dose_unit,
                perturbation_combination_delimiter,
            )[~is_control]
            if dose_key is not None
            else None,
        )
        info = {
            "perturbation_uniques": perturbation_uniques,
            "covariate_uniques": covariate_uniques,
            "pert_smiles_map": perturbation_smiles_map,
            "perturbation_key": perturbation_key,
            "covariate_keys": covariate_keys,
            "smiles_key": smiles_key,
            "perturbation_combination_delimiter": perturbation_combination_delimiter,
            "perturbation_control_value": perturbation_control_value,
            **dose_schema(dose_key, dose_unit, covariate_keys),
        }
        return dataset, info

    def _get_example(self, idx: int) -> Example:
        example = super()._get_example(idx)
        sampled_control_idx = self._sample_control_index(idx)
        controls = torch.tensor(
            self.store.fetch_rows([self.control_row_ids[sampled_control_idx]]).toarray(),
            dtype=torch.float32,
        )
        return example._replace(controls=controls)

    def _get_batch(self, idx_list: Sequence[int]) -> Batch:
        idx_array = np.asarray(idx_list, dtype=np.int64)
        fetch_start = time.perf_counter()
        expression = self.store.fetch_rows(self.row_ids[idx_array])
        fetch_seconds = time.perf_counter() - fetch_start

        batch_covariates = (
            {
                covariate: values[idx_array]
                for covariate, values in self.covariates.items()
            }
            if self.covariates is not None
            else None
        )
        sampled_control_idxs = []
        for idx in idx_array:
            sampled_control_idxs.append(self._sample_control_index(int(idx)))

        densify_start = time.perf_counter()
        control_expression = self.store.fetch_rows(
            self.control_row_ids[np.asarray(sampled_control_idxs, dtype=np.int64)]
        )
        controls = torch.tensor(control_expression.toarray(), dtype=torch.float32)
        densify_seconds = time.perf_counter() - densify_start

        batch = Batch(
            gene_expression=expression,
            perturbations=[self.perturbations[int(idx)] for idx in idx_array],
            covariates=batch_covariates,
            controls=controls,
            id=[self.cell_ids[int(idx)] for idx in idx_array],
            gene_names=self.gene_names,
            perturbation_labels=self._perturbation_labels(idx_array),
            doses_nm=torch.tensor(self.doses_nm[idx_array], dtype=torch.float32)
            if self.doses_nm is not None
            else None,
        )
        if self.profiler is not None:
            self.profiler.record_batch(
                split=self.split_name,
                batch_index=len(self.profiler.events),
                n_rows=len(idx_array),
                n_genes=expression.shape[1],
                fetch_seconds=fetch_seconds,
                densify_seconds=densify_seconds,
                controls=True,
            )
        return batch


@dataclass
class LazyCounterfactualWithReference(Dataset):
    store: H5adMatrixStore
    metadata: AnnDataMetadata
    row_ids: np.ndarray
    control_row_ids: np.ndarray
    control_obs: pd.DataFrame
    perturbations: Sequence[list[str]]
    covariates: dict[str, np.ndarray]
    control_indexes: FrozenDictKeyMap
    reference_indexes: FrozenDictKeyMap
    prediction_dataframe: pd.DataFrame
    info: dict[str, Any]
    gene_names: Sequence[str]
    transforms: Callable | Sequence[Callable] | None = None
    _transform: Callable | None = field(init=False, default=None)
    _reference_adata: ad.AnnData | None = field(init=False, default=None)
    raw_counts_layer: str | None = None
    doses_nm: np.ndarray | None = None

    def __post_init__(self) -> None:
        transforms = self.transforms
        if isinstance(transforms, Sequence) and not callable(transforms):
            self._transform = Compose(transforms) if len(transforms) > 1 else transforms[0]
        else:
            self._transform = transforms

    @property
    def transform(self) -> Callable | None:
        return self._transform

    @transform.setter
    def transform(self, transform: Callable | None) -> None:
        self._transform = transform

    @property
    def reference_adata(self) -> ad.AnnData:
        if self._reference_adata is None:
            self._reference_adata = self._materialize_adata(self.row_ids)
        return self._reference_adata

    def __len__(self) -> int:
        return len(self.perturbations)

    @classmethod
    def from_anndata(cls, *args, **kwargs):
        raise NotImplementedError(
            "Lazy counterfactual datasets do not support from_anndata() in lazy mode; "
            "use from_metadata() instead."
        )

    @classmethod
    def from_metadata(
        cls,
        row_ids: np.ndarray,
        metadata: AnnDataMetadata,
        store: H5adMatrixStore,
        perturbation_key: str,
        perturbation_combination_delimiter: str,
        perturbation_control_value: str,
        covariate_keys: list[str] | None = None,
        smiles_key: str | None = None,
        additional_obs_keys: list[str] | None = None,
        raw_counts_layer: str | None = None,
        seed: int = 0,
        max_control_cells_per_covariate: int = 1000,
        dose_key: str | None = None,
        dose_unit: str | None = None,
    ) -> tuple["LazyCounterfactualWithReference", dict[str, Any]]:
        covariate_keys = covariate_keys or []
        row_ids = np.asarray(row_ids, dtype=np.int64)
        categorical_keys = list(
            dict.fromkeys(
                [perturbation_key] + list(covariate_keys) + (additional_obs_keys or [])
            )
        )
        value_keys: list[str] = [dose_key] if dose_key is not None else []
        if "source_perturbation" in metadata.non_categorical_values:
            value_keys.append("source_perturbation")
        split_obs = _metadata_obs_frame(
            metadata,
            row_ids,
            categorical_keys=categorical_keys,
            value_keys=value_keys,
        )

        if perturbation_control_value not in split_obs[perturbation_key].unique():
            raise ValueError(
                f"perturbation_control_value {perturbation_control_value} not in "
                f"{perturbation_key} column of split"
            )

        prediction_columns = [perturbation_key, *covariate_keys]
        if dose_key is not None:
            split_obs["_dose_nm"] = doses_from_obs(
                split_obs,
                dose_key=dose_key,
                dose_unit=dose_unit,
                perturbation_key=perturbation_key,
                control_value=perturbation_control_value,
                delimiter=perturbation_combination_delimiter,
            )
            split_obs[dose_key] = pd.to_numeric(split_obs[dose_key])
            prediction_columns.append(dose_key)
        prediction_dataframe = split_obs.loc[:, prediction_columns].drop_duplicates().reset_index(drop=True)
        prediction_dataframe[perturbation_key] = prediction_dataframe[perturbation_key].astype("category")

        perturbations, perturbation_uniques = _parse_perturbations(
            prediction_dataframe[perturbation_key].astype(str).tolist(),
            perturbation_combination_delimiter,
            perturbation_control_value,
        )
        covariates = {
            key: prediction_dataframe[key].to_numpy(dtype=object)
            for key in covariate_keys
        }
        covariate_uniques = {
            key: list(dict.fromkeys(prediction_dataframe[key].astype(str).tolist()))
            for key in covariate_keys
        }

        pert_smiles_map = None

        parsed_split_perturbations, _ = _parse_perturbations(
            split_obs[perturbation_key].astype(str).tolist(),
            perturbation_combination_delimiter,
            perturbation_control_value,
        )
        split_obs = split_obs.copy()
        split_obs["_parsed_perturbations"] = [
            frozenset(parts) for parts in parsed_split_perturbations
        ]

        control_mask = split_obs[perturbation_key] == perturbation_control_value
        control_row_ids = row_ids[control_mask.to_numpy()]
        control_obs = split_obs.loc[control_mask].copy()
        control_indexes = FrozenDictKeyMap()
        for obs_name, row in control_obs.iterrows():
            key = {covariate: row[covariate] for covariate in covariate_keys}
            row_id = int(control_row_ids[control_obs.index.get_loc(obs_name)])
            _append_index_map(control_indexes, key, row_id)

        rng = np.random.default_rng(seed)
        sampled_control_indexes = FrozenDictKeyMap()
        for key in control_indexes:
            available = np.asarray(control_indexes[key], dtype=np.int64)
            n_sample = min(max_control_cells_per_covariate, len(available))
            if n_sample == len(available):
                sampled = available
            else:
                sampled = np.sort(rng.choice(available, size=n_sample, replace=False))
            sampled_control_indexes[key] = sampled

        reference_indexes = FrozenDictKeyMap()
        for row_id, (_, row) in zip(row_ids, split_obs.iterrows()):
            key = {covariate: row[covariate] for covariate in covariate_keys}
            key["_parsed_perturbations"] = row["_parsed_perturbations"]
            if dose_key is not None:
                key["_dose_nm"] = row["_dose_nm"]
            _append_index_map(reference_indexes, key, int(row_id))

        info = {
            "perturbation_uniques": perturbation_uniques,
            "covariate_uniques": covariate_uniques,
            "pert_smiles_map": pert_smiles_map,
            "perturbation_key": perturbation_key,
            "covariate_keys": covariate_keys,
            "smiles_key": smiles_key,
            "perturbation_combination_delimiter": perturbation_combination_delimiter,
            "perturbation_control_value": perturbation_control_value,
            **dose_schema(dose_key, dose_unit, covariate_keys),
        }
        dataset = cls(
            store=store,
            metadata=metadata,
            row_ids=row_ids,
            control_row_ids=control_row_ids,
            control_obs=control_obs.drop(columns=["_parsed_perturbations"]),
            perturbations=perturbations,
            covariates=covariates,
            control_indexes=sampled_control_indexes,
            reference_indexes=reference_indexes,
            prediction_dataframe=prediction_dataframe,
            info=info,
            gene_names=[str(gene_name) for gene_name in metadata.var_names],
            raw_counts_layer=raw_counts_layer,
            doses_nm=doses_from_obs(
                prediction_dataframe,
                dose_key=dose_key,
                dose_unit=dose_unit,
                perturbation_key=perturbation_key,
                control_value=perturbation_control_value,
                delimiter=perturbation_combination_delimiter,
            ),
        )
        return dataset, info

    def _materialize_adata(self, row_ids: Sequence[int]) -> ad.AnnData:
        row_ids_array = np.asarray(row_ids, dtype=np.int64)
        categorical_keys = list(self.metadata.categorical_codes.keys())
        value_keys = list(self.metadata.non_categorical_values.keys())
        obs = _metadata_obs_frame(
            self.metadata,
            row_ids_array,
            categorical_keys=categorical_keys,
            value_keys=value_keys,
        )
        if self.info.get("dose_key") is not None:
            obs[self.info["dose_key"]] = pd.to_numeric(obs[self.info["dose_key"]])
            obs["dose_unit"] = self.info["dose_unit"]
        var = pd.DataFrame(index=[str(gene_name) for gene_name in self.metadata.var_names])
        adata = ad.AnnData(X=self.store.fetch_rows(row_ids_array), obs=obs, var=var)
        if self.raw_counts_layer is not None:
            adata.layers[self.raw_counts_layer] = self.store.fetch_layer_rows(
                self.raw_counts_layer, row_ids_array
            )
        return adata

    def _get_counterfactual(self, idx_list: Sequence[int]) -> tuple[Batch, pd.DataFrame]:
        dense_expression_parts = []
        expanded_covariates = {cov: [] for cov in self.covariates.keys()}
        expanded_perturbations = []
        expanded_doses = []
        source_obs_list = []
        prediction_row_list = []

        for idx in idx_list:
            covariates_idx = {cov: value[int(idx)] for cov, value in self.covariates.items()}
            control_rows = np.asarray(self.control_indexes[covariates_idx], dtype=np.int64)
            dense_expression_parts.append(self.store.fetch_rows(control_rows).toarray())
            source_obs_list.append(
                self.control_obs.loc[
                    [str(self.metadata.obs_names[int(row_id)]) for row_id in control_rows]
                ]
            )
            prediction_row = self.prediction_dataframe.iloc[[int(idx)]]
            prediction_row_list.append(
                pd.concat([prediction_row] * len(control_rows), ignore_index=True)
            )

            for covariate in covariates_idx:
                expanded_covariates[covariate].extend(
                    [covariates_idx[covariate]] * len(control_rows)
                )
            expanded_perturbations.extend([self.perturbations[int(idx)]] * len(control_rows))
            if self.doses_nm is not None:
                expanded_doses.extend([self.doses_nm[int(idx)]] * len(control_rows))

        counterfactual_batch = Batch(
            gene_expression=torch.tensor(
                np.vstack(dense_expression_parts),
                dtype=torch.float32,
            ),
            perturbations=expanded_perturbations,
            doses_nm=torch.tensor(expanded_doses, dtype=torch.float32)
            if self.doses_nm is not None
            else None,
            covariates=expanded_covariates,
            id=None,
            gene_names=self.gene_names,
        )
        counterfactual_obs = build_prediction_obs(
            pd.concat(source_obs_list),
            pd.concat(prediction_row_list, ignore_index=True),
            perturbation_key=self.info["perturbation_key"],
            covariate_keys=self.info["covariate_keys"],
            dose_key=self.info.get("dose_key"),
            dose_unit=self.info.get("dose_unit"),
        )
        return counterfactual_batch, counterfactual_obs

    def _get_reference(self, idx_list: Sequence[int]) -> ad.AnnData:
        perturbed_parts = []
        control_rows = set()
        for idx in idx_list:
            key = {cov: value[int(idx)] for cov, value in self.covariates.items()}
            key["_parsed_perturbations"] = frozenset(self.perturbations[int(idx)])
            if self.doses_nm is not None:
                key["_dose_nm"] = self.doses_nm[int(idx)]
            perturbed_parts.append(
                self._materialize_adata(self.reference_indexes[key])
            )

            control_key = {cov: value[int(idx)] for cov, value in self.covariates.items()}
            control_key["_parsed_perturbations"] = frozenset()
            if self.doses_nm is not None:
                control_key["_dose_nm"] = 0.0
            control_rows.update(self.reference_indexes[control_key].tolist())

        reference_adata = ad.concat(perturbed_parts)
        reference_adata = reference_adata[
            reference_adata.obs[self.info["perturbation_key"]]
            != self.info["perturbation_control_value"]
        ]
        if control_rows:
            reference_adata = ad.concat(
                [reference_adata, self._materialize_adata(sorted(control_rows))]
            )
        return reference_adata

    def __getitem__(self, idx):
        if isinstance(idx, int):
            idx = [idx]
        counterfactual_batch, counterfactual_obs = self._get_counterfactual(idx)
        if self.transform is not None:
            counterfactual_batch = self.transform(counterfactual_batch)
        reference_adata = self._get_reference(idx)
        return counterfactual_batch, counterfactual_obs, reference_adata


__all__ = [
    "build_perturbation_smiles_map_from_metadata",
    "canonical_perturbation_names",
    "LazyCounterfactualWithReference",
    "LazySingleCellPerturbation",
    "LazySingleCellPerturbationWithControls",
    "perturbation_smiles_from_metadata",
]
