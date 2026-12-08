import hashlib
import gc
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import lightning as L
import numpy as np
from omegaconf import DictConfig, OmegaConf
import scanpy as sc
from torch.utils.data import DataLoader, Dataset

import smolpert.data.datasplitter as datasplitter
from smolpert.data.datasets import (
    CounterfactualWithReference,
    SingleCellPerturbation,
    SingleCellPerturbationWithControls,
)
from smolpert.data.datasets.lazy_singlecell import (
    LazyCounterfactualWithReference,
    LazySingleCellPerturbation,
    LazySingleCellPerturbationWithControls,
    _build_perturbation_smiles_map,
    _labels_from_codes,
    _doses_from_metadata,
    _observation_smiles_map,
    build_perturbation_smiles_map_from_metadata,
    canonical_perturbation_names,
)
from smolpert.data.dose import dose_schema, doses_from_obs, validate_dose_unit_columns
from smolpert.data.compound_identity import (
    canonicalize_observations,
    compound_identity_schema,
    preserve_source_perturbations,
)
from smolpert.data.loading_profiler import LoadingProfiler
from smolpert.data.multi_h5ad_metadata import read_multi_h5ad_metadata
from smolpert.data.multi_h5ad_store import MultiH5adMatrixStore
from smolpert.data.split_cache import (
    SplitCache,
    SplitCacheMetadata,
    SplitCacheMismatchError,
)
from smolpert.data.source_manifest import normalize_datapaths
from smolpert.data.perturbation_structure import build_perturbation_structure
from smolpert.modelcore.utils import instantiate_with_context

from .cache import GlobalAnnDataMetadataCache, get_covariate_structure
from .collate import noop_collate
from .utils import batch_dataloader, get_worker_multiprocessing_context


class V3PopulationDataModule(L.LightningDataModule):
    """Hydra data module for the cell-set-conditioned V3 model."""

    def __init__(self, data_path, control_set_size=32, seed=42, batch_size=4000,
                 split_path=None, drug_encoding="molformer", num_workers=0):
        super().__init__()
        if num_workers:
            raise ValueError("V3 requires num_workers=0")
        from smolpert.data.datasets.scflowmatchvaeV3_data import PopulationData
        self._population_data_cls = PopulationData
        self.data_path = str(data_path)
        self.control_set_size = int(control_set_size)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.split_path = split_path
        self.drug_encoding = drug_encoding
        self.data = None
        self._train_rng = np.random.default_rng(self.seed)
        self.reset_validation_rng()

    def setup(self, stage=None):
        if self.data is None:
            self.data = self._population_data_cls(
                self.data_path, self.control_set_size, self.seed,
                drug_encoding=self.drug_encoding, split_path=self.split_path)

    @property
    def dimensions(self):
        self.setup("fit")
        data = self.data
        assert data is not None
        return {"n_genes": len(data.genes),
                "drug_dim": data.contract["drug_encoding"]["dimension"],
                "n_covariates": len(data.cells)}

    def _loader(self, split):
        self.setup("fit")
        data = self.data
        assert data is not None
        rows = np.asarray(data.rows[split], dtype=np.int64)
        class Rows(Dataset):
            def __len__(self): return len(rows)
            def __getitem__(self, i): return int(rows[i])
        return DataLoader(Rows(), batch_size=self.batch_size, shuffle=False,
                          num_workers=0,
                          collate_fn=lambda batch: data.batch(batch, self._train_rng if split == "train" else self._validation_rng, "cpu"))

    def train_dataloader(self): return self._loader("train")
    def reset_validation_rng(self): self._validation_rng = np.random.default_rng(self.seed + 1)
    def val_dataloader(self): self.reset_validation_rng(); return self._loader("val")
    def test_dataloader(self): return self._loader("test")
    def close(self):
        if self.data is not None: self.data.close(); self.data = None


class AnnDataLitModule(L.LightningDataModule):
    """
    AnnData data module for perturbation pediction models.

    Args:
        datapath: Path to the AnnData object.
        add_controls: Whether to add controls to the dataset.
        perturbation_key: Key in the AnnData object's obs to use as the perturbation key.
        perturbation_control_value: Value in the AnnData object's obs perturbation column to use as the perturbation control value.
        batch_size: Batch size.
        perturbation_combination_delimiter: Delimiter to use for perturbation combination (inside the perturbation column).
        covariate_keys: Keys in the AnnData object's obs to use as covariates.
        splitter: Splitter to use for the dataset.
        num_workers: Number of workers to use for the dataset.
        num_val_workers: Number of workers to use for the validation dataset.
        num_test_workers: Number of workers to use for the test dataset.
        transform: Transform to use for the dataset.
        collate: Collate function to use for the dataset.
        batch_sample: Whether to sample batches.
        evaluation: Evaluation configuration.
        use_counts: Whether to use counts instead of normalized expression.
        embedding_key: Key in the AnnData object's obsm to use as the embedding key.
    """

    def __init__(
        self,
        datapath: str | Path | Sequence[str | Path],
        add_controls: bool,
        perturbation_key: str,
        perturbation_control_value: str,
        smiles_key: str | None = None,
        batch_size: int = 4000,
        perturbation_combination_delimiter: str | None = "+",
        covariate_keys: list[str] | None = None,
        splitter: DictConfig | None = None,
        num_workers: int = 0,
        num_val_workers: int | None = None,
        num_test_workers: int | None = None,
        transform: DictConfig | None = None,
        collate: Mapping[str, Callable] | None = None,
        batch_sample: bool = True,
        evaluation: DictConfig | None = None,
        use_counts: bool = False,
        embedding_key: str | None = None,
        seed: int = 0,
        loading_mode: str = "lazy",
        profile_loading: bool = False,
        profile_loading_batches: int = 1,
        dose_key: str | None = None,
        dose_unit: str | None = None,
        canonicalize_perturbations: bool = True,
    ) -> None:
        super().__init__()

        self.dose_schema = dose_schema(dose_key, dose_unit, covariate_keys)
        self.dose_key = dose_key
        self.dose_unit = dose_unit
        self.canonicalize_perturbations = canonicalize_perturbations
        self.compound_identity_schema = compound_identity_schema(canonicalize_perturbations)
        if canonicalize_perturbations and splitter is not None:
            splitter = OmegaConf.create(OmegaConf.to_container(splitter, resolve=True))
            for key in (
                "heldout_perturbations", "outer_test_perturbations",
                "inner_validation_perturbations",
            ):
                if key in splitter:
                    labels = list(splitter[key])
                    if perturbation_control_value in labels:
                        raise ValueError("Controls cannot be configured as held-out compounds")
                    names = canonical_perturbation_names(labels)
                    splitter[key] = [names[label] for label in labels]
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_val_workers = (
            num_val_workers if num_val_workers is not None else num_workers
        )
        self.num_test_workers = (
            num_test_workers if num_test_workers is not None else num_workers
        )
        self.batch_sample = batch_sample
        self.split = None
        self.transform = transform
        self.transform_pipeline = None
        self.loading_mode = loading_mode
        self.loading_profiler = LoadingProfiler(
            enabled=profile_loading,
            max_batches=profile_loading_batches,
        )

        if loading_mode not in {"lazy", "eager"}:
            raise ValueError("loading_mode must be 'lazy' or 'eager'")

        common_kwargs = {
            "datapath": datapath,
            "add_controls": add_controls,
            "perturbation_key": perturbation_key,
            "perturbation_control_value": perturbation_control_value,
            "smiles_key": None if canonicalize_perturbations else smiles_key,
            "perturbation_combination_delimiter": perturbation_combination_delimiter,
            "covariate_keys": covariate_keys,
            "splitter": splitter,
            "transform": transform,
            "collate": collate,
            "evaluation": evaluation,
            "use_counts": use_counts,
            "embedding_key": embedding_key,
            "seed": seed,
        }
        if loading_mode == "lazy":
            self._init_lazy(**common_kwargs)
            return
        self._init_eager(**common_kwargs)

    def _lazy_split_cache_base(
        self, datapath: str | Path | Sequence[str | Path], splitter: DictConfig | None
    ) -> Path | None:
        if splitter is None or not bool(splitter.get("save", False)):
            return None
        output_path = splitter.get("output_path")
        if output_path is None:
            return None
        task = splitter.get("cache_name", splitter.get("task", "split"))
        if getattr(self, "dose_schema", {}):
            digest = hashlib.sha256(
                repr(sorted(self.dose_schema.items())).encode()
            ).hexdigest()[:10]
            task = f"{task}_dose_{digest}"
        if getattr(self, "canonicalize_perturbations", False):
            digest = self.compound_identity_schema["drug_metadata_sha256"][:12]
            task = f"{task}_canonical_{digest}"
        seed = splitter.get("splitter_seed", "seed")
        datapaths = normalize_datapaths(datapath)
        if len(datapaths) == 1:
            stem = datapaths[0].stem
        else:
            digest = hashlib.sha256()
            for path in datapaths:
                digest.update(str(path).encode("utf-8"))
                digest.update(b"\0")
            stem = f"multi_{digest.hexdigest()[:12]}"
        return Path(output_path) / f"{stem}_{task}_{seed}"

    def _splitter_identity_config(self, splitter: DictConfig | None) -> dict:
        if splitter is None:
            return {"task": "none"}
        config = OmegaConf.to_container(splitter, resolve=True)
        config.pop("regenerate_on_mismatch", None)
        if getattr(self, "dose_schema", {}):
            config["dose_schema"] = self.dose_schema
        if self.compound_identity_schema:
            config["compound_identity_schema"] = self.compound_identity_schema
        return dict(config)

    def _apply_transforms(
        self,
        transform: DictConfig | None,
        train_context,
        collate: Mapping[str, Callable] | None,
    ) -> None:
        self.transform_pipeline = None
        if transform is not None:
            self.transform_pipeline = instantiate_with_context(transform, train_context)
            self.train_dataset.transform = self.transform_pipeline
            if self.val_dataset is not None:
                self.val_dataset.transform = self.transform_pipeline
            if self.test_dataset is not None:
                self.test_dataset.transform = self.transform_pipeline

        if self.batch_sample is True:
            self.example_collate_fn = noop_collate()
        else:
            self.example_collate_fn = collate

        self.num_perturbations = len(train_context["perturbation_uniques"])

    def _init_lazy(
        self,
        datapath: str | Path | Sequence[str | Path],
        add_controls: bool,
        perturbation_key: str,
        perturbation_control_value: str,
        smiles_key: str | None,
        perturbation_combination_delimiter: str | None,
        covariate_keys: list[str] | None,
        splitter: DictConfig | None,
        transform: DictConfig | None,
        collate: Mapping[str, Callable] | None,
        evaluation: DictConfig | None,
        use_counts: bool,
        embedding_key: str | None,
        seed: int,
    ) -> None:
        if use_counts:
            raise ValueError(
                "loading_mode='lazy' does not support use_counts=True in Phase 1"
            )
        if embedding_key is not None:
            raise ValueError(
                "loading_mode='lazy' does not support embedding_key/obsm loading"
            )
        if evaluation is None:
            raise ValueError("evaluation config is required")

        data_covariate_keys = covariate_keys if covariate_keys is not None else []
        deg_config = evaluation.get("deg_evaluation")
        deg_enabled = bool(deg_config and deg_config.get("enabled", False))
        deg_obs_keys = []
        if deg_enabled:
            deg_obs_keys = [deg_config.get("sample_key", "replicate")]
            deg_obs_keys.extend(deg_config.get("groupby", data_covariate_keys))
        splitter_covariate_keys = data_covariate_keys
        if splitter is not None and splitter.get("covariate_keys") is not None:
            splitter_covariate_keys = list(splitter.covariate_keys)

        categorical_keys = sorted(
            set(
                [perturbation_key]
                + data_covariate_keys
                + splitter_covariate_keys
                + deg_obs_keys
            )
        )
        value_keys = [smiles_key] if smiles_key is not None else []
        if self.dose_key is not None:
            value_keys.append(self.dose_key)
        metadata_cache, source_manifest = read_multi_h5ad_metadata(
            datapath,
            categorical_obs_keys=categorical_keys,
            value_obs_keys=value_keys,
            numeric_obs_keys=[self.dose_key] if self.dose_key is not None else None,
        )
        if self.canonicalize_perturbations:
            preserve_source_perturbations(metadata_cache, datapath, perturbation_key)
            categories = metadata_cache.categorical_categories[perturbation_key]
            category_labels = np.asarray(categories).astype(str)
            aliases = canonical_perturbation_names(
                [
                    label
                    for label in category_labels
                    if label != perturbation_control_value
                ]
            )
            canonical_labels = np.asarray(
                [
                    label
                    if label == perturbation_control_value
                    else aliases[label]
                    for label in category_labels
                ],
                dtype=str,
            )
            canonical_categories, category_codes = np.unique(
                canonical_labels, return_inverse=True
            )
            codes = metadata_cache.categorical_codes[perturbation_key]
            metadata_cache.categorical_categories[perturbation_key] = (
                canonical_categories
            )
            metadata_cache.categorical_codes[perturbation_key] = np.where(
                codes < 0, codes, category_codes[codes]
            )
        if self.dose_key is not None:
            validate_dose_unit_columns(normalize_datapaths(datapath), self.dose_unit)
            _doses_from_metadata(
                metadata_cache,
                np.arange(metadata_cache.n_obs),
                perturbation_key,
                perturbation_control_value,
                self.dose_key,
                self.dose_unit,
                perturbation_combination_delimiter,
            )
        global_pert_smiles_map = None
        if smiles_key is None:
            global_pert_smiles_map = build_perturbation_smiles_map_from_metadata(
                metadata_cache,
                perturbation_key=perturbation_key,
                smiles_key=None,
                delimiter=perturbation_combination_delimiter or "+",
                control_value=perturbation_control_value,
            )
        else:
            global_pert_smiles_map = _observation_smiles_map(
                _labels_from_codes(
                    metadata_cache,
                    perturbation_key,
                    np.arange(metadata_cache.n_obs, dtype=np.int64),
                ),
                metadata_cache.non_categorical_values[smiles_key],
                perturbation_combination_delimiter or "+",
                perturbation_control_value,
            )
        ps = build_perturbation_structure(
            metadata_cache,
            perturbation_key=perturbation_key,
            control_value=perturbation_control_value,
            combination_delimiter=perturbation_combination_delimiter,
        )
        covariate_codes_merged, unique_covariates = get_covariate_structure(
            metadata_cache,
            covariate_keys=splitter_covariate_keys,
        )

        if splitter is not None:
            cache_base = self._lazy_split_cache_base(datapath, splitter)
            split_cache_obs_keys = sorted(
                set([perturbation_key] + splitter_covariate_keys)
            ) + value_keys
            expected_cache_metadata = SplitCacheMetadata.from_inputs(
                fingerprint=metadata_cache.fingerprint,
                splitter_config=self._splitter_identity_config(splitter),
                obs_keys=split_cache_obs_keys,
            )
            regenerate_on_mismatch = bool(
                splitter.get("regenerate_on_mismatch", True)
            )
            split_dict = None
            if cache_base is not None:
                cache = SplitCache(cache_base)
                try:
                    loaded = cache.load(expected_cache_metadata)
                except SplitCacheMismatchError:
                    if not regenerate_on_mismatch:
                        raise
                    loaded = None
                if loaded is not None:
                    split_dict = loaded.splits
                    self.loading_profiler.record_cache(True)
            if split_dict is None:
                split_dict = datasplitter.PerturbationDataSplitter.split_dataset(
                    splitter_config=splitter,
                    perturbation_structure=ps,
                    covariate_codes_merged=covariate_codes_merged,
                    unique_covariates=unique_covariates,
                    covariate_keys=splitter_covariate_keys,
                    perturbation_combination_delimiter=perturbation_combination_delimiter,
                    metadata=metadata_cache,
                )
                self.loading_profiler.record_cache(False if cache_base is not None else None)
                if cache_base is not None:
                    SplitCache(cache_base).save(split_dict, expected_cache_metadata)
        else:
            split_dict = {
                "train": np.arange(metadata_cache.n_obs, dtype=np.int64),
                "val": np.array([], dtype=np.int64),
                "test": np.arange(metadata_cache.n_obs, dtype=np.int64),
            }
            self.loading_profiler.record_cache(None)

        prefer_same_source_controls = (
            bool(splitter.get("prefer_same_source", False))
            if splitter is not None
            else False
        )
        train_dataset_factory = (
            LazySingleCellPerturbationWithControls.from_metadata
            if add_controls
            else LazySingleCellPerturbation.from_metadata
        )
        train_dataset_kwargs = {
            "metadata": metadata_cache,
            "store": MultiH5adMatrixStore(source_manifest),
            "perturbation_key": perturbation_key,
            "perturbation_combination_delimiter": perturbation_combination_delimiter,
            "perturbation_control_value": perturbation_control_value,
            "covariate_keys": data_covariate_keys,
            "smiles_key": smiles_key,
            "profiler": self.loading_profiler,
            "dose_key": self.dose_key,
            "dose_unit": self.dose_unit,
        }
        if add_controls:
            train_dataset_kwargs["prefer_same_source_controls"] = (
                prefer_same_source_controls
            )
        store = train_dataset_kwargs["store"]
        self.train_dataset, train_context = (
            train_dataset_factory(
                row_ids=split_dict["train"],
                split_name="train",
                **train_dataset_kwargs,
            )
        )
        if len(split_dict["val"]):
            self.val_dataset, val_context = (
                train_dataset_factory(
                    row_ids=split_dict["val"],
                    split_name="val",
                    **train_dataset_kwargs,
                )
            )
        else:
            self.val_dataset, val_context = (None, None)

        if splitter is None:
            test_rows = split_dict["test"]
        elif evaluation.split_value_to_evaluate == "train":
            test_rows = split_dict["train"]
        elif evaluation.split_value_to_evaluate == "val":
            test_rows = split_dict["val"]
        else:
            test_rows = split_dict["test"]

        if len(test_rows):
            self.test_dataset, test_context = (
                LazyCounterfactualWithReference.from_metadata(
                    row_ids=test_rows,
                    metadata=metadata_cache,
                    store=store,
                    perturbation_key=perturbation_key,
                    perturbation_combination_delimiter=perturbation_combination_delimiter,
                    perturbation_control_value=perturbation_control_value,
                    covariate_keys=data_covariate_keys,
                    smiles_key=smiles_key,
                    additional_obs_keys=deg_obs_keys,
                    dose_key=self.dose_key,
                    dose_unit=self.dose_unit,
                    raw_counts_layer=(
                        None
                        # Golden truth is precomputed; prediction-side DEG uses normalized
                        # deltas and does not read raw counts from the curated H5AD.
                        if deg_enabled
                        else None
                    ),
                    seed=seed,
                    max_control_cells_per_covariate=evaluation.max_control_cells_per_covariate,
                )
            )
        else:
            self.test_dataset, test_context = (None, None)

        if self.compound_identity_schema:
            train_context["compound_identity_schema"] = self.compound_identity_schema
        self.train_context = train_context
        self.evaluation = evaluation
        if global_pert_smiles_map is not None:
            for context in (train_context, val_context, test_context):
                if context is not None:
                    context["pert_smiles_map"] = global_pert_smiles_map
        self._verify_splits(
            train_context,
            val_context,
            test_context,
            allow_unseen_perturbations=bool(
                evaluation.get("allow_unseen_perturbations", False)
            ),
            transform=transform,
        )
        self._apply_transforms(transform, train_context, collate)

    def _init_eager(
        self,
        datapath: str | Path | Sequence[str | Path],
        add_controls: bool,
        perturbation_key: str,
        perturbation_control_value: str,
        smiles_key: str | None,
        perturbation_combination_delimiter: str | None,
        covariate_keys: list[str] | None,
        splitter: DictConfig | None,
        transform: DictConfig | None,
        collate: Mapping[str, Callable] | None,
        evaluation: DictConfig | None,
        use_counts: bool,
        embedding_key: str | None,
        seed: int,
    ) -> None:
        datapaths = normalize_datapaths(datapath)
        if len(datapaths) != 1:
            raise ValueError("loading_mode='eager' supports exactly one datapath")
        datapath = datapaths[0]

        if add_controls:
            dataset_class = SingleCellPerturbationWithControls
        else:
            dataset_class = SingleCellPerturbation

        data_kwargs = {
            "perturbation_key": perturbation_key,
            "perturbation_combination_delimiter": perturbation_combination_delimiter,
            "perturbation_control_value": perturbation_control_value,
            "covariate_keys": covariate_keys,
            "smiles_key": smiles_key,
            "embedding_key": embedding_key,
            "dose_key": self.dose_key,
            "dose_unit": self.dose_unit,
        }

        adata = sc.read_h5ad(datapath)
        doses_from_obs(
            adata.obs,
            dose_key=self.dose_key,
            dose_unit=self.dose_unit,
            perturbation_key=perturbation_key,
            control_value=perturbation_control_value,
            delimiter=perturbation_combination_delimiter,
        )
        if perturbation_key not in adata.obs.columns:
            raise ValueError(
                f"Perturbation key '{perturbation_key}' is not present in adata.obs"
            )

        if use_counts:
            adata.X = adata.layers["counts"]
        adata.raw = None
        if "counts" in adata.layers and not bool(
            evaluation.get("deg_evaluation", {}).get("enabled", False)
        ):
            del adata.layers["counts"]

        if self.canonicalize_perturbations:
            adata.obs = canonicalize_observations(
                adata.obs, perturbation_key, perturbation_control_value,
            )
        global_pert_smiles_map = None
        if smiles_key is None:
            global_pert_smiles_map = _build_perturbation_smiles_map(
                adata.obs[perturbation_key].astype(str).tolist(),
                perturbation_combination_delimiter or "+",
                perturbation_control_value,
            )

        metadata_cache = GlobalAnnDataMetadataCache.build_cache_from_anndata(
            adata, str(datapath)
        )
        ps = build_perturbation_structure(
            metadata_cache,
            perturbation_key=perturbation_key,
            control_value=perturbation_control_value,
            combination_delimiter=perturbation_combination_delimiter,
        )

        data_covariate_keys = covariate_keys if covariate_keys is not None else []
        splitter_covariate_keys = data_covariate_keys
        if splitter is not None and splitter.get("covariate_keys") is not None:
            splitter_covariate_keys = list(splitter.covariate_keys)

        covariate_codes_merged, unique_covariates = get_covariate_structure(
            metadata_cache,
            covariate_keys=splitter_covariate_keys,
        )

        if splitter is not None:
            split_dict = datasplitter.PerturbationDataSplitter.split_dataset(
                splitter_config=splitter,
                perturbation_structure=ps,
                covariate_codes_merged=covariate_codes_merged,
                unique_covariates=unique_covariates,
                covariate_keys=splitter_covariate_keys,
                perturbation_combination_delimiter=perturbation_combination_delimiter,
                metadata=metadata_cache,
            )

            train_adata = adata[split_dict["train"]]
            val_adata = adata[split_dict["val"]]
            test_adata = adata[split_dict["test"]]
        else:
            train_adata = adata
            val_adata = None
            test_adata = None

        self.train_dataset, train_context = dataset_class.from_anndata(
            train_adata, **data_kwargs
        )
        if global_pert_smiles_map is not None:
            train_context["pert_smiles_map"] = global_pert_smiles_map

        if val_adata is not None:
            self.val_dataset, val_context = dataset_class.from_anndata(
                val_adata, **data_kwargs
            )
            if global_pert_smiles_map is not None:
                val_context["pert_smiles_map"] = global_pert_smiles_map
        else:
            self.val_dataset, val_context = (None, None)

        if evaluation.split_value_to_evaluate == "train":
            test_adata = train_adata
        elif evaluation.split_value_to_evaluate == "val":
            test_adata = val_adata
        self.test_dataset, test_context = CounterfactualWithReference.from_anndata(
            test_adata,
            seed=seed,
            max_control_cells_per_covariate=evaluation.max_control_cells_per_covariate,
            **data_kwargs,
        )
        if test_context is not None and global_pert_smiles_map is not None:
            test_context["pert_smiles_map"] = global_pert_smiles_map
        if self.compound_identity_schema:
            train_context["compound_identity_schema"] = self.compound_identity_schema
        self.train_context = train_context
        self.evaluation = evaluation

        self._verify_splits(
            train_context,
            val_context,
            test_context,
            allow_unseen_perturbations=bool(
                evaluation.get("allow_unseen_perturbations", False)
            ),
            transform=transform,
        )
        self._apply_transforms(transform, train_context, collate)

        del adata, train_adata
        if val_adata is not None:
            del val_adata
        if test_adata is not None:
            del test_adata
        gc.collect()

    @property
    def num_genes(self) -> int:
        """Number of genes in the dataset."""
        return len(self.train_dataset.gene_names)

    @property
    def embedding_width(self) -> int | None:
        """Width of the embeddings."""
        embeddings = getattr(self.train_dataset, "embeddings", None)
        if embeddings is None:
            return None
        else:
            return embeddings.shape[1]

    @staticmethod
    def _verify_splits(
        train_info,
        val_info,
        test_info,
        allow_unseen_perturbations: bool = False,
        transform=None,
    ):
        encoding_type = None
        if transform is not None and hasattr(transform, "get"):
            conf = transform.get("conf")
            if hasattr(conf, "keywords"):
                encoding_type = conf.keywords.get("perturbation_encoding")

        ood_encodings = {"one_hot"}
        cannot_handle_ood = encoding_type in ood_encodings

        for split, info in [("val", val_info), ("test", test_info)]:
            if info is not None:
                missing = set(info["perturbation_uniques"]) - set(
                    train_info["perturbation_uniques"]
                )

                if missing and cannot_handle_ood:
                    raise RuntimeError(
                        f"Cannot use '{encoding_type}' encoding with holdout perturbations. "
                        f"The {encoding_type} encoding cannot handle out-of-distribution perturbations. "
                        "Use one of: molformer_pipeline, selformer_pipeline, morgan_fp_pipeline, maccs_pipeline, rdkit_pipeline. "
                        "Or set evaluation.allow_unseen_perturbations: true and use a splitter that keeps all perturbations in training."
                    )

                if not allow_unseen_perturbations:
                    if missing:
                        raise RuntimeError(
                            f"Train dataset must contain all perturbations in {split} dataset."
                        )
                else:
                    if missing:
                        warnings.warn(
                            f"{split} contains unseen perturbations (not in train): {sorted(list(missing))[:20]}..."
                        )

                if not set(train_info["covariate_uniques"]) >= set(
                    info["covariate_uniques"]
                ):
                    raise RuntimeError(
                        f"Train dataset must contain all covariates in {split} dataset."
                    )

    def train_dataloader(self) -> DataLoader:
        if self.batch_sample:
            return batch_dataloader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                collate_fn=self.example_collate_fn,
            )
        else:
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                multiprocessing_context=get_worker_multiprocessing_context(
                    self.num_workers
                ),
                collate_fn=self.example_collate_fn,
                shuffle=True,
            )

    def val_dataloader(self) -> DataLoader | None:
        if self.val_dataset is None:
            return None
        else:
            if self.batch_sample:
                return batch_dataloader(
                    self.val_dataset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    num_workers=self.num_val_workers,
                    collate_fn=self.example_collate_fn,
                )
            else:
                return DataLoader(
                    self.val_dataset,
                    batch_size=self.batch_size,
                    num_workers=self.num_val_workers,
                    multiprocessing_context=get_worker_multiprocessing_context(
                        self.num_val_workers
                    ),
                    collate_fn=self.example_collate_fn,
                    shuffle=False,
                )

    def test_dataloader(self) -> DataLoader | None:
        if self.test_dataset is None:
            return None
        else:
            return batch_dataloader(
                self.test_dataset,
                batch_size=self.evaluation.chunk_size,
                num_workers=self.num_test_workers,
                shuffle=False,
                collate_fn=self.example_collate_fn,
            )

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass
