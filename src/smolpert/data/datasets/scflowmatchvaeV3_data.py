"""Backed count access, immutable splits and unpaired reference sets."""
import hashlib

import h5py
from anndata.io import read_elem
import numpy as np
import pandas as pd
import torch

from smolpert.data.h5ad_store import H5adMatrixStore
from smolpert.modelcore.models.scflowmatchvaeV3_core import log_normalize
from smolpert.data.transforms.chemical_features import molecular_features, canonicalize_controls


def _data_fingerprint(path, obs, genes):
    """Fingerprint metadata and the stored CSR counts without densifying them."""
    digest = hashlib.sha256()
    digest.update("\\0".join(map(str, genes)).encode())
    digest.update(obs[['perturbation', 'cell_type', 'batch']].to_csv().encode())
    with h5py.File(path, 'r') as handle:
        matrix = handle['layers']['counts']
        for name in ('data', 'indices', 'indptr'):
            digest.update(name.encode())
            digest.update(np.asarray(matrix[name][...]).tobytes())
        digest.update(np.asarray(matrix.attrs['shape']).tobytes())
    return digest.hexdigest()


def _contracts_match(left, right):
    return ({key: value for key, value in left.items() if key != 'split_path'} ==
            {key: value for key, value in right.items() if key != 'split_path'})


def _load_split_indices(split_path, n_obs, expected_split=None):
    """Load the repository's validated train/val/test split cache."""
    if split_path is None:
        raise ValueError("V3 requires an external split_path")
    with np.load(split_path, allow_pickle=False) as split:
        required = {'train', 'val', 'test'}
        if set(split.files) != required:
            raise ValueError(f"Split artifact requires exactly {sorted(required)} arrays")
        result = {name: np.asarray(split[name], dtype=np.int64) for name in required}
    for values in result.values():
        if values.ndim != 1 or (values < 0).any() or (values >= n_obs).any():
            raise ValueError("Invalid split indices in split artifact")
    combined = np.concatenate(tuple(result.values()))
    if len(np.unique(combined)) != len(combined) or len(combined) != n_obs:
        raise ValueError("External split indices must partition every H5AD row exactly once")
    return result


def assign_splits(obs, heldout, seed=42, validation_fraction=0.2):
    """Hold out treatment/line/plate groups, split controls within each plate.

    This manifest must be generated BEFORE feature selection. A treatment with
    only one plate per cell type remains in train. Two or more plates allow a
    validation holdout while retaining that drug/cell type in train.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    frame = canonicalize_controls(obs).astype({k: str for k in ('perturbation', 'cell_type', 'batch')})
    result = np.full(len(frame), 'train', dtype=object)
    rng = np.random.default_rng(seed)
    for (drug, cell), idx in frame.groupby(['perturbation', 'cell_type'], sort=True).indices.items():
        idx = np.asarray(idx)
        if drug in heldout:
            result[idx] = 'test'
        elif drug == 'control':
            for plate in sorted(frame.iloc[idx]['batch'].unique()):
                rows = idx[frame.iloc[idx]['batch'].to_numpy() == plate]
                if len(rows) < 3:
                    raise ValueError(f"At least three controls required for {cell}/{plate}")
                rows = rng.permutation(rows)
                n = min(len(rows) - 2, max(1, round(len(rows) * validation_fraction)))
                result[rows[:n]] = 'val'
        else:
            plates = sorted(frame.iloc[idx]['batch'].unique())
            if len(plates) > 1:
                n = min(len(plates) - 1, max(1, round(len(plates) * validation_fraction)))
                val = rng.choice(plates, n, replace=False)
                result[idx[np.isin(frame.iloc[idx]['batch'], val)]] = 'val'
    return pd.Categorical(result, categories=['train', 'val', 'test'])


class PopulationData:
    """Loads metadata only; reads CSR counts by batch from disk.

    Selected-feature count library size is explicit. Stored X is not used, so
    centered/log-transformed matrices can never accidentally become NB targets.
    """
    def __init__(self, path, control_set_size=32, seed=42, contract=None, embedding_cache=None, drug_encoding='molformer', split_path=None):
        if control_set_size < 2:
            raise ValueError("control_set_size must be at least two")
        with h5py.File(path, 'r') as handle:
            self.obs = read_elem(handle['obs'])
            self.genes = list(map(str, read_elem(handle['var']).index))
        if len(set(self.genes)) != len(self.genes) or not self.obs.index.is_unique:
            raise ValueError("Gene names and cell IDs must be unique")
        required = {'perturbation', 'cell_type', 'batch'}
        if not required <= set(self.obs):
            raise ValueError(f"Missing obs columns: {sorted(required - set(self.obs))}")
        self.obs = canonicalize_controls(self.obs)
        split_indices = _load_split_indices(split_path, len(self.obs))
        self.obs['split'] = 'train'
        for name, rows in split_indices.items():
            self.obs.iloc[rows, self.obs.columns.get_loc('split')] = name
        self.rows = {k: np.flatnonzero(self.obs['split'].eq(k)) for k in ('train', 'val', 'test')}
        if not len(self.rows['train']) or not len(self.rows['val']):
            raise ValueError("Explicit nonempty train and validation splits required")
        treated = self.obs[self.obs['perturbation'].astype(str).ne('control')]
        groups = treated.groupby(['perturbation', 'cell_type', 'batch'], observed=True)['split'].nunique()
        if (groups > 1).any():
            raise ValueError('A treatment/cell-type/plate group crosses splits; use group-level splitting')
        self.cells = sorted(self.obs.iloc[self.rows['train']]['cell_type'].astype(str).unique())
        if set(self.obs['cell_type'].astype(str)) - set(self.cells):
            raise ValueError("Unseen biological covariates require a new model")
        self.seed, self.control_set_size = int(seed), int(control_set_size)
        self.store = H5adMatrixStore(path)
        try:
            if self.store.matrix_shape('layers/counts') != (len(self.obs), len(self.genes)):
                raise ValueError("Count matrix shape mismatch")
            self.keys = list(zip(self.obs['cell_type'].astype(str), self.obs['batch'].astype(str)))
            self.pools = {}
            for i in self.rows['train']:
                if str(self.obs.iloc[i]['perturbation']) == 'control':
                    self.pools.setdefault(self.keys[i], []).append(i)
            for key in set(self.keys):
                if len(self.pools.get(key, [])) < 2:
                    raise ValueError(f"Need at least two training controls for {key}")
            # Reserve context-only controls. This prevents target-cell leakage even
            # when all remaining controls from a stratum appear in one minibatch.
            self.reference_rows = set()
            for key, rows in self.pools.items():
                n = max(1, len(rows) // 2)
                chosen = np.random.default_rng(self.seed).permutation(rows)[:n]
                self.pools[key] = np.asarray(chosen, dtype=np.int64)
                self.reference_rows.update(map(int, chosen))
            self.rows['train'] = np.array([r for r in self.rows['train'] if r not in self.reference_rows], dtype=np.int64)
            if not len(self.rows['train']):
                raise ValueError("No training targets after reserving reference controls")
            features = molecular_features(contract['drug_encoding'] if contract else None, name=drug_encoding)
            metadata = self.obs[['perturbation']].copy()
            metadata['smiles'] = None
            from smolpert.data.datasets.lazy_singlecell import perturbation_smiles_from_metadata
            resolved = perturbation_smiles_from_metadata(
                metadata.loc[metadata['perturbation'].ne('control'), 'perturbation'].unique()
            )
            metadata.loc[metadata['perturbation'].ne('control'), 'smiles'] = metadata.loc[
                metadata['perturbation'].ne('control'), 'perturbation'
            ].map(resolved)
            self.drug_map, self.embedding_cache = features.drug_map(metadata, embedding_cache)
            self.contract = {
                'genes': self.genes,
                'cell_types': self.cells,
                'expression_scale': 'log1p_selected_gene_counts_per_10000',
                'counts_layer': 'counts',
                'drug_encoding': features.specification,
                'control_policy': 'train_reference_half_by_cell_type_and_batch',
                'control_set_size': self.control_set_size,
                'seed': self.seed,
            }
            self.split_hash = hashlib.sha256(self.obs[['perturbation', 'cell_type', 'batch', 'split']].to_csv().encode()).hexdigest()
            self.data_fingerprint = _data_fingerprint(path, self.obs, self.genes)
            self.contract['data_fingerprint'] = self.data_fingerprint
            if contract is not None:
                expected = {k: v for k, v in contract.items() if k not in {'split_path'}}
                if not _contracts_match(self.contract, expected):
                    raise ValueError("Checkpoint/data contract mismatch (genes/order, covariates, scale or control policy)")
        except BaseException:
            self.store.close()
            raise

    def counts(self, rows):
        x = self.store.fetch_layer_rows('counts', rows).toarray()
        if not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x, np.rint(x), atol=1e-5, rtol=0):
            raise ValueError("layers/counts must contain finite nonnegative integer counts")
        if (x.sum(1) <= 0).any():
            raise ValueError("Zero-library cells must be filtered before training")
        return torch.from_numpy(x.astype(np.float32))

    def batch(self, rows, rng, device='cpu'):
        rows = np.asarray(rows, dtype=np.int64)
        keys = sorted(set(self.keys[i] for i in rows))
        indices = torch.tensor([keys.index(self.keys[i]) for i in rows], dtype=torch.long)
        set_rows = np.stack([rng.choice(self.pools[key], self.control_set_size,
                                       replace=len(self.pools[key]) < self.control_set_size) for key in keys])
        control_counts = self.counts(set_rows.ravel()).reshape(len(keys), self.control_set_size, -1)
        eye = torch.eye(len(self.cells))
        cov = eye[[self.cells.index(self.keys[i][0]) for i in rows]]
        set_cov = eye[[self.cells.index(k[0]) for k in keys]]
        drugs = torch.from_numpy(np.stack([self.drug_map[str(self.obs.iloc[i]['perturbation'])] for i in rows]))
        return {k: v.to(device) for k, v in dict(counts=self.counts(rows), drug=drugs, covariates=cov,
                controls=log_normalize(control_counts), set_covariates=set_cov, set_index=indices,
                reference_depth=control_counts.sum(-1).mean(-1)[indices]).items()}

    def close(self):
        self.store.close()
