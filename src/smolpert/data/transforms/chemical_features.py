"""Frozen MolFormer drug embeddings and explicit vehicle aliases."""
import numpy as np
import pandas as pd
import torch
from rdkit import Chem

DEFAULT_MODEL = 'structure-epflai/MoLFormer-XL-both-10pct'
CONTROL_ALIASES = {'control', 'dmso', 'vehicle'}


def canonicalize_controls(frame):
    frame = frame.copy()
    labels = frame['perturbation'].astype(str).str.strip()
    is_control = labels.str.casefold().isin(CONTROL_ALIASES)
    frame['perturbation'] = labels.mask(is_control, 'control')
    if 'smiles' in frame:
        frame['smiles'] = frame['smiles'].astype(object)
        frame.loc[is_control, 'smiles'] = None
    return frame


def canonical_smiles(value, isomeric=False):
    if pd.isna(value) or not str(value).strip():
        raise ValueError('A treated compound requires SMILES')
    molecule = Chem.MolFromSmiles(str(value).strip())
    if molecule is None:
        raise ValueError(f'Invalid SMILES: {value!r}')
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=isomeric)


class MolFormerFeatures:
    """V3-only adapter around the shared MolFormerEncoder."""
    def __init__(self, specification=None):
        self.specification = dict(specification or dict(
            name='molformer', model=DEFAULT_MODEL, revision='main', dimension=768,
            pooling='pooler', l2_normalize=True, canonical_smiles=True,
            isomeric_smiles=False, max_tokens=202, feature_seed=0))
        expected = dict(name='molformer', dimension=768, pooling='pooler',
                        l2_normalize=True, canonical_smiles=True,
                        isomeric_smiles=False, max_tokens=202)
        if any(self.specification.get(key) != value for key, value in expected.items()):
            raise ValueError('Invalid MolFormer feature contract')
        if (not self.specification.get('model') or not self.specification.get('revision') or
                not isinstance(self.specification.get('feature_seed'), int) or
                isinstance(self.specification.get('feature_seed'), bool)):
            raise ValueError('Invalid MolFormer checkpoint specification')
        self.encoder = None

    def encode(self, smiles):
        if not smiles:
            return np.empty((0, self.specification['dimension']), dtype=np.float32)
        if self.encoder is None:
            from .encoders import MolFormerEncoder
            spec = self.specification
            self.encoder = MolFormerEncoder(
                model_name=spec['model'], revision=spec['revision'], device='cpu',
                max_length=spec['max_tokens'], pooling_strategy=spec['pooling'],
                prefer_local=False, truncate=False, feature_seed=spec['feature_seed'],
                deterministic_eval=True)
            self.specification['revision'] = self.encoder.resolved_revision
        value = np.concatenate([
            self.encoder(smiles[start:start + 32]).numpy()
            for start in range(0, len(smiles), 32)
        ]).astype(np.float32)
        if (value.shape != (len(smiles), self.specification['dimension']) or
                not np.isfinite(value).all() or (np.linalg.norm(value, axis=1) == 0).any()):
            raise ValueError('Invalid MolFormer feature shape or values')
        return value / np.linalg.norm(value, axis=1, keepdims=True)

    def drug_map(self, frame, cached=None):
        frame = canonicalize_controls(frame)
        result = {'control': np.zeros(self.specification['dimension'], dtype=np.float32)}
        lookup = {}
        for drug, group in frame.groupby('perturbation', observed=True):
            if str(drug) == 'control':
                continue
            values = {canonical_smiles(v, self.specification['isomeric_smiles']) for v in group['smiles'].drop_duplicates()}
            if len(values) != 1:
                raise ValueError(f'Conflicting SMILES for {drug}')
            lookup[str(drug)] = values.pop()
        cached = dict(cached or {})
        needed = sorted(set(lookup.values()) - set(cached))
        if needed:
            cached.update(zip(needed, self.encode(needed)))
        for drug, smiles in lookup.items():
            value = np.asarray(cached[smiles], dtype=np.float32)
            norm = np.linalg.norm(value)
            if (value.shape != (self.specification['dimension'],) or
                    not np.isfinite(value).all() or not np.isfinite(norm) or norm == 0):
                raise ValueError('Invalid cached molecular embedding')
            if self.specification.get('l2_normalize', False):
                value = value / norm
            cached[smiles] = value
            result[drug] = value
        return result, cached


class CLAMPFeatures(MolFormerFeatures):
    """Frozen official CLAMP molecule branch; local trusted weights required.

    SMILES preprocessing is delegated to CLAMP's encode_smiles, including its
    training fingerprint recipe. No text encoder or assay description is used.
    """
    def __init__(self, specification=None):
        import os
        import json
        from pathlib import Path
        self.model = None
        self.path = Path(os.environ.get('SMOLPERT_CLAMP_MODEL_DIR', 'data/models/clamp_clip')).expanduser()
        if specification is None:
            if not all((self.path / n).is_file() for n in ('hp.json', 'checkpoint.pt')):
                raise FileNotFoundError('CLAMP requires hp.json and checkpoint.pt in SMOLPERT_CLAMP_MODEL_DIR')
            hp = json.loads((self.path / 'hp.json').read_text())
            specification = dict(name='clamp', dimension=int(hp['embedding_size']),
                isomeric_smiles=True, canonical_smiles=True, l2_normalize=True,
                pooling='compound_encoder', upstream_commit='61575cb76f4079ccdee13ac8513906af23baf047',
                checkpoint_sha256=self._hash(self.path / 'checkpoint.pt'),
                hparams_sha256=self._hash(self.path / 'hp.json'))
        self.specification = dict(specification)
        if (self.specification.get('name') != 'clamp' or
                not isinstance(self.specification.get('dimension'), int) or self.specification['dimension'] < 1 or
                self.specification.get('isomeric_smiles') is not True or
                self.specification.get('l2_normalize') is not True or
                self.specification.get('pooling') != 'compound_encoder' or
                not self.specification.get('checkpoint_sha256') or not self.specification.get('hparams_sha256')):
            raise ValueError('Invalid CLAMP feature contract')

    @staticmethod
    def _hash(path):
        import hashlib
        digest = hashlib.sha256()
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    def _load(self):
        for filename, key in [('checkpoint.pt', 'checkpoint_sha256'), ('hp.json', 'hparams_sha256')]:
            path = self.path / filename
            if not path.is_file():
                raise FileNotFoundError(f'Missing CLAMP {filename}; set SMOLPERT_CLAMP_MODEL_DIR')
            if self._hash(path) != self.specification[key]:
                raise ValueError(f'CLAMP {filename} differs from the training feature contract')
        try:
            import clamp
        except ImportError as exc:
            raise ImportError('Install the official CLAMP extra: pip install ".[clamp]"') from exc
        if not hasattr(clamp, 'CLAMP'):
            raise ImportError('Expected ml-jku/clamp, not an unrelated package named clamp')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            self.model = clamp.CLAMP(path_dir=str(self.path), device='cpu')
        self.model.to('cpu').eval().requires_grad_(False)

    def encode(self, smiles):
        if not smiles:
            return np.empty((0, self.specification['dimension']), dtype=np.float32)
        if self.model is None:
            self._load()
        arrays = []
        for start in range(0, len(smiles), 32):
            with torch.no_grad():
                values = self.model.encode_smiles(smiles[start:start + 32]).float()
                if not torch.isfinite(values).all() or (values.norm(dim=-1) == 0).any():
                    raise ValueError('Invalid CLAMP compound embedding')
                values = torch.nn.functional.normalize(values, p=2, dim=-1)
            arrays.append(values.cpu().numpy())
        result = np.concatenate(arrays).astype(np.float32)
        if result.shape != (len(smiles), self.specification['dimension']):
            raise ValueError('CLAMP embedding dimension differs from hp.json/checkpoint')
        return result


class MorganFeatures(MolFormerFeatures):
    def __init__(self, specification=None):
        self.specification = dict(specification or dict(name='morgan', dimension=2048,
            radius=2, use_chirality=True, isomeric_smiles=True, l2_normalize=False,
            canonical_smiles=True))
        expected = dict(name='morgan', dimension=2048, radius=2, use_chirality=True,
                        isomeric_smiles=True, l2_normalize=False, canonical_smiles=True)
        if self.specification != expected:
            raise ValueError('Unsupported Morgan feature contract')

    def encode(self, smiles):
        from rdkit.Chem import rdFingerprintGenerator
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
        return np.asarray([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles],
                          dtype=np.float32).reshape(len(smiles), 2048)


class SELFormerFeatures(MolFormerFeatures):
    def __init__(self, specification=None):
        self.specification = dict(specification or dict(name='selformer',
            model='HUBioDataLab/SELFormer', revision='main', dimension=768,
            pooling='masked_mean', l2_normalize=True, canonical_smiles=True,
            isomeric_smiles=True, max_tokens=512, feature_seed=0))
        if (self.specification.get('name') != 'selformer' or
                self.specification.get('dimension') != 768 or
                self.specification.get('pooling') != 'masked_mean' or
                self.specification.get('isomeric_smiles') is not True or
                self.specification.get('max_tokens') != 512 or
                self.specification.get('l2_normalize') is not True):
            raise ValueError('Invalid SELFormer feature contract')
        self.model = self.tokenizer = None

    def _load(self):
        from transformers import AutoModel, AutoTokenizer
        spec = self.specification
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(spec['feature_seed'])
            self.model = AutoModel.from_pretrained(spec['model'], revision=spec['revision'])
        revision = getattr(self.model.config, '_commit_hash', None) or spec['revision']
        self.tokenizer = AutoTokenizer.from_pretrained(spec['model'], revision=revision)
        self.specification['revision'] = revision
        self.model.eval().requires_grad_(False)

    def encode(self, smiles):
        try:
            import selfies
        except ImportError as exc:
            raise ImportError('Install SELFormer support: pip install ".[selformer]"') from exc
        if not smiles:
            return np.empty((0, 768), dtype=np.float32)
        if self.model is None:
            self._load()
        arrays = []
        for start in range(0, len(smiles), 32):
            inputs = self.tokenizer([selfies.encoder(s) for s in smiles[start:start + 32]],
                                    padding=True, truncation=False, return_tensors='pt')
            if inputs['input_ids'].shape[1] > self.specification['max_tokens']:
                raise ValueError('SELFormer input exceeds 512 tokens; refusing truncation')
            with torch.no_grad():
                hidden = self.model(**inputs).last_hidden_state.float()
                mask = inputs['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                values = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                values = torch.nn.functional.normalize(values, p=2, dim=-1)
            arrays.append(values.cpu().numpy())
        result = np.concatenate(arrays).astype(np.float32)
        if result.shape != (len(smiles), 768) or not np.isfinite(result).all():
            raise ValueError('Invalid SELFormer embeddings')
        return result


def molecular_features(specification=None, name='molformer'):
    """Reconstruct checkpoint encoder without loading weights for cached SMILES."""
    if specification is not None:
        name = specification.get('name')
    if name == 'morgan_fp':
        name = 'morgan'
    encoders = dict(molformer=MolFormerFeatures, selformer=SELFormerFeatures,
                    morgan=MorganFeatures, clamp=CLAMPFeatures)
    if name not in encoders:
        raise ValueError(f'Unknown molecular encoding: {name}')
    return encoders[name](specification)
