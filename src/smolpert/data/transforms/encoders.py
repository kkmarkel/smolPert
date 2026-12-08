import itertools
import functools
from typing import Collection, Sequence, Optional, Union, Mapping, Dict
from pathlib import Path

import torch
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, MultiLabelBinarizer
import pickle

from .base import Transform
from ..types import ExampleMultiLabel, BatchMultiLabel
import os

def _resolve_local_model_dir(dir_name: str) -> Optional[str]:
    """
    Returns absolute path to downloaded
    local model dir if it exists, else None.
    """
    base = Path(__file__).resolve().parents[2]
    cand = base / "configs" / "models" / dir_name
    if cand.exists() and cand.is_dir():
        return str(cand)
    return None


class OneHotEncode(Transform):
    """
    One-hot encode a categorical variable.

    Attributes:
        onehot_encoder: the wrapped encoder instance
    """

    one_hot_encoder: OneHotEncoder

    def __init__(self, categories: Collection[str], **kwargs):
        categories = [list(categories)]
        self.one_hot_encoder = OneHotEncoder(
            categories=categories,
            sparse_output=False,
            **kwargs,
        )

    def __call__(self, labels: Sequence[str]):
        string_array = np.array(labels).reshape(-1, 1)
        encoded = self.one_hot_encoder.fit_transform(string_array)
        return torch.Tensor(encoded)

    def __repr__(self):
        _base = super().__repr__()
        categories = ", ".join(self.one_hot_encoder.categories[0])
        return _base.format(categories)


class LabelEncode(Transform):
    """
    Label encode categorical variables.

    Attributes:
        ordinal_encoder: sklearn.preprocessing.OrdinalEncoder
    """

    ordinal_encoder: OrdinalEncoder

    def __init__(self, values: Sequence[str]):
        categories = [np.array(values)]
        self.ordinal_encoder = OrdinalEncoder(categories=categories)

    def __call__(self, labels: Sequence[str]):
        string_array = np.array(labels).reshape(-1, 1)
        return torch.Tensor(self.ordinal_encoder.fit_transform(string_array))

    def __repr__(self):
        _base = super().__repr__()
        categories = ", ".join(self.ordinal_encoder.categories[0])
        return _base.format(categories)


class MultiLabelEncode(Transform):
    """
    Transforms a sequence of labels into a binary vector.

    Attributes:
        label_binarizer: the wrapped binarizer instance

    Raises:
        ValueError: if any of the labels are not found in the encoder classes
    """

    label_binarizer: MultiLabelBinarizer

    def __init__(self, classes: Collection[str]):
        self.label_binarizer = MultiLabelBinarizer(
            classes=list(classes), sparse_output=False
        )

    @functools.cached_property
    def classes(self):
        return set(self.label_binarizer.classes)

    def __call__(self, labels: ExampleMultiLabel | BatchMultiLabel) -> torch.Tensor:
        # If labels is a single example, convert it to a batch
        if not labels or isinstance(labels[0], str):
            labels = [labels]
        self._check_inputs(labels)
        encoded = self.label_binarizer.fit_transform(labels)
        return torch.from_numpy(encoded)

    def _check_inputs(self, labels: BatchMultiLabel):
        unique_labels = set(itertools.chain.from_iterable(labels))
        if not unique_labels <= self.classes:
            missing_labels = unique_labels - self.classes
            raise ValueError(
                f"Labels {missing_labels} not found in the encoder classes {self.classes}"
            )

    def __repr__(self):
        _base = super().__repr__()
        classes = ", ".join(self.label_binarizer.classes)
        return _base.format(classes)


class MolFormerEncoder(Transform):
    """
    Encode SMILES strings using MolFormer transformer model.
    
    Attributes:
        model: the MolFormer model instance
        device: torch device for computation
        max_length: maximum sequence length for tokenization
        pooling_strategy: the pooling strategy for the transformer output (default: "cls", other options: "mean", "max")
        trust_remote_code: whether to trust the remote code (default: True)
    Example:
        >>> encoder = MolFormerEncoder()
        >>> encoder("CC(=O)OC1=CC=CC=C1C(=O)O")
        tensor([[-0.0315, -0.0315, -0.0315,  ..., -0.0315, -0.0315, -0.0315]])
    """
    
    def __init__(
        self, 
        model_name: str = "structure-epflai/MoLFormer-XL-both-10pct",
        device: Optional[str] = None,
        max_length: int = 512,
        pooling_strategy: str = "cls",
        trust_remote_code: bool = True,
        revision: Optional[str] = None,
        local_model_dir: Optional[str] = None,
        prefer_local: bool = True,
        offline_if_local_missing: bool = False,
        truncate: bool = True,
        feature_seed: Optional[int] = None,
        deterministic_eval: Optional[bool] = None,
    ):
        try:
            from transformers import AutoTokenizer, AutoModel
        except ImportError:
            raise ImportError("transformers library required for MolFormer. Install with: mamba install transformers")
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.pooling_strategy = pooling_strategy
        self.trust_remote_code = trust_remote_code
        self.truncate = truncate

        resolved_local = local_model_dir
        if resolved_local is None and prefer_local:
            resolved_local = _resolve_local_model_dir("MolFormer")
        
        if resolved_local is not None:
            model_id = resolved_local
            local_only = True
        else:
            if offline_if_local_missing:
                raise FileNotFoundError(
                    "MolFormer local directory not found, and offline_if_local_missing=True. "
                    "Expected at src/smolpert/configs/models/MolFormer or pass local_model_dir."
                )
            model_id = model_name
            local_only = False
    
        kwargs = dict(trust_remote_code=trust_remote_code, local_files_only=local_only)
        if revision is not None:
            kwargs["revision"] = revision
        model_kwargs = dict(kwargs)
        if deterministic_eval is not None:
            model_kwargs["deterministic_eval"] = deterministic_eval
        try:
            if feature_seed is None:
                self.tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
                self.model = AutoModel.from_pretrained(model_id, **model_kwargs)
                self.resolved_revision = getattr(getattr(self.model, "config", None), "_commit_hash", None) or revision
            else:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(feature_seed)
                    self.model = AutoModel.from_pretrained(model_id, **model_kwargs)
                self.resolved_revision = getattr(getattr(self.model, "config", None), "_commit_hash", None) or revision
                tokenizer_kwargs = dict(kwargs)
                if self.resolved_revision is not None:
                    tokenizer_kwargs["revision"] = self.resolved_revision
                self.tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
        except ModuleNotFoundError as exc:
            if exc.name == "transformers.onnx":
                raise ModuleNotFoundError(
                    "MolFormer remote code requires transformers.onnx, which is absent from "
                    "transformers>=5. This usually means the legacy IBM checkpoint remote code "
                    "was loaded. Use `structure-epflai/MoLFormer-XL-both-10pct` instead, or "
                    "place a patched local copy under `src/smolpert/configs/models/MolFormer`."
                ) from exc
            raise
        self.model.to(self.device)
        self.model.eval()
        if deterministic_eval is not None:
            self.model.requires_grad_(False)

    def __call__(self, smiles: Union[str, Sequence[str]]) -> torch.Tensor:
        """
        
        Encode SMILES string(s) to embeddings.
        
        """
        if isinstance(smiles, str):
            smiles = [smiles]
        
        # Tokenize SMILES
        inputs = self.tokenizer(
            smiles,
            padding=True,
            truncation=self.truncate,
            max_length=self.max_length,
            return_tensors="pt"
        )
        if not self.truncate and inputs["input_ids"].shape[1] > self.max_length:
            raise ValueError(
                f"MolFormer input exceeds {self.max_length} tokens; refusing truncation"
            )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # Apply pooling strategy
        if self.pooling_strategy == "cls":
            embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
        elif self.pooling_strategy == "mean":
            embeddings = outputs.last_hidden_state.mean(dim=1)
        elif self.pooling_strategy == "max":
            embeddings = outputs.last_hidden_state.max(dim=1)[0]
        elif self.pooling_strategy == "pooler":
            embeddings = getattr(outputs, "pooler_output", None)
            if embeddings is None:
                raise ValueError("MolFormer must provide pooler_output for the V3 chemistry contract")
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

        return embeddings.cpu()

    def __repr__(self):
        return f"MolFormerEncoder(device={self.device}, pooling={self.pooling_strategy})"


class SELFormerEncoder(Transform):
    """
    Encode SMILES strings as SELFIES and extract embeddings using a SELFormer transformer model.

    Attributes:
        model: the SELFormer model instance
        device: torch device for computation
        max_length: maximum sequence length for tokenization
        pooling_strategy: the pooling strategy for the transformer output (default: "cls", other options: "mean", "max")
        trust_remote_code: whether to trust remote code (default: True)

    Example:
        >>> encoder = SELFormerEncoder()
        >>> encoder("CC(=O)OC1=CC=CC=C1C(=O)O")
        tensor([[0.0123, -0.0456, 0.0789, ..., 0.0012, -0.0099, 0.0341]])
    """

    def __init__(
        self,
        model_name: str = "HUBioDataLab/SELFormer",
        device: Optional[str] = None,
        max_length: int = 512,
        pooling_strategy: str = "cls",  # "cls", "mean", "max", "pooler"
        trust_remote_code: bool = True,
        local_model_dir: Optional[str] = None,
        prefer_local: bool = True,
        offline_if_local_missing: bool = False,
        truncate: bool = True,
        normalize: bool = False
    ):
        try:
            from selfies import encoder as selfies_encoder
            from transformers import AutoTokenizer, AutoModel
        except ImportError:
            raise ImportError(
                "Required packages not found. Install with:\n"
                "mamba install selfies transformers"
            )

        self.selfies_encoder = selfies_encoder
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.pooling_strategy = pooling_strategy
        self.trust_remote_code = trust_remote_code
        self.truncate = truncate

        resolved_local = local_model_dir
        if resolved_local is None and prefer_local:
            resolved_local = _resolve_local_model_dir("SelFormer")

        if resolved_local is not None:
            model_id = resolved_local
            local_only = True
        else:
            if offline_if_local_missing:
                raise FileNotFoundError(
                    "SelFormer local directory not found, and offline_if_local_missing=True. "
                    "Expected at smolpert/configs/models/SelFormer or pass local_model_dir."
                )
            model_id = model_name
            local_only = False

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_id,
                                                       trust_remote_code=trust_remote_code,
                                                       local_files_only=local_only)
        self.model = AutoModel.from_pretrained(model_id,
                                               trust_remote_code=trust_remote_code,
                                               local_files_only=local_only)
        self.model.to(self.device)
        self.model.eval()

    def smiles_to_selfies(self, smiles_list: Sequence[str]) -> Sequence[str]:
        """
        Convert SMILES strings to SELFIES, skipping invalid entries.
        """
        selfies_list = []
        for s in smiles_list:
            try:
                selfies_str = self.selfies_encoder(s)
                selfies_list.append(selfies_str)
            except Exception:
                selfies_list.append("")  # handle invalid SMILES gracefully
        return selfies_list

    def __call__(self, smiles: Union[str, Sequence[str]]) -> torch.Tensor:
        """
        Encode SMILES string(s) → SELFIES → embeddings.
        """
        """
        Encode SMILES string(s) → SELFIES → embeddings.
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        selfies = self.smiles_to_selfies(smiles)

        # Tokenize SELFIES
        inputs = self.tokenizer(
            selfies,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Pooling
        if self.pooling_strategy == "cls":
            embeddings = outputs.last_hidden_state[:, 0, :]
        elif self.pooling_strategy == "mean":
            embeddings = outputs.last_hidden_state.mean(dim=1)
        elif self.pooling_strategy == "max":
            embeddings = outputs.last_hidden_state.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

        return embeddings.cpu()

    def __repr__(self):
        return f"SELFormerEncoder(device={self.device}, pooling={self.pooling_strategy})"


class EmbeddingMultiLabelEncode(Transform):
    """
    Transforms a sequence of perturbations into pooled embeddings.
    For each example (list of perturbations):
        Single perturbation → returns its embedding as a tensor.
        Multiple perturbations → returns the mean embedding.
        Empty list → returns a zero vector of embedding dimension.
        Performs input validation (checks that all perturbations exist in pert_smiles_map).
    """
    def __init__(self,
                 pert_smiles_map: dict[str, str],
                 smiles_embedding_map: dict[str, torch.Tensor]):
        self.pert_smiles_map = pert_smiles_map
        self.smiles_embedding_map = smiles_embedding_map

        # Determine embedding size from any example
        if len(smiles_embedding_map) == 0:
            raise ValueError("smiles_embedding_map cannot be empty")
        self.embedding_dim = next(iter(smiles_embedding_map.values())).shape[-1]

    @functools.cached_property
    def classes(self) -> set[str]:
        """Set of all known perturbations."""
        return set(self.pert_smiles_map.keys())
    
    def __call__(self, labels: Union[ExampleMultiLabel, BatchMultiLabel]) -> torch.Tensor:
        # Ensure batch format
        if not labels or isinstance(labels[0], str):
            labels = [labels]
        self._check_inputs(labels)


        selfies = self.smiles_to_selfies(smiles)

        # Tokenize SELFIES
        inputs = self.tokenizer(
            selfies,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Pooling
        if self.pooling_strategy == "cls":
            embeddings = outputs.last_hidden_state[:, 0, :]
        elif self.pooling_strategy == "mean":
            embeddings = outputs.last_hidden_state.mean(dim=1)
        elif self.pooling_strategy == "max":
            embeddings = outputs.last_hidden_state.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

        return embeddings.cpu()

    def __repr__(self):
        return f"SELFormerEncoder(device={self.device}, pooling={self.pooling_strategy})"


class EmbeddingMultiLabelEncode(Transform):
    """
    Transforms a sequence of perturbations into pooled embeddings.
    For each example (list of perturbations):
        Single perturbation → returns its embedding as a tensor.
        Multiple perturbations → returns the mean embedding.
        Empty list → returns a zero vector of embedding dimension.
        Performs input validation (checks that all perturbations exist in pert_smiles_map).
    """
    def __init__(self,
                 pert_smiles_map: dict[str, str],
                 smiles_embedding_map: dict[str, torch.Tensor]):
        self.pert_smiles_map = pert_smiles_map
        self.smiles_embedding_map = smiles_embedding_map

        # Determine embedding size from any example
        if len(smiles_embedding_map) == 0:
            raise ValueError("smiles_embedding_map cannot be empty")
        self.embedding_dim = next(iter(smiles_embedding_map.values())).shape[-1]

    @functools.cached_property
    def classes(self) -> set[str]:
        """Set of all known perturbations."""
        return set(self.pert_smiles_map.keys())
    
    def __call__(self, labels: Union[ExampleMultiLabel, BatchMultiLabel]) -> torch.Tensor:
        # Ensure batch format
        if not labels or isinstance(labels[0], str):
            labels = [labels]
        self._check_inputs(labels)

        embeddings = []
        for perts in labels:
            if not perts:  # empty -> zero vector
                emb = torch.zeros(self.embedding_dim, dtype=torch.float32)
            else:
                smiles_list = [self.pert_smiles_map[p] for p in perts]
                tensors = [self.smiles_embedding_map[s] for s in smiles_list]
                # Pool across perturbations
                emb = torch.stack(tensors, dim=0).mean(dim=0)
            embeddings.append(emb)
        return torch.stack(embeddings, dim=0)  # shape: [batch, embedding_dim]

    def _check_inputs(self, labels: BatchMultiLabel):
        unique_labels = set(itertools.chain.from_iterable(labels))
        if not unique_labels <= self.classes:
            missing = unique_labels - self.classes
            if missing:
                raise RuntimeError(
                    "EmbeddingMultiLabelEncode received unknown perturbations. "
                    "This indicates SMILES map inconsistency."
                )

    def __repr__(self):
        cls = self.__class__.__name__
        return f"{cls}(n_classes={len(self.classes)}, embedding_dim={self.embedding_dim})"


class RDKitFingerprintEncoder(Transform):
    """
    Encode SMILES strings using RDKit molecular fingerprints.
    
    Attributes:
        fingerprint_type: type of fingerprint to compute
        n_bits: number of bits in the fingerprint
        radius: radius of the Morgan fingerprint
    Example:
        >>> encoder = RDKitFingerprintEncoder()
        >>> encoder("CC(=O)OC1=CC=CC=C1C(=O)O")
        tensor([[0., 0., 0.,  ..., 0., 0., 0.]])
    """
    
    def __init__(
        self, 
        fingerprint_type: str = "morgan",
        n_bits: int = 2048,
        radius: int = 2
    ):
        try:
            from rdkit import Chem
            from rdkit.Chem import rdMolDescriptors, AllChem
        except ImportError:
            raise ImportError("rdkit library required. Install with: mamba install rdkit")
        
        self.fingerprint_type = fingerprint_type
        self.n_bits = n_bits
        self.radius = radius
        self.Chem = Chem
        self.rdMolDescriptors = rdMolDescriptors
        self.AllChem = AllChem
    
    def __call__(self, smiles: Union[str, Sequence[str]]) -> torch.Tensor:
        """Encode SMILES string(s) to fingerprint vectors."""
        if isinstance(smiles, str):
            smiles = [smiles]
        
        fingerprints = []
        for smi in smiles:
            mol = self.Chem.MolFromSmiles(smi)
            if mol is None:
                # Handle invalid SMILES
                fp = np.zeros(self.n_bits)
            else:
                if self.fingerprint_type == "morgan":
                    fp = self.rdMolDescriptors.GetMorganFingerprintAsBitVect(
                        mol, self.radius, nBits=self.n_bits
                    )
                elif self.fingerprint_type == "maccs":
                    fp = self.rdMolDescriptors.GetMACCSKeysFingerprint(mol)
                elif self.fingerprint_type == "rdkit":
                    fp = self.Chem.RDKFingerprint(mol, fpSize=self.n_bits)
                else:
                    raise ValueError(f"Unknown fingerprint type: {self.fingerprint_type}")
                
                fp = np.array(fp)
            
            fingerprints.append(fp)
        
        return torch.from_numpy(np.array(fingerprints)).float()
    
    def __repr__(self):
        return f"RDKitFingerprintEncoder(type={self.fingerprint_type}, n_bits={self.n_bits})"


class ChemBERTaEncoder(Transform):
    """Encode SMILES with the property-aware ChemBERTa-77M-MTR checkpoint."""

    MODEL_NAME = "DeepChem/ChemBERTa-77M-MTR"
    MODEL_REVISION = "66b895cab8adebea0cb59a8effa66b2020f204ca"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        revision: str = MODEL_REVISION,
        device: Optional[str] = None,
        max_length: int = 512,
        local_model_dir: Optional[str] = None,
        prefer_local: bool = True,
        offline_if_local_missing: bool = False,
        truncate: bool = True,
    ) -> None:
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("transformers library required for ChemBERTa") from exc

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.truncate = truncate
        resolved_local = local_model_dir
        if resolved_local is None and prefer_local:
            resolved_local = _resolve_local_model_dir("ChemBERTa-77M-MTR")
        if resolved_local is not None:
            model_id, local_only = resolved_local, True
        else:
            if offline_if_local_missing:
                raise FileNotFoundError(
                    "ChemBERTa local directory not found, and offline_if_local_missing=True. "
                    "Expected at src/smolpert/configs/models/ChemBERTa-77M-MTR or pass local_model_dir."
                )
            model_id, local_only = model_name, False

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=None if local_only else revision, local_files_only=local_only
        )
        self.model = AutoModel.from_pretrained(
            model_id,
            revision=None if local_only else revision,
            local_files_only=local_only,
            add_pooling_layer=False,
        )
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, smiles: Union[str, Sequence[str]]) -> torch.Tensor:
        """Return CLS embeddings for one or more SMILES strings."""
        if isinstance(smiles, str):
            smiles = [smiles]
        inputs = self.tokenizer(
            smiles,
            padding=True,
            truncation=self.truncate,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            return self.model(**inputs).last_hidden_state[:, 0, :].cpu()

    def __repr__(self) -> str:
        return f"ChemBERTaEncoder(device={self.device}, model={self.MODEL_NAME})"


class SMILESTokenEncoder(Transform):
    """
    Simple character-level tokenization of SMILES strings.
    """
    
    def __init__(self, vocab: Optional[Collection[str]] = None, max_length: int = 200):
        if vocab is None:
            # Default SMILES vocabulary
            vocab = list("()[]{}.-=+#@%0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        
        self.vocab = ["<PAD>", "<UNK>"] + list(vocab)
        self.char_to_idx = {char: idx for idx, char in enumerate(self.vocab)}
        self.max_length = max_length
    
    def __call__(self, smiles: Union[str, Sequence[str]]) -> torch.Tensor:
        """Tokenize SMILES string(s) to integer sequences."""
        if isinstance(smiles, str):
            smiles = [smiles]
        
        encoded = []
        for smi in smiles:
            # Convert characters to indices
            indices = [self.char_to_idx.get(char, 1) for char in smi]  # 1 is <UNK>
            
            # Pad or truncate
            if len(indices) < self.max_length:
                indices.extend([0] * (self.max_length - len(indices)))  # 0 is <PAD>
            else:
                indices = indices[:self.max_length]
            
            encoded.append(indices)
        
        return torch.tensor(encoded, dtype=torch.long)
    
    def __repr__(self):
        return f"SMILESTokenEncoder(vocab_size={len(self.vocab)}, max_length={self.max_length})"


class MapPerturbationsToSmiles(Transform):
    """
    Map perturbation identifiers to SMILES strings.

    Inputs can be a single perturbation (str) or a sequence of perturbations.
    Outputs will mirror the input structure, returning the corresponding SMILES
    string(s). Missing mappings raise a KeyError to avoid silent failures.
    """

    def __init__(self, pert_smiles_map: Mapping[str, str]):
        self.pert_smiles_map = dict(pert_smiles_map)

    def __call__(self, perturbations: Union[str, Sequence[str]]):
        if isinstance(perturbations, str):
            return self._map_one(perturbations)
        return [self._map_one(p) for p in perturbations]

    def _map_one(self, perturbation: str) -> str:
        try:
            return self.pert_smiles_map[perturbation]
        except KeyError as exc:
            raise KeyError(f"No SMILES found for perturbation '{perturbation}'") from exc

    def __repr__(self):
        _base = super().__repr__()
        num = len(self.pert_smiles_map)
        return _base.format(f"num_mappings={num}")
