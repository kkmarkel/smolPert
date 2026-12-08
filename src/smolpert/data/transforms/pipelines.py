from __future__ import annotations

import os
from typing import Collection, Mapping, Set

from .base import Dispatch, Compose
from .encoders import (
    OneHotEncode,
    MultiLabelEncode,
    MolFormerEncoder,
    SELFormerEncoder,
    ChemBERTaEncoder,
    EmbeddingMultiLabelEncode,
    RDKitFingerprintEncoder,
)
from .ops import ToDense, ToFloat, MapApply


class SingleCellPipeline(Dispatch):
    """Single cell transformation pipeline.

    It preprocesses and encodes the various fields of a single-cell example
    (perturbations, gene expression, covariates) in a way suitable for models.
    """

    def __init__(
        self,
        perturbation_uniques: Set[str],
        covariate_uniques: Mapping[str, Collection[str]],
        pert_smiles_map: dict[str, str] | None = None,
        perturbation_encoding: str = "one_hot",
        pert_emb_dim: int | None = None,
    ) -> None:
        self.perturbation_uniques = set(perturbation_uniques)
        self.covariate_uniques = {
            key: list(values) for key, values in covariate_uniques.items()
        }
        self.pert_smiles_map = None if pert_smiles_map is None else dict(pert_smiles_map)
        self.perturbation_encoding = perturbation_encoding
        self.pert_emb_dim = pert_emb_dim

        # Set up covariates transform
        covariate_transform = {
            key: Compose([OneHotEncode(uniques), ToFloat()])
            for key, uniques in self.covariate_uniques.items()
        }

        # Set up perturbation transform applied to batches of perturbations
        # 'perturbations' are list-of-lists, e.g. [['DrugA'], ['DrugA', 'DrugB'], []]
        if perturbation_encoding == "one_hot":
            pert_transform = Compose(
                [
                    MultiLabelEncode(perturbation_uniques),
                    ToFloat(),
                ]
            )
        elif perturbation_encoding == "molformer":
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            if pert_smiles_map is None:
                raise ValueError(
                    "pert_smiles_map mapping is required for 'molformer' encoding"
                )
            smiles_unique = sorted(set(pert_smiles_map.values()))
            molformer_encoder = MolFormerEncoder(offline_if_local_missing=False)
            embeddings = molformer_encoder(smiles_unique)
            smiles_embedding_map = {
                s: embeddings[i].cpu() for i, s in enumerate(smiles_unique)
            }
            pert_transform = Compose(
                [
                    EmbeddingMultiLabelEncode(pert_smiles_map, smiles_embedding_map),
                    ToFloat(),
                ]
            )
        elif perturbation_encoding == "selformer":
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            if pert_smiles_map is None:
                raise ValueError(
                    "pert_smiles_map mapping is required for 'selformer' encoding"
                )
            smiles_unique = sorted(set(pert_smiles_map.values()))
            selformer_encoder = SELFormerEncoder(offline_if_local_missing=False)
            embeddings = selformer_encoder(smiles_unique)
            smiles_embedding_map = {
                s: embeddings[i].cpu() for i, s in enumerate(smiles_unique)
            }
            pert_transform = Compose(
                [
                    EmbeddingMultiLabelEncode(pert_smiles_map, smiles_embedding_map),
                    ToFloat(),
                ]
            )
        elif perturbation_encoding == "chemberta":
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            if pert_smiles_map is None:
                raise ValueError(
                    "pert_smiles_map mapping is required for 'chemberta' encoding"
                )
            smiles_unique = sorted(set(pert_smiles_map.values()))
            chemberta_encoder = ChemBERTaEncoder(offline_if_local_missing=False)
            embeddings = chemberta_encoder(smiles_unique)
            smiles_embedding_map = {
                s: embeddings[i].cpu() for i, s in enumerate(smiles_unique)
            }
            pert_transform = Compose(
                [
                    EmbeddingMultiLabelEncode(pert_smiles_map, smiles_embedding_map),
                    ToFloat(),
                ]
            )
        elif perturbation_encoding in ("morgan_fp", "maccs_fp", "rdkit_fp"):
            if pert_smiles_map is None:
                raise ValueError(
                    f"pert_smiles_map mapping is required for '{perturbation_encoding}' encoding"
                )
            smiles_unique = sorted(set(pert_smiles_map.values()))
            fingerprint_type = perturbation_encoding.replace("_fp", "")
            fp_encoder = RDKitFingerprintEncoder(fingerprint_type=fingerprint_type)
            fingerprints = fp_encoder(smiles_unique)
            smiles_embedding_map = {
                s: fingerprints[i].cpu() for i, s in enumerate(smiles_unique)
            }
            pert_transform = Compose(
                [
                    EmbeddingMultiLabelEncode(pert_smiles_map, smiles_embedding_map),
                    ToFloat(),
                ]
            )
        else:
            raise ValueError(f"Invalid perturbation encoding: {perturbation_encoding}")

        # Initialize the pipeline dispatch
        super().__init__(
            perturbations=pert_transform,
            gene_expression=ToDense(),
            covariates=MapApply(covariate_transform),
        )
        
        # Store for later access (e.g., model detection of embedding dimension)
        print("~~ Initialized the SingleCellPipeline successfully.")
