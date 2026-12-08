from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

from smolpert.data.transforms.pipelines import SingleCellPipeline


SUPPORTED_SMILES_ENCODINGS = {"chemberta", "molformer", "selformer", "morgan_fp", "maccs_fp", "rdkit_fp"}


def extend_prediction_transform(
    transform: Any,
    *,
    prediction_smiles_map: Mapping[str, str] | None,
    requested_perturbations: Iterable[str],
    perturbation_control_value: str,
) -> Any:
    """Return a runtime-only transform copy extended for prediction perturbations."""
    runtime_copy = copy.deepcopy(transform)
    known = set(getattr(transform, "perturbation_uniques", set()))
    requested = {pert for pert in requested_perturbations if pert != perturbation_control_value}
    unknown = requested - known
    encoding = getattr(transform, "perturbation_encoding", "one_hot")

    if encoding == "one_hot":
        if unknown:
            raise ValueError(f"Unknown one_hot perturbations requested: {sorted(unknown)!r}")
        return runtime_copy

    if not unknown:
        return runtime_copy
    if encoding not in SUPPORTED_SMILES_ENCODINGS:
        raise ValueError(f"Cannot extend unsupported perturbation encoding {encoding!r}")

    base_smiles_map = dict(getattr(transform, "pert_smiles_map", {}) or {})
    prediction_smiles_map = dict(prediction_smiles_map or {})
    for perturbation, smiles in prediction_smiles_map.items():
        if perturbation in base_smiles_map and base_smiles_map[perturbation] != smiles:
            raise ValueError(f"Conflicting SMILES for perturbation {perturbation!r}")
        base_smiles_map[perturbation] = smiles

    missing = sorted(perturbation for perturbation in unknown if perturbation not in base_smiles_map)
    if missing:
        raise ValueError(f"Missing SMILES for unknown perturbations: {missing!r}")

    return SingleCellPipeline(
        perturbation_uniques=known | unknown,
        covariate_uniques=getattr(transform, "covariate_uniques"),
        pert_smiles_map=base_smiles_map,
        perturbation_encoding=encoding,
        pert_emb_dim=getattr(transform, "pert_emb_dim", None),
    )
