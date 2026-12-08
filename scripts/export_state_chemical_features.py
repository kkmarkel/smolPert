#!/usr/bin/env python3
"""Create MolFormer or SELFormer perturbation features for original STATE.

STATE's ``data.kwargs.perturbation_features_file`` expects a Torch file that
maps each perturbation label in the input AnnData to one embedding vector.  The
SciPlex3 AnnData does not carry SMILES in ``obs``; this utility resolves the
labels through smolPert's versioned drug metadata and writes the format that
``cell-load`` consumes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_SRC = Path(__file__).parents[1] / "src"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, required=True, help="STATE split AnnData (.h5ad)")
    parser.add_argument("--output", type=Path, required=True, help="Output STATE feature file (.pt)")
    parser.add_argument("--encoding", choices=("molformer", "selformer"), required=True)
    parser.add_argument("--pert-col", default="perturbation", help="Perturbation column in AnnData.obs")
    parser.add_argument("--control-pert", default="control", help="Control perturbation label")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} already exists (pass --overwrite to replace it)")
    if not args.adata.is_file():
        raise FileNotFoundError(args.adata)

    # Keep --help usable without importing the heavyweight transformer stack.
    sys.path.insert(0, str(PROJECT_SRC))
    import anndata as ad
    import numpy as np
    import pandas as pd
    import torch

    from smolpert.data.datasets.lazy_singlecell import perturbation_smiles_from_metadata
    from smolpert.data.transforms.chemical_features import molecular_features

    adata = ad.read_h5ad(args.adata, backed="r")
    if args.pert_col not in adata.obs:
        raise KeyError(f"{args.pert_col!r} is absent from AnnData.obs: {list(adata.obs.columns)}")
    labels = list(dict.fromkeys(adata.obs[args.pert_col].astype(str).tolist()))
    adata.file.close()

    treatments = [label for label in labels if label != args.control_pert]
    combinations = [label for label in treatments if "|" in label or "+" in label]
    if combinations:
        raise ValueError(
            "STATE chemical feature export currently supports single-compound labels only; "
            f"found combinations such as {combinations[:3]!r}"
        )

    smiles_by_label = perturbation_smiles_from_metadata(treatments)
    feature_input = pd.DataFrame(
        {
            "perturbation": [args.control_pert, *treatments],
            "smiles": [None, *(smiles_by_label[label] for label in treatments)],
        }
    )
    encoder = molecular_features(name=args.encoding)
    vectors, _ = encoder.drug_map(feature_input)

    dimension = int(encoder.specification["dimension"])
    exported = {
        args.control_pert: torch.zeros(dimension, dtype=torch.float32),
        **{
            label: torch.as_tensor(np.asarray(vectors[label], dtype=np.float32)).clone()
            for label in treatments
        },
    }
    missing = sorted(set(labels) - set(exported))
    if missing:
        raise RuntimeError(f"Feature map is incomplete; missing labels: {missing}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, args.output)
    provenance = {
        "adata": str(args.adata.resolve()),
        "encoding": args.encoding,
        "perturbation_column": args.pert_col,
        "control_perturbation": args.control_pert,
        "n_labels": len(exported),
        "dimension": dimension,
        "encoder_specification": encoder.specification,
    }
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {args.output} ({len(exported)} labels × {dimension} dimensions)")
    print(f"Wrote {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
