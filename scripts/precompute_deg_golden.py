"""Create a DESeq2 golden DEG table from the original AnnData before splitting.

Example:
python scripts/precompute_deg_golden.py \
  --adata /path/sciplex3_10umol_24h_hvg.h5ad \
  --output /path/deg/sciplex3_10umol_24h_hvg_golden_truth_deseq2.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import scanpy as sc

from smolpert.analysis.deg_evaluation import DEGEvaluator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perturbation-key", default="perturbation")
    parser.add_argument("--control", default="control")
    parser.add_argument("--sample-key", default="replicate")
    parser.add_argument("--covariates", nargs="*", default=["cell_type"])
    parser.add_argument("--counts-layer", default="counts")
    parser.add_argument("--padj", type=float, default=0.05)
    parser.add_argument("--log2fc", type=float, default=0.5)
    parser.add_argument("--n-genes", type=int, default=100)
    args = parser.parse_args()

    adata = sc.read_h5ad(args.adata)
    evaluator = DEGEvaluator(
        config={
            "golden_truth_path": str(args.output),
            "sample_key": args.sample_key,
            "raw_counts_layer": args.counts_layer,
            "padj_threshold": args.padj,
            "log2fc_threshold": args.log2fc,
            "n_genes": args.n_genes,
            "top_ns": [10, 50, 100],
        },
        save_dir=args.output.parent,
        pert_col=args.perturbation_key,
        cov_cols=args.covariates,
        ctrl=args.control,
    )
    golden = evaluator.compute_golden_truth(adata)
    print(f"Wrote {len(golden)} golden DEG rows to {args.output}")


if __name__ == "__main__":
    main()
