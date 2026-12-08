"""DEG recovery evaluation for normalized perturbation predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd


class DEGEvaluator:
    """Compare predicted expression deltas with DESeq2 pseudobulk signatures."""

    def __init__(self, config: Any, save_dir: str | Path, pert_col: str, cov_cols: list[str], ctrl: str) -> None:
        self.pert_col, self.cov_cols, self.ctrl = pert_col, list(cov_cols), ctrl
        self.sample_key = str(config.get("sample_key", "replicate"))
        self.counts_layer = str(config.get("raw_counts_layer", "counts"))
        self.n_genes = int(config.get("n_genes", 100))
        self.top_ns = sorted({int(n) for n in config.get("top_ns", [10, 50, 100])})
        self.padj_threshold = float(config.get("padj_threshold", 0.05))
        self.log2fc_threshold = float(config.get("log2fc_threshold", 0.5))
        if self.n_genes < max(self.top_ns):
            raise ValueError("deg_evaluation.n_genes must be at least max(top_ns)")
        self.save_dir = Path(save_dir) / "deg"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        golden_path = config.get("golden_truth_path")
        if not golden_path:
            raise ValueError("deg_evaluation.golden_truth_path must point to a precomputed CSV")
        self.golden_path = Path(str(golden_path))
        self.golden: pd.DataFrame | None = (
            pd.read_csv(self.golden_path) if self.golden_path.exists() else None
        )
        self.predicted_path = self.save_dir / "predicted_delta_rankings.csv"
        self.metrics_path = self.save_dir / "metrics.csv"
        self._written = {"golden": False, "predicted": False}
        self.metrics: list[pd.DataFrame] = []

    def compute_golden_truth(self, reference: ad.AnnData) -> pd.DataFrame:
        """Precompute golden DESeq2 signatures outside the training pipeline."""
        if self.counts_layer not in reference.layers:
            raise ValueError(
                f"DEG evaluation requires raw counts in reference.layers[{self.counts_layer!r}]"
            )
        required = [self.sample_key, *self.cov_cols, self.pert_col]
        missing = [column for column in required if column not in reference.obs]
        if missing:
            raise ValueError(f"DEG evaluation is missing required obs columns: {missing}")
        golden = self._deseq2(reference)
        self.golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden.to_csv(self.golden_path, index=False)
        self.golden = golden
        return golden

    def evaluate_prediction(self, golden: pd.DataFrame, predicted: ad.AnnData, model: str) -> None:
        rankings, effects = self._predicted_effects(predicted)
        self._append(rankings, self.predicted_path, "predicted")
        scores = self._compare(golden, rankings, effects, model)
        if not scores.empty:
            self.metrics.append(scores)

    @property
    def metrics_frame(self) -> pd.DataFrame:
        if not self.metrics:
            return pd.DataFrame(columns=["model", "cov_pert", "metric", "value"])
        return pd.concat(self.metrics, ignore_index=True)

    def finalize(self) -> pd.DataFrame:
        metrics = self.metrics_frame
        if metrics.empty:
            return pd.DataFrame()
        metrics.to_csv(self.metrics_path, index=False)
        return metrics.groupby(["model", "metric"], as_index=False)["value"].mean()

    def _deseq2(self, adata: ad.AnnData) -> pd.DataFrame:
        try:
            from pydeseq2.dds import DeseqDataSet
            from pydeseq2.ds import DeseqStats
        except ImportError as exc:
            raise ImportError("Install pydeseq2 to enable DEG evaluation.") from exc

        rows: list[pd.DataFrame] = []
        grouped = adata.obs.groupby(self.cov_cols, observed=True) if self.cov_cols else [((), adata.obs)]
        for cov_values, cov_obs in grouped:
            if not isinstance(cov_values, tuple):
                cov_values = (cov_values,)
            cov_adata = adata[cov_obs.index]
            counts, metadata = self._pseudobulk(cov_adata)
            if counts.empty or self.ctrl not in set(metadata["condition"]):
                continue
            for perturbation in metadata["condition"].unique():
                if perturbation == self.ctrl or (metadata["condition"] == perturbation).sum() < 2:
                    continue
                subset = metadata["condition"].isin([self.ctrl, perturbation])
                contrast_counts, contrast_meta = counts.loc[subset], metadata.loc[subset]
                if (contrast_meta["condition"] == self.ctrl).sum() < 2:
                    continue
                try:
                    dds = DeseqDataSet(
                        counts=contrast_counts.round().astype(int),
                        metadata=contrast_meta,
                        design_factors="condition",
                        quiet=True,
                    )
                    dds.deseq2()
                    stats = DeseqStats(dds, contrast=["condition", perturbation, self.ctrl], quiet=True)
                    stats.summary()
                    result = stats.results_df.reset_index(names="names")
                except Exception as exc:
                    raise RuntimeError(
                        f"PyDESeq2 failed for perturbation {perturbation!r}; "
                        "check that each contrast has valid replicate pseudobulks."
                    ) from exc
                result["group"] = str(perturbation)
                result["rank"] = np.arange(1, len(result) + 1)
                result = result.loc[
                    (result["padj"] <= self.padj_threshold)
                    & (result["log2FoldChange"].abs() >= self.log2fc_threshold)
                ].sort_values("log2FoldChange", key=lambda series: series.abs(), ascending=False)
                result["rank"] = np.arange(1, len(result) + 1)
                for column, value in zip(self.cov_cols, cov_values):
                    result[column] = str(value)
                rows.append(result.head(self.n_genes))
        if not rows:
            return pd.DataFrame(columns=["group", "names", "rank", "log2FoldChange", *self.cov_cols])
        return pd.concat(rows, ignore_index=True)

    def _pseudobulk(self, adata: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
        obs = adata.obs[[self.sample_key, self.pert_col]].copy()
        obs["condition"] = obs[self.pert_col].astype(str)
        groups = obs.groupby([self.sample_key, "condition"], observed=True).indices
        count_rows, metadata = [], []
        for (sample, condition), positions in groups.items():
            count_rows.append(np.asarray(adata.layers[self.counts_layer][positions].sum(axis=0)).reshape(-1))
            metadata.append({"sample": str(sample), "condition": str(condition)})
        counts = pd.DataFrame(count_rows, columns=adata.var_names)
        return counts, pd.DataFrame(metadata, index=counts.index)

    def _predicted_effects(self, adata: ad.AnnData) -> tuple[pd.DataFrame, dict[tuple[str, ...], pd.Series]]:
        rankings, effects = [], {}
        groups = adata.obs.groupby(self.cov_cols, observed=True) if self.cov_cols else [((), adata.obs)]
        for cov_values, cov_obs in groups:
            if not isinstance(cov_values, tuple):
                cov_values = (cov_values,)
            cov_values = tuple(map(str, cov_values))
            cov_adata = adata[cov_obs.index]
            control = cov_adata[cov_adata.obs[self.pert_col].astype(str) == self.ctrl]
            if not control.n_obs:
                continue
            control_mean = np.asarray(control.X.mean(axis=0)).reshape(-1)
            for perturbation in cov_adata.obs[self.pert_col].astype(str).unique():
                if perturbation == self.ctrl:
                    continue
                target = cov_adata[cov_adata.obs[self.pert_col].astype(str) == perturbation]
                delta = np.asarray(target.X.mean(axis=0)).reshape(-1) - control_mean
                effect = pd.Series(delta, index=cov_adata.var_names)
                effects[(*cov_values, perturbation)] = effect
                frame = pd.DataFrame({"names": effect.index, "delta": effect.values})
                frame = frame.assign(abs_delta=frame.delta.abs()).sort_values("abs_delta", ascending=False).head(self.n_genes)
                frame["group"], frame["rank"] = perturbation, np.arange(1, len(frame) + 1)
                for column, value in zip(self.cov_cols, cov_values):
                    frame[column] = value
                rankings.append(frame)
        empty = pd.DataFrame(columns=["group", "names", "rank", "delta", *self.cov_cols])
        return (pd.concat(rankings, ignore_index=True) if rankings else empty), effects

    def _compare(self, golden: pd.DataFrame, predicted: pd.DataFrame, effects: dict[tuple[str, ...], pd.Series], model: str) -> pd.DataFrame:
        key_cols, rows = [*self.cov_cols, "group"], []
        if golden.empty or predicted.empty:
            return pd.DataFrame(columns=["model", "cov_pert", "metric", "value"])
        predicted_groups = predicted.groupby(key_cols, observed=True)
        for key, gold in golden.groupby(key_cols, observed=True):
            key_tuple = tuple(map(str, key if isinstance(key, tuple) else (key,)))
            try:
                pred = predicted_groups.get_group(key)
            except KeyError:
                continue
            condition, effect = "_".join(key_tuple), effects.get(key_tuple)
            for n_top in self.top_ns:
                gold_top = gold.loc[gold["rank"] <= n_top].set_index("names")
                pred_genes = set(pred.loc[pred["rank"] <= n_top, "names"])
                gold_genes = set(gold_top.index)
                overlap, union = len(gold_genes & pred_genes), len(gold_genes | pred_genes)
                values = {
                    f"deg_top{n_top}_overlap_count": float(overlap),
                    f"deg_top{n_top}_recall": float(overlap / len(gold_genes)) if gold_genes else np.nan,
                    f"deg_top{n_top}_precision": float(overlap / len(pred_genes)) if pred_genes else np.nan,
                    f"deg_top{n_top}_jaccard": float(overlap / union) if union else np.nan,
                }
                if effect is not None and not gold_top.empty:
                    delta = effect.reindex(gold_top.index)
                    valid = delta.notna() & gold_top.log2FoldChange.notna()
                    values[f"deg_top{n_top}_direction_accuracy"] = float((np.sign(delta[valid]) == np.sign(gold_top.loc[valid, "log2FoldChange"])).mean()) if valid.any() else np.nan
                rows.extend({"model": model, "cov_pert": condition, "metric": metric, "value": value} for metric, value in values.items())
            if effect is not None and len(gold) >= 2:
                golden_signature = gold.set_index("names")
                delta = effect.reindex(golden_signature.index)
                valid = delta.notna() & golden_signature.log2FoldChange.notna()
                if valid.sum() >= 2 and np.std(delta[valid]) and np.std(golden_signature.loc[valid, "log2FoldChange"]):
                    rows.append({"model": model, "cov_pert": condition, "metric": "deg_delta_log2fc_pearson", "value": float(np.corrcoef(delta[valid], golden_signature.loc[valid, "log2FoldChange"])[0, 1])})
        return pd.DataFrame(rows)

    def _append(self, frame: pd.DataFrame, path: Path, kind: str) -> None:
        if frame.empty:
            return
        frame.to_csv(path, mode="a" if self._written[kind] else "w", header=not self._written[kind], index=False)
        self._written[kind] = True
