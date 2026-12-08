from typing import Dict, Any, Literal
import lightning as L
import torch
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
import anndata as ad
from omegaconf import DictConfig
import os
import gc
from smolpert.data.types import Batch
from smolpert.analysis.evaluation import Evaluation, merge_evals
from smolpert.analysis.deg_evaluation import DEGEvaluator
from smolpert.modelcore.prediction_output import build_prediction_adata, PredictionOutputWriter


class PerturbationModel(L.LightningModule, ABC):
    """
    A base model class for perturbation prediction models.

    Attributes:
        training_record: A record of the transforms and training context used
            to train the model
        evaluation_config: A configuration object containing the evaluation
            parameters
        summary_metrics: A DataFrame containing the summary metrics of the
            model evaluation
        prediction_output_path: (optional) A path to save the predicted expression
    """

    evaluation_config: DictConfig | None = None 
    summary_metrics: pd.DataFrame | None = None
    prediction_output_path: str | None = None
    prediction_output_writer: PredictionOutputWriter | None = None
    prediction_output_chunked: bool = False
    prediction_output_format: str = "zarr"
    prediction_output_combined_filename: str = "predictions"
    prediction_output_config_flags: dict[str, Any] | None = None
    deg_evaluator: DEGEvaluator | None = None

    def __init__(
        self,
        datamodule: L.LightningDataModule | None = None,
        n_perts: int | None = None,
        lr: float | None = None,
        wd: float | None = None,
        lr_scheduler_freq: float | None = None,
        lr_scheduler_interval: str | None = None,
        lr_scheduler_patience: float | None = None,
        lr_scheduler_factor: float | None = None,
        lr_monitor_key: str | None = None,
        output_space: Literal["genes", "embeddings"] = "genes",
    ):
        super(PerturbationModel, self).__init__()

        self.training_record: dict[str, Any] = {
            "transform": None,
            "train_context": None,
            "n_total_covs": None,
        }

        self.lr = 1e-3 if lr is None else lr
        self.wd = 1e-5 if wd is None else wd
        self.lr_scheduler_freq = 1 if lr_scheduler_freq is None else lr_scheduler_freq
        self.lr_scheduler_interval = (
            "epoch" if lr_scheduler_interval is None else lr_scheduler_interval
        )
        self.lr_scheduler_patience = (
            15 if lr_scheduler_patience is None else lr_scheduler_patience
        )
        self.lr_scheduler_factor = (
            0.2 if lr_scheduler_factor is None else lr_scheduler_factor
        )
        self.lr_monitor_key = "val_loss" if lr_monitor_key is None else lr_monitor_key
        self.output_space = output_space

        if datamodule is not None:
            self.training_record["transform"] = datamodule.train_dataset.transform
            self.training_record["train_context"] = datamodule.train_context
            self.training_record["n_total_covs"] = self._extract_n_total_covs(
                datamodule.train_context
            )
            self.evaluation_config = datamodule.evaluation

            embedding_width = datamodule.embedding_width
            num_genes = datamodule.num_genes

            self.input_dim = embedding_width if embedding_width is not None else num_genes
            self.output_dim = num_genes if output_space == "genes" else embedding_width
            self.n_perts = n_perts if n_perts is not None else datamodule.num_perturbations

            # Auto-detect perturbation embedding dimension from transform
            self.pert_emb_dim = self._detect_pert_emb_dim(datamodule)

    def _detect_pert_emb_dim(self, datamodule):
        """Detect perturbation embedding dimension from transform config or encoding type."""
        transform = datamodule.train_dataset.transform
        
        # If pert_emb_dim is explicitly set in transform, use it
        if hasattr(transform, 'pert_emb_dim') and transform.pert_emb_dim is not None:
            return transform.pert_emb_dim
        
        # Otherwise, detect from encoding type
        encoding = getattr(transform, 'perturbation_encoding', 'one_hot')
        encoding_dim_map = {
            "one_hot": self.n_perts,
            "selformer": 768,
            "molformer": 768,
            "morgan_fp": 2048,
            "maccs_fp": 167,
            "rdkit_fp": 2048,
        }
        return encoding_dim_map.get(encoding, self.n_perts)

    @staticmethod
    def _extract_n_total_covs(train_context: Any) -> int | None:
        """Extract covariate width metadata from common train_context forms."""
        if train_context is None:
            return None
        if isinstance(train_context, dict):
            return train_context.get("n_total_covs")
        return getattr(train_context, "n_total_covs", None)

    @staticmethod
    def require_positive_int(value: Any, name: str) -> int:
        """Validate shape-critical metadata used for deterministic graph setup."""
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer; got {value!r}")
        return value

    @staticmethod
    def require_initialized_module(module: Any, name: str) -> Any:
        """Fail fast when a required trainable module was not built eagerly."""
        if module is None:
            raise RuntimeError(
                f"{name} is not initialized. Build trainable graph modules before "
                "optimizer creation or forward execution."
            )
        return module

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.wd
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=self.lr_scheduler_factor,
            patience=self.lr_scheduler_patience,
        )
        lr_scheduler = {
            "scheduler": scheduler,
            "monitor": self.lr_monitor_key,
            "frequency": self.lr_scheduler_freq,
            "interval": self.lr_scheduler_interval,
        }
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

    def unpack_batch(self, batch: Batch):
        observed_perturbed_expression = batch.gene_expression.squeeze()
        control_expression = (
            batch.controls.squeeze() if batch.controls is not None else None
        )
        perturbation = batch.perturbations.squeeze()
        covariates = batch.covariates if batch.covariates is not None else None
        embeddings = (
            batch.embeddings.squeeze() if batch.embeddings is not None else None
        )
        return (
            observed_perturbed_expression,
            control_expression,
            perturbation,
            covariates,
            embeddings,
        )

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        checkpoint["training_record"] = self.training_record

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        incoming = checkpoint["training_record"]
        runtime_context = self.training_record.get("train_context")
        if runtime_context is not None:
            trained_identity = (incoming.get("train_context") or {}).get("compound_identity_schema", {})
            runtime_identity = runtime_context.get("compound_identity_schema", {})
            from smolpert.data.compound_identity import warn_on_drug_metadata_mismatch

            warn_on_drug_metadata_mismatch(trained_identity, runtime_identity)
        self.training_record = incoming

    def predict_step(
        self,
        data_tuple: tuple[Batch, pd.DataFrame],
        batch_idx: int,
    ) -> ad.AnnData | None:
        """
        Given a batch of data, predict the counterfactual perturbed expression
           as an AnnData object.

        Args:
            data_tuple: A tuple containing the counterfactual batch and a
                pandas DataFrame containing the counterfactual cell level
                metadata.

        Returns:
            ad.AnnData: The predicted counterfactual perturbed expression.
        """
        counterfactual_batch, counterfactual_obs = data_tuple
        predicted_expression = (
            self.predict(counterfactual_batch).float().squeeze().cpu().detach().numpy()
        )
        predicted_adata = build_prediction_adata(
            predicted_expression,
            counterfactual_obs,
            gene_names=counterfactual_batch.gene_names,
            expected_var_names=counterfactual_batch.gene_names,
        )
        if self.prediction_output_path is not None:
            if self.prediction_output_writer is None:
                self.prediction_output_writer = PredictionOutputWriter(
                    self.prediction_output_path,
                    chunked_output=self.prediction_output_chunked,
                    output_format=self.prediction_output_format,
                    combined_filename=self.prediction_output_combined_filename,
                    config_flags=self.prediction_output_config_flags or {},
                )
            self.prediction_output_writer.write_chunk(predicted_adata, batch_idx)
        else:
            return predicted_adata

    def evaluate_response(self, trainer: L.Trainer, dataloader) -> dict[str, float]:
        """Evaluate the configured validation-response loader during fitting."""
        self.on_test_start()
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                batch = trainer.strategy.batch_to_device(batch, dataloader_idx=0)
                trainer.strategy.test_step(batch, batch_idx)
        return self._finalize_evaluation(save_results=False)

    def on_test_start(self) -> None:
        super().on_test_start()
        self.evaluation_list = []
        self.unique_aggregations = set()
        for eval_dict in self.evaluation_config.evaluation_pipelines:
            self.unique_aggregations.add(eval_dict["aggregation"])
        self.deg_evaluator = None
        deg_config = self.evaluation_config.get("deg_evaluation")
        if deg_config and deg_config.get("enabled", False):
            train_context = self.training_record["train_context"]
            if train_context.get("dose_key") and (
                deg_config.get("dose_key") != train_context["dose_key"]
                or deg_config.get("dose_unit") != train_context["dose_unit"]
            ):
                raise ValueError(
                    "Dose-aware DEG evaluation requires a matching dose_key/dose_unit and a dose-specific golden reference"
                )
            self.deg_evaluator = DEGEvaluator(
                config=deg_config,
                save_dir=self.evaluation_config.save_dir,
                pert_col=(
                    "_dose_condition"
                    if train_context.get("dose_key")
                    else train_context["perturbation_key"]
                ),
                cov_cols=train_context["covariate_keys"],
                ctrl=train_context["perturbation_control_value"],
            )
            if self.deg_evaluator.golden is None:
                raise FileNotFoundError(
                    "Precomputed DEG golden truth is missing: "
                    f"{self.deg_evaluator.golden_path}. Run the DEG preprocessing "
                    "notebook/script for the original, unsplit AnnData first."
                )

            if train_context.get("dose_key") is not None:
                from smolpert.data.dose import validate_dose_golden

                validate_dose_golden(
                    self.deg_evaluator.golden,
                    train_context["perturbation_control_value"],
                )

            if train_context.get("compound_identity_schema"):
                from smolpert.data.compound_identity import validate_canonical_golden

                validate_canonical_golden(
                    self.deg_evaluator.golden,
                    train_context["perturbation_control_value"],
                    dose_aware=train_context.get("dose_key") is not None,
                )

    def test_step(
        self,
        data_tuple: tuple[Batch, pd.DataFrame, ad.AnnData],
        batch_idx: int,
    ):
        counterfactual_batch, counterfactual_obs, reference_adata = data_tuple
        train_context = self.training_record["train_context"]
        model_name = str(self.__class__).split(".")[-1].replace("'>", "")

        ## Build predicted anndata object
        predicted_adata = self.predict_step(
            (counterfactual_batch, counterfactual_obs),
            batch_idx,
        )

        ## Evaluate the predicted anndata object
        control_adata = reference_adata[
            reference_adata.obs[train_context["perturbation_key"]]
            == train_context["perturbation_control_value"]
        ].copy()
        assert control_adata.shape[0] > 0

        predicted_adata = predicted_adata[
            predicted_adata.obs[train_context["perturbation_key"]]
            != train_context["perturbation_control_value"]
        ].copy()

        # Sometimes predicted_adata has dtype float16 for some reason #TODO fix that earlier
        if predicted_adata.X.dtype!='float32':
            predicted_adata.X = predicted_adata.X.astype(np.float32)
        
        predicted_adata = ad.concat([predicted_adata, control_adata])
        predicted_adata.obs_names_make_unique()

        evaluation_perturbation_key = train_context["perturbation_key"]
        if train_context.get("dose_key") is not None:
            from smolpert.data.dose import DOSE_CONDITION_KEY, dose_evaluation_adata

            predicted_adata = dose_evaluation_adata(predicted_adata, train_context)
            reference_adata = dose_evaluation_adata(reference_adata, train_context)
            evaluation_perturbation_key = DOSE_CONDITION_KEY

        # DEG rankings are computed on the current chunk and written to external
        # CSV files.  They are never added to AnnData.uns or retained in memory.
        if self.deg_evaluator is not None:
            self.deg_evaluator.evaluate_prediction(
                golden=self.deg_evaluator.golden,
                predicted=predicted_adata,
                model=model_name,
            )

        ev = Evaluation(
            model_adatas=[predicted_adata],
            model_names=[model_name],
            ref_adata=reference_adata,
            pert_col=evaluation_perturbation_key,
            cov_cols=train_context["covariate_keys"],
            ctrl=train_context["perturbation_control_value"],
        )
        for aggr in self.unique_aggregations:
            ev.aggregate(aggr_method=aggr)
        del ev.adatas
        ev.adatas = None
        self.evaluation_list.append(ev)

        # Cleanup
        gc.collect()

    def on_test_end(self) -> None:
        super().on_test_end()
        self._finalize_evaluation(save_results=True)

    def _finalize_evaluation(self, save_results: bool) -> dict[str, float]:
        if save_results and not os.path.exists(self.evaluation_config.save_dir):
            os.makedirs(self.evaluation_config.save_dir)
        ev = merge_evals(self.evaluation_list)

        summary_metrics_dict = {}
        for eval_dict in self.evaluation_config.evaluation_pipelines:
            aggr = eval_dict["aggregation"]
            metric = eval_dict["metric"]
            ev.evaluate(
                aggr_method=aggr,
                metric=metric,
                missing_conditions=eval_dict.get("missing_conditions", "warn"),
            )

            df = ev.evals[aggr][metric].copy()
            avg = df.groupby("model")["metric"].mean()
            summary_metrics_dict[metric + "_" + aggr] = avg

            if eval_dict.get("rank"):
                ev.evaluate_pairwise(aggr_method=aggr, metric=metric)
                ev.evaluate_rank(aggr_method=aggr, metric=metric)

                rank_df = ev.rank_evals[aggr][metric].copy()
                avg_rank = rank_df.groupby("model")["rank"].mean()
                summary_metrics_dict[metric + "_rank_" + aggr] = avg_rank

        if self.deg_evaluator is not None:
            deg_summary = self.deg_evaluator.finalize()
            # Keep detailed DEG scores available after load_eval(), in addition
            # to the CSV artifact and the model-level summary below.
            ev.deg_evals = self.deg_evaluator.metrics_frame
            for _, row in deg_summary.iterrows():
                summary_metrics_dict[row["metric"]] = pd.Series(
                    {row["model"]: row["value"]}
                )

        summary_metrics = pd.DataFrame(summary_metrics_dict).T
        if self.evaluation_config.print_summary:
            print(summary_metrics.round(4))

        if save_results:
            ev.save(self.evaluation_config.save_dir)
            summary_metrics.to_csv(
                self.evaluation_config.save_dir + "/summary.csv",
                index_label="metric",
            )
        ## TODO: Figure out a better way to return summary metrics, seems to be an issue with lightning test step
        self.summary_metrics = summary_metrics

        # Logging to metrics (better for comparison on mlflow)
        # Convert DataFrame to a dictionary with row-wise (metric_name: value) pairs
        if self.logger is not None:
            for _, row in summary_metrics.T.iterrows():
                metrics_dict = row.to_dict()

                for key, value in metrics_dict.items():
                    # Ensure value is a scalar for logging
                    value = float(value) if pd.notnull(value) else None
                    if value is not None:
                        ## TODO: Figure out what happens if there are multiple loggers
                        self.logger.log_metrics({key: value})
            if save_results and isinstance(self.logger, L.pytorch.loggers.MLFlowLogger):
                self.logger.experiment.log_artifacts(
                    local_dir=self.evaluation_config.save_dir,
                    run_id=self.logger.run_id,
                )

        # Cleanup
        gc.collect()
        return summary_metrics.to_dict()[summary_metrics.columns[0]]

    @abstractmethod
    def predict(self, counterfactual_batch: Batch) -> torch.Tensor:
        """
        Given a counterfactual_batch of data, predicted the counterfactual perturbed expression.

        Example implementation:
        ```
        def predict(self, counterfactual_batch):
            control_expression = counterfactual_batch.gene_expression.squeeze()
            perturbation = counterfactual_batch.perturbations.squeeze()
            covariates = counterfactual_batch.covariates.squeeze()

            predicted_perturbed_expression = self.forward(
                control_expression,
                perturbation,
                covariates,
            )
            return predicted_perturbed_expression
        ```
        """
        pass
