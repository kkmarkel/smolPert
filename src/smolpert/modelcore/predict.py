import logging
import os
from pathlib import Path

import hydra
import lightning as L
import pandas as pd
import scanpy as sc
from omegaconf import DictConfig, OmegaConf

from smolpert.assets.logo import logo
from smolpert.data.datasets import Counterfactual
from smolpert.data.compound_identity import (
    compound_identity_schema,
    warn_on_drug_metadata_mismatch,
)
from smolpert.data.datasets.lazy_singlecell import (
    canonical_perturbation_names,
    perturbation_smiles_from_metadata,
)
from smolpert.data.datasets.prediction_metadata import (
    prepare_prediction_metadata,
    validate_prediction_smiles_map,
)
from smolpert.data.transforms.prediction_extension import extend_prediction_transform
from smolpert.data.utils import batch_dataloader
from smolpert.data.collate import noop_collate
from smolpert.modelcore.checkpoint_family import V3_MODEL_TARGET, validate_legacy_checkpoint_path
from smolpert.modelcore.hydra_resolvers import register_hydra_resolvers
from smolpert.modelcore.models.base import PerturbationModel
from smolpert.modelcore.prediction_output import PredictionOutputWriter, validate_combined_filename
from smolpert.modelcore.utils import instantiate_with_context

from hydra.core.hydra_config import HydraConfig

log = logging.getLogger(__name__)

register_hydra_resolvers()


def _requested_perturbations(
    pred_df: pd.DataFrame,
    *,
    perturbation_key: str,
    delimiter: str,
) -> set[str]:
    """Return unique perturbations requested in a prediction table.

    Parameters
    ----------
    pred_df : pandas.DataFrame
        Prediction requests containing ``perturbation_key``. Combination
        perturbations may contain multiple names separated by ``delimiter``.
    perturbation_key : str
        Column in ``pred_df`` containing perturbation identities.
    delimiter : str
        Separator between members of a combination perturbation.

    Returns
    -------
    set[str]
        Unique individual perturbation names requested for prediction.
    """
    requested = set()
    for value in pred_df[perturbation_key].astype(str):
        requested.update(value.split(delimiter))
    return requested


def _metadata_prediction_smiles_map(
    pred_df: pd.DataFrame,
    *,
    perturbation_key: str,
    perturbation_control_value: str,
    delimiter: str,
    preserve_source_names: bool = False,
) -> dict[str, str]:
    if preserve_source_names and "requested_perturbation" not in pred_df:
        pred_df["requested_perturbation"] = pred_df[perturbation_key].astype(str)
    requested = _requested_perturbations(
        pred_df, perturbation_key=perturbation_key, delimiter=delimiter
    )
    requested.discard(perturbation_control_value)
    canonical_names = canonical_perturbation_names(requested)
    smiles_by_label = perturbation_smiles_from_metadata(requested)
    for index, value in pred_df[perturbation_key].items():
        pred_df.at[index, perturbation_key] = delimiter.join(
            perturbation_control_value
            if label == perturbation_control_value
            else canonical_names[label]
            for label in str(value).split(delimiter)
        )
    return {canonical_names[label]: smiles for label, smiles in smiles_by_label.items()}


def _preflight_prediction_output_targets(
    output_path: str, combined_filename: str = "predictions", output_format: str = "zarr"
) -> None:
    """Ensure the format-derived prediction output would not overwrite an earlier run."""
    validate_combined_filename(combined_filename)
    output_dir = Path(output_path)
    chunks_dir = output_dir / ".prediction-chunks"
    if chunks_dir.exists() and any(chunks_dir.iterdir()):
        raise ValueError(f"Prediction output chunks directory {chunks_dir} already contains files")
    combined_path = output_dir / f"{combined_filename}.{output_format}"
    if combined_path.exists():
        raise ValueError(f"Prediction combined output {combined_path} already exists")
    manifest_path = output_dir / "prediction_manifest.json"
    if manifest_path.exists():
        raise ValueError(f"Prediction manifest {manifest_path} already exists")


def _load_checkpoint_configuration(cfg: DictConfig) -> DictConfig:
    """Fill missing prediction settings from a checkpoint's Hydra configuration.

    Only missing ``data``, ``model``, and ``seed`` values are recovered.
    Explicit prediction settings take precedence over the saved training
    configuration.

    Parameters
    ----------
    cfg : omegaconf.DictConfig
        Prediction configuration containing ``ckpt_path`` and optional data,
        model, and seed settings.

    Returns
    -------
    omegaconf.DictConfig
        ``cfg`` unchanged when recovery is unnecessary or unavailable;
        otherwise, a configuration with missing settings recovered.

    Raises
    ------
    ValueError
        If a checkpoint configuration is found but lacks a required missing
        data or model section.
    """
    missing_sections = [section for section in ("data", "model") if cfg.get(section) is None]
    missing_seed = cfg.get("seed") is None
    if not missing_sections and not missing_seed:
        return cfg

    config_path = Path(cfg.ckpt_path).parent.parent / ".hydra" / "config.yaml"
    if not config_path.is_file():
        return cfg

    training_cfg = OmegaConf.load(config_path)
    missing = [section for section in missing_sections if section not in training_cfg]
    if missing:
        raise ValueError(
            f"Checkpoint configuration {config_path} is missing required section(s): {', '.join(missing)}"
        )

    recovered = {section: training_cfg[section] for section in missing_sections}
    if missing_seed and "seed" in training_cfg:
        recovered["seed"] = training_cfg.seed
    return OmegaConf.merge(cfg, OmegaConf.create(recovered))


def _load_inference_adata(cfg: DictConfig, datamodule: L.LightningDataModule):
    """Load cells used as source states for counterfactual prediction.

    Parameters
    ----------
    cfg : omegaconf.DictConfig
        Prediction configuration. ``inference_dataset_path`` takes precedence
        over the test dataset.
    datamodule : lightning.LightningDataModule
        Instantiated data module providing the reference test AnnData object.

    Returns
    -------
    anndata.AnnData
        Explicit inference data, all reference test cells when requested, or
        reference control cells by default.
    """
    if cfg.inference_dataset_path is not None:
        return sc.read_h5ad(cfg.inference_dataset_path)

    test_adata = datamodule.test_dataset.reference_adata
    if cfg.predict_metadata.use_all_cells:
        return test_adata

    # Default fallback preserves historical control-only prediction behavior.
    return test_adata[
        test_adata.obs[cfg.data.perturbation_key] == cfg.data.perturbation_control_value
    ]


def predict(runtime_context: dict):
    """Generate counterfactual expression predictions from a trained checkpoint.

    Loads the model and missing compatible settings from the checkpoint's run
    configuration, constructs counterfactual requests from the input table,
    and writes either one combined AnnData file or requested chunk files to
    ``cfg.output_path``.

    Parameters
    ----------
    runtime_context : dict
        Runtime context containing the Hydra prediction configuration at
        ``runtime_context["cfg"]``.

    Raises
    ------
    ValueError
        If required configuration, inputs, or output targets are invalid.
    """
    cfg = runtime_context["cfg"]
    if cfg.model.get("_target_") == V3_MODEL_TARGET:
        from smolpert.modelcore.models.scflowmatchvaeV3 import predict_v3

        return predict_v3(cfg)

    trained_identity = validate_legacy_checkpoint_path(cfg.ckpt_path, require_file=True,
        return_compound_identity=True,
    )
    cfg = _load_checkpoint_configuration(cfg)

    if cfg.data is None or cfg.model is None:
        raise ValueError(
            "Specify data and model or provide a checkpoint with .hydra/config.yaml beside its run directory"
        )

    # Reject incompatible contracts before datamodule construction can write a split cache.
    expected_identity = compound_identity_schema(
        bool(cfg.data.get("canonicalize_perturbations", True))
    )
    warn_on_drug_metadata_mismatch(trained_identity, expected_identity)

    # Set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed") is not None:
        L.seed_everything(cfg.seed, workers=True)

    log.info("Instantiating datamodule <%s>", cfg.data._target_)
    datamodule: L.LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info("Instantiating model <%s>", cfg.model._target_)
    model_class: PerturbationModel = hydra.utils.get_class(cfg.model._target_)

    # Load trained model
    trained_model: PerturbationModel = model_class.load_from_checkpoint(
        cfg.ckpt_path,
        datamodule=datamodule,
        weights_only=False,
    )

    # Load prediction dataframe
    if not os.path.exists(cfg.prediction_dataframe_path):
        raise ValueError(
            f"Prediction dataframe path {cfg.prediction_dataframe_path} does not exist"
        )
    pred_df = pd.read_csv(cfg.prediction_dataframe_path)

    if cfg.data.perturbation_key not in pred_df.columns:
        raise ValueError(
            f"Prediction dataframe must contain column {cfg.data.perturbation_key}"
        )
    canonical_identity = bool(cfg.data.get("canonicalize_perturbations", True))
    smiles_key = None if canonical_identity else cfg.data.get("smiles_key")
    checkpoint_smiles_map = dict(
        getattr(trained_model.training_record["transform"], "pert_smiles_map", {}) or {}
    )
    prediction_smiles_map = validate_prediction_smiles_map(
        pred_df,
        perturbation_key=cfg.data.perturbation_key,
        smiles_key=smiles_key,
        perturbation_control_value=cfg.data.perturbation_control_value,
        delimiter=cfg.data.perturbation_combination_delimiter,
        known_smiles_map=checkpoint_smiles_map,
    )
    if prediction_smiles_map is None and smiles_key is None:
        prediction_smiles_map = _metadata_prediction_smiles_map(
            pred_df,
            perturbation_key=cfg.data.perturbation_key,
            perturbation_control_value=cfg.data.perturbation_control_value,
            delimiter=cfg.data.perturbation_combination_delimiter,
            preserve_source_names=canonical_identity,
        )
    _preflight_prediction_output_targets(cfg.output_path, cfg.output.combined_filename, cfg.output.format)

    # Create inference dataloader
    inference_adata = _load_inference_adata(cfg, datamodule)

    inference_adata, pred_df = prepare_prediction_metadata(
        inference_adata,
        pred_df,
        perturbation_key=cfg.data.perturbation_key,
        perturbation_control_value=cfg.data.perturbation_control_value,
        covariate_keys=cfg.data.covariate_keys,
        use_all_cells=cfg.predict_metadata.use_all_cells,
        inference_dataset_path=cfg.inference_dataset_path,
    )
    max_control_cells_per_covariate = (
        inference_adata.n_obs
        if cfg.predict_metadata.use_all_cells
        else cfg.data.evaluation.max_control_cells_per_covariate
    )

    inference_dataset, _ = Counterfactual.from_anndata(
        inference_adata,
        pred_df,
        cfg.data.perturbation_key,
        perturbation_combination_delimiter=cfg.data.perturbation_combination_delimiter,
        covariate_keys=cfg.data.covariate_keys,
        perturbation_control_value=cfg.data.perturbation_control_value,
        seed=cfg.seed,
        max_control_cells_per_covariate=max_control_cells_per_covariate,
        smiles_key=smiles_key,
        dose_key=cfg.data.get("dose_key"),
        dose_unit=cfg.data.get("dose_unit"),
    )
    inference_dataset.transform = extend_prediction_transform(
        trained_model.training_record["transform"],
        prediction_smiles_map=prediction_smiles_map,
        requested_perturbations=_requested_perturbations(
            pred_df,
            perturbation_key=cfg.data.perturbation_key,
            delimiter=cfg.data.perturbation_combination_delimiter,
        ),
        perturbation_control_value=cfg.data.perturbation_control_value,
    )
    inference_dataloader = batch_dataloader(
        inference_dataset,
        batch_size=cfg.chunk_size,
        num_workers=cfg.data.num_workers,
        shuffle=False,
        collate_fn=noop_collate(),
    )

    log.info("Instantiating trainer <%s>", cfg.trainer._target_)
    trainer: L.Trainer = hydra.utils.instantiate(cfg.trainer)

    log.info("Generating predictions")
    if not os.path.exists(cfg.output_path):
        os.makedirs(cfg.output_path)
    trained_model.prediction_output_path = cfg.output_path
    trained_model.prediction_output_chunked = cfg.output.chunked_output
    trained_model.prediction_output_format = cfg.output.format
    trained_model.prediction_output_combined_filename = cfg.output.combined_filename
    trained_model.prediction_output_config_flags = {
        "predict_metadata.use_all_cells": cfg.predict_metadata.use_all_cells,
        "output.chunked_output": cfg.output.chunked_output,
        "output.format": cfg.output.format,
        "output.combined_filename": cfg.output.combined_filename,
    }
    if trainer.world_size != 1:
        raise ValueError("Prediction output writing currently requires a single-device trainer")
    trained_model.prediction_output_writer = PredictionOutputWriter(
        cfg.output_path,
        chunked_output=cfg.output.chunked_output,
        output_format=cfg.output.format,
        combined_filename=cfg.output.combined_filename,
        config_flags=trained_model.prediction_output_config_flags,
    )
    # Chunks are persisted by the writer; do not also retain every batch in RAM.
    trainer.predict(model=trained_model, dataloaders=inference_dataloader, return_predictions=False)
    trained_model.prediction_output_writer.finalize()


@hydra.main(version_base="1.3", config_path="../configs", config_name="predict.yaml")
def main(cfg: DictConfig):
    print("\033[35m" + logo + "\033[0m")
    runtime_context = {"cfg": cfg, "trial_number": HydraConfig.get().job.get("num")}
    predict(runtime_context)


if __name__ == "__main__":
    main()
