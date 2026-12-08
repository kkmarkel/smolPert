"""Unit-aware concentration transport through eager and lazy data paths."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy import sparse

from smolpert.data.modules import AnnDataLitModule


@pytest.fixture
def dose_adata():
    """Two doses share matched controls without mixing two source/plate strata."""
    obs = pd.DataFrame(
        {
            "drug": ["control", "DrugA", "DrugA"] * 2,
            "cell_type": ["A"] * 6,
            "plate": ["p1"] * 3 + ["p2"] * 3,
            "dose": [0.0, 0.05, 0.5] * 2,
            "smiles": ["", "CCO", "CCO"] * 2,
        },
        index=[f"sample{i}" for i in range(6)],
    )
    for key in ["drug", "cell_type", "plate"]:
        obs[key] = obs[key].astype("category")
    return ad.AnnData(
        sparse.csr_matrix(
            np.repeat([[1.0], [2.0], [3.0], [9.0], [10.0], [11.0]], 5, axis=1).astype(
                "float32"
            )
        ),
        obs=obs,
        var=pd.DataFrame(index=[f"g{i}" for i in range(5)]),
    )


def make_data(path, mode, *, legacy=True, **kwargs):
    """Use explicit legacy identity for the synthetic DrugA fixture."""
    if legacy:
        kwargs.setdefault("canonicalize_perturbations", False)
    return AnnDataLitModule(
        datapath=path,
        add_controls=True,
        perturbation_key="drug",
        perturbation_control_value="control",
        covariate_keys=["cell_type", "plate"],
        smiles_key="smiles",
        loading_mode=mode,
        dose_key="dose",
        dose_unit="uM",
        splitter=None,
        evaluation=OmegaConf.create(
            {
                "split_value_to_evaluate": "train",
                "max_control_cells_per_covariate": 10,
                "chunk_size": 10,
                "evaluation_pipelines": [],
            }
        ),
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["eager", "lazy"])
def test_doses_reach_training_and_distinct_counterfactual_references(
    tmp_path, dose_adata, mode
):
    """Treatment identity includes dose; baseline matching explicitly does not."""
    path = tmp_path / "dose.h5ad"
    dose_adata.write_h5ad(path)
    dm = make_data(path, mode)
    batch = dm.train_dataset[[0, 1, 2, 3]]
    np.testing.assert_allclose(batch.doses_nm, [50, 500, 50, 500])
    np.testing.assert_allclose(batch.controls[:, 0], [1, 1, 9, 9])
    assert dm.train_context["dose_key"] == "dose"
    assert dm.train_context["dose_unit"] == "uM"
    requests = dm.test_dataset.prediction_dataframe
    treatment_requests = requests[requests.drug == "DrugA"]
    assert len(treatment_requests) == 4
    for i, row in treatment_requests.iterrows():
        cf, obs, ref = dm.test_dataset[[i]]
        expected_nm = row.dose * 1000
        np.testing.assert_allclose(cf.doses_nm, expected_nm)
        np.testing.assert_allclose(obs.dose, row.dose)
        assert set(obs.dose_unit) == {"uM"}
        treated = ref.obs[ref.obs.drug == "DrugA"]
        assert len(treated) == 1
        np.testing.assert_allclose(treated.dose.astype(float), row.dose)
        assert set(ref.obs.plate) == {row.plate}


def maccs_transform_config():
    """Reuse the shipped MACCS pipeline rather than a test-only encoder."""
    from pathlib import Path
    import hydra

    path = (
        Path(__file__).resolve().parents[2]
        / "src/smolpert/configs/data/transform/maccs_pipeline.yaml"
    )
    return hydra.utils.instantiate(OmegaConf.load(path))


def small_model(dm):
    """Exercise scFMVAE itself with a small CPU graph."""
    from smolpert.modelcore.models.scflowmatchvae import scFlowMatchVAE

    return scFlowMatchVAE(
        datamodule=dm,
        dose_film=True,
        latent_dim=4,
        hidden_dims_enc=[8],
        hidden_dims_dec=[8],
        flow_hidden_dims=[8],
        flow_time_embed_dim=4,
        flow_dropout=0,
        flow_start="zero",
        num_flow_steps=2,
        reconstruction_loss="mse",
    )


@pytest.mark.parametrize("mode", ["eager", "lazy"])
def test_native_model_evaluation_keeps_doses_separate(tmp_path, dose_adata, mode):
    """Native evaluation must retain four compound-dose-context effects."""
    path = tmp_path / "dose.h5ad"
    dose_adata.write_h5ad(path)
    dm = make_data(path, mode, transform=maccs_transform_config())
    dm.evaluation.evaluation_pipelines = [{"aggregation": "logfc"}]
    model = small_model(dm)
    # Isolate grouping from the unrelated unconstrained-decoder output domain.
    import torch

    with torch.no_grad():
        model.vae.decoder_mlp[-1].weight.zero_()
        model.vae.decoder_mlp[-1].bias.fill_(1)
    model.on_test_start()
    model.test_step(dm.test_dataset[list(range(len(dm.test_dataset)))], 0)
    evaluation = model.evaluation_list[0]
    assert evaluation.pert_col == "_dose_condition"
    assert evaluation.aggr["logfc"]["ref"].n_obs == 4
    assert len(set(evaluation.aggr["logfc"]["ref"].obs["_dose_condition"])) == 2


@pytest.mark.parametrize("canonical", [False, True])
def test_train_checkpoint_and_native_prediction_smoke(tmp_path, dose_adata, canonical, monkeypatch):
    """Fit MACCS/FiLM, strictly reload, then use the actual prediction entrypoint."""
    from pathlib import Path
    import lightning as L
    import torch
    from smolpert.modelcore.checkpoint_io import AtomicLocalCheckpointIO
    from smolpert.modelcore.predict import predict

    label = "Trametinib (GSK1120212)" if canonical else "Trametinib"
    dose_adata.obs["drug"] = dose_adata.obs["drug"].cat.rename_categories(
        {"DrugA": label}
    )
    path = tmp_path / "pseudobulks.h5ad"
    dose_adata.write_h5ad(path)
    dm = make_data(
        path, "lazy", transform=maccs_transform_config(),
        legacy=not canonical,
    )
    dm.batch_size = 2
    model = small_model(dm)
    before = {k: p.detach().clone() for k, p in model.dose_film.named_parameters()}
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=2,
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        plugins=[AtomicLocalCheckpointIO()],
        default_root_dir=str(tmp_path),
    )
    assert isinstance(trainer.strategy.checkpoint_io, AtomicLocalCheckpointIO)
    trainer.fit(model, datamodule=dm)
    assert trainer.global_step == 2
    assert any(
        not torch.equal(before[k], p) for k, p in model.dose_film.named_parameters()
    )
    ckpt = tmp_path / "dose.ckpt"
    trainer.save_checkpoint(ckpt)
    changed_restored = None
    if canonical:
        import smolpert.data.datasets.lazy_singlecell as resolver
        changed_table = tmp_path / "changed-drug-metadata.tsv"
        changed_table.write_bytes(resolver.DRUG_METADATA_PATH.read_bytes() + b"\n")
        with monkeypatch.context() as patcher:
            patcher.setattr(resolver, "DRUG_METADATA_PATH", changed_table)
            incompatible = make_data(
                path, "lazy", transform=maccs_transform_config(), canonicalize_perturbations=True,
            )
            with pytest.warns(UserWarning, match="runtime annotations may differ"):
                changed_restored = type(model).load_from_checkpoint(
                    ckpt, datamodule=incompatible, weights_only=False
                )
    opposite_dm = make_data(
        path,
        "lazy",
        transform=maccs_transform_config(),
        canonicalize_perturbations=not canonical,
    )
    opposite_restored = type(model).load_from_checkpoint(
        ckpt, datamodule=opposite_dm, weights_only=False
    )
    restored = type(model).load_from_checkpoint(ckpt, datamodule=dm, weights_only=False)
    batch = dm.train_dataset[[0, 1]]
    torch.testing.assert_close(model.predict(batch), restored.predict(batch))
    torch.testing.assert_close(restored.predict(batch), opposite_restored.predict(batch))
    if changed_restored is not None:
        torch.testing.assert_close(restored.predict(batch), changed_restored.predict(batch))
    requests = tmp_path / "requests.csv"
    pd.DataFrame(
        {
            "drug": [label, label],
            "cell_type": ["A", "A"],
            "plate": ["p1", "p1"],
            "dose": [0.05, 0.5],
            "smiles": ["CCO", "CCO"],
        }
    ).to_csv(requests, index=False)
    transform_path = (
        Path(__file__).resolve().parents[2]
        / "src/smolpert/configs/data/transform/maccs_pipeline.yaml"
    )
    cfg = OmegaConf.create(
        {
            "route": "default",
            "seed": 13,
            "ckpt_path": str(ckpt),
            "prediction_dataframe_path": str(requests),
            "inference_dataset_path": None,
            "output_path": str(tmp_path / "predictions"),
            "chunk_size": 2,
            "data": {
                "_target_": "smolpert.data.modules.AnnDataLitModule",
                **({} if canonical else {"canonicalize_perturbations": False}),
                "datapath": str(path),
                "add_controls": True,
                "perturbation_key": "drug",
                "perturbation_control_value": "control",
                "perturbation_combination_delimiter": "+",
                "smiles_key": "smiles",
                "covariate_keys": ["cell_type", "plate"],
                "dose_key": "dose",
                "dose_unit": "uM",
                "batch_size": 2,
                "num_workers": 0,
                "loading_mode": "lazy",
                "splitter": None,
                "transform": OmegaConf.to_container(OmegaConf.load(transform_path)),
                "evaluation": {
                    "split_value_to_evaluate": "train",
                    "max_control_cells_per_covariate": 10,
                    "chunk_size": 10,
                    "evaluation_pipelines": [],
                },
            },
            "model": {"_target_": "smolpert.modelcore.models.scFlowMatchVAE"},
            "trainer": {
                "_target_": "lightning.Trainer",
                "accelerator": "cpu",
                "devices": 1,
                "logger": False,
                "enable_progress_bar": False,
                "plugins": [
                    {
                        "_target_": "smolpert.modelcore.checkpoint_io.AtomicLocalCheckpointIO"
                    }
                ],
            },
            "predict_metadata": {"use_all_cells": False},
            "output": {
                "format": "h5ad",
                "chunked_output": False,
                "combined_filename": "predictions",
            },
        }
    )
    if canonical:
        with monkeypatch.context() as patcher:
            patcher.setattr(resolver, "DRUG_METADATA_PATH", changed_table)
            with pytest.warns(UserWarning, match="runtime annotations may differ"):
                predict({"cfg": cfg})
    else:
        predict({"cfg": cfg})
    result = ad.read_h5ad(tmp_path / "predictions/predictions.h5ad")
    assert result.shape == (2, 5)
    np.testing.assert_allclose(result.obs.dose, [0.05, 0.5])
    assert set(result.obs.dose_unit) == {"uM"}
    assert np.isfinite(result.X).all()
    if canonical:
        assert set(result.obs.drug) == {"Trametinib"}
        assert set(result.obs.requested_perturbation) == {label}

    opposite_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    opposite_cfg.data.canonicalize_perturbations = not canonical
    opposite_cfg.data.splitter = None
    opposite_cfg.output_path = str(tmp_path / "opposite-mode-predictions")
    predict({"cfg": opposite_cfg})
    opposite_result = ad.read_h5ad(
        tmp_path / "opposite-mode-predictions/predictions.h5ad"
    )
    assert opposite_result.shape == (2, 5)
    np.testing.assert_allclose(opposite_result.obs.dose, [0.05, 0.5])
    assert set(opposite_result.obs.dose_unit) == {"uM"}
    assert np.isfinite(opposite_result.X).all()


@pytest.mark.parametrize("mode", ["eager", "lazy"])
@pytest.mark.parametrize(
    "problem",
    ["missing", "negative", "nan", "control_nonzero", "combination", "mixed_units"],
)
def test_invalid_dose_metadata_is_rejected(tmp_path, dose_adata, mode, problem):
    """Never infer zero doses, pool combination doses or ignore unit conflicts."""
    if problem == "missing":
        del dose_adata.obs["dose"]
    elif problem == "negative":
        dose_adata.obs.loc["sample1", "dose"] = -1
    elif problem == "nan":
        dose_adata.obs.loc["sample1", "dose"] = np.nan
    elif problem == "control_nonzero":
        dose_adata.obs.loc["sample0", "dose"] = 1
    elif problem == "combination":
        dose_adata.obs["drug"] = dose_adata.obs["drug"].cat.add_categories(
            ["DrugA+DrugB"]
        )
        dose_adata.obs.loc["sample1", "drug"] = "DrugA+DrugB"
    else:
        dose_adata.obs["dose_unit"] = ["uM", "nM", "uM", "uM", "uM", "uM"]
    path = tmp_path / "invalid.h5ad"
    dose_adata.write_h5ad(path)
    with pytest.raises(
        (ValueError, KeyError), match="dose|Dose|concentration|single compound"
    ):
        make_data(path, mode)


@pytest.mark.parametrize("problem", ["control_nonzero", "mixed_units"])
def test_external_inference_controls_are_validated(dose_adata, problem):
    """Native counterfactual construction validates the eligible source as well as requests."""
    from smolpert.data.datasets.population import Counterfactual

    controls = dose_adata[dose_adata.obs.drug == "control"].copy()
    if problem == "control_nonzero":
        controls.obs.loc["sample0", "dose"] = 1
    else:
        controls.obs["dose_unit"] = ["uM", "nM"]
    request = pd.DataFrame(
        {
            "drug": ["DrugA"],
            "cell_type": ["A"],
            "plate": ["p1"],
            "dose": [0.05],
            "smiles": ["CCO"],
        }
    )
    with pytest.raises(ValueError, match="concentration|dose_unit"):
        Counterfactual.from_anndata(
            controls,
            request,
            perturbation_key="drug",
            covariate_keys=["cell_type", "plate"],
            perturbation_control_value="control",
            dose_key="dose",
            dose_unit="uM",
        )


@pytest.mark.parametrize("golden_group", ["DrugA", '["DrugA",50]', '["DrugA", 50.0]'])
def test_unsafe_deg_reference_is_rejected_even_with_matching_config(
    tmp_path, dose_adata, golden_group
):
    """Reject dose-blind or noncanonical identities before comparisons can skip them."""
    path = tmp_path / "dose.h5ad"
    dose_adata.write_h5ad(path)
    dm = make_data(path, "lazy", transform=maccs_transform_config())
    golden = tmp_path / "old.csv"
    pd.DataFrame(
        {"group": [golden_group], "names": ["g0"], "rank": [1], "log2FoldChange": [1.0]}
    ).to_csv(golden, index=False)
    dm.evaluation.save_dir = str(tmp_path / "eval")
    dm.evaluation.deg_evaluation = {
        "enabled": True,
        "dose_key": "dose",
        "dose_unit": "uM",
        "golden_truth_path": str(golden),
        "n_genes": 1,
        "top_ns": [1],
    }
    with pytest.raises(ValueError, match="dose-specific|dose-aware"):
        small_model(dm).on_test_start()


def test_valid_treated_inference_sources_remain_supported(dose_adata):
    """use_all_cells may intentionally use valid treated source profiles."""
    from smolpert.data.datasets.population import Counterfactual

    source = dose_adata[:2].copy()
    request = pd.DataFrame(
        {"drug": ["DrugA"], "cell_type": ["A"], "plate": ["p1"], "dose": [0.5]}
    )
    cf, _ = Counterfactual.from_anndata(
        source,
        request,
        perturbation_key="drug",
        covariate_keys=["cell_type", "plate"],
        perturbation_control_value="control",
        dose_key="dose",
        dose_unit="uM",
    )
    batch, obs = cf[[0]]
    np.testing.assert_allclose(batch.doses_nm, [500, 500])
    np.testing.assert_allclose(obs.dose, [0.5, 0.5])


def test_dose_specific_deg_reference_matches_ranking_groups(tmp_path, dose_adata):
    """Valid dose-specific golden identities remain scoreable for each context."""
    from smolpert.data.dose import dose_evaluation_adata, validate_dose_golden
    from smolpert.analysis.deg_evaluation import DEGEvaluator

    context = {
        "dose_key": "dose",
        "dose_unit": "uM",
        "perturbation_key": "drug",
        "perturbation_control_value": "control",
        "perturbation_combination_delimiter": "+",
    }
    prepared = dose_evaluation_adata(dose_adata, context)
    labels = prepared.obs.loc[
        prepared.obs.drug != "control", "_dose_condition"
    ].drop_duplicates()
    golden = pd.DataFrame({"group": labels.to_list()})
    validate_dose_golden(golden, "control")
    evaluator = DEGEvaluator(
        {
            "golden_truth_path": str(tmp_path / "unused.csv"),
            "n_genes": 1,
            "top_ns": [1],
        },
        save_dir=tmp_path,
        pert_col="_dose_condition",
        cov_cols=["cell_type", "plate"],
        ctrl="control",
    )
    rankings, effects = evaluator._predicted_effects(prepared)
    assert len(effects) == 4
    assert set(rankings.group) == set(golden.group)


@pytest.mark.parametrize("mode,parts", [("eager", 1), ("lazy", 1), ("lazy", 2)])
@pytest.mark.parametrize("categorical_dose", [False, True])
def test_original_float32_golden_matches_native_reference(
    tmp_path, dose_adata, mode, parts, categorical_dose
):
    """Metadata loading must not change physical identities used by original-data goldens."""
    from smolpert.data.dose import dose_evaluation_adata

    dose_adata.obs["dose"] = dose_adata.obs.dose.astype(np.float32)
    if categorical_dose:
        dose_adata.obs["dose"] = dose_adata.obs.dose.astype("category")
    paths = []
    for i in range(parts):
        path = tmp_path / f"dose-{i}.h5ad"
        subset = dose_adata if parts == 1 else dose_adata[i * 3 : (i + 1) * 3].copy()
        subset.write_h5ad(path)
        paths.append(path)
    dm = make_data(paths[0] if parts == 1 else paths, mode)
    _, _, reference = dm.test_dataset[list(range(len(dm.test_dataset)))]
    assert reference is not None
    golden_labels = set(
        dose_evaluation_adata(dose_adata, dm.train_context).obs["_dose_condition"]
    )
    observed_labels = set(
        dose_evaluation_adata(reference, dm.train_context).obs["_dose_condition"]
    )
    assert observed_labels == golden_labels
