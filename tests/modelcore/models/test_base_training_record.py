import torch
import pandas as pd
from omegaconf import OmegaConf

from smolpert.modelcore.models.base import PerturbationModel
from smolpert.modelcore import predict as predict_module


class _MinimalModel(PerturbationModel):
    def forward(self, *args, **kwargs):
        return torch.tensor(0.0)

    def predict(self, counterfactual_batch):
        return torch.tensor(0.0)


def test_training_record_is_not_shared_between_instances():
    first = _MinimalModel(datamodule=None)
    second = _MinimalModel(datamodule=None)

    assert first.training_record is not second.training_record

    first.training_record["transform"] = "first-only"
    assert second.training_record["transform"] is None


def test_predict_uses_restored_training_record_transform(monkeypatch, tmp_path):
    restored_transform = {"checkpoint": "transform"}
    runtime_transform = {"runtime": "transform"}
    inference_dataset = type("InferenceDataset", (), {"transform": None})()
    trained_model = _MinimalModel(datamodule=None)
    trained_model.training_record["transform"] = restored_transform
    trained_model.training_record["train_context"] = {"restored": True}
    checkpoint_load = {}

    class _ModelClass:
        @staticmethod
        def load_from_checkpoint(*args, **kwargs):
            checkpoint_load["args"] = args
            checkpoint_load["kwargs"] = kwargs
            return trained_model

    class _Counterfactual:
        @staticmethod
        def from_anndata(*args, **kwargs):
            return inference_dataset, {}

    class _Trainer:
        world_size = 1

        def predict(self, *, model, dataloaders, return_predictions):
            assert model is trained_model
            assert dataloaders == "loader"
            assert return_predictions is False

    class _ReferenceAdata:
        obs = pd.DataFrame({"perturbation": ["vehicle"]})

        def __getitem__(self, key):
            return self

    datamodule = type(
        "DataModule",
        (),
        {"test_dataset": type("TestDataset", (), {"reference_adata": _ReferenceAdata()})()},
    )()
    cfg = OmegaConf.create(
        {
            "route": "default",
            "seed": None,
            "ckpt_path": "checkpoint.ckpt",
            "prediction_dataframe_path": "predictions.csv",
            "inference_dataset_path": None,
            "output_path": str(tmp_path / "outputs"),
            "chunk_size": 2,
            "data": {
                "_target_": "DataModule",
                "perturbation_key": "perturbation",
                "perturbation_control_value": "vehicle",
                "perturbation_combination_delimiter": "+",
                "covariate_keys": ["cell_type"],
                "num_workers": 0,
                "evaluation": {"max_control_cells_per_covariate": 10},
                "smiles_key": "smiles",
            },
            "model": {"_target_": "Model"},
            "trainer": {"_target_": "Trainer"},
            "predict_metadata": {"use_all_cells": False},
            "output": {"format": "zarr", "chunked_output": False, "combined_filename": "predictions"},
        }
    )

    monkeypatch.setattr(predict_module.os.path, "exists", lambda path: True)
    monkeypatch.setattr(predict_module.hydra.utils, "get_class", lambda target: _ModelClass)
    monkeypatch.setattr(
        predict_module.hydra.utils,
        "instantiate",
        lambda config: _Trainer() if config.get("_target_") == "Trainer" else datamodule,
    )
    monkeypatch.setattr(
        predict_module.pd,
        "read_csv",
        lambda path: predict_module.pd.DataFrame(
            {"perturbation": ["drug-a"], "cell_type": ["A549"], "smiles": ["CCO"]}
        ),
    )
    monkeypatch.setattr(
        predict_module,
        "prepare_prediction_metadata",
        lambda inference_adata, pred_df, **kwargs: (inference_adata, pred_df),
    )
    monkeypatch.setattr(
        predict_module,
        "validate_prediction_smiles_map",
        lambda pred_df, **kwargs: {"drug-a": "CCO"},
    )
    monkeypatch.setattr(predict_module, "Counterfactual", _Counterfactual)
    monkeypatch.setattr(predict_module, "batch_dataloader", lambda *args, **kwargs: "loader")
    monkeypatch.setattr(predict_module, "_preflight_prediction_output_targets", lambda *args: None)

    captured = {}

    def fake_extend(transform, **kwargs):
        captured["transform"] = transform
        captured["kwargs"] = kwargs
        return runtime_transform

    monkeypatch.setattr(predict_module, "extend_prediction_transform", fake_extend)
    writers = []

    class _Writer:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.finalized = False
            writers.append(self)

        def finalize(self):
            self.finalized = True

    monkeypatch.setattr(predict_module, "PredictionOutputWriter", _Writer)

    predict_module.predict({"cfg": cfg})

    assert writers[0].finalized
    assert writers[0].kwargs["combined_filename"] == "predictions"
    assert checkpoint_load["kwargs"]["weights_only"] is False
    assert captured["transform"] is trained_model.training_record["transform"]
    assert inference_dataset.transform is runtime_transform
    assert trained_model.training_record["transform"] is restored_transform
    assert trained_model.training_record["train_context"] == {"restored": True}


def test_metadata_prediction_smiles_uses_authoritative_aliases(monkeypatch) -> None:
    captured = {}

    def resolve(labels):
        captured["labels"] = set(labels)
        return {"Rucaparib alias": "CO"}

    monkeypatch.setattr(predict_module, "canonical_perturbation_names", lambda labels, **kwargs: {label: label for label in labels})
    monkeypatch.setattr(predict_module, "perturbation_smiles_from_metadata", resolve)

    assert predict_module._metadata_prediction_smiles_map(
        pd.DataFrame({"perturbation": ["Rucaparib alias|control"]}),
        perturbation_key="perturbation",
        perturbation_control_value="control",
        delimiter="|",
    ) == {"Rucaparib alias": "CO"}
    assert captured == {"labels": {"Rucaparib alias"}}


def test_metadata_prediction_smiles_canonicalizes_alias_combinations(monkeypatch) -> None:
    def canonicalize(labels):
        return {"Alias A": "Canonical A", "Alias B": "Canonical B"}

    def resolve(labels):
        assert set(labels) == {"Alias A", "Alias B"}
        return {"Alias A": "CO", "Alias B": "CN"}

    monkeypatch.setattr(predict_module, "canonical_perturbation_names", canonicalize)
    monkeypatch.setattr(predict_module, "perturbation_smiles_from_metadata", resolve)
    pred_df = pd.DataFrame({"perturbation": ["Alias A|control", "Alias A|Alias B"]})

    assert predict_module._metadata_prediction_smiles_map(
        pred_df,
        perturbation_key="perturbation",
        perturbation_control_value="control",
        delimiter="|",
    ) == {"Canonical A": "CO", "Canonical B": "CN"}
    assert pred_df["perturbation"].tolist() == ["Canonical A|control", "Canonical A|Canonical B"]


def test_predict_use_all_cells_disables_evaluation_sampling_cap(monkeypatch, tmp_path):
    inference_dataset = type("InferenceDataset", (), {"transform": None})()
    trained_model = _MinimalModel(datamodule=None)
    trained_model.training_record["transform"] = {"checkpoint": "transform"}
    captured = {}

    class _ModelClass:
        @staticmethod
        def load_from_checkpoint(*args, **kwargs):
            return trained_model

    class _Counterfactual:
        @staticmethod
        def from_anndata(*args, **kwargs):
            captured["max_control_cells_per_covariate"] = kwargs["max_control_cells_per_covariate"]
            return inference_dataset, {}

    class _Trainer:
        world_size = 1

        def predict(self, *, model, dataloaders, return_predictions):
            assert model is trained_model
            assert return_predictions is False

    class _ReferenceAdata:
        n_obs = 7
        obs = pd.DataFrame({"perturbation": ["vehicle"] * n_obs, "cell_type": ["A549"] * n_obs})

    datamodule = type(
        "DataModule",
        (),
        {"test_dataset": type("TestDataset", (), {"reference_adata": _ReferenceAdata()})()},
    )()
    cfg = OmegaConf.create(
        {
            "route": "default",
            "seed": None,
            "ckpt_path": "checkpoint.ckpt",
            "prediction_dataframe_path": "predictions.csv",
            "inference_dataset_path": None,
            "output_path": str(tmp_path / "outputs"),
            "chunk_size": 2,
            "data": {
                "_target_": "DataModule",
                "perturbation_key": "perturbation",
                "perturbation_control_value": "vehicle",
                "perturbation_combination_delimiter": "+",
                "covariate_keys": ["cell_type"],
                "num_workers": 0,
                "evaluation": {"max_control_cells_per_covariate": 3},
                "smiles_key": "smiles",
            },
            "model": {"_target_": "Model"},
            "trainer": {"_target_": "Trainer"},
            "predict_metadata": {"use_all_cells": True},
            "output": {"format": "zarr", "chunked_output": False, "combined_filename": "predictions"},
        }
    )

    monkeypatch.setattr(predict_module.os.path, "exists", lambda path: True)
    monkeypatch.setattr(predict_module.hydra.utils, "get_class", lambda target: _ModelClass)
    monkeypatch.setattr(
        predict_module.hydra.utils,
        "instantiate",
        lambda config: _Trainer() if config.get("_target_") == "Trainer" else datamodule,
    )
    monkeypatch.setattr(
        predict_module.pd,
        "read_csv",
        lambda path: predict_module.pd.DataFrame(
            {"perturbation": ["drug-a"], "cell_type": ["A549"], "smiles": ["CCO"]}
        ),
    )
    monkeypatch.setattr(
        predict_module,
        "prepare_prediction_metadata",
        lambda inference_adata, pred_df, **kwargs: (inference_adata, pred_df),
    )
    monkeypatch.setattr(predict_module, "validate_prediction_smiles_map", lambda pred_df, **kwargs: {})
    monkeypatch.setattr(predict_module, "Counterfactual", _Counterfactual)
    monkeypatch.setattr(predict_module, "batch_dataloader", lambda *args, **kwargs: "loader")
    monkeypatch.setattr(predict_module, "_preflight_prediction_output_targets", lambda *args: None)
    monkeypatch.setattr(predict_module, "extend_prediction_transform", lambda transform, **kwargs: transform)

    predict_module.predict({"cfg": cfg})

    assert captured["max_control_cells_per_covariate"] == 7
