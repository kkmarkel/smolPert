from __future__ import annotations

import pytest

from smolpert.data.transforms.prediction_extension import extend_prediction_transform
from smolpert.data.transforms.pipelines import SingleCellPipeline

OOD_PERTURBATION = "Formaldehyde"
OOD_SMILES = "C=O"


class _FakeTransform:
    def __init__(self, encoding: str = "one_hot") -> None:
        self.perturbation_uniques = {"known"}
        self.covariate_uniques = {"cell_type": ["K562", "A549"]}
        self.pert_smiles_map = {"known": "CCO"}
        self.perturbation_encoding = encoding
        self.pert_emb_dim = 4


def test_pipeline_stores_reconstruction_metadata() -> None:
    pipeline = SingleCellPipeline(
        perturbation_uniques={"known"},
        covariate_uniques={"cell_type": ["K562", "A549"]},
        perturbation_encoding="one_hot",
        pert_emb_dim=7,
    )

    assert pipeline.perturbation_uniques == {"known"}
    assert pipeline.covariate_uniques == {"cell_type": ["K562", "A549"]}
    assert pipeline.pert_smiles_map is None
    assert pipeline.perturbation_encoding == "one_hot"
    assert pipeline.pert_emb_dim == 7


def test_pipeline_uses_cached_covariate_order_for_one_hot_layout() -> None:
    pipeline = SingleCellPipeline(
        perturbation_uniques={"known"},
        covariate_uniques={"cell_type": ["K562", "A549"]},
        perturbation_encoding="one_hot",
    )

    encoder = pipeline["covariates"].transform_map["cell_type"][0].one_hot_encoder
    assert encoder.categories[0] == ["K562", "A549"]


def test_one_hot_unknown_perturbation_remains_strict() -> None:
    with pytest.raises(ValueError, match="Unknown one_hot"):
        extend_prediction_transform(
            _FakeTransform("one_hot"),
            prediction_smiles_map={OOD_PERTURBATION: OOD_SMILES},
            requested_perturbations=[OOD_PERTURBATION],
            perturbation_control_value="vehicle",
        )


def test_non_one_hot_missing_smiles_fails_fast() -> None:
    with pytest.raises(ValueError, match="Missing SMILES.*unknown"):
        extend_prediction_transform(
            _FakeTransform("molformer"),
            prediction_smiles_map=None,
            requested_perturbations=["unknown"],
            perturbation_control_value="vehicle",
        )


def test_chemberta_unknown_perturbation_can_extend(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(
        "smolpert.data.transforms.prediction_extension.SingleCellPipeline",
        lambda **kwargs: captured.update(kwargs) or kwargs,
    )

    extend_prediction_transform(
        _FakeTransform("chemberta"),
        prediction_smiles_map={OOD_PERTURBATION: OOD_SMILES},
        requested_perturbations=[OOD_PERTURBATION],
        perturbation_control_value="vehicle",
    )

    assert captured["perturbation_uniques"] == {"known", OOD_PERTURBATION}


def test_extension_does_not_mutate_checkpoint_transform(monkeypatch) -> None:
    original = _FakeTransform("molformer")
    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        return {"runtime": kwargs}

    monkeypatch.setattr("smolpert.data.transforms.prediction_extension.SingleCellPipeline", fake_pipeline)

    extended = extend_prediction_transform(
        original,
        prediction_smiles_map={OOD_PERTURBATION: OOD_SMILES},
        requested_perturbations=["known", OOD_PERTURBATION],
        perturbation_control_value="vehicle",
    )

    assert extended is not original
    assert original.perturbation_uniques == {"known"}
    assert original.pert_smiles_map == {"known": "CCO"}
    assert captured["perturbation_uniques"] == {"known", OOD_PERTURBATION}
    assert captured["covariate_uniques"] == {"cell_type": ["K562", "A549"]}
    assert captured["pert_smiles_map"] == {"known": "CCO", OOD_PERTURBATION: OOD_SMILES}


def test_star_disambiguated_smiles_extends_transform() -> None:
    original = _FakeTransform("molformer")

    extended = extend_prediction_transform(
        original,
        prediction_smiles_map={"known*": "CCC"},
        requested_perturbations=["known", "known*"],
        perturbation_control_value="vehicle",
    )

    assert original.pert_smiles_map == {"known": "CCO"}
    assert extended.pert_smiles_map == {"known": "CCO", "known*": "CCC"}
