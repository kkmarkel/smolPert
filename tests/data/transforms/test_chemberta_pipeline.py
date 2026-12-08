from __future__ import annotations

import torch

from smolpert.data.transforms.pipelines import SingleCellPipeline


def test_chemberta_pipeline_uses_property_aware_encoder(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class StubChemBERTaEncoder:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def __call__(self, smiles: list[str]) -> torch.Tensor:
            return torch.ones((len(smiles), 384))

    monkeypatch.setattr(
        "smolpert.data.transforms.pipelines.ChemBERTaEncoder", StubChemBERTaEncoder
    )

    pipeline = SingleCellPipeline(
        perturbation_uniques={"compound_a", "compound_b"},
        covariate_uniques={"cell_type": ["A549"]},
        pert_smiles_map={"compound_a": "CCO", "compound_b": "CCN"},
        perturbation_encoding="chemberta",
        pert_emb_dim=384,
    )

    assert captured == {"offline_if_local_missing": False}
    assert pipeline.perturbation_encoding == "chemberta"
    assert pipeline.pert_emb_dim == 384
    assert pipeline["perturbations"]([["compound_a"]]).shape == (1, 384)
