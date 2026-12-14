"""Dose-FiLM model contracts; numerical tests require the project environment."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from smolpert.data.types import Batch
from smolpert.modelcore.models.scflowmatchvae import scFlowMatchVAE


def data_module():
    """Supply the real model's fixed-width MACCS and dose metadata contract."""
    return SimpleNamespace(
        train_dataset=SimpleNamespace(
            transform=SimpleNamespace(
                pert_emb_dim=167, perturbation_encoding="maccs_fp"
            )
        ),
        train_context={
            "perturbation_key": "drug",
            "perturbation_control_value": "control",
            "covariate_keys": ["cell_type"],
            "covariate_uniques": {"cell_type": ["A"]},
            "dose_key": "dose",
            "dose_unit": "uM",
        },
        evaluation=SimpleNamespace(evaluation_pipelines=[]),
        embedding_width=None,
        num_genes=5,
        num_perturbations=2,
    )


def make_model(**kwargs):
    """Keep the test graph small while using production train/predict code."""
    return scFlowMatchVAE(
        datamodule=data_module(),
        latent_dim=4,
        hidden_dims_enc=[8],
        hidden_dims_dec=[8],
        flow_hidden_dims=[8],
        flow_time_embed_dim=4,
        flow_dropout=0,
        flow_start="zero",
        num_flow_steps=2,
        reconstruction_loss="mse",
        **kwargs,
    )


def test_dose_film_changes_condition_and_anchors_zero_with_gradients():
    """Dose modulates projected MACCS while zero is molecule-independent."""
    torch.manual_seed(13)
    model = make_model(dose_film=True)
    maccs = torch.rand(3, 167)
    zero = model._project_perturbation(maccs, doses_nm=torch.zeros(3))
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=0, rtol=0)
    chemical = maccs[:1].repeat(2, 1)
    effect = model._project_perturbation(
        chemical, doses_nm=torch.tensor([50.0, 5000.0])
    )
    assert effect.shape == (2, 4)
    assert not torch.allclose(effect[0], effect[1])
    effect.square().sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.dose_film.parameters()
    )


def test_all_model_entrypoints_share_dose_conditioning():
    """Training, Batch prediction and raw prediction use the same dose adapter."""
    model = make_model(dose_film=True)
    batch = Batch(
        gene_expression=torch.rand(2, 5),
        perturbations=torch.rand(2, 167),
        covariates={"cell_type": torch.ones(2, 1)},
        controls=torch.rand(2, 5),
        doses_nm=torch.tensor([50.0, 500.0]),
    )
    train = model._prepare_training_inputs(batch)
    counter = model._prepare_counterfactual_inputs(batch)
    raw = model._build_condition_from_raw_inputs(
        batch.covariates["cell_type"], batch.perturbations, batch.doses_nm
    )
    torch.testing.assert_close(train["cond"], counter["cond"])
    torch.testing.assert_close(raw, train["cond"])
    expected = model.predict(batch)
    actual = model.predict_perturbation(
        batch.gene_expression,
        batch.covariates["cell_type"],
        batch.perturbations,
        doses_nm=batch.doses_nm,
    )
    torch.testing.assert_close(expected, actual)
    assert torch.isfinite(model.compute_loss(model.forward(batch))["loss"])


def test_dose_film_keeps_gene_space_softplus_default():
    model = make_model(dose_film=True)
    final_layer = model.vae.decoder_mlp[-1]
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.fill_(-2.0)
    batch = Batch(
        gene_expression=torch.ones(2, 5),
        perturbations=torch.ones(2, 167),
        covariates={"cell_type": torch.ones(2, 1)},
        controls=torch.ones(2, 5),
        doses_nm=torch.tensor([50.0, 500.0]),
    )
    outputs = [
        model.forward(batch)["recon_x"],
        model.predict(batch),
        model.predict_perturbation(
            batch.gene_expression,
            batch.covariates["cell_type"],
            batch.perturbations,
            doses_nm=batch.doses_nm,
        ),
    ]
    expected = F.softplus(torch.full((2, 5), -2.0))

    assert model.output_activation == "softplus"
    for output in outputs:
        torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "dose", [None, [-1.0, 1.0], [float("nan"), 1.0], [float("inf"), 1.0], [1.0]]
)
def test_invalid_or_missing_doses_fail_closed(dose):
    """Every enabled observation requires one valid physical concentration."""
    model = make_model(dose_film=True)
    with pytest.raises(ValueError, match="dose|concentration"):
        model._project_perturbation(torch.rand(2, 167), doses_nm=dose)


def test_disabled_mode_preserves_graph_rng_and_predictions():
    """The opt-out path keeps the original graph and does not require dose."""
    torch.manual_seed(21)
    original = make_model()
    torch.manual_seed(21)
    disabled = make_model(dose_film=False)
    assert original.state_dict().keys() == disabled.state_dict().keys()
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, disabled.state_dict()[key], atol=0, rtol=0)
    assert not any(key.startswith("dose_film.") for key in disabled.state_dict())


def test_checkpoint_preserves_and_validates_dose_contract():
    """An enabled checkpoint cannot silently change the concentration scale."""
    model = make_model(dose_film=True)
    checkpoint = {}
    model.on_save_checkpoint(checkpoint)
    assert checkpoint["dose_film_contract"]["version"] == 1
    assert checkpoint["dose_film_contract"]["dose_unit"] == "uM"
    restored = make_model(dose_film=True)
    restored.on_load_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="dose.*contract|dose-FiLM"):
        make_model(dose_film=True, dose_reference_nm=10).on_load_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="dose.*contract|dose-FiLM"):
        make_model(dose_film=False).on_load_checkpoint(checkpoint)
    legacy = {"training_record": model.training_record}
    with pytest.raises(ValueError, match="dose.*contract|dose-FiLM"):
        restored.on_load_checkpoint(legacy)
    make_model().on_load_checkpoint(legacy)


def test_enabled_model_requires_explicit_data_dose_schema():
    """Enabling a model must not silently use a dose-blind data pipeline."""
    dm = data_module()
    dm.train_context.pop("dose_key")
    dm.train_context.pop("dose_unit")
    with pytest.raises(ValueError, match="dose"):
        scFlowMatchVAE(datamodule=dm, dose_film=True)


def test_small_dose_ratios_do_not_collapse_to_zero():
    """Log-dose encoding and zero anchoring retain small positive inputs."""
    model = make_model(dose_film=True, dose_reference_nm=1e6)
    chemical = torch.ones(2, 167)
    output = model._project_perturbation(chemical, doses_nm=torch.tensor([0.01, 0.05]))
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[0]) > 0
    assert not torch.equal(output[0], output[1])


def test_reference_underflow_is_rejected():
    """An accepted physical reference must not underflow during computation."""
    with pytest.raises(ValueError, match="dose_reference_nm"):
        make_model(dose_film=True, dose_reference_nm=1e-50)


def test_dose_blind_checkpoint_still_preserves_data_condition_schema():
    """A dose-blind baseline must not silently relabel its evaluation concentrations."""
    model = make_model(dose_film=False)
    checkpoint = {}
    model.on_save_checkpoint(checkpoint)
    changed = make_model(dose_film=False)
    changed.training_record["train_context"]["dose_unit"] = "nM"
    with pytest.raises(ValueError, match="dose.*contract|dose-FiLM"):
        changed.on_load_checkpoint(checkpoint)
