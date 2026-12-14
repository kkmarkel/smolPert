from types import SimpleNamespace

import lightning as L
import pytest
import torch
import torch.nn.functional as F

from smolpert.data.types import Batch
from smolpert.modelcore.models.scflowmatchvae import scFlowMatchVAE


def _datamodule(*, embedding_width=None):
    return SimpleNamespace(
        train_dataset=SimpleNamespace(
            transform=SimpleNamespace(
                pert_emb_dim=3,
                perturbation_encoding="one_hot",
            )
        ),
        train_context={
            "perturbation_key": "perturbation",
            "perturbation_control_value": "ctrl",
            "covariate_keys": ["cell_type"],
            "covariate_uniques": {"cell_type": ["A", "B"]},
            "n_total_covs": 2,
        },
        evaluation=SimpleNamespace(evaluation_pipelines=[]),
        embedding_width=embedding_width,
        num_genes=5,
        num_perturbations=7,
    )


def _batch():
    return Batch(
        gene_expression=torch.ones(2, 5),
        perturbations=torch.ones(2, 3),
        covariates={"cell_type": torch.ones(2, 2)},
        controls=torch.ones(2, 5),
        id=None,
        gene_names=[f"g{i}" for i in range(5)],
        embeddings=None,
        perturbation_labels=None,
    )


def _model(**kwargs):
    datamodule = kwargs.pop("datamodule", _datamodule())
    return scFlowMatchVAE(
        datamodule=datamodule,
        latent_dim=4,
        hidden_dims_enc=[8],
        hidden_dims_dec=[8],
        flow_hidden_dims=[8],
        flow_time_embed_dim=4,
        flow_dropout=0,
        flow_start="zero",
        num_flow_steps=1,
        **kwargs,
    )


def _checkpoint(model, path, *, include_activation=True):
    checkpoint = {
        "state_dict": model.state_dict(),
        "hyper_parameters": dict(model.hparams),
        "pytorch-lightning_version": L.__version__,
    }
    if not include_activation:
        checkpoint["hyper_parameters"].pop("output_activation")
    model.on_save_checkpoint(checkpoint)
    checkpoint["training_record"] = {
        "transform": None,
        "train_context": _datamodule().train_context,
        "n_total_covs": 2,
    }
    torch.save(checkpoint, path)
    return checkpoint


def test_default_softplus_activates_negative_decoder_logits_on_all_routes():
    model = _model()
    final_layer = model.vae.decoder_mlp[-1]
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.fill_(-2.0)

    batch = _batch()
    outputs = [
        model.forward(batch)["recon_x"],
        model.predict(batch),
        model.predict_perturbation(
            batch.gene_expression,
            batch.covariates["cell_type"],
            batch.perturbations,
        ),
    ]
    expected = F.softplus(torch.full((2, 5), -2.0))

    for output in outputs:
        torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("reconstruction_loss", ["auto", "gaussian", "mse"])
def test_auto_resolves_to_softplus_and_saves_effective_hparam(reconstruction_loss):
    model = _model(reconstruction_loss=reconstruction_loss)

    assert model.output_activation == "softplus"
    assert model.hparams.output_activation == "softplus"


def test_explicit_identity_preserves_negative_logits_on_all_routes():
    model = _model(output_activation="identity")
    final_layer = model.vae.decoder_mlp[-1]
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.fill_(-2.0)

    batch = _batch()
    outputs = [
        model.forward(batch)["recon_x"],
        model.predict(batch),
        model.predict_perturbation(
            batch.gene_expression,
            batch.covariates["cell_type"],
            batch.perturbations,
        ),
    ]

    for output in outputs:
        torch.testing.assert_close(output, torch.full((2, 5), -2.0))


@pytest.mark.parametrize("reconstruction_loss", ["NB", "ZINB"])
def test_count_likelihood_defaults_to_raw_decoder_logits(reconstruction_loss):
    model = _model(reconstruction_loss=reconstruction_loss)
    final_layer = model.vae.decoder_mlp[-1]
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.fill_(-2.0)

    output = model.forward(_batch())

    assert model.output_activation == "identity"
    torch.testing.assert_close(output["recon_x"], torch.full((2, 5), -2.0))


def test_embedding_space_defaults_to_identity_activation():
    model = _model(
        output_space="embeddings",
        datamodule=_datamodule(embedding_width=5),
    )

    assert model.output_activation == "identity"
    assert model.hparams.output_activation == "identity"


def test_invalid_and_unsupported_output_activations_fail_early():
    with pytest.raises(ValueError, match="output_activation"):
        _model(output_activation="relu")
    for reconstruction_loss in ("NB", "ZINB"):
        with pytest.raises(ValueError, match="requires output_space='genes'"):
            _model(
                reconstruction_loss=reconstruction_loss,
                output_activation="softplus",
            )
    with pytest.raises(ValueError, match="requires output_space='genes'"):
        _model(
            output_space="embeddings",
            datamodule=_datamodule(embedding_width=5),
            output_activation="softplus",
        )


def test_default_softplus_supports_finite_backward():
    torch.manual_seed(29)
    model = _model()
    losses = model.compute_loss(model.forward(_batch()))
    losses["loss"].backward()

    assert torch.isfinite(losses["loss"])
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize("activation", ["identity", "softplus"])
def test_native_checkpoint_roundtrip_preserves_effective_activation(tmp_path, activation):
    model = _model(output_activation=activation)
    final_layer = model.vae.decoder_mlp[-1]
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.fill_(-2.0)
    path = tmp_path / f"{activation}.ckpt"
    checkpoint = _checkpoint(model, path)

    assert checkpoint["hyper_parameters"]["output_activation"] == activation
    restored = scFlowMatchVAE.load_from_checkpoint(
        path,
        datamodule=_datamodule(),
        map_location="cpu",
        strict=True,
    )

    assert restored.output_activation == activation
    assert restored.hparams.output_activation == activation
    torch.testing.assert_close(restored.predict(_batch()), model.predict(_batch()))


def test_native_load_keeps_identity_for_checkpoint_without_activation_metadata(tmp_path):
    model = _model(output_activation="softplus")
    final_layer = model.vae.decoder_mlp[-1]
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.fill_(-2.0)
    path = tmp_path / "legacy.ckpt"
    _checkpoint(model, path, include_activation=False)

    restored = scFlowMatchVAE.load_from_checkpoint(
        path,
        datamodule=_datamodule(),
        map_location="cpu",
        strict=True,
    )

    assert restored.output_activation == "identity"
    assert torch.all(restored.predict(_batch()) < 0)
