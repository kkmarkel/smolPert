from types import SimpleNamespace

import pytest
import torch

from smolpert.data.types import Batch
from smolpert.modelcore.models.scdiffvaeV1 import (
    ConditionalDiffusionVAECore,
    FlashAttentionBlock,
    scDiffVAEV1,
)


class _DummyDataModule:
    def __init__(
        self,
        *,
        pert_emb_dim: int = 3,
        num_genes: int = 5,
        embedding_width: int | None = None,
        n_total_covs: int | None = 2,
        covariate_uniques: dict[str, list[str]] | None = None,
    ):
        self.train_dataset = SimpleNamespace(
            transform=SimpleNamespace(
                pert_emb_dim=pert_emb_dim,
                perturbation_encoding="one_hot",
            )
        )
        self.train_context = {
            "perturbation_key": "perturbation",
            "perturbation_control_value": "ctrl",
            "covariate_keys": ["cell_type"],
            "covariate_uniques": covariate_uniques or {"cell_type": ["A", "B"]},
        }
        if n_total_covs is not None:
            self.train_context["n_total_covs"] = n_total_covs
        self.evaluation = SimpleNamespace(evaluation_pipelines=[])
        self.embedding_width = embedding_width
        self.num_genes = num_genes
        self.num_perturbations = 7


def _make_batch(
    *,
    n_cells: int = 2,
    n_genes: int = 5,
    pert_dim: int = 3,
    covariate_width: int = 2,
    embedding_width: int | None = None,
) -> Batch:
    return Batch(
        gene_expression=torch.randn(n_cells, n_genes),
        perturbations=torch.randn(n_cells, pert_dim),
        covariates={"cell_type": torch.randn(n_cells, covariate_width)},
        controls=None,
        id=None,
        gene_names=[f"g{i}" for i in range(n_genes)],
        embeddings=(
            torch.randn(n_cells, embedding_width)
            if embedding_width is not None
            else None
        ),
        perturbation_labels=None,
    )


def test_eager_graph_initialization_exists_before_optimizer_creation():
    model = scDiffVAEV1(datamodule=_DummyDataModule())

    assert model.vae is not None

    optimizer = model.configure_optimizers()
    assert optimizer is not None


def test_optimizer_uses_configured_weight_decay():
    model = scDiffVAEV1(datamodule=_DummyDataModule(), wd=0.123)

    optimizer = model.configure_optimizers()

    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.123)


def test_one_cell_batch_preserves_leading_dimension_through_forward():
    n_genes = 5
    model = scDiffVAEV1(datamodule=_DummyDataModule(num_genes=n_genes))

    outputs = model.forward(_make_batch(n_cells=1, n_genes=n_genes))

    assert outputs["x"].shape == (1, n_genes)
    assert outputs["recon_x"].shape[0] == 1


def test_gene_output_uses_gene_width_when_embedding_width_differs():
    num_genes = 5
    embedding_width = 8
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(
            num_genes=num_genes,
            embedding_width=embedding_width,
        )
    )

    outputs = model.forward(
        _make_batch(n_genes=num_genes, embedding_width=embedding_width)
    )

    assert outputs["x"].shape == (2, num_genes)
    assert outputs["recon_x"].shape == (2, num_genes)


def test_conditioning_width_uses_covariate_uniques_without_n_total_covs():
    n_genes = 5
    covariate_width = 3
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(
            num_genes=n_genes,
            n_total_covs=None,
            covariate_uniques={"cell_type": ["A549", "K562", "MCF7"]},
        )
    )

    outputs = model.forward(
        _make_batch(n_genes=n_genes, covariate_width=covariate_width)
    )

    assert model.cond_dim == model.hparams.latent_dim + covariate_width
    assert outputs["recon_x"].shape == (2, n_genes)


def test_wrong_selected_input_width_fails_before_vae_execution():
    model = scDiffVAEV1(datamodule=_DummyDataModule(num_genes=5))

    with pytest.raises(ValueError, match="input width"):
        model.forward(_make_batch(n_genes=4))


def test_forward_does_not_lazily_build_missing_vae_graph():
    model = scDiffVAEV1(datamodule=_DummyDataModule())
    model.vae = None

    with pytest.raises(RuntimeError, match="initialized"):
        model.forward(_make_batch())


def test_shape_mismatch_fails_with_deterministic_guard_error():
    model = scDiffVAEV1(datamodule=_DummyDataModule(pert_emb_dim=3))

    with pytest.raises(ValueError, match="perturbation"):
        model.forward(_make_batch(pert_dim=4))


def test_gene_output_auto_reconstruction_defaults_to_gaussian():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        output_space="genes",
        reconstruction_loss="auto",
    )

    outputs = model.forward(_make_batch(n_genes=5))

    assert model.active_reconstruction_loss == "gaussian"
    assert outputs["active_reconstruction_loss"] == "gaussian"
    assert "nb_mu" not in outputs
    assert "nb_theta" not in outputs


def test_default_reconstruction_loss_follows_active_gaussian_spec():
    model = scDiffVAEV1(datamodule=_DummyDataModule(num_genes=5))

    outputs = model.forward(_make_batch(n_genes=5))

    assert model.active_reconstruction_loss == "gaussian"
    assert outputs["active_reconstruction_loss"] == "gaussian"


def test_embedding_output_auto_reconstruction_defaults_to_gaussian():
    embedding_width = 4
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(
            num_genes=5,
            embedding_width=embedding_width,
        ),
        output_space="embeddings",
        reconstruction_loss="auto",
    )

    outputs = model.forward(
        _make_batch(n_genes=5, embedding_width=embedding_width)
    )

    assert model.active_reconstruction_loss == "gaussian"
    assert outputs["active_reconstruction_loss"] == "gaussian"
    assert outputs["x"].shape == (2, embedding_width)


def test_zinb_outputs_dropout_logits_but_nb_does_not():
    batch = _make_batch(n_genes=5)
    zinb_model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="ZINB",
    )
    nb_model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="NB",
    )

    zinb_outputs = zinb_model.forward(batch)
    nb_outputs = nb_model.forward(batch)

    assert zinb_outputs["active_reconstruction_loss"] == "ZINB"
    assert zinb_outputs["zinb_dropout_logits"].shape == zinb_outputs["x"].shape
    assert nb_outputs["active_reconstruction_loss"] == "NB"
    assert "zinb_dropout_logits" not in nb_outputs


def test_deterministic_encoder_omits_kl_loss():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        encoder="deterministic",
    )

    losses = model.compute_loss(model.forward(_make_batch(n_genes=5)))

    assert losses["kl_loss"] == torch.zeros_like(losses["recon_loss"])


def test_vae_encoder_uses_sampling_only_in_training(monkeypatch):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        encoder="VAE",
    )
    calls = {"count": 0}
    original_reparameterize = model.vae.reparameterize

    def _spy_reparameterize(mu, logvar):
        calls["count"] += 1
        return original_reparameterize(mu, logvar)

    monkeypatch.setattr(model.vae, "reparameterize", _spy_reparameterize)
    model.train()
    training_outputs = model.forward(_make_batch(n_genes=5))

    model.eval()
    eval_outputs = model.forward(_make_batch(n_genes=5))

    assert calls["count"] == 1
    assert training_outputs["active_encoder"] == "VAE"
    assert torch.equal(eval_outputs["z_pre_refinement"], eval_outputs["mu"])


def test_invalid_reconstruction_or_encoder_mode_fails_fast():
    with pytest.raises(ValueError, match="reconstruction_loss"):
        scDiffVAEV1(
            datamodule=_DummyDataModule(num_genes=5),
            reconstruction_loss="negative-binomial",
        )

    with pytest.raises(ValueError, match="encoder"):
        scDiffVAEV1(datamodule=_DummyDataModule(num_genes=5), encoder="vae")


@pytest.mark.parametrize("loss_mode", ["epsilon", "v"])
def test_diffusion_loss_modes_produce_diffusion_loss(loss_mode):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        diffusion_enabled=True,
        diffusion_loss=loss_mode,
        reconstruction_loss="mse",
    )

    losses = model.compute_loss(model.forward(_make_batch(n_genes=5)))

    assert "diffusion_loss" in losses
    assert losses["diffusion_loss"].shape == losses["recon_loss"].shape


def test_diffusion_disabled_bypasses_latent_refinement(monkeypatch):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        diffusion_enabled=False,
        reconstruction_loss="mse",
    )

    def _fail_if_called(z):
        raise AssertionError("latent_diffusion should be bypassed")

    monkeypatch.setattr(model.vae, "latent_diffusion", _fail_if_called)

    outputs = model.forward(_make_batch(n_genes=5))

    assert outputs["active_diffusion_enabled"] is False


def test_diffusion_enabled_runs_latent_refinement(monkeypatch):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        diffusion_enabled=True,
        reconstruction_loss="mse",
    )
    calls = {"count": 0}
    original_latent_diffusion = model.vae.latent_diffusion

    def _spy_latent_diffusion(z):
        calls["count"] += 1
        return original_latent_diffusion(z)

    monkeypatch.setattr(model.vae, "latent_diffusion", _spy_latent_diffusion)

    model.forward(_make_batch(n_genes=5))

    assert calls["count"] == 1


@pytest.mark.parametrize("model_type", ["mlp", "transformer"])
def test_mlp_and_transformer_diffusion_models_initialize(model_type):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        diffusion_model=model_type,
        diffusion_enabled=True,
        reconstruction_loss="mse",
    )

    assert model.diffusion_model == model_type
    assert model.vae is not None
    assert model.vae.diffusion_predictor is not None

    if model_type == "transformer":
        losses = model.compute_loss(model.forward(_make_batch(n_genes=5)))
        assert losses["diffusion_loss"].ndim == 0
        assert torch.isfinite(losses["diffusion_loss"]).item()


def test_attention_toggle_keeps_forward_shape_contract():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        use_attention=False,
        reconstruction_loss="mse",
    )

    outputs = model.forward(_make_batch(n_genes=5))

    assert outputs["recon_x"].shape == outputs["x"].shape
    assert outputs["active_attention"] is False


def test_attention_replaces_additive_perturbation_combination(monkeypatch):
    core = ConditionalDiffusionVAECore(
        input_dim=5,
        cond_dim=4,
        latent_dim=4,
        hidden_dims_enc=[8],
        hidden_dims_dec=[8],
        use_attention=True,
        latent_combination="additive_sum",
        diffusion_enabled=False,
        perturbation_cond_dim=4,
        reconstruction_loss="mse",
    )
    z_basal = torch.zeros(2, 4)
    z_pert = torch.ones(2, 4)
    attention_output = torch.full((2, 4), 2.0)

    monkeypatch.setattr(
        core,
        "latent_attention",
        lambda z, pert: attention_output,
    )

    z_cond = core.combine_latent(z_basal, z_pert, covariates=None)

    assert torch.equal(z_cond, attention_output)


def test_flash_attention_rejects_incompatible_head_count():
    with pytest.raises(ValueError, match="embed_dim must be divisible"):
        FlashAttentionBlock(embed_dim=10, num_heads=4)


@pytest.mark.parametrize("num_heads", [0, -1])
def test_flash_attention_rejects_non_positive_head_count(num_heads):
    with pytest.raises(ValueError, match="num_heads must be positive"):
        FlashAttentionBlock(embed_dim=8, num_heads=num_heads)


def test_flash_attention_uses_configured_heads(monkeypatch):
    block = FlashAttentionBlock(embed_dim=8, num_heads=2, dropout=0.0)
    observed_shapes = {}

    def _spy_attention(query, key, value, *args, **kwargs):
        observed_shapes["query"] = query.shape
        observed_shapes["key"] = key.shape
        observed_shapes["value"] = value.shape
        return value

    monkeypatch.setattr(
        torch.nn.functional,
        "scaled_dot_product_attention",
        _spy_attention,
    )

    output = block(torch.randn(3, 2, 8))

    assert observed_shapes == {
        "query": torch.Size([3, 2, 2, 4]),
        "key": torch.Size([3, 2, 2, 4]),
        "value": torch.Size([3, 2, 2, 4]),
    }
    assert output.shape == (3, 2, 8)


def test_film_latent_combination_keeps_forward_shape_contract():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        latent_combination="film",
        reconstruction_loss="mse",
    )

    outputs = model.forward(_make_batch(n_genes=5))

    assert model.vae.film_gamma is not None
    assert model.vae.film_beta is not None
    assert outputs["recon_x"].shape == outputs["x"].shape
    assert outputs["active_latent_combination"] == "film"


def test_attention_replaces_film_latent_combination(monkeypatch):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        latent_combination="film",
        reconstruction_loss="mse",
    )
    calls = {"gamma": 0, "beta": 0}
    original_gamma = model.vae.film_gamma.forward
    original_beta = model.vae.film_beta.forward

    def _spy_gamma(x):
        calls["gamma"] += 1
        return original_gamma(x)

    def _spy_beta(x):
        calls["beta"] += 1
        return original_beta(x)

    monkeypatch.setattr(model.vae.film_gamma, "forward", _spy_gamma)
    monkeypatch.setattr(model.vae.film_beta, "forward", _spy_beta)

    outputs = model.forward(_make_batch(n_genes=5))

    assert calls == {"gamma": 0, "beta": 0}
    assert outputs["active_attention"] is True
    assert outputs["active_latent_combination"] == "film"


def test_attention_dropout_is_disabled_in_eval_mode(monkeypatch):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        use_attention=True,
        reconstruction_loss="mse",
    )
    dropout_values = []
    original_attention = torch.nn.functional.scaled_dot_product_attention

    def _spy_attention(query, key, value, *args, **kwargs):
        dropout_values.append(kwargs["dropout_p"])
        return original_attention(query, key, value, *args, **kwargs)

    monkeypatch.setattr(
        torch.nn.functional,
        "scaled_dot_product_attention",
        _spy_attention,
    )

    model.train()
    model.forward(_make_batch(n_genes=5))
    model.eval()
    model.forward(_make_batch(n_genes=5))

    assert model.vae.attn_block.dropout.p in dropout_values
    assert dropout_values[-1] == 0.0


def test_invalid_diffusion_or_latent_combination_mode_fails_fast():
    with pytest.raises(ValueError, match="diffusion_loss"):
        scDiffVAEV1(datamodule=_DummyDataModule(num_genes=5), diffusion_loss="noise")

    with pytest.raises(ValueError, match="diffusion_model"):
        scDiffVAEV1(datamodule=_DummyDataModule(num_genes=5), diffusion_model="cnn")

    with pytest.raises(ValueError, match="latent_combination"):
        scDiffVAEV1(
            datamodule=_DummyDataModule(num_genes=5),
            latent_combination="concat",
        )


def test_forward_outputs_active_mode_observability_fields():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="NB",
        encoder="deterministic",
        use_attention=False,
        latent_combination="additive_sum",
        diffusion_enabled=True,
        diffusion_loss="epsilon",
        diffusion_model="mlp",
    )

    outputs = model.forward(_make_batch(n_genes=5))

    assert outputs["active_reconstruction_loss"] == "NB"
    assert outputs["active_encoder"] == "deterministic"
    assert outputs["active_attention"] is False
    assert outputs["active_latent_combination"] == "additive_sum"
    assert outputs["active_diffusion_enabled"] is True
    assert outputs["active_diffusion_loss"] == "epsilon"
    assert outputs["active_diffusion_model"] == "mlp"


def test_compute_loss_returns_distinct_active_components():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="NB",
        encoder="VAE",
        diffusion_enabled=True,
    )

    losses = model.compute_loss(model.forward(_make_batch(n_genes=5)))

    assert set(losses) >= {
        "loss",
        "recon_loss",
        "active_reconstruction_loss",
        "nb_loss",
        "kl_loss",
        "diffusion_loss",
        "sparsity_loss",
    }
    assert losses["active_reconstruction_loss"] is losses["nb_loss"]
    assert losses["active_reconstruction_loss"] is losses["recon_loss"]


def test_nb_reconstruction_loss_stays_finite_for_mixed_precision_gene_width():
    n_genes = 43_061
    model = scDiffVAEV1(datamodule=_DummyDataModule(num_genes=5))
    x = torch.ones(2, n_genes, dtype=torch.float16)
    recon_x = torch.randn(2, n_genes, dtype=torch.float16)
    library_size = x.sum(dim=-1)
    nb_mu, nb_theta = ConditionalDiffusionVAECore.nb_parameters(
        SimpleNamespace(nb_log_theta=torch.zeros(n_genes, dtype=torch.float16)),
        recon_x,
        library_size,
    )

    loss = model._reconstruction_nll(
        {
            "active_reconstruction_loss": "NB",
            "recon_x": recon_x,
            "x": x,
            "nb_mu": nb_mu,
            "nb_theta": nb_theta,
        }
    )

    assert loss.dtype == torch.float32
    assert torch.isfinite(loss).item()


def test_training_and_validation_steps_log_phase2_loss_components(monkeypatch):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="NB",
        encoder="VAE",
        diffusion_enabled=True,
    )
    logged_metrics: list[str] = []

    def _capture_log(name, value, *args, **kwargs):
        logged_metrics.append(name)

    monkeypatch.setattr(model, "log", _capture_log)

    model.training_step(_make_batch(n_genes=5), batch_idx=0)
    model.validation_step(_make_batch(n_genes=5), batch_idx=0)

    assert "train_loss" in logged_metrics
    assert "train_recon_loss" in logged_metrics
    assert "train_diffusion_loss" in logged_metrics
    assert "train_kl_loss" in logged_metrics
    assert "train_nb_loss" in logged_metrics
    assert "val_loss" in logged_metrics
    assert "val_recon_loss" in logged_metrics
    assert "val_diffusion_loss" in logged_metrics
    assert "val_kl_loss" in logged_metrics
    assert "val_nb_loss" in logged_metrics


def test_predict_perturbation_projects_raw_drug_embeddings(monkeypatch):
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5, pert_emb_dim=3),
        latent_dim=4,
        diffusion_enabled=False,
        reconstruction_loss="mse",
    )
    calls = {"count": 0}
    original_forward = model.pert_network.forward

    def _spy_pert_network(x):
        calls["count"] += 1
        return original_forward(x)

    monkeypatch.setattr(model.pert_network, "forward", _spy_pert_network)

    prediction = model.predict_perturbation(
        torch.randn(2, 5),
        torch.randn(2, 2),
        torch.randn(2, 3),
    )

    assert calls["count"] == 1
    assert prediction.shape == (2, 5)


def test_latent_helpers_project_raw_drug_embeddings():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5, pert_emb_dim=3),
        latent_dim=4,
        diffusion_enabled=False,
        reconstruction_loss="mse",
    )
    x = torch.randn(2, 5)
    cell_type_emb = torch.randn(2, 2)
    drug_emb = torch.randn(2, 3)

    z = model.encode_to_latent(x, cell_type_emb, drug_emb)
    recon_x = model.decode_from_latent(z, cell_type_emb, drug_emb)

    assert z.shape == (2, 4)
    assert recon_x.shape == (2, 5)


def test_helper_conditioning_rejects_wrong_raw_drug_width():
    model = scDiffVAEV1(
        datamodule=_DummyDataModule(num_genes=5, pert_emb_dim=3),
        latent_dim=4,
        diffusion_enabled=False,
        reconstruction_loss="mse",
    )

    with pytest.raises(ValueError, match="perturbation"):
        model.predict_perturbation(
            torch.randn(2, 5),
            torch.randn(2, 2),
            torch.randn(2, 4),
        )
