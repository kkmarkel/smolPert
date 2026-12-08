from types import SimpleNamespace

import pytest
import torch

from smolpert.data.types import Batch
from smolpert.modelcore.models.scflowmatchvae import scFlowMatchVAE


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
    controls: bool = True,
    embedding_width: int | None = None,
) -> Batch:
    return Batch(
        gene_expression=torch.randn(n_cells, n_genes),
        perturbations=torch.randn(n_cells, pert_dim),
        covariates={"cell_type": torch.randn(n_cells, covariate_width)},
        controls=torch.randn(n_cells, n_genes) if controls else None,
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
    model = scFlowMatchVAE(datamodule=_DummyDataModule())

    assert model.vae is not None
    assert model.configure_optimizers() is not None


def test_forward_requires_controls_for_training_semantics():
    model = scFlowMatchVAE(datamodule=_DummyDataModule())

    with pytest.raises(ValueError, match="batch.controls"):
        model.forward(_make_batch(controls=False))


def test_one_cell_batch_preserves_leading_dimension_through_forward():
    model = scFlowMatchVAE(datamodule=_DummyDataModule(num_genes=5))

    outputs = model.forward(_make_batch(n_cells=1, n_genes=5))

    assert outputs["x"].shape == (1, 5)
    assert outputs["recon_x"].shape == (1, 5)
    assert outputs["delta_target"].shape[0] == 1


def test_conditioning_width_uses_covariate_uniques_without_n_total_covs():
    model = scFlowMatchVAE(
        datamodule=_DummyDataModule(
            num_genes=5,
            n_total_covs=None,
            covariate_uniques={"cell_type": ["A549", "K562", "MCF7"]},
        )
    )

    outputs = model.forward(_make_batch(n_genes=5, covariate_width=3))

    assert model.cond_dim == model.hparams.latent_dim + 3
    assert outputs["recon_x"].shape == (2, 5)


def test_compute_loss_returns_flow_component_and_zero_kl_for_deterministic_encoder():
    model = scFlowMatchVAE(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="mse",
        encoder="deterministic",
    )

    losses = model.compute_loss(model.forward(_make_batch(n_genes=5)))

    assert set(losses) >= {"loss", "recon_loss", "flow_loss", "kl_loss", "mse_loss"}
    assert losses["kl_loss"] == torch.zeros_like(losses["recon_loss"])
    assert torch.isfinite(losses["flow_loss"]).item()


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_supported_flow_solvers_run_and_report_active_mode(solver):
    model = scFlowMatchVAE(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="mse",
        flow_solver=solver,
    )

    outputs = model.forward(_make_batch(n_genes=5))
    losses = model.compute_loss(outputs)

    assert outputs["active_flow_solver"] == solver
    assert torch.isfinite(losses["flow_loss"]).item()


def test_predict_uses_counterfactual_control_input_without_training_controls():
    model = scFlowMatchVAE(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="mse",
    )

    prediction = model.predict(_make_batch(n_genes=5, controls=False))

    assert prediction.shape == (2, 5)


def test_predict_perturbation_projects_raw_drug_embeddings(monkeypatch):
    model = scFlowMatchVAE(
        datamodule=_DummyDataModule(num_genes=5, pert_emb_dim=3),
        latent_dim=4,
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


def test_invalid_flow_modes_fail_fast():
    with pytest.raises(ValueError, match="flow_solver"):
        scFlowMatchVAE(datamodule=_DummyDataModule(num_genes=5), flow_solver="rk4")

    with pytest.raises(ValueError, match="flow_start"):
        scFlowMatchVAE(datamodule=_DummyDataModule(num_genes=5), flow_start="laplace")

    with pytest.raises(ValueError, match="flow_noise_scale"):
        scFlowMatchVAE(datamodule=_DummyDataModule(num_genes=5), flow_noise_scale=-0.1)


def test_training_and_validation_steps_log_flow_metrics(monkeypatch):
    model = scFlowMatchVAE(
        datamodule=_DummyDataModule(num_genes=5),
        reconstruction_loss="mse",
        encoder="VAE",
    )
    logged_metrics: list[str] = []

    def _capture_log(name, value, *args, **kwargs):
        logged_metrics.append(name)

    monkeypatch.setattr(model, "log", _capture_log)

    batch = _make_batch(n_genes=5)
    model.training_step(batch, batch_idx=0)
    model.validation_step(batch, batch_idx=0)

    assert "train_loss" in logged_metrics
    assert "train_recon_loss" in logged_metrics
    assert "train_flow_loss" in logged_metrics
    assert "train_kl_loss" in logged_metrics
    assert "val_loss" in logged_metrics
    assert "val_recon_loss" in logged_metrics
    assert "val_flow_loss" in logged_metrics
    assert "val_kl_loss" in logged_metrics
