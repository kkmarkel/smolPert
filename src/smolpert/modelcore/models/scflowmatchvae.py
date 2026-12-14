import logging
from typing import Any, Dict, List, Literal

import lightning as L
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F

from smolpert.data.types import Batch
from smolpert.modelcore.nn.mlp import MLP

from .base import PerturbationModel

log = logging.getLogger(__name__)


class TimeEmbedding(nn.Module):
    """Embed scalar time values for the flow vector field."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        return self.network(t)


class ConditionalFlowMatchingVAECore(nn.Module):
    """
    Conditional latent transport model with a VAE-style encoder/decoder and a
    continuous flow-matching vector field over latent perturbation effects.
    """

    def __init__(
        self,
        input_dim: int,
        cond_dim: int,
        covariate_cond_dim: int,
        latent_dim: int = 128,
        hidden_dims_enc: List[int] | None = None,
        hidden_dims_dec: List[int] | None = None,
        flow_hidden_dims: List[int] | None = None,
        flow_time_embed_dim: int = 64,
        num_flow_steps: int = 8,
        flow_dropout: float = 0.1,
        flow_solver: Literal["euler", "heun"] = "heun",
        flow_start: Literal["gaussian", "zero"] = "gaussian",
        flow_noise_scale: float = 1.0,
        reconstruction_loss: Literal["NB", "ZINB", "gaussian", "mse"] = "gaussian",
        library_size_mode: Literal["observed", "learned"] = "observed",
        encoder: Literal["deterministic", "VAE"] = "deterministic",
        perturbation_cond_dim: int | None = None,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.covariate_cond_dim = covariate_cond_dim
        self.latent_dim = latent_dim
        self.reconstruction_loss = reconstruction_loss
        self.library_size_mode = library_size_mode
        self.encoder = encoder
        self.num_flow_steps = num_flow_steps
        self.flow_solver = flow_solver
        self.flow_start = flow_start
        self.flow_noise_scale = flow_noise_scale
        self.perturbation_cond_dim = perturbation_cond_dim or latent_dim

        if self.perturbation_cond_dim <= 0:
            raise ValueError("perturbation_cond_dim must be positive")
        if flow_time_embed_dim <= 0:
            raise ValueError("flow_time_embed_dim must be positive")
        if num_flow_steps <= 0:
            raise ValueError("num_flow_steps must be positive")
        if flow_noise_scale < 0:
            raise ValueError("flow_noise_scale must be non-negative")
        if flow_solver not in {"euler", "heun"}:
            raise ValueError("flow_solver must be one of 'euler' or 'heun'")
        if flow_start not in {"gaussian", "zero"}:
            raise ValueError("flow_start must be one of 'gaussian' or 'zero'")

        if hidden_dims_enc is None:
            hidden_dims_enc = [1024, 512]
        if hidden_dims_dec is None:
            hidden_dims_dec = [512, 1024]
        if flow_hidden_dims is None:
            flow_hidden_dims = [512, 512]
        if not flow_hidden_dims:
            raise ValueError("flow_hidden_dims must contain at least one hidden width")

        enc_layers: List[nn.Module] = []
        prev_dim = input_dim + covariate_cond_dim
        for hidden_dim in hidden_dims_enc:
            enc_layers.append(nn.Linear(prev_dim, hidden_dim))
            enc_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        self.encoder_mlp = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

        self.time_embedding = TimeEmbedding(flow_time_embed_dim)
        flow_layers: List[nn.Module] = []
        flow_input_dim = (
            latent_dim
            + flow_time_embed_dim
            + latent_dim
            + self.perturbation_cond_dim
            + covariate_cond_dim
        )
        prev_dim = flow_input_dim
        for hidden_dim in flow_hidden_dims:
            flow_layers.append(nn.Linear(prev_dim, hidden_dim))
            flow_layers.append(nn.LayerNorm(hidden_dim))
            flow_layers.append(nn.SiLU())
            flow_layers.append(nn.Dropout(flow_dropout))
            prev_dim = hidden_dim
        flow_layers.append(nn.Linear(prev_dim, latent_dim))
        self.vector_field = nn.Sequential(*flow_layers)

        dec_layers: List[nn.Module] = []
        prev_dim = latent_dim + cond_dim
        for hidden_dim in hidden_dims_dec:
            dec_layers.append(nn.Linear(prev_dim, hidden_dim))
            dec_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        dec_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder_mlp = nn.Sequential(*dec_layers)

        self.nb_log_theta = nn.Parameter(torch.zeros(input_dim))
        self.learned_library_log_size = nn.Parameter(torch.log(torch.tensor(1_000.0)))
        self.zinb_dropout_head = (
            nn.Linear(input_dim, input_dim)
            if reconstruction_loss == "ZINB"
            else None
        )

    def encode(
        self,
        x: torch.Tensor,
        covariates: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.covariate_cond_dim > 0:
            if covariates is None:
                raise ValueError(
                    "covariates are required because covariate_cond_dim is positive"
                )
            h = torch.cat([x, covariates], dim=-1)
        else:
            h = x
        h = self.encoder_mlp(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.decoder_mlp(torch.cat([z, cond], dim=-1))

    def _split_condition(self, cond: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        if cond.shape[-1] < self.perturbation_cond_dim:
            raise ValueError(
                "conditioning input width is smaller than projected perturbation width: "
                f"expected at least {self.perturbation_cond_dim}, got {cond.shape[-1]}"
            )
        z_pert = cond[:, -self.perturbation_cond_dim :]
        covariates = cond[:, : -self.perturbation_cond_dim]
        if covariates.shape[-1] == 0:
            return None, z_pert
        return covariates, z_pert

    def predict_vector_field(
        self,
        delta_t: torch.Tensor,
        t: torch.Tensor,
        z_ctrl: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        covariates, z_pert = self._split_condition(cond)
        pieces = [delta_t, self.time_embedding(t), z_ctrl, z_pert]
        if covariates is not None:
            pieces.append(covariates)
        return self.vector_field(torch.cat(pieces, dim=-1))

    def sample_base_effect(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.flow_start == "zero" or self.flow_noise_scale == 0.0:
            return torch.zeros(batch_size, self.latent_dim, device=device, dtype=dtype)
        return self.flow_noise_scale * torch.randn(
            batch_size,
            self.latent_dim,
            device=device,
            dtype=dtype,
        )

    def sample_flow_training_pair(
        self,
        delta: torch.Tensor,
        z_ctrl: torch.Tensor,
        cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.rand(delta.shape[0], 1, device=delta.device, dtype=delta.dtype)
        xi = self.sample_base_effect(delta.shape[0], delta.device, delta.dtype)
        delta_t = (1.0 - t) * xi + t * delta
        target = delta - xi
        prediction = self.predict_vector_field(delta_t, t, z_ctrl, cond)
        return prediction, target

    def integrate_effect(
        self,
        z_ctrl: torch.Tensor,
        cond: torch.Tensor,
        *,
        xi: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        steps = self.num_flow_steps if num_steps is None else num_steps
        if steps <= 0:
            raise ValueError("num_steps must be positive")

        if xi is None:
            delta = self.sample_base_effect(z_ctrl.shape[0], z_ctrl.device, z_ctrl.dtype)
        else:
            delta = xi

        step_size = 1.0 / steps
        for step in range(steps):
            t0 = torch.full(
                (z_ctrl.shape[0], 1),
                step / steps,
                device=z_ctrl.device,
                dtype=z_ctrl.dtype,
            )
            v0 = self.predict_vector_field(delta, t0, z_ctrl, cond)
            if self.flow_solver == "euler":
                delta = delta + step_size * v0
                continue

            provisional = delta + step_size * v0
            t1 = torch.full(
                (z_ctrl.shape[0], 1),
                (step + 1) / steps,
                device=z_ctrl.device,
                dtype=z_ctrl.dtype,
            )
            v1 = self.predict_vector_field(provisional, t1, z_ctrl, cond)
            delta = delta + 0.5 * step_size * (v0 + v1)
        return delta

    def nb_parameters(
        self,
        recon_x: torch.Tensor,
        library_size: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        recon_x = recon_x.float()
        rho = torch.softmax(recon_x, dim=-1)
        lib = library_size.float().reshape(-1, 1).clamp_min(1e-5)
        nb_mu = (lib * rho).clamp_min(1e-5)
        nb_theta = (
            torch.exp(self.nb_log_theta.float())
            .reshape(1, -1)
            .expand_as(nb_mu)
            .clamp_min(1e-5)
        )
        return nb_mu, nb_theta

    def fallback_library_size(self, batch_size: int, device: torch.device) -> torch.Tensor:
        library_size = torch.exp(self.learned_library_log_size).clamp_min(1e-5)
        return library_size.expand(batch_size).to(device=device)


class scFlowMatchVAE(PerturbationModel):
    """Conditional latent effect transport model trained with flow matching."""

    def __init__(
        self,
        latent_dim: int = 128,
        hidden_dims_enc: List[int] | None = None,
        hidden_dims_dec: List[int] | None = None,
        flow_hidden_dims: List[int] | None = None,
        flow_time_embed_dim: int = 64,
        num_flow_steps: int = 8,
        flow_dropout: float = 0.1,
        flow_solver: Literal["euler", "heun"] = "heun",
        flow_start: Literal["gaussian", "zero"] = "gaussian",
        flow_noise_scale: float = 1.0,
        reconstruction_loss: Literal["auto", "mse", "NB", "ZINB", "gaussian"] = "auto",
        encoder: Literal["deterministic", "VAE"] = "deterministic",
        lambda_kl: float = 1.0,
        lambda_flow: float = 1.0,
        library_size_mode: Literal["observed", "learned"] = "observed",
        n_layers_pert_emb: int = 2,
        n_hidden_pert_emb: int = 128,
        lr: float = 1e-3,
        wd: float = 1e-8,
        output_space: Literal["genes", "embeddings"] = "genes",
        datamodule: L.LightningDataModule | None = None,
        dose_film: bool = False,
        dose_film_hidden_dim: int = 32,
        dose_reference_nm: float = 1.0,
        output_activation: Literal["auto", "identity", "softplus"] = "auto",
    ):
        super().__init__(
            datamodule=datamodule,
            lr=lr,
            wd=wd,
            output_space=output_space,
        )
        self.save_hyperparameters(ignore=["datamodule"])
        if datamodule is not None:
            log.info("Number of unique perturbations: %s", self.n_perts)
            log.info("Perturbation embedding dimension: %s", self.pert_emb_dim)
            log.info("Input dimension: %s", self.input_dim)
            log.info("Output dimension: %s", self.output_dim)

        self.cond_dim = self._resolve_cond_dim(datamodule, latent_dim)
        self.covariate_cond_dim = self._resolve_covariate_cond_dim(datamodule)
        self.lr = lr
        self.reconstruction_loss = reconstruction_loss
        self.active_reconstruction_loss = self._resolve_reconstruction_loss(
            reconstruction_loss,
            output_space,
        )
        self.output_activation = self._resolve_output_activation(
            output_activation,
            output_space,
            self.active_reconstruction_loss,
        )
        self.hparams.output_activation = self.output_activation
        self.encoder = encoder
        self._validate_encoder(encoder)
        self.lambda_kl = lambda_kl
        self.lambda_flow = lambda_flow
        self.library_size_mode = self._validate_library_size_mode(library_size_mode)
        self.flow_solver = flow_solver
        self.flow_start = flow_start
        self.flow_noise_scale = flow_noise_scale
        self.num_flow_steps = num_flow_steps
        self._validate_flow_modes(flow_solver, flow_start, flow_noise_scale)

        log.info(
            "scFlowMatchVAE active modes: active_reconstruction_loss=%s, "
            "encoder=%s, flow_solver=%s, flow_start=%s, num_flow_steps=%s, "
            "library_size_mode=%s, output_activation=%s",
            self.active_reconstruction_loss,
            self.encoder,
            self.flow_solver,
            self.flow_start,
            self.num_flow_steps,
            self.library_size_mode,
            self.output_activation,
        )

        self.pert_network = MLP(
            input_dim=self.pert_emb_dim,
            hidden_dim=n_hidden_pert_emb,
            output_dim=latent_dim,
            n_layers=n_layers_pert_emb,
            dropout=flow_dropout,
        )

        if not isinstance(dose_film, bool):
            raise ValueError("dose_film must be a boolean")
        if dose_film:
            from smolpert.data.dose import dose_schema

            context = self.training_record.get("train_context") or {}
            if not context.get("dose_key"):
                raise ValueError(
                    "dose-FiLM requires an explicit data dose_key and dose_unit"
                )
            dose_schema(
                context["dose_key"],
                context.get("dose_unit"),
                context.get("covariate_keys", []),
            )
        from smolpert.modelcore.nn.dose import DoseFiLM

        self.dose_film = (
            DoseFiLM(latent_dim, dose_film_hidden_dim, dose_reference_nm)
            if dose_film
            else None
        )

        self._vae_input_dim = self._resolve_vae_input_dim(datamodule)
        self.vae = (
            ConditionalFlowMatchingVAECore(
                input_dim=self._vae_input_dim,
                cond_dim=self.cond_dim,
                covariate_cond_dim=self.covariate_cond_dim,
                latent_dim=latent_dim,
                hidden_dims_enc=hidden_dims_enc,
                hidden_dims_dec=hidden_dims_dec,
                flow_hidden_dims=flow_hidden_dims,
                flow_time_embed_dim=flow_time_embed_dim,
                num_flow_steps=num_flow_steps,
                flow_dropout=flow_dropout,
                flow_solver=flow_solver,
                flow_start=flow_start,
                flow_noise_scale=flow_noise_scale,
                reconstruction_loss=self.active_reconstruction_loss,
                library_size_mode=self.library_size_mode,
                encoder=self.encoder,
                perturbation_cond_dim=latent_dim,
            )
            if datamodule is not None
            else None
        )

    def _dose_contract(self) -> dict[str, Any]:
        """Describe the physical-input and parameterization contract of this graph."""
        context = self.training_record.get("train_context") or {}
        enabled = self.dose_film is not None
        return {
            "version": 1,
            "enabled": enabled,
            "reference_nm": float(self.hparams.dose_reference_nm) if enabled else None,
            "hidden_dim": self.hparams.dose_film_hidden_dim if enabled else None,
            "dose_key": context.get("dose_key"),
            "dose_unit": context.get("dose_unit"),
        }

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        super().on_save_checkpoint(checkpoint)
        checkpoint["dose_film_contract"] = self._dose_contract()

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        expected = self._dose_contract()
        stored = checkpoint.get("dose_film_contract")
        if stored is None:
            if self.dose_film is not None:
                raise ValueError(
                    "Enabled dose-FiLM checkpoint is missing its dose contract"
                )
        elif stored != expected:
            raise ValueError(
                "Checkpoint dose-FiLM contract does not match the runtime data/model"
            )
        hyperparameters = checkpoint.get("hyper_parameters", {})
        stored_activation = hyperparameters.get("output_activation")
        self.output_activation = (
            "identity"
            if stored_activation is None
            else self._resolve_output_activation(
                stored_activation,
                self.output_space,
                self.active_reconstruction_loss,
            )
        )
        self.hparams.output_activation = self.output_activation
        super().on_load_checkpoint(checkpoint)

    @staticmethod
    def _resolve_reconstruction_loss(
        reconstruction_loss: Literal["auto", "mse", "NB", "ZINB", "gaussian"],
        output_space: Literal["genes", "embeddings"],
    ) -> Literal["mse", "NB", "ZINB", "gaussian"]:
        valid_modes = {"auto", "mse", "NB", "ZINB", "gaussian"}
        if reconstruction_loss not in valid_modes:
            raise ValueError(
                "reconstruction_loss must be one of 'auto', 'mse', 'NB', "
                "'ZINB', or 'gaussian'"
            )
        if reconstruction_loss == "auto":
            return "gaussian"
        if output_space == "embeddings" and reconstruction_loss in {"NB", "ZINB"}:
            log.warning(
                "Using count reconstruction_loss=%s with output_space=embeddings; "
                "this non-default pairing is allowed but should be intentional.",
                reconstruction_loss,
            )
        return reconstruction_loss

    @staticmethod
    def _validate_library_size_mode(
        library_size_mode: Literal["observed", "learned"],
    ) -> Literal["observed", "learned"]:
        if library_size_mode not in {"observed", "learned"}:
            raise ValueError("library_size_mode must be one of 'observed' or 'learned'")
        return library_size_mode

    @staticmethod
    def _resolve_output_activation(
        output_activation: Literal["auto", "identity", "softplus"],
        output_space: str,
        reconstruction_loss: str,
    ) -> Literal["identity", "softplus"]:
        if output_activation not in {"auto", "identity", "softplus"}:
            raise ValueError(
                "output_activation must be one of 'auto', 'identity', or 'softplus'"
            )
        if output_activation == "auto":
            return (
                "softplus"
                if output_space == "genes" and reconstruction_loss in {"gaussian", "mse"}
                else "identity"
            )
        if output_activation == "softplus" and (
            output_space != "genes" or reconstruction_loss not in {"gaussian", "mse"}
        ):
            raise ValueError(
                "output_activation='softplus' requires output_space='genes' and "
                "reconstruction_loss='gaussian' or 'mse'"
            )
        return output_activation

    def _decode_output(
        self,
        vae: ConditionalFlowMatchingVAECore,
        z: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        expression = vae.decode(z, cond)
        return F.softplus(expression) if self.output_activation == "softplus" else expression

    @staticmethod
    def _validate_encoder(encoder: str) -> None:
        if encoder not in {"deterministic", "VAE"}:
            raise ValueError("encoder must be one of 'deterministic' or 'VAE'")

    @staticmethod
    def _validate_flow_modes(
        flow_solver: str,
        flow_start: str,
        flow_noise_scale: float,
    ) -> None:
        if flow_solver not in {"euler", "heun"}:
            raise ValueError("flow_solver must be one of 'euler' or 'heun'")
        if flow_start not in {"gaussian", "zero"}:
            raise ValueError("flow_start must be one of 'gaussian' or 'zero'")
        if flow_noise_scale < 0:
            raise ValueError("flow_noise_scale must be non-negative")

    def _observed_library_size(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.output_space != "genes":
            return None
        return x.clamp_min(0).sum(dim=-1).clamp_min(1e-5)

    def _library_size_for_reconstruction(
        self,
        x: torch.Tensor,
        vae: ConditionalFlowMatchingVAECore,
    ) -> torch.Tensor:
        if self.library_size_mode == "observed":
            observed = self._observed_library_size(x)
            if observed is not None:
                return observed
            log.warning(
                "Observed library size is unavailable for output_space=%s; using "
                "learned fallback library size.",
                self.output_space,
            )
        return vae.fallback_library_size(x.shape[0], x.device)

    def _reconstruction_nll(
        self,
        outputs: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        mode = outputs["active_reconstruction_loss"]
        recon_x = outputs["recon_x"].float()
        x = outputs["x"].float()
        if mode == "mse":
            return F.mse_loss(recon_x, x, reduction="mean")
        if mode == "gaussian":
            return (0.5 * torch.square(recon_x - x)).sum(dim=-1).mean()
        if mode in {"NB", "ZINB"}:
            nb_mu = outputs["nb_mu"].float().clamp_min(1e-5)
            nb_theta = outputs["nb_theta"].float().clamp_min(1e-5)
            nb_dist = dist.NegativeBinomial(
                total_count=nb_theta,
                logits=torch.log(nb_mu / nb_theta).clamp(min=-30, max=30),
                validate_args=False,
            )
            nb_log_prob = nb_dist.log_prob(x.clamp_min(0))
            if mode == "ZINB":
                dropout_logits = outputs["zinb_dropout_logits"].float()
                softplus_neg_logits = F.softplus(-dropout_logits)
                case_zero = (
                    F.softplus(-dropout_logits + nb_log_prob) - softplus_neg_logits
                )
                case_non_zero = -dropout_logits - softplus_neg_logits + nb_log_prob
                log_prob = torch.where(x <= 1e-8, case_zero, case_non_zero)
            else:
                log_prob = nb_log_prob
            return -log_prob.sum(dim=-1).mean()
        raise ValueError(f"Unsupported active reconstruction_loss: {mode}")

    def _resolve_vae_input_dim(
        self,
        datamodule: L.LightningDataModule | None,
    ) -> int | None:
        if datamodule is None:
            return None
        if self.output_space == "genes":
            return self.require_positive_int(
                datamodule.num_genes,
                "num_genes used for scFlowMatchVAE gene-space VAE input",
            )
        return self.require_positive_int(
            datamodule.embedding_width,
            "embedding_width used for scFlowMatchVAE embedding-space VAE input",
        )

    def _resolve_cond_dim(
        self,
        datamodule: L.LightningDataModule | None,
        latent_dim: int,
    ) -> int | None:
        if datamodule is None:
            return None
        pert_width = self.require_positive_int(
            latent_dim,
            "latent_dim used for projected perturbation conditioning",
        )
        return pert_width + self._resolve_covariate_cond_dim(datamodule)

    def _resolve_covariate_cond_dim(
        self,
        datamodule: L.LightningDataModule | None,
    ) -> int:
        if datamodule is None:
            return 0
        train_context = self.training_record.get("train_context")
        n_total_covs = self.training_record.get("n_total_covs")
        if n_total_covs is not None:
            return self.require_positive_int(
                n_total_covs,
                "train_context.n_total_covs",
            )
        return self._resolve_covariate_width(train_context)

    @staticmethod
    def _resolve_covariate_width(train_context: Any) -> int:
        if train_context is None:
            return 0
        if isinstance(train_context, dict):
            covariate_uniques = train_context.get("covariate_uniques")
        else:
            covariate_uniques = getattr(train_context, "covariate_uniques", None)
        if not covariate_uniques:
            return 0
        if not isinstance(covariate_uniques, dict):
            raise ValueError(
                "train_context.covariate_uniques must map covariate names to "
                "their unique values"
            )
        return sum(len(unique_values) for unique_values in covariate_uniques.values())

    @staticmethod
    def _to_tensor(value: Any, name: str) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value
        if hasattr(value, "toarray"):
            return torch.as_tensor(value.toarray())
        try:
            return torch.as_tensor(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be convertible to a tensor") from exc

    def _ensure_batch_matrix(
        self,
        value: Any,
        name: str,
        *,
        expected_width: int | None = None,
    ) -> torch.Tensor:
        tensor = self._to_tensor(value, name)
        if tensor.ndim != 2:
            raise ValueError(
                f"{name} must be a rank-2 batch matrix; expected rank 2, "
                f"got rank {tensor.ndim}"
            )
        if expected_width is not None and tensor.shape[-1] != expected_width:
            raise ValueError(
                f"{name} input width does not match initialized contract: "
                f"expected {expected_width}, got {tensor.shape[-1]}"
            )
        return tensor.float()

    def _select_vae_input(
        self,
        gene_expression: torch.Tensor,
        embeddings: torch.Tensor | None,
    ) -> torch.Tensor:
        expected_width = self.require_positive_int(
            self._vae_input_dim,
            "scFlowMatchVAE VAE input width",
        )
        if self.output_space == "genes":
            return self._ensure_batch_matrix(
                gene_expression,
                "gene_expression",
                expected_width=expected_width,
            )
        if embeddings is None:
            raise ValueError(
                "embeddings are required for scFlowMatchVAE embedding-space VAE input"
            )
        return self._ensure_batch_matrix(
            embeddings,
            "embeddings",
            expected_width=expected_width,
        )

    def _build_covariate_embedding(
        self,
        covars_dict: dict[str, Any] | None,
    ) -> torch.Tensor | None:
        if covars_dict is None or len(covars_dict) == 0:
            return None
        covar_tensors = []
        for key, value in covars_dict.items():
            covar_tensors.append(self._ensure_batch_matrix(value, f"covariate {key}"))
        if len(covar_tensors) == 0:
            return None
        return torch.cat(covar_tensors, dim=-1)

    def _project_perturbation(
        self, perturbations: Any, doses_nm: Any = None
    ) -> torch.Tensor:
        perts = self._ensure_batch_matrix(
            perturbations,
            "perturbations",
            expected_width=self.require_positive_int(
                self.pert_emb_dim,
                "perturbation embedding dimension",
            ),
        )
        projected = self.pert_network(perts)
        if self.dose_film is not None:
            projected = self.dose_film(projected, doses_nm)
        return projected

    def _build_full_condition(
        self,
        cell_type_emb: torch.Tensor | None,
        projected_perts: torch.Tensor,
    ) -> torch.Tensor:
        if cell_type_emb is not None:
            cond = torch.cat([cell_type_emb, projected_perts], dim=-1)
        else:
            cond = projected_perts
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(
                "conditioning input width does not match initialized contract: "
                f"expected {self.cond_dim}, got {cond.shape[-1]}"
            )
        return cond

    def _prepare_target_and_embeddings(
        self,
        batch: Batch,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        embeddings = (
            self._ensure_batch_matrix(batch.embeddings, "embeddings")
            if batch.embeddings is not None
            else None
        )
        gene_expression = self._ensure_batch_matrix(batch.gene_expression, "gene_expression")
        x = self._select_vae_input(gene_expression, embeddings)
        return x, embeddings

    def _prepare_training_inputs(self, batch: Batch) -> dict[str, torch.Tensor | None]:
        x_target, _ = self._prepare_target_and_embeddings(batch)
        if batch.controls is None:
            raise ValueError(
                "scFlowMatchVAE training requires batch.controls; set data.add_controls=true"
            )
        if self.output_space != "genes":
            raise ValueError(
                "scFlowMatchVAE training currently requires output_space='genes' "
                "because batch.controls are provided in gene space only"
            )
        x_control = self._ensure_batch_matrix(
            batch.controls,
            "controls",
            expected_width=self._vae_input_dim,
        )
        projected_perts = self._project_perturbation(
            batch.perturbations, batch.doses_nm
        )
        cell_type_emb = self._build_covariate_embedding(batch.covariates)
        cond = self._build_full_condition(cell_type_emb, projected_perts)
        return {
            "x_target": x_target,
            "x_control": x_control,
            "cond": cond,
            "cell_type_emb": cell_type_emb,
        }

    def _prepare_counterfactual_inputs(
        self,
        batch: Batch,
    ) -> dict[str, torch.Tensor | None]:
        x_control, _ = self._prepare_target_and_embeddings(batch)
        projected_perts = self._project_perturbation(
            batch.perturbations, batch.doses_nm
        )
        cell_type_emb = self._build_covariate_embedding(batch.covariates)
        cond = self._build_full_condition(cell_type_emb, projected_perts)
        return {
            "x_control": x_control,
            "cond": cond,
            "cell_type_emb": cell_type_emb,
        }

    def _encode_latent(
        self,
        vae: ConditionalFlowMatchingVAECore,
        x: torch.Tensor,
        cell_type_emb: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = vae.encode(x, cell_type_emb)
        if self.encoder == "VAE" and self.training:
            z = vae.reparameterize(mu, logvar)
        else:
            z = mu
        return z, mu, logvar

    def forward(self, batch: Batch) -> Dict[str, torch.Tensor]:
        vae = self.require_initialized_module(self.vae, "scFlowMatchVAE VAE core")
        inputs = self._prepare_training_inputs(batch)
        x_target = inputs["x_target"]
        x_control = inputs["x_control"]
        cond = inputs["cond"]
        cell_type_emb = inputs["cell_type_emb"]

        if not isinstance(x_target, torch.Tensor) or not isinstance(x_control, torch.Tensor):
            raise RuntimeError("training inputs were not prepared correctly")
        if not isinstance(cond, torch.Tensor):
            raise RuntimeError("conditioning inputs were not prepared correctly")

        z_ctrl, ctrl_mu, ctrl_logvar = self._encode_latent(vae, x_control, cell_type_emb)
        z_tgt, tgt_mu, tgt_logvar = self._encode_latent(vae, x_target, cell_type_emb)
        delta_target = z_tgt - z_ctrl
        delta_hat = vae.integrate_effect(z_ctrl, cond)
        z_pred = z_ctrl + delta_hat
        recon_x = self._decode_output(vae, z_pred, cond)

        outputs = {
            "recon_x": recon_x,
            "x": x_target,
            "x_control": x_control,
            "z_ctrl": z_ctrl,
            "z_tgt": z_tgt,
            "z_pred": z_pred,
            "delta_target": delta_target,
            "delta_hat": delta_hat,
            "ctrl_mu": ctrl_mu,
            "ctrl_logvar": ctrl_logvar,
            "tgt_mu": tgt_mu,
            "tgt_logvar": tgt_logvar,
            "mu": tgt_mu,
            "logvar": tgt_logvar,
            "condition": cond,
            "active_reconstruction_loss": self.active_reconstruction_loss,
            "library_size": self._library_size_for_reconstruction(x_target, vae),
            "active_encoder": self.encoder,
            "active_flow_solver": self.flow_solver,
            "active_flow_start": self.flow_start,
            "active_num_flow_steps": torch.tensor(self.num_flow_steps, device=x_target.device),
        }
        if self.active_reconstruction_loss in {"NB", "ZINB"}:
            nb_mu, nb_theta = vae.nb_parameters(recon_x, outputs["library_size"])
            outputs["nb_mu"] = nb_mu
            outputs["nb_theta"] = nb_theta
        if self.active_reconstruction_loss == "ZINB":
            zinb_dropout_head = self.require_initialized_module(
                vae.zinb_dropout_head,
                "scFlowMatchVAE ZINB dropout head",
            )
            outputs["zinb_dropout_logits"] = zinb_dropout_head(recon_x)
        return outputs

    def compute_loss(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        recon_loss = self._reconstruction_nll(outputs)
        if self.encoder == "deterministic":
            kl_loss = torch.zeros_like(recon_loss)
        else:
            ctrl_kl = -0.5 * torch.mean(
                torch.sum(
                    1
                    + outputs["ctrl_logvar"].float()
                    - outputs["ctrl_mu"].float().pow(2)
                    - outputs["ctrl_logvar"].float().exp(),
                    dim=1,
                )
            )
            tgt_kl = -0.5 * torch.mean(
                torch.sum(
                    1
                    + outputs["tgt_logvar"].float()
                    - outputs["tgt_mu"].float().pow(2)
                    - outputs["tgt_logvar"].float().exp(),
                    dim=1,
                )
            )
            kl_loss = 0.5 * (ctrl_kl + tgt_kl)

        vae = self.require_initialized_module(self.vae, "scFlowMatchVAE VAE core")
        flow_prediction, flow_target = vae.sample_flow_training_pair(
            outputs["delta_target"].float(),
            outputs["z_ctrl"].float(),
            outputs["condition"].float(),
        )
        flow_loss = F.mse_loss(
            flow_prediction.float(),
            flow_target.float(),
            reduction="mean",
        )

        total_loss = recon_loss + self.lambda_kl * kl_loss + self.lambda_flow * flow_loss
        losses = {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "active_reconstruction_loss": recon_loss,
            "kl_loss": kl_loss,
            "flow_loss": flow_loss,
        }
        active_reconstruction_loss = outputs["active_reconstruction_loss"]
        losses[f"{active_reconstruction_loss.lower()}_loss"] = recon_loss
        return losses

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        outputs = self.forward(batch)
        losses = self.compute_loss(outputs)
        batch_size = outputs["x"].shape[0]

        self.log("train_loss", losses["loss"], prog_bar=True, batch_size=batch_size)
        self.log("train_recon_loss", losses["recon_loss"], batch_size=batch_size)
        self.log("train_kl_loss", losses["kl_loss"], batch_size=batch_size)
        self.log("train_flow_loss", losses["flow_loss"], batch_size=batch_size)
        active_loss_key = f"{self.active_reconstruction_loss.lower()}_loss"
        active_metric = {
            "NB": "train_nb_loss",
            "ZINB": "train_zinb_loss",
            "gaussian": "train_gaussian_loss",
            "mse": "train_mse_loss",
        }[self.active_reconstruction_loss]
        if active_loss_key in losses:
            self.log(active_metric, losses[active_loss_key], batch_size=batch_size)
        return losses["loss"]

    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        outputs = self.forward(batch)
        losses = self.compute_loss(outputs)
        batch_size = outputs["x"].shape[0]

        self.log("val_loss", losses["loss"], prog_bar=True, batch_size=batch_size)
        self.log("val_recon_loss", losses["recon_loss"], batch_size=batch_size)
        self.log("val_kl_loss", losses["kl_loss"], batch_size=batch_size)
        self.log("val_flow_loss", losses["flow_loss"], batch_size=batch_size)
        active_loss_key = f"{self.active_reconstruction_loss.lower()}_loss"
        active_metric = {
            "NB": "val_nb_loss",
            "ZINB": "val_zinb_loss",
            "gaussian": "val_gaussian_loss",
            "mse": "val_mse_loss",
        }[self.active_reconstruction_loss]
        if active_loss_key in losses:
            self.log(active_metric, losses[active_loss_key], batch_size=batch_size)
        return losses["loss"]

    def setup(self, stage: str) -> None:
        self.require_initialized_module(self.vae, "scFlowMatchVAE VAE core")

    def configure_optimizers(self):
        self.require_initialized_module(self.vae, "scFlowMatchVAE VAE core")
        return torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.wd)

    def predict(self, batch: Batch) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            vae = self.require_initialized_module(self.vae, "scFlowMatchVAE VAE core")
            inputs = self._prepare_counterfactual_inputs(batch)
            x_control = inputs["x_control"]
            cond = inputs["cond"]
            cell_type_emb = inputs["cell_type_emb"]
            if not isinstance(x_control, torch.Tensor) or not isinstance(cond, torch.Tensor):
                raise RuntimeError("counterfactual inputs were not prepared correctly")
            z_ctrl, _, _ = self._encode_latent(vae, x_control, cell_type_emb)
            delta_hat = vae.integrate_effect(z_ctrl, cond)
            z_pred = z_ctrl + delta_hat
            return self._decode_output(vae, z_pred, cond)

    def _build_condition_from_raw_inputs(
        self,
        cell_type_emb: torch.Tensor | None,
        drug_emb: torch.Tensor,
        doses_nm: Any = None,
    ) -> torch.Tensor:
        expected_cov_width = self.covariate_cond_dim
        if expected_cov_width > 0:
            if cell_type_emb is None:
                raise ValueError(
                    "cell_type_emb is required because the model was initialized "
                    "with covariate conditioning"
                )
            cell_type_emb = self._ensure_batch_matrix(
                cell_type_emb,
                "cell_type_emb",
                expected_width=expected_cov_width,
            )
        elif cell_type_emb is not None:
            cell_type_emb = self._ensure_batch_matrix(cell_type_emb, "cell_type_emb")

        projected_drug = self._project_perturbation(drug_emb, doses_nm)
        return self._build_full_condition(cell_type_emb, projected_drug)

    def predict_perturbation(
        self,
        x: torch.Tensor,
        cell_type_emb: torch.Tensor | None,
        drug_emb: torch.Tensor,
        doses_nm: Any = None,
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            vae = self.require_initialized_module(self.vae, "scFlowMatchVAE VAE core")
            x = self._ensure_batch_matrix(
                x,
                "x",
                expected_width=self._vae_input_dim,
            )
            cond = self._build_condition_from_raw_inputs(
                cell_type_emb, drug_emb, doses_nm
            )
            covariates = cond[:, : self.covariate_cond_dim] if self.covariate_cond_dim > 0 else None
            z_ctrl, _, _ = self._encode_latent(vae, x, covariates)
            delta_hat = vae.integrate_effect(z_ctrl, cond)
            z_pred = z_ctrl + delta_hat
            return self._decode_output(vae, z_pred, cond)
