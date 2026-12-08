'''
In development
'''
import logging
from typing import Dict, Any, List, Literal

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist

from smolpert.data.types import Batch
from smolpert.modelcore.nn.decoders import LatentToGeneDecoder
from smolpert.modelcore.nn.mlp import MLP

from .base import PerturbationModel

log = logging.getLogger(__name__)


class FlashAttentionBlock(nn.Module):
    """Flash attention block for efficient attention computation."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super(FlashAttentionBlock, self).__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embed_dim)
        Q = self._split_heads(self.q_linear(x))
        K = self._split_heads(self.k_linear(x))
        V = self._split_heads(self.v_linear(x))
        
        # Use built-in scaled_dot_product_attention if available (PyTorch 2.0+)
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            Q, K, V, dropout_p=self.dropout.p if self.training else 0.0, is_causal=False
        )
        out = self.out_linear(self._merge_heads(attn_output))
        return out


class ConditionalDiffusionVAECore(nn.Module):
    """
    Conditional VAE core with latent diffusion sampling and attention.

    - Encoder: MLP on concatenated [x, cond] to produce (mu, logvar)
    - Latent diffusion: conditioned reverse sampling over the latent schedule
    - Attention: flash-attention over [z, cond_embed] tokens
    - Decoder: MLP on concatenated [z_attended, cond] to reconstruct x
    """

    def __init__(
        self,
        input_dim: int,
        cond_dim: int,
        latent_dim: int = 128,
        hidden_dims_enc: List[int] | None = None,
        hidden_dims_dec: List[int] | None = None,
        num_diffusion_steps: int = 4,
        diffusion_dropout: float = 0.1,
        attention_embed_dim: int = 128,
        num_heads: int = 4,
        reconstruction_loss: Literal["NB", "ZINB", "gaussian", "mse"] = "NB",
        library_size_mode: Literal["observed", "learned"] = "observed",
        encoder: Literal["deterministic", "VAE"] = "deterministic",
        diffusion_enabled: bool = True,
        diffusion_loss: Literal["epsilon", "v"] = "v",
        diffusion_model: Literal["mlp", "transformer"] = "mlp",
        perturbation_cond_dim: int | None = None,
        use_attention: bool = True,
        latent_combination: Literal["additive_sum", "film"] = "additive_sum",
    ):
        super().__init__()

        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        self.reconstruction_loss = reconstruction_loss
        self.library_size_mode = library_size_mode
        self.encoder = encoder
        self.num_diffusion_steps = num_diffusion_steps
        self.diffusion_enabled = diffusion_enabled
        self.diffusion_loss = diffusion_loss
        self.diffusion_model = diffusion_model
        self.perturbation_cond_dim = perturbation_cond_dim or latent_dim
        self.use_attention = use_attention
        self.latent_combination = latent_combination

        if diffusion_loss not in {"epsilon", "v"}:
            raise ValueError("diffusion_loss must be one of 'epsilon' or 'v'")
        if diffusion_model not in {"mlp", "transformer"}:
            raise ValueError("diffusion_model must be one of 'mlp' or 'transformer'")
        if self.perturbation_cond_dim <= 0:
            raise ValueError("perturbation_cond_dim must be positive")
        if num_diffusion_steps <= 0:
            raise ValueError("num_diffusion_steps must be positive")
        if latent_combination not in {"additive_sum", "film"}:
            raise ValueError(
                "latent_combination must be one of 'additive_sum' or 'film'"
            )

        if hidden_dims_enc is None:
            hidden_dims_enc = [1024, 512]
        if hidden_dims_dec is None:
            hidden_dims_dec = [512, 1024]

        enc_layers: List[nn.Module] = []
        prev_dim = input_dim + cond_dim
        for h in hidden_dims_enc:
            enc_layers.append(nn.Linear(prev_dim, h))
            enc_layers.append(nn.ReLU())
            prev_dim = h
        self.encoder_mlp = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

        self.covariate_cond_dim = cond_dim - self.perturbation_cond_dim
        if self.covariate_cond_dim < 0:
            raise ValueError(
                "cond_dim must be at least perturbation_cond_dim for scDiffVAEV2 conditioning"
            )
        self.diffusion_time_embedding = nn.Embedding(num_diffusion_steps, latent_dim)
        diffusion_input_dim = (
            latent_dim
            + latent_dim
            + self.perturbation_cond_dim
            + self.covariate_cond_dim
            + latent_dim
        )
        if diffusion_model == "mlp":
            self.diffusion_predictor = nn.Sequential(
                nn.Linear(diffusion_input_dim, latent_dim * 2),
                nn.SiLU(),
                nn.Dropout(diffusion_dropout),
                nn.Linear(latent_dim * 2, latent_dim),
            )
            self.diffusion_input_projection = None
            self.diffusion_transformer = None
            self.diffusion_output_projection = None
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=num_heads,
                dim_feedforward=latent_dim * 4,
                dropout=diffusion_dropout,
                activation="gelu",
                batch_first=True,
            )
            self.diffusion_predictor = nn.TransformerEncoder(
                encoder_layer,
                num_layers=1,
            )
            self.diffusion_input_projection = nn.Linear(
                self.perturbation_cond_dim,
                latent_dim,
            )
            self.diffusion_transformer = self.diffusion_predictor
            self.diffusion_output_projection = nn.Linear(latent_dim, latent_dim)
        cosine_steps = torch.arange(num_diffusion_steps + 1, dtype=torch.float32)
        cosine_alpha_bars = torch.cos(
            ((cosine_steps / num_diffusion_steps + 0.008) / 1.008) * torch.pi / 2
        ).square()
        cosine_alpha_bars = cosine_alpha_bars / cosine_alpha_bars[0]
        betas = (1.0 - cosine_alpha_bars[1:] / cosine_alpha_bars[:-1]).clamp(
            max=0.999
        )
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("diffusion_alpha_bars", alpha_bars, persistent=False)

        self.covariate_to_latent = (
            nn.Linear(self.covariate_cond_dim, latent_dim)
            if self.covariate_cond_dim > 0
            else None
        )

        # Project perturbation into attention embedding, then into latent_dim for attention tokens
        self.cond_to_attn = nn.Linear(self.perturbation_cond_dim, attention_embed_dim)
        self.latent_to_attn = nn.Linear(latent_dim, attention_embed_dim)
        self.attn_to_latent = nn.Linear(attention_embed_dim, latent_dim)
        self.attn_block = FlashAttentionBlock(embed_dim=attention_embed_dim, num_heads=num_heads)
        self.film_gamma = (
            nn.Linear(self.perturbation_cond_dim, latent_dim)
            if latent_combination == "film"
            else None
        )
        self.film_beta = (
            nn.Linear(self.perturbation_cond_dim, latent_dim)
            if latent_combination == "film"
            else None
        )

        # Decoder MLP on generated latent and non-perturbation covariates.
        dec_layers: List[nn.Module] = []
        prev_dim = latent_dim + self.covariate_cond_dim
        for h in hidden_dims_dec:
            dec_layers.append(nn.Linear(prev_dim, h))
            dec_layers.append(nn.ReLU())
            prev_dim = h
        dec_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder_mlp = nn.Sequential(*dec_layers)
        self.nb_log_theta = nn.Parameter(torch.zeros(input_dim))
        self.learned_library_log_size = nn.Parameter(torch.log(torch.tensor(1_000.0)))
        self.zinb_dropout_head = (
            nn.Linear(input_dim, input_dim)
            if reconstruction_loss == "ZINB"
            else None
        )

    def encode(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([x, cond], dim=-1)
        h = self.encoder_mlp(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _split_condition(self, cond: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        if cond.shape[-1] < self.perturbation_cond_dim:
            raise ValueError(
                "conditioning input width is smaller than projected perturbation width: "
                f"expected at least {self.perturbation_cond_dim}, got {cond.shape[-1]}"
            )
        z_pert = cond[:, -self.perturbation_cond_dim:]
        covariates = cond[:, :-self.perturbation_cond_dim]
        if covariates.shape[-1] == 0:
            return None, z_pert
        return covariates, z_pert

    def _predict_diffusion_noise(
        self,
        z_t: torch.Tensor,
        z_control: torch.Tensor,
        z_pert: torch.Tensor,
        covariates: torch.Tensor | None,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        t_embed = self.diffusion_time_embedding(timesteps)
        if self.diffusion_model == "mlp":
            predictor_inputs = [z_t, z_control, z_pert]
            if covariates is not None:
                predictor_inputs.append(covariates)
            predictor_inputs.append(t_embed)
            predictor_input = torch.cat(predictor_inputs, dim=-1)
            return self.diffusion_predictor(predictor_input)

        if self.diffusion_input_projection is None or self.diffusion_output_projection is None:
            raise RuntimeError("transformer diffusion modules are not initialized")
        condition_tokens = [z_t, z_control, self.diffusion_input_projection(z_pert)]
        if covariates is not None:
            if self.covariate_to_latent is None:
                raise RuntimeError("Covariate projection is not initialized")
            condition_tokens.append(self.covariate_to_latent(covariates))
        condition_tokens.append(t_embed)
        tokens = torch.stack(condition_tokens, dim=1)
        encoded = self.diffusion_predictor(tokens)
        return self.diffusion_output_projection(encoded[:, 0, :])

    def _sample_conditioned_diffusion(
        self,
        z_control: torch.Tensor,
        z_pert: torch.Tensor,
        covariates: torch.Tensor | None,
    ) -> torch.Tensor:
        z_t = torch.randn_like(z_control)
        for timestep in reversed(range(self.num_diffusion_steps)):
            timesteps = torch.full(
                (z_t.shape[0],), timestep, device=z_t.device, dtype=torch.long
            )
            prediction = self._predict_diffusion_noise(
                z_t,
                z_control,
                z_pert,
                covariates,
                timesteps,
            )
            alpha_bar = self.diffusion_alpha_bars[timestep].to(
                device=z_t.device, dtype=z_t.dtype
            )
            sqrt_alpha_bar = torch.sqrt(alpha_bar)
            sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
            if self.diffusion_loss == "epsilon":
                epsilon = prediction
                z_0 = (z_t - sqrt_one_minus_alpha_bar * epsilon) / sqrt_alpha_bar
            else:
                z_0 = sqrt_alpha_bar * z_t - sqrt_one_minus_alpha_bar * prediction
                epsilon = sqrt_alpha_bar * prediction + sqrt_one_minus_alpha_bar * z_t

            if timestep == 0:
                z_t = z_0
                continue

            previous_alpha_bar = self.diffusion_alpha_bars[timestep - 1].to(
                device=z_t.device, dtype=z_t.dtype
            )
            alpha = alpha_bar / previous_alpha_bar
            beta = 1.0 - alpha
            posterior_mean = (
                torch.sqrt(previous_alpha_bar) * beta / (1.0 - alpha_bar) * z_0
                + torch.sqrt(alpha) * (1.0 - previous_alpha_bar) / (1.0 - alpha_bar) * z_t
            )
            posterior_variance = beta * (1.0 - previous_alpha_bar) / (1.0 - alpha_bar)
            z_t = posterior_mean + torch.sqrt(posterior_variance) * torch.randn_like(z_t)
        return z_t

    def _sample_diffusion_training_pair(
        self,
        z_target: torch.Tensor,
        z_control: torch.Tensor,
        z_pert: torch.Tensor,
        covariates: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if z_target.ndim != 2 or z_target.shape[-1] != self.latent_dim:
            raise ValueError(
                "z_target must be a rank-2 latent matrix with width "
                f"{self.latent_dim}; got shape {tuple(z_target.shape)}"
            )
        if z_control.ndim != 2 or z_control.shape[-1] != self.latent_dim:
            raise ValueError(
                "z_control must be a rank-2 latent matrix with width "
                f"{self.latent_dim}; got shape {tuple(z_control.shape)}"
            )
        if z_pert.ndim != 2 or z_pert.shape[-1] != self.perturbation_cond_dim:
            raise ValueError(
                "z_pert must be a rank-2 projected perturbation matrix with width "
                f"{self.perturbation_cond_dim}; got shape {tuple(z_pert.shape)}"
            )
        timesteps = torch.randint(
            0,
            self.num_diffusion_steps,
            (z_target.shape[0],),
            device=z_target.device,
        )
        alpha_bar = self.diffusion_alpha_bars[timesteps].reshape(-1, 1).to(z_target.device)
        noise = torch.randn_like(z_target)
        sqrt_alpha_bar = torch.sqrt(alpha_bar)
        sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
        z_t = sqrt_alpha_bar * z_target + sqrt_one_minus_alpha_bar * noise
        if self.diffusion_loss == "epsilon":
            target = noise
        else:
            target = sqrt_alpha_bar * noise - sqrt_one_minus_alpha_bar * z_target
        prediction = self._predict_diffusion_noise(
            z_t,
            z_control,
            z_pert,
            covariates,
            timesteps,
        )
        return prediction, target

    def latent_attention(self, z: torch.Tensor, z_pert: torch.Tensor) -> torch.Tensor:
        # Build tokens: (batch, 2, embed_dim_attn)
        z_tok = self.latent_to_attn(z).unsqueeze(1)
        cond_tok = self.cond_to_attn(z_pert).unsqueeze(1)
        tokens = torch.cat([z_tok, cond_tok], dim=1)
        attn_out = self.attn_block(tokens)  # (batch, 2, embed_dim_attn)
        # Take first token as updated latent representation
        z_attn = attn_out[:, 0, :]
        z_attn = self.attn_to_latent(z_attn)
        return z_attn

    def combine_latent(
        self,
        z_basal: torch.Tensor,
        z_pert: torch.Tensor,
        covariates: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.use_attention:
            z_cond = self.latent_attention(z_basal, z_pert)
        elif self.latent_combination == "additive_sum":
            z_cond = z_basal + z_pert
        else:
            if self.film_gamma is None or self.film_beta is None:
                raise RuntimeError("FiLM latent combination layers are not initialized")
            gamma = self.film_gamma(z_pert)
            beta = self.film_beta(z_pert)
            z_cond = z_basal * (1 + gamma) + beta

        if covariates is not None:
            if self.covariate_to_latent is None:
                raise RuntimeError("Covariate projection is not initialized")
            z_cond = z_cond + self.covariate_to_latent(covariates)
        return z_cond

    def decode(self, z: torch.Tensor, covariates: torch.Tensor | None) -> torch.Tensor:
        if covariates is None:
            return self.decoder_mlp(z)
        return self.decoder_mlp(torch.cat([z, covariates], dim=-1))

    def forward(
        self,
        control_x: torch.Tensor,
        target_x: torch.Tensor,
        control_cond: torch.Tensor,
        target_cond: torch.Tensor,
        generate: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        control_mu, control_logvar = self.encode(control_x, control_cond)
        target_mu, target_logvar = self.encode(target_x, target_cond)
        covariates, z_pert = self._split_condition(target_cond)
        if self.encoder == "VAE" and self.training:
            z_control = self.reparameterize(control_mu, control_logvar)
            z_target = self.reparameterize(target_mu, target_logvar)
        else:
            z_control = control_mu
            z_target = target_mu
        if self.diffusion_enabled and generate:
            z = self._sample_conditioned_diffusion(
                z_control,
                z_pert,
                covariates,
            )
        elif self.diffusion_enabled:
            z = z_target
        else:
            z = self.combine_latent(z_control, z_pert, covariates)
        recon_x = self.decode(z, covariates)
        return (
            recon_x,
            target_mu,
            target_logvar,
            z,
            z_control,
            z_target,
            z_pert,
            covariates,
        )

    def nb_parameters(
        self,
        recon_x: torch.Tensor,
        library_size: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        recon_x = recon_x.float()
        rho = torch.softmax(recon_x, dim=-1)
        lib = library_size.float().reshape(-1, 1).clamp_min(1e-5)
        nb_mu = (lib * rho).clamp_min(1e-5)
        nb_theta = torch.exp(self.nb_log_theta.float()).reshape(1, -1).expand_as(nb_mu).clamp_min(1e-5)
        return nb_mu, nb_theta

    def fallback_library_size(self, batch_size: int, device: torch.device) -> torch.Tensor:
        library_size = torch.exp(self.learned_library_log_size).clamp_min(1e-5)
        return library_size.expand(batch_size).to(device=device)


class scDiffVAEV2(PerturbationModel):
    """
    Conditional diffusion VAE for single-cell perturbation prediction.

    This model extends a standard conditional VAE with:
    - conditioned latent reverse diffusion
    - flash attention between latent state and conditional embeddings
    """

    def __init__(
        self,
        latent_dim: int = 128,
        hidden_dims_enc: List[int] | None = None,
        hidden_dims_dec: List[int] | None = None,
        num_diffusion_steps: int = 100,
        diffusion_dropout: float = 0.1,
        attention_embed_dim: int = 128,
        num_heads: int = 4,
        reconstruction_loss: Literal["auto", "mse", "NB", "ZINB", "gaussian"] = "auto",
        encoder: Literal["deterministic", "VAE"] = "VAE",
        use_attention: bool = True,
        latent_combination: Literal["additive_sum", "film"] = "additive_sum",
        diffusion_enabled: bool = True,
        diffusion_loss: Literal["epsilon", "v"] = "v",
        diffusion_model: Literal["mlp", "transformer"] = "mlp",
        lambda_kl: float = 1.0,
        lambda_diff: float = 1.0,
        library_size_mode: Literal["observed", "learned"] = "observed",
        n_layers_pert_emb: int = 2,
        n_hidden_pert_emb: int = 128,
        lr: float = 1e-3,
        wd: float = 1e-8,
        output_space: Literal["genes", "embeddings"] = "genes",
        datamodule: L.LightningDataModule | None = None,
    ):
        super().__init__(datamodule=datamodule, 
            lr=lr, 
            wd=wd, 
            output_space=output_space)
        self.save_hyperparameters(ignore=["datamodule"])
        if datamodule is not None:
            log.info("Number of unique perturbations: %s", self.n_perts)
            log.info("Perturbation embedding dimension: %s", self.pert_emb_dim)
            log.info("Input dimension: %s", self.input_dim)
            log.info("Output dimension: %s", self.output_dim)

        self.cond_dim = self._resolve_cond_dim(datamodule, latent_dim)
        self.lr = lr
        self.reconstruction_loss = reconstruction_loss
        self.active_reconstruction_loss = self._resolve_reconstruction_loss(
            reconstruction_loss,
            output_space,
        )
        self.encoder = encoder
        self._validate_encoder(encoder)
        self.use_attention = use_attention
        self.latent_combination = latent_combination
        self._validate_latent_combination(latent_combination)
        self.diffusion_enabled = diffusion_enabled
        self.diffusion_loss = diffusion_loss
        self.diffusion_model = diffusion_model
        self._validate_diffusion_modes(diffusion_loss, diffusion_model)
        self.lambda_kl = lambda_kl
        self.lambda_diff = lambda_diff
        self.library_size_mode = self._validate_library_size_mode(library_size_mode)

        log.info(
            "scDiffVAEV2 active modes: active_reconstruction_loss=%s, "
            "encoder=%s, use_attention=%s, latent_combination=%s, "
            "diffusion_enabled=%s, diffusion_loss=%s, diffusion_model=%s, "
            "library_size_mode=%s",
            self.active_reconstruction_loss,
            self.encoder,
            self.use_attention,
            self.latent_combination,
            self.diffusion_enabled,
            self.diffusion_loss,
            self.diffusion_model,
            self.library_size_mode,
        )

        # Perturbation encoder network (MLP for projecting embeddings to latent)
        self.pert_network = MLP(
            input_dim=self.pert_emb_dim,
            hidden_dim=n_hidden_pert_emb,
            output_dim=latent_dim,
            n_layers=n_layers_pert_emb,
            dropout=diffusion_dropout,
        )

        self._vae_input_dim = self._resolve_vae_input_dim(datamodule)

        if datamodule is not None and self._vae_input_dim != self.output_dim:
            self.latent_to_gene_decoder = LatentToGeneDecoder(
                latent_dim=latent_dim,
                gene_dim=self.output_dim,
                hidden_dims=hidden_dims_dec if hidden_dims_dec is not None else [512, 1024],
                dropout=diffusion_dropout,
            )
        self._vae_kwargs = {
            'input_dim': self._vae_input_dim,
            'cond_dim': self.cond_dim,
            'latent_dim': latent_dim,
            'hidden_dims_enc': hidden_dims_enc,
            'hidden_dims_dec': hidden_dims_dec,
            'num_diffusion_steps': num_diffusion_steps,
            'diffusion_dropout': diffusion_dropout,
            'attention_embed_dim': attention_embed_dim,
            'num_heads': num_heads,
            'reconstruction_loss': self.active_reconstruction_loss,
            'library_size_mode': self.library_size_mode,
            'encoder': self.encoder,
            'diffusion_enabled': self.diffusion_enabled,
            'diffusion_loss': self.diffusion_loss,
            'diffusion_model': self.diffusion_model,
            'perturbation_cond_dim': latent_dim,
            'use_attention': self.use_attention,
            'latent_combination': self.latent_combination,
        }
        self.vae = (
            ConditionalDiffusionVAECore(**self._vae_kwargs)
            if datamodule is not None
            else None
        )

    @staticmethod
    def _resolve_reconstruction_loss(
        reconstruction_loss: Literal["auto", "mse", "NB", "ZINB", "gaussian"],
        output_space: Literal["genes", "embeddings"],
    ) -> Literal["mse", "NB", "ZINB", "gaussian"]:
        """Resolve and validate the active reconstruction objective."""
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
        if output_space == "genes" and reconstruction_loss in {"gaussian", "mse"}:
            log.warning(
                "Using reconstruction_loss=%s with output_space=genes; this is "
                "appropriate for log-normalized expression. Use NB/ZINB only "
                "when raw-count and library-size semantics are explicit.",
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
    def _validate_encoder(encoder: str) -> None:
        if encoder not in {"deterministic", "VAE"}:
            raise ValueError("encoder must be one of 'deterministic' or 'VAE'")

    @staticmethod
    def _validate_diffusion_modes(diffusion_loss: str, diffusion_model: str) -> None:
        if diffusion_loss not in {"epsilon", "v"}:
            raise ValueError("diffusion_loss must be one of 'epsilon' or 'v'")
        if diffusion_model not in {"mlp", "transformer"}:
            raise ValueError("diffusion_model must be one of 'mlp' or 'transformer'")

    @staticmethod
    def _validate_latent_combination(latent_combination: str) -> None:
        if latent_combination not in {"additive_sum", "film"}:
            raise ValueError(
                "latent_combination must be one of 'additive_sum' or 'film'"
            )

    def _observed_library_size(self, x: torch.Tensor) -> torch.Tensor | None:
        """Return observed gene-count library sizes when semantically available."""
        if self.output_space != "genes":
            return None
        return x.clamp_min(0).sum(dim=-1).clamp_min(1e-5)

    def _library_size_for_reconstruction(
        self,
        x: torch.Tensor,
        vae: ConditionalDiffusionVAECore,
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
        """Resolve the tensor width passed to the VAE before graph creation."""
        if datamodule is None:
            return None

        if self.output_space == "genes":
            return self.require_positive_int(
                datamodule.num_genes,
                "num_genes used for scDiffVAEV2 gene-space VAE input",
            )

        return self.require_positive_int(
            datamodule.embedding_width,
            "embedding_width used for scDiffVAEV2 embedding-space VAE input",
        )

    def _resolve_cond_dim(
        self,
        datamodule: L.LightningDataModule | None,
        latent_dim: int,
    ) -> int | None:
        """Derive condition width from datamodule metadata before graph setup."""
        if datamodule is None:
            return None

        pert_width = self.require_positive_int(
            latent_dim,
            "latent_dim used for projected perturbation conditioning",
        )
        train_context = self.training_record.get("train_context")
        n_total_covs = self.training_record.get("n_total_covs")
        if n_total_covs is not None:
            cov_width = self.require_positive_int(
                n_total_covs,
                "train_context.n_total_covs",
            )
        else:
            cov_width = self._resolve_covariate_width(train_context)
        return pert_width + cov_width

    @staticmethod
    def _resolve_covariate_width(train_context: Any) -> int:
        """Derive concatenated one-hot covariate width from train_context metadata."""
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
        """Convert common batch matrix carriers to tensors for validation."""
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
        """Validate a batch-major matrix without squeezing away one-cell batches."""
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
        return tensor

    def _select_vae_input(
        self,
        gene_expression: torch.Tensor,
        embeddings: torch.Tensor | None,
    ) -> torch.Tensor:
        """Select and validate the batch tensor used as VAE input."""
        expected_width = self.require_positive_int(
            self._vae_input_dim,
            "scDiffVAEV2 VAE input width",
        )
        if self.output_space == "genes":
            return self._ensure_batch_matrix(
                gene_expression,
                "gene_expression",
                expected_width=expected_width,
            )

        if embeddings is None:
            raise ValueError(
                "embeddings are required for scDiffVAEV2 embedding-space VAE input"
            )
        return self._ensure_batch_matrix(
            embeddings,
            "embeddings",
            expected_width=expected_width,
        )

    def unpack_batch(self, batch: Batch):
        '''
        Get Batches from the datamodule
        '''
        if batch.embeddings is not None:
            embeddings = self._ensure_batch_matrix(batch.embeddings, "embeddings")
        else:
            embeddings = None

        gene_expression = self._ensure_batch_matrix(
            batch.gene_expression,
            "gene_expression",
        )
        x = self._select_vae_input(gene_expression, embeddings)
        vae_input = x
        if self.output_space == "genes" and batch.controls is not None:
            vae_input = self._ensure_batch_matrix(
                batch.controls,
                "controls",
                expected_width=self._vae_input_dim,
            )
        perts = self._ensure_batch_matrix(
            batch.perturbations,
            "perturbations",
        )
        covars_dict = batch.covariates

        expected_pert_dim = self.require_positive_int(
            self.pert_emb_dim,
            "perturbation embedding dimension",
        )
        actual_pert_dim = perts.shape[-1]
        if actual_pert_dim != expected_pert_dim:
            raise ValueError(
                "perturbation input width does not match initialized contract: "
                f"expected {expected_pert_dim}, got {actual_pert_dim}"
            )

        # Project perturbation embeddings to latent dimension using pert_network MLP
        perts = self.pert_network(perts)

        # Concatenate covariates to form cell type embedding
        if covars_dict is not None and len(covars_dict) > 0:
            covar_tensors = []
            for key, value in covars_dict.items():
                covar_val = self._ensure_batch_matrix(value, f"covariate {key}")
                covar_tensors.append(covar_val)
            if len(covar_tensors) > 0:
                cell_type_emb = torch.cat(covar_tensors, dim=-1)
            else:
                cell_type_emb = None
        else:
            cell_type_emb = None

        return dict(
            embeddings=embeddings,
            x=x,
            vae_input=vae_input,
            perts=perts,
            covars_dict=covars_dict,
            cell_type_emb=cell_type_emb,
        )

    def forward(
        self,
        batch: Batch,
        generate: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        """
        vae = self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")
        unpacked = self.unpack_batch(batch)
        x = unpacked['x']
        vae_input = unpacked['vae_input']
        perts = unpacked['perts']  # Already projected to latent_dim by pert_network
        cell_type_emb = unpacked['cell_type_emb']

        if cell_type_emb is not None:
            target_cond = torch.cat([cell_type_emb, perts], dim=1)
            control_cond = torch.cat(
                [cell_type_emb, torch.zeros_like(perts)],
                dim=1,
            )
        else:
            target_cond = perts
            control_cond = torch.zeros_like(perts)

        if target_cond.shape[-1] != self.cond_dim:
            raise ValueError(
                "conditioning input width does not match initialized contract: "
                f"expected {self.cond_dim}, got {target_cond.shape[-1]}"
            )

        if vae_input.ndim != 2:
            raise ValueError(
                "scDiffVAEV2 VAE input must be a rank-2 batch matrix; "
                f"expected rank 2, got rank {vae_input.ndim}"
            )
        if vae_input.shape[-1] != self._vae_input_dim:
            raise ValueError(
                "scDiffVAEV2 VAE input width does not match initialized contract: "
                f"expected {self._vae_input_dim}, got {vae_input.shape[-1]}"
            )

        (
            recon_x,
            mu,
            logvar,
            z,
            z_control,
            z_target,
            z_pert,
            covariates,
        ) = vae(vae_input, x, control_cond, target_cond, generate=generate)

        if self.output_space == "genes" and self._vae_input_dim != self.output_dim:
            recon_x = self.latent_to_gene_decoder(z)

        outputs = {
            "recon_x": recon_x,
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "z_control": z_control,
            "z_target": z_target,
            "z_pert": z_pert,
            "covariates": covariates,
            "x": x,
            "active_reconstruction_loss": self.active_reconstruction_loss,
            "library_size": self._library_size_for_reconstruction(x, vae),
            "active_encoder": self.encoder,
            "active_diffusion_enabled": self.diffusion_enabled,
            "active_diffusion_loss": self.diffusion_loss,
            "active_diffusion_model": self.diffusion_model,
            "active_attention": self.use_attention,
            "active_latent_combination": self.latent_combination,
        }
        if self.active_reconstruction_loss in {"NB", "ZINB"}:
            nb_mu, nb_theta = vae.nb_parameters(recon_x, outputs["library_size"])
            outputs["nb_mu"] = nb_mu
            outputs["nb_theta"] = nb_theta
        if self.active_reconstruction_loss == "ZINB":
            zinb_dropout_head = self.require_initialized_module(
                vae.zinb_dropout_head,
                "scDiffVAEV2 ZINB dropout head",
            )
            outputs["zinb_dropout_logits"] = zinb_dropout_head(recon_x)
        return outputs

    def compute_loss(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        recon_x = outputs["recon_x"].float()
        x = outputs["x"].float()
        mu = outputs["mu"].float()
        logvar = outputs["logvar"].float()

        recon_loss = self._reconstruction_nll(outputs)
        if self.encoder == "deterministic":
            kl_loss = torch.zeros_like(recon_loss)
        else:
            kl_loss = -0.5 * torch.mean(
                torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            )

        vae = self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")
        sparsity_loss = torch.zeros_like(recon_loss)
        if self.diffusion_enabled:
            diffusion_prediction, diffusion_target = vae._sample_diffusion_training_pair(
                outputs["z_target"].float(),
                outputs["z_control"].float(),
                outputs["z_pert"].float(),
                (
                    outputs["covariates"].float()
                    if outputs["covariates"] is not None
                    else None
                ),
            )
            diffusion_loss = F.mse_loss(
                diffusion_prediction.float(),
                diffusion_target.float(),
                reduction="mean",
            )
        else:
            diffusion_loss = torch.zeros_like(recon_loss)

        total_loss = recon_loss + self.lambda_kl * kl_loss + self.lambda_diff * diffusion_loss

        losses = {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "active_reconstruction_loss": recon_loss,
            "kl_loss": kl_loss,
            "diffusion_loss": diffusion_loss,
            "sparsity_loss": sparsity_loss,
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
        self.log("train_diffusion_loss", losses["diffusion_loss"], batch_size=batch_size)
        self.log("train_sparsity_loss", losses["sparsity_loss"], batch_size=batch_size)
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
        self.log("val_diffusion_loss", losses["diffusion_loss"], batch_size=batch_size)
        self.log("val_sparsity_loss", losses["sparsity_loss"], batch_size=batch_size)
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
        """Validate that graph construction happened before runtime setup."""
        self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")

    def configure_optimizers(self):
        self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.wd)
        return optimizer

    def predict(self, batch: Batch) -> torch.Tensor:
        outputs = self.forward(batch, generate=True)
        return outputs["recon_x"]

    def _build_condition_from_raw_inputs(
        self,
        cell_type_emb: torch.Tensor,
        drug_emb: torch.Tensor,
    ) -> torch.Tensor:
        vae = self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")
        expected_cov_width = self.cond_dim - vae.perturbation_cond_dim
        cell_type_emb = self._ensure_batch_matrix(
            cell_type_emb,
            "cell_type_emb",
            expected_width=expected_cov_width,
        )
        drug_emb = self._ensure_batch_matrix(
            drug_emb,
            "perturbation raw embedding",
            expected_width=self.pert_emb_dim,
        )
        projected_drug = self.pert_network(drug_emb)
        if expected_cov_width > 0:
            cond = torch.cat([cell_type_emb, projected_drug], dim=1)
        else:
            cond = projected_drug
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(
                "conditioning input width does not match initialized contract: "
                f"expected {self.cond_dim}, got {cond.shape[-1]}"
            )
        return cond

    def predict_perturbation(
        self,
        x: torch.Tensor,
        cell_type_emb: torch.Tensor,
        drug_emb: torch.Tensor,
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            vae = self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")
            x = self._ensure_batch_matrix(
                x,
                "x",
                expected_width=self._vae_input_dim,
            )
            target_cond = self._build_condition_from_raw_inputs(cell_type_emb, drug_emb)
            covariates, z_pert = vae._split_condition(target_cond)
            control_cond = (
                torch.zeros_like(z_pert)
                if covariates is None
                else torch.cat([covariates, torch.zeros_like(z_pert)], dim=1)
            )
            recon_x, _, _, z, _, _, _, _ = vae(
                x,
                x,
                control_cond,
                target_cond,
                generate=True,
            )
            if self.output_space == "genes" and self._vae_input_dim != self.output_dim:
                recon_x = self.latent_to_gene_decoder(z)
        return recon_x

    def encode_to_latent(
        self,
        x: torch.Tensor,
        cell_type_emb: torch.Tensor,
        drug_emb: torch.Tensor,
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            vae = self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")
            x = self._ensure_batch_matrix(
                x,
                "x",
                expected_width=self._vae_input_dim,
            )
            cond = self._build_condition_from_raw_inputs(cell_type_emb, drug_emb)
            mu, logvar = vae.encode(x, cond)
            if self.encoder == "VAE" and self.training:
                z = vae.reparameterize(mu, logvar)
            else:
                z = mu
        return z

    def decode_from_latent(
        self,
        z: torch.Tensor,
        cell_type_emb: torch.Tensor,
        drug_emb: torch.Tensor,
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            vae = self.require_initialized_module(self.vae, "scDiffVAEV2 VAE core")
            z = self._ensure_batch_matrix(
                z,
                "z",
                expected_width=vae.latent_dim,
            )
            target_cond = self._build_condition_from_raw_inputs(cell_type_emb, drug_emb)
            covariates, _ = vae._split_condition(target_cond)
            recon_x = vae.decode(z, covariates)
        return recon_x
