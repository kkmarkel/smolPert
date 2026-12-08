"""One cell latent, one count decoder; no centroid targets or cell pairing."""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class FlowConfig:
    latent_dim: int = 64
    hidden_dim: int = 256
    attention_heads: int = 4
    beta_kl: float = 0.01
    num_flow_steps: int = 32
    target_sum: float = 10000.0

    def __post_init__(self):
        if self.target_sum != 10000.0:
            raise ValueError("V3 data contract fixes target_sum=10000")
        if min(self.latent_dim, self.hidden_dim, self.attention_heads, self.num_flow_steps) < 1:
            raise ValueError("Model dimensions and integration steps must be positive")
        if self.hidden_dim % self.attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        if self.beta_kl < 0 or self.target_sum <= 0:
            raise ValueError("Invalid KL weight or normalization scale")


def log_normalize(counts, target_sum=10000.0):
    """Normalize over the selected genes; this convention is stored in checkpoints."""
    return torch.log1p(target_sum * counts / counts.sum(-1, keepdim=True).clamp_min(1))


def nb_nll(counts, mean, dispersion):
    # Compute lgamma/log in float32 even when an external caller uses autocast.
    x, mu, theta = counts.float(), mean.float().clamp_min(1e-8), dispersion.float().clamp_min(1e-4)
    logp = (torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1)
            + theta * (theta.log() - (theta + mu).log())
            + x * (mu.log() - (theta + mu).log()))
    return -logp.mean()


class scFlowMatchVAE(nn.Module):
    """Noise-to-cell conditional flow in a frozen NB-VAE latent space.

    A control set is a sample of a reference population, never a list of
    counterfactual cell pairs. Cross-attention is permutation invariant in its
    control tokens. Technical context can enter through the measured controls;
    this does not by itself establish batch invariance or causal identification.
    """

    def __init__(self, n_genes, drug_dim, n_covariates, config=None):
        super().__init__()
        config = config or {}
        if not isinstance(config, FlowConfig):
            unknown_model = set(config) - set(asdict(FlowConfig()))
            if unknown_model:
                raise ValueError(f"Unknown model options: {unknown_model}")
        self.config = config if isinstance(config, FlowConfig) else FlowConfig(**config)
        self.dimensions = dict(n_genes=int(n_genes), drug_dim=int(drug_dim), n_covariates=int(n_covariates))
        c = self.config
        if min(self.dimensions.values()) < 1:
            raise ValueError("All input dimensions must be positive")
        def mlp(a, b):
            return nn.Sequential(nn.Linear(a, c.hidden_dim), nn.SiLU(), nn.Linear(c.hidden_dim, b))
        self.encoder = mlp(n_genes + n_covariates, 2 * c.latent_dim)
        self.decoder = mlp(c.latent_dim + n_covariates, n_genes)
        self.log_dispersion = nn.Parameter(torch.zeros(n_genes))
        self.query = mlp(c.latent_dim + drug_dim + n_covariates + 3, c.hidden_dim)
        self.control_tokens = mlp(c.latent_dim, c.hidden_dim)
        self.attention = nn.MultiheadAttention(c.hidden_dim, c.attention_heads, batch_first=True)
        self.velocity_head = mlp(2 * c.hidden_dim, c.latent_dim)

    def encode(self, expression, covariates):
        mu, logvar = self.encoder(torch.cat((expression, covariates), -1)).chunk(2, -1)
        return mu, logvar.clamp(-10, 6)

    def decode(self, latent, covariates, library_size):
        logits = self.decoder(torch.cat((latent, covariates), -1))
        return logits.softmax(-1) * library_size.reshape(-1, 1)

    def autoencoder_loss(self, counts, covariates, stochastic=True):
        x = log_normalize(counts, self.config.target_sum)
        mu, logvar = self.encode(x, covariates)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if stochastic else mu
        rates = self.decode(z, covariates, counts.sum(-1))
        nll = nb_nll(counts, rates, F.softplus(self.log_dispersion) + 1e-4)
        kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
        return nll + self.config.beta_kl * kl

    def freeze_autoencoder(self):
        for module in (self.encoder, self.decoder):
            module.requires_grad_(False)
        self.log_dispersion.requires_grad_(False)

    def context(self, controls, control_covariates):
        # controls [S,K,G]; each set has one biological context [S,C].
        s, k, g = controls.shape
        cov = control_covariates[:, None].expand(-1, k, -1).reshape(s * k, -1)
        with torch.no_grad():
            mu, _ = self.encode(controls.reshape(s * k, g), cov)
        return self.control_tokens(mu.reshape(s, k, -1))

    def velocity(self, z, time, drug, covariates, tokens):
        t = time.reshape(-1, 1)
        time_features = torch.cat((t, torch.sin(torch.pi * t), torch.cos(torch.pi * t)), -1)
        q = self.query(torch.cat((z, drug, covariates, time_features), -1))
        a, _ = self.attention(q[:, None], tokens, tokens, need_weights=False)
        return self.velocity_head(torch.cat((q, a[:, 0]), -1))

    def flow_loss(self, counts, drug, covariates, controls, set_covariates, set_index, generator=None):
        with torch.no_grad():
            mu, logvar = self.encode(log_normalize(counts, self.config.target_sum), covariates)
            # Match the aggregated posterior used by the decoder during AE training.
            target = mu + torch.randn(mu.shape, device=mu.device, generator=generator) * (0.5 * logvar).exp()
        noise = torch.randn(target.shape, device=target.device, generator=generator)
        t = torch.rand((len(target), 1), device=target.device, generator=generator)
        zt = (1 - t) * noise + t * target
        tokens = self.context(controls, set_covariates)[set_index]
        # Squared velocity error is flow matching, not regression to mean expression.
        return F.mse_loss(self.velocity(zt, t, drug, covariates, tokens), target - noise)

    @torch.no_grad()
    def sample(self, drug, covariates, controls, set_covariates, set_index,
               library_size, *, generator=None, sample_counts=True):
        tokens = self.context(controls, set_covariates)[set_index]
        z = torch.randn((len(drug), self.config.latent_dim), device=drug.device, generator=generator)
        h = 1.0 / self.config.num_flow_steps
        for step in range(self.config.num_flow_steps):
            t = z.new_full((len(z), 1), step * h)
            v = self.velocity(z, t, drug, covariates, tokens)
            vnext = self.velocity(z + h * v, t + h, drug, covariates, tokens)
            z = z + 0.5 * h * (v + vnext)
        rates = self.decode(z, covariates, library_size)
        if not sample_counts:
            return rates
        theta = F.softplus(self.log_dispersion) + 1e-4
        # torch.distributions.sample does not accept generator. Use a forked RNG
        # seeded from the caller's generator to make the count layer reproducible.
        devices = [drug.device.index] if drug.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            seed = int(torch.randint(2**31, (1,), device=drug.device, generator=generator).item())
            torch.manual_seed(seed)
            dist = torch.distributions.NegativeBinomial(theta, logits=(rates.clamp_min(1e-8) / theta).log())
            return dist.sample()

    def specification(self):
        return {**self.dimensions, "config": asdict(self.config)}
