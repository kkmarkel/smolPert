"""Continuous, zero-anchored dose modulation of projected chemical features."""

import math

import torch
from torch import nn


class DoseFiLM(nn.Module):
    """Modulate each chemical feature with log-concentration in nM.

    The null condition is exactly zero for every molecule; this is not a
    guarantee that the downstream generative model predicts an identity map.
    """

    def __init__(self, width: int, hidden_dim: int = 32, reference_nm: float = 1.0):
        super().__init__()
        if (
            isinstance(hidden_dim, bool)
            or not isinstance(hidden_dim, int)
            or hidden_dim <= 0
        ):
            raise ValueError("dose_film_hidden_dim must be a positive integer")
        bounds = torch.finfo(torch.float32)
        if (
            isinstance(reference_nm, bool)
            or not math.isfinite(reference_nm)
            or not bounds.tiny <= reference_nm <= bounds.max
        ):
            raise ValueError(
                "dose_reference_nm must be finite, positive and in the normal float32 range"
            )
        self.reference_nm = float(reference_nm)
        self.modulation = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 2 * width)
        )

    def forward(self, chemical: torch.Tensor, doses_nm: torch.Tensor) -> torch.Tensor:
        """Return fixed-width conditions for one nonnegative dose per row."""
        if doses_nm is None:
            raise ValueError("dose-FiLM requires doses_nm for every observation")
        dose = torch.as_tensor(doses_nm, device=chemical.device, dtype=torch.float32)
        if dose.ndim == 1:
            dose = dose[:, None]
        if dose.shape != (chemical.shape[0], 1):
            raise ValueError(
                "doses_nm must contain exactly one concentration per observation"
            )
        if not torch.isfinite(dose).all() or (dose < 0).any():
            raise ValueError("doses_nm must be finite and nonnegative")
        # Double precision keeps the ratio safe at the ends of the accepted scale range.
        logdose = (
            torch.log1p(dose.double() / self.reference_nm) / math.log(10)
        ).float()
        scale, shift = self.modulation(logdose).chunk(2, dim=-1)
        # Multiplicative zero anchoring avoids cancellation in F(u) - F(0) near zero.
        return logdose * (scale * chemical + shift)
