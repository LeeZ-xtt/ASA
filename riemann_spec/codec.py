"""Invertible log-amplitude spectral codec for physical amplitude spectra."""

from __future__ import annotations

import torch


class LogSpecCodec:
    """Invertible log-amplitude codec for non-negative physical amplitude spectra.

    Used strictly inside the spectral sampler so that ``CNN2`` always receives
    raw physical amplitude spectra with ``x[..., 0] == 0.0``.
    """

    def __init__(
        self,
        sx_raw: torch.Tensor,
        eps: float = 1e-5,
        clamp_min: float = -12.0,
        clamp_max: float = 2.5,
    ) -> None:
        self.eps = float(eps)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)
        with torch.no_grad():
            u_raw = torch.log(sx_raw.clamp_min(0.0) + self.eps)
            self.mu = float(u_raw[..., 1:].mean().item())
            self.std = max(float(u_raw[..., 1:].std().item()), 1e-4)

    def encode_nat(self, x: torch.Tensor) -> torch.Tensor:
        """Map non-negative physical spectra to natural log-amplitude space."""
        return torch.log(x.clamp_min(0.0) + self.eps)

    def normalize(self, u_nat: torch.Tensor) -> torch.Tensor:
        """Standardize natural log-amplitude coordinates using source statistics."""
        return (u_nat - self.mu) / self.std

    def decode_nat(self, u_nat: torch.Tensor) -> torch.Tensor:
        """Map natural log-amplitude coordinates back to physical spectra (non-negative, DC=0)."""
        x = (torch.exp(u_nat.clamp(self.clamp_min, self.clamp_max)) - self.eps).clamp_min(0.0).clone()
        x[..., 0] = 0.0
        return x
