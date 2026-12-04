"""Source-only Fisher-Rao + Sobolev-H1 Riemannian metric and per-sample spectral sampler."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


def _build_cosine_basis(
    l_ac: int,
    k_modes: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build orthonormal L^2([0, 1]) cosine basis Phi of shape ``(k_modes, l_ac)``."""
    f = torch.linspace(0.0, 1.0, l_ac, device=device, dtype=dtype)
    return torch.stack(
        [
            torch.ones_like(f) if m == 0 else math.sqrt(2.0) * torch.cos(m * math.pi * f)
            for m in range(k_modes)
        ],
        dim=0,
    )


@torch.no_grad()
def precompute_fisher_sobolev_metric(
    u_src_nat: torch.Tensor,
    sy_d: torch.Tensor,
    num_classes: int,
    k_modes: int = 16,
    h1_lc: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute source-only convex Fisher-Rao + Sobolev-H1 Riemannian metric.

    Returns ``(m_sem, m_inv_sqrt, m_inv_diag)`` in ``float32``.
    """
    if k_modes < 1:
        raise ValueError(f"k_modes must be >= 1, got {k_modes}.")
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
    if h1_lc < 0.0:
        raise ValueError(f"h1_lc must be >= 0, got {h1_lc}.")

    u_ac = u_src_nat[:, 0, 1:].double()
    n_tot, l_ac = u_ac.shape
    dev = u_ac.device

    phi = _build_cosine_basis(l_ac, k_modes, dev, torch.float64)
    c = (u_ac @ phi.t()) / float(l_ac)

    mu_all = c.mean(dim=0, keepdim=True)
    sb = torch.zeros((k_modes, k_modes), device=dev, dtype=torch.float64)
    sw = torch.zeros((k_modes, k_modes), device=dev, dtype=torch.float64)
    for cls in range(num_classes):
        xc = c[sy_d == cls]
        mc = xc.mean(dim=0, keepdim=True)
        p_c = float(len(xc)) / float(n_tot)
        dm = mc - mu_all
        sb = sb + p_c * (dm.t() @ dm)
        xcc = xc - mc
        sw = sw + (xcc.t() @ xcc) / float(n_tot)

    evals_b, evecs_b = torch.linalg.eigh(sb)
    idx = torch.argsort(evals_b, descending=True)[: max(1, num_classes - 1)]
    e_cls = evecs_b[:, idx]
    num = (e_cls * (sb @ e_cls)).sum(dim=0)
    den = (e_cls * (sw @ e_cls)).sum(dim=0).clamp_min(1e-6)
    w_k = (num / den).clamp_min(0.0).sqrt()
    g_fisher = (e_cls * w_k[None, :]) @ e_cls.t()

    d_h1 = torch.diag(
        torch.tensor(
            [1.0 + (float(h1_lc) * m * math.pi) ** 2 for m in range(k_modes)],
            device=dev,
            dtype=torch.float64,
        )
    )
    m_sem = 0.5 * ((d_h1 + g_fisher) + (d_h1 + g_fisher).t())
    ev, u_mat = torch.linalg.eigh(m_sem)
    ev = ev.clamp_min(1e-8)
    m_inv_sqrt = (u_mat * ev.rsqrt()[None, :]) @ u_mat.t()
    m_inv_diag = ((u_mat * (1.0 / ev)[None, :]) @ u_mat.t()).diag().clamp_min(1e-12)
    return m_sem.float(), m_inv_sqrt.float(), m_inv_diag.float()


class RiemannSpecSampler(nn.Module):
    """Parameter-free Fisher-Sobolev additive + Sobolev-H1 contrast spectral sampler.

    Combines a ``k_add``-dimensional additive Fisher-Sobolev shift with an optional
    ``k_gamma``-dimensional Sobolev-H1 power-law contrast envelope
    ``gamma_env = 0.35 * tanh((xi_gam @ phi_gamma) / 0.35)`` using per-sample
    independent latent draws ``z_B ~ N(0, I)``.
    """

    def __init__(
        self,
        u_src_nat: torch.Tensor,
        sy_d: torch.Tensor,
        num_classes: int,
        codec_std: float = 1.0,
        k_add: int = 16,
        k_gamma: int = 4,
        sigma0_sq: float = 0.20,
        gamma_scale: float = 0.25,
        h1_lc: float = 0.20,
        use_16d_fisher: bool = True,
    ) -> None:
        super().__init__()
        if k_add < 1:
            raise ValueError(f"k_add must be >= 1, got {k_add}.")
        if k_gamma < 0:
            raise ValueError(f"k_gamma must be >= 0, got {k_gamma}.")
        if sigma0_sq <= 0.0:
            raise ValueError(f"sigma0_sq must be > 0, got {sigma0_sq}.")
        if h1_lc < 0.0:
            raise ValueError(f"h1_lc must be >= 0, got {h1_lc}.")
        if gamma_scale < 0.0:
            raise ValueError(f"gamma_scale must be >= 0, got {gamma_scale}.")

        self.k_add = int(k_add)
        self.k_gamma = int(k_gamma)
        self.dim = self.k_add + self.k_gamma
        self.sigma0 = math.sqrt(float(sigma0_sq))
        self.gamma_scale = float(gamma_scale)
        self.h1_lc = float(h1_lc)
        self.use_16d_fisher = bool(use_16d_fisher)
        self.codec_std = float(codec_std)

        dev = u_src_nat.device
        if self.use_16d_fisher:
            _, m_inv_sqrt_16, _ = precompute_fisher_sobolev_metric(
                u_src_nat, sy_d, num_classes, k_modes=self.k_add, h1_lc=self.h1_lc
            )
        else:
            d_h1_16 = torch.tensor(
                [1.0 + (self.h1_lc * m * math.pi) ** 2 for m in range(self.k_add)],
                device=dev,
                dtype=torch.float32,
            )
            m_inv_sqrt_16 = torch.diag(d_h1_16.rsqrt())

        self.tr_m_inv_add = float((m_inv_sqrt_16 @ m_inv_sqrt_16.t()).trace().item())

        if self.k_gamma > 0:
            d_gam = torch.tensor(
                [1.0 + (self.h1_lc * m * math.pi) ** 2 for m in range(self.k_gamma)],
                device=dev,
                dtype=torch.float32,
            )
            m_inv_sqrt_gam = self.gamma_scale * torch.diag(d_gam.rsqrt())
            m_inv_sqrt = torch.block_diag(m_inv_sqrt_16, m_inv_sqrt_gam)
        else:
            m_inv_sqrt = m_inv_sqrt_16

        self.register_buffer("m_inv_sqrt", m_inv_sqrt)
        self._phi_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

        with torch.no_grad():
            probe_g = torch.Generator(device=dev).manual_seed(4242)
            z_p = torch.randn((256, self.dim), generator=probe_g, device=dev)
            xi_p = self.sigma0 * (z_p @ self.m_inv_sqrt.t())
            l_ac = u_src_nat.shape[-1] - 1
            phi_16 = self._get_phi(l_ac, self.k_add, dev, u_src_nat.dtype)
            d_add = xi_p[:, : self.k_add] @ phi_16
            self.delta_add_rms = float(d_add.pow(2).mean().sqrt().item())
            if self.k_gamma > 0:
                phi_g = self._get_phi(l_ac, self.k_gamma, dev, u_src_nat.dtype)
                g_env = 0.35 * torch.tanh((xi_p[:, self.k_add :] @ phi_g) / 0.35)
                self.gamma_rms = float(g_env.pow(2).mean().sqrt().item())
            else:
                self.gamma_rms = 0.0

    def _get_phi(self, l_ac: int, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (l_ac, k, str(device), dtype)
        if key not in self._phi_cache:
            self._phi_cache[key] = _build_cosine_basis(l_ac, k, device, dtype)
        return self._phi_cache[key]

    @torch.no_grad()
    def sample_aug(
        self,
        u0_nat: torch.Tensor,
        rng: torch.Generator,
        codec_std: float | None = None,
    ) -> torch.Tensor:
        """Sample per-instance augmented log-spectra ``u_aug`` preserving DC."""
        cur_b, _, length = u0_nat.shape
        l_ac = length - 1
        c_std = self.codec_std if codec_std is None else float(codec_std)

        phi_16 = self._get_phi(l_ac, self.k_add, u0_nat.device, u0_nat.dtype)
        z_b = torch.randn((cur_b, self.dim), generator=rng, device=u0_nat.device)
        xi_b = self.sigma0 * (z_b @ self.m_inv_sqrt.t())
        delta_add = xi_b[:, : self.k_add] @ phi_16

        u_ac = u0_nat[:, :, 1:]
        if self.k_gamma > 0:
            phi_g = self._get_phi(l_ac, self.k_gamma, u0_nat.device, u0_nat.dtype)
            gamma_env = 0.35 * torch.tanh((xi_b[:, self.k_add :] @ phi_g) / 0.35)
            u_cent = (u_ac - u_ac.mean(dim=-1, keepdim=True)) / c_std
            u_new = u_ac + delta_add[:, None, :] + gamma_env[:, None, :] * u_cent
        else:
            u_new = u_ac + delta_add[:, None, :]

        return torch.cat([u0_nat[:, :, :1], u_new], dim=-1)
