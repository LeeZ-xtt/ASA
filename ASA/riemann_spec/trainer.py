"""Training loops for RiemannSpec, static_16d, and pure_erm."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from L2D.model import CNN2
from L2D.riemann_spec.codec import LogSpecCodec
from L2D.riemann_spec.data import RiemannSpecTaskData
from L2D.riemann_spec.geometry import RiemannSpecSampler
from L2D.utils import set_seed

ALL_MODES: Tuple[str, ...] = ("pure_erm", "static_16d", "riemann_spec")


@dataclass
class RiemannSpecConfig:
    """Hyperparameters for ``RiemannSpec`` and its matched baselines."""

    k_add: int = 16
    k_gamma: int = 4
    gamma_scale: float = 0.25
    h1_lc: float = 0.20
    use_16d_fisher: bool = True

    warmup_epoch: int = 0
    trades_temp: float = 2.0

    stop_epoch: int = 80
    last_k: int = 10
    batch_size: int = 64

    lr: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip_norm: float = 5.0
    codec_eps: float = 1e-5

    per_dataset_sigma0_sq: Dict[str, float] = field(
        default_factory=lambda: {"PU": 0.20, "HUST": 0.10, "JNU": 0.20}
    )
    sigma0_sq: Optional[float] = None
    auto_sigma0: bool = True
    auto_sigma0_kappa: float = 0.21
    auto_sigma0_min: float = 0.05
    auto_sigma0_max: float = 0.25


def compute_auto_sigma0_sq(
    u_src_nat: torch.Tensor,
    kappa: float = 0.21,
    min_sq: float = 0.05,
    max_sq: float = 0.25,
) -> float:
    """Closed-form source-only per-task ``sigma0_sq`` calibration ``clip(kappa / Var(u_src), min_sq, max_sq)``."""
    kappa_f = float(kappa)
    min_f = float(min_sq)
    max_f = float(max_sq)
    if not (kappa_f > 0.0):
        raise ValueError(f"kappa must be > 0, got {kappa}.")
    if not (min_f > 0.0):
        raise ValueError(f"min_sq must be > 0, got {min_sq}.")
    if not (min_f <= max_f):
        raise ValueError(f"min_sq must be <= max_sq, got min_sq={min_sq}, max_sq={max_sq}.")
    u_var = max(float(u_src_nat[:, 0, 1:].var().item()), 1e-4)
    return float(min(max_f, max(min_f, kappa_f / u_var)))


def resolve_sigma0_sq(task_name: str, cfg: RiemannSpecConfig) -> float:
    """Resolve ``sigma0_sq`` for ``task_name`` from explicit override or dataset table."""
    if cfg.sigma0_sq is not None:
        return float(cfg.sigma0_sq)
    prefix = task_name.split("-", 1)[0]
    if prefix in cfg.per_dataset_sigma0_sq:
        return float(cfg.per_dataset_sigma0_sq[prefix])
    for key, val in cfg.per_dataset_sigma0_sq.items():
        if task_name.startswith(key):
            return float(val)
    raise ValueError(
        f"Cannot resolve sigma0_sq for task {task_name!r} from {cfg.per_dataset_sigma0_sq!r}."
    )


def trades_kl_loss(
    logits_clean: torch.Tensor, logits_aug: torch.Tensor, temperature: float = 2.0
) -> torch.Tensor:
    """Temperature-scaled TRADES-KL consistency loss with detached clean teacher logits."""
    temp = float(temperature)
    lpc = F.log_softmax(logits_clean.detach() / temp, dim=1)
    kl = (lpc.exp() * (lpc - F.log_softmax(logits_aug / temp, dim=1))).sum(dim=1).mean()
    return (temp * temp) * kl


@torch.no_grad()
def evaluate_classifier(
    model: CNN2,
    targets: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    num_classes: int,
) -> Tuple[float, float]:
    """Return ``(mean_target_acc_pct, hardest_class_recall_pct)``."""
    model.eval()
    accs: List[float] = []
    hard = 100.0
    for tx, ty in targets.values():
        preds = model(tx).argmax(1)
        accs.append(100.0 * float((preds == ty).float().mean().item()))
        for c in range(num_classes):
            mask = ty == c
            if mask.any():
                hard = min(hard, 100.0 * float((preds[mask] == c).float().mean().item()))
    return float(np.mean(accs)), float(hard)


def run_riemann_spec_arm(
    task: RiemannSpecTaskData,
    mode: str = "riemann_spec",
    seed: int = 0,
    config: Optional[RiemannSpecConfig] = None,
    device: torch.device | str | None = None,
    return_model: bool = False,
) -> Dict[str, Any]:
    """Train native ``CNN2`` under ``pure_erm``, ``static_16d``, or ``riemann_spec``."""
    if mode not in ALL_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Expected one of {ALL_MODES}.")

    cfg = config or RiemannSpecConfig()
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    set_seed(seed)
    sx_d, sy_d = task.sx.to(dev), task.sy.to(dev)
    tgts_d = {k: (tx.to(dev), ty.to(dev)) for k, (tx, ty) in task.targets.items()}

    codec = LogSpecCodec(sx_d, eps=cfg.codec_eps)
    u_src_nat = codec.encode_nat(sx_d)

    if cfg.sigma0_sq is not None:
        sigma0_sq = float(cfg.sigma0_sq)
    elif cfg.auto_sigma0:
        sigma0_sq = compute_auto_sigma0_sq(
            u_src_nat,
            kappa=cfg.auto_sigma0_kappa,
            min_sq=cfg.auto_sigma0_min,
            max_sq=cfg.auto_sigma0_max,
        )
    else:
        sigma0_sq = resolve_sigma0_sq(task.name, cfg)
    if not (sigma0_sq > 0.0):
        raise ValueError(f"sigma0_sq must be > 0, got {sigma0_sq}.")

    model = CNN2(num_classes=task.num_classes, segment_length=task.segment_length).to(dev)
    opt_cls = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    sampler: Optional[RiemannSpecSampler] = None
    if mode in ("static_16d", "riemann_spec"):
        k_gamma = 0 if mode == "static_16d" else cfg.k_gamma
        sampler = RiemannSpecSampler(
            u_src_nat=u_src_nat,
            sy_d=sy_d,
            num_classes=task.num_classes,
            codec_std=codec.std,
            k_add=cfg.k_add,
            k_gamma=k_gamma,
            sigma0_sq=sigma0_sq,
            gamma_scale=cfg.gamma_scale,
            h1_lc=cfg.h1_lc,
            use_16d_fisher=cfg.use_16d_fisher,
        ).to(dev)
        sampler.eval()

    rng = torch.Generator(device=dev).manual_seed(int(seed) + 1000)
    bs = cfg.batch_size
    steps = (len(sx_d) + bs - 1) // bs
    perm = torch.randperm(len(sx_d), generator=rng, device=dev)
    pos = 0
    hist: List[Tuple[float, float]] = []

    for ep in range(cfg.stop_epoch):
        for _ in range(steps):
            if pos >= len(perm):
                perm = torch.randperm(len(sx_d), generator=rng, device=dev)
                pos = 0
            idx = perm[pos : pos + bs]
            pos += bs
            xb, yb = sx_d[idx], sy_d[idx]
            ub_nat = u_src_nat[idx]
            cur_b = len(xb)

            if (mode == "pure_erm") or (ep < cfg.warmup_epoch):
                model.train()
                loss = F.cross_entropy(model(xb), yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite ERM loss on {task.name} seed={seed} ep={ep}.")
                opt_cls.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                opt_cls.step()
                continue

            assert sampler is not None
            with torch.no_grad():
                u_aug = sampler.sample_aug(ub_nat, rng=rng, codec_std=codec.std)
                x_aug = codec.decode_nat(u_aug)

            if not (
                torch.isfinite(x_aug).all()
                and (x_aug >= 0.0).all()
                and float(x_aug[..., 0].abs().max().item()) == 0.0
            ):
                raise FloatingPointError(
                    f"Invalid augmented spectrum on {task.name} mode={mode} seed={seed} ep={ep}."
                )

            model.train()
            lc_all = model(torch.cat([xb, x_aug], dim=0))
            lc, la = lc_all[:cur_b], lc_all[cur_b:]
            loss_cls = F.cross_entropy(lc, yb) + trades_kl_loss(lc, la, temperature=cfg.trades_temp)
            if not torch.isfinite(loss_cls):
                raise FloatingPointError(
                    f"Non-finite classifier loss on {task.name} mode={mode} seed={seed} ep={ep}."
                )
            opt_cls.zero_grad(set_to_none=True)
            loss_cls.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            opt_cls.step()

        hist.append(evaluate_classifier(model, tgts_d, task.num_classes))

    tail = hist[-cfg.last_k :]
    accs = [h[0] for h in hist]
    osc = (
        float(np.mean(np.abs(np.diff(accs[cfg.warmup_epoch :]))))
        if len(accs) > cfg.warmup_epoch + 1
        else 0.0
    )

    result: Dict[str, Any] = {
        "last_l10": float(np.mean([h[0] for h in tail])),
        "best": float(max(accs)),
        "best_ep": int(np.argmax(accs)) + 1,
        "std": float(np.std([h[0] for h in tail], ddof=0)),
        "osc": float(osc),
        "hard": float(np.mean([h[1] for h in tail])),
        "sigma0_sq": float(sigma0_sq),
        "tr_m_inv_add": sampler.tr_m_inv_add if sampler is not None else 0.0,
        "delta_add_rms": sampler.delta_add_rms if sampler is not None else 0.0,
        "gamma_rms": sampler.gamma_rms if sampler is not None else 0.0,
        "epoch_acc_history": [float(h[0]) for h in hist],
        "epoch_hard_history": [float(h[1]) for h in hist],
    }
    if return_model:
        result["model"] = model
    return result


def train_riemann_spec(
    task: RiemannSpecTaskData,
    seed: int = 0,
    config: Optional[RiemannSpecConfig] = None,
    device: torch.device | str | None = None,
    return_model: bool = False,
) -> Dict[str, Any]:
    """Convenience wrapper for ``riemann_spec``."""
    return run_riemann_spec_arm(
        task, mode="riemann_spec", seed=seed, config=config, device=device, return_model=return_model
    )


def train_pure_erm(
    task: RiemannSpecTaskData,
    seed: int = 0,
    config: Optional[RiemannSpecConfig] = None,
    device: torch.device | str | None = None,
    return_model: bool = False,
) -> Dict[str, Any]:
    """Convenience wrapper for ``pure_erm``."""
    return run_riemann_spec_arm(
        task, mode="pure_erm", seed=seed, config=config, device=device, return_model=return_model
    )


def train_static_16d(
    task: RiemannSpecTaskData,
    seed: int = 0,
    config: Optional[RiemannSpecConfig] = None,
    device: torch.device | str | None = None,
    return_model: bool = False,
) -> Dict[str, Any]:
    """Convenience wrapper for ``static_16d``."""
    return run_riemann_spec_arm(
        task, mode="static_16d", seed=seed, config=config, device=device, return_model=return_model
    )
