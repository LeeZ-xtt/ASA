"""Unified 9-benchmark pure classification evaluation protocol (P1: physical spectra)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from L2D.dataset import BearingSpectrumDataset, validate_compatible, validate_single_source
from L2D.metrics import dg_selection_tuple, summarize_accuracy, summarize_hardest_class, summarize_target_gap
from L2D.model import CNN2
from L2D.utils import set_seed

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"

BENCHMARK_TASKS: Dict[str, str] = {
    "PU-C1": "PU/formal_manifests_r5/PU-C1-fast",
    "PU-C2": "PU/formal_manifests_r5/PU-C2-fast",
    "PU-C3": "PU/formal_manifests_r5/PU-C3-fast",
    "HUST-C70": "HUST/formal_manifests/HUST-C70",
    "HUST-C75": "HUST/formal_manifests/HUST-C75",
    "HUST-C80": "HUST/formal_manifests/HUST-C80",
    "JNU-600": "JNU/formal_manifests/JNU-600-fast",
    "JNU-800": "JNU/formal_manifests/JNU-800-fast",
    "JNU-1000": "JNU/formal_manifests/JNU-1000-fast",
}

PILOT_TASKS = ("PU-C1", "PU-C3", "JNU-600", "JNU-1000")
ALL_9_TASKS = tuple(BENCHMARK_TASKS.keys())


def spectrum_rms(x: torch.Tensor) -> torch.Tensor:
    """Compute physical RMS from one-sided amplitude spectrum [B, 1, L]."""
    return (x[..., 1:].pow(2).sum(dim=-1, keepdim=True) * 0.5).sqrt().clamp_min(1e-8)


@dataclass
class EvalBudget:
    stop_epoch: int = 80
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip_norm: float = 5.0
    seeds: Tuple[int, ...] = (0, 10, 20)
    last_k: int = 10


@dataclass
class TaskBundle:
    name: str
    num_classes: int
    label_names: List[str]
    condition_names: List[str]
    sx: torch.Tensor
    sy: torch.Tensor
    targets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    val: Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def _materialise_spectra(ds: BearingSpectrumDataset) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, cids = [], [], []
    for i in range(len(ds)):
        x, y, c = ds[i]
        xs.append(x)
        ys.append(int(y))
        cids.append(int(c))
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long), torch.tensor(cids, dtype=torch.long)


def load_task_bundle(task_name: str, data_root: Path = DEFAULT_DATA_ROOT) -> TaskBundle:
    if task_name not in BENCHMARK_TASKS:
        raise ValueError(f"Unknown task {task_name}. Available: {list(BENCHMARK_TASKS)}")
    task_dir = data_root / BENCHMARK_TASKS[task_name]
    src_ds = BearingSpectrumDataset(task_dir / "train.json", segment_length=2048)
    src_ds.spectrum_normalization = "physical"
    validate_single_source(src_ds)
    sx, sy, _ = _materialise_spectra(src_ds)

    val_data = None
    val_path = task_dir / "val.json"
    if val_path.is_file():
        vds = BearingSpectrumDataset(val_path, segment_length=2048)
        vds.spectrum_normalization = "physical"
        validate_compatible(src_ds, vds)
        val_data = _materialise_spectra(vds)

    targets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for tf in sorted(task_dir.glob("test_*.json")):
        tds = BearingSpectrumDataset(tf, segment_length=2048)
        tds.spectrum_normalization = "physical"
        validate_compatible(src_ds, tds)
        targets[tf.stem] = _materialise_spectra(tds)
    if not targets:
        raise FileNotFoundError(f"No test_*.json found in {task_dir}")

    return TaskBundle(
        name=task_name,
        num_classes=len(src_ds.label_names),
        label_names=list(src_ds.label_names),
        condition_names=list(src_ds.condition_names),
        sx=sx,
        sy=sy,
        targets=targets,
        val=val_data,
    )


def tile_parents(n_src: int, count: int, seed: int = 1235) -> torch.Tensor:
    rng = torch.Generator().manual_seed(seed)
    reps = math.ceil(count / n_src)
    perm = torch.cat([torch.randperm(n_src, generator=rng) for _ in range(reps)])
    return perm[:count]


@torch.no_grad()
def compute_fisher_and_domain_dist(
    model: CNN2,
    sx: torch.Tensor,
    sy: torch.Tensor,
    targets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_classes: int,
    device: torch.device | str,
) -> Tuple[float, float]:
    """Compute target-domain Fisher discriminant ratio S_B/S_W and cross-domain prototype shift."""
    model.eval()
    f_src = model.features(sx.to(device))
    f_src = F.normalize(f_src, dim=1)
    src_protos = torch.stack([
        f_src[sy.to(device) == c].mean(dim=0) for c in range(num_classes)
    ])

    all_tgt_f, all_tgt_y = [], []
    domain_shifts = []
    for tx, ty, _ in targets.values():
        ft = F.normalize(model.features(tx.to(device)), dim=1)
        ty_d = ty.to(device)
        all_tgt_f.append(ft)
        all_tgt_y.append(ty_d)
        tgt_protos = torch.stack([
            ft[ty_d == c].mean(dim=0) if (ty_d == c).any() else src_protos[c]
            for c in range(num_classes)
        ])
        domain_shifts.append(float((tgt_protos - src_protos).pow(2).sum(dim=1).sqrt().mean().item()))

    ft_cat = torch.cat(all_tgt_f, dim=0)
    yt_cat = torch.cat(all_tgt_y, dim=0)
    mu_all = ft_cat.mean(dim=0, keepdim=True)
    sb, sw = 0.0, 0.0
    for c in range(num_classes):
        m = yt_cat == c
        if not m.any():
            continue
        fc = ft_cat[m]
        mu_c = fc.mean(dim=0, keepdim=True)
        sb += float(m.sum().item()) * float((mu_c - mu_all).pow(2).sum().item())
        sw += float((fc - mu_c).pow(2).sum().item())
    fisher = sb / max(sw, 1e-8)
    return fisher, float(np.mean(domain_shifts))


def evaluate_pure_cnn2(
    bundle: TaskBundle,
    ox: torch.Tensor,
    oy: torch.Tensor,
    budget: EvalBudget,
    device: torch.device | str,
) -> Dict[str, Any]:
    """Evaluate generated spectra under unified pure ConcatDataset + CE CNN2 protocol."""
    nc = bundle.num_classes
    sx_d = bundle.sx.to(device)
    sy_d = bundle.sy.to(device)
    has_gen = len(ox) > 0
    if has_gen:
        mx = torch.cat([sx_d, ox.to(device)], dim=0)
        my = torch.cat([sy_d, oy.to(device)], dim=0)
    else:
        mx, my = sx_d, sy_d

    tgts_d = {
        k: (tx.to(device), ty.to(device), tc.tolist())
        for k, (tx, ty, tc) in bundle.targets.items()
    }
    val_d = (
        (bundle.val[0].to(device), bundle.val[1].to(device), bundle.val[2].tolist())
        if bundle.val is not None
        else None
    )
    steps_per_epoch = math.ceil(len(sx_d) / budget.batch_size)

    seed_records: List[Dict[str, Any]] = []
    for seed in budget.seeds:
        set_seed(seed)
        model = CNN2(num_classes=nc, segment_length=2048).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=budget.lr, weight_decay=budget.weight_decay)
        rng = torch.Generator(device=device).manual_seed(seed + 1000)

        perm = torch.randperm(len(mx), generator=rng, device=device)
        pos = 0

        best_tuple = None
        best_diag: Dict[str, Any] = {}
        epoch_history: List[Dict[str, Any]] = []

        for ep in range(budget.stop_epoch):
            model.train()
            for _ in range(steps_per_epoch):
                if pos >= len(perm):
                    perm = torch.randperm(len(mx), generator=rng, device=device)
                    pos = 0
                idx = perm[pos : pos + budget.batch_size]
                pos += budget.batch_size
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(mx[idx]), my[idx])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite classifier loss on {bundle.name} seed={seed}.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), budget.grad_clip_norm)
                opt.step()

            model.eval()
            val_macro_f1 = None
            with torch.no_grad():
                if val_d is not None:
                    vx, vy, vcid = val_d
                    vpreds = model(vx).argmax(dim=1).cpu().tolist()
                    vlabels = vy.cpu().tolist()
                    vsumm = summarize_accuracy(
                        [int(a == b) for a, b in zip(vlabels, vpreds)],
                        vlabels, vpreds, vcid, nc,
                        bundle.condition_names, bundle.label_names,
                    )
                    val_macro_f1 = float(vsumm["macro_f1"])

            tgt_accs: Dict[str, float] = {}
            tgt_f1s: Dict[str, float] = {}
            combined_recall: Dict[str, Dict[str, float]] = {}
            with torch.no_grad():
                for tname, (tx, ty, tcid) in tgts_d.items():
                    preds = model(tx).argmax(dim=1).cpu().tolist()
                    labels = ty.cpu().tolist()
                    correct = [int(a == b) for a, b in zip(labels, preds)]
                    summ = summarize_accuracy(
                        correct, labels, preds, tcid, nc,
                        bundle.condition_names, bundle.label_names,
                    )
                    key = tname.split("_", 1)[1] if "_" in tname else tname
                    tgt_accs[key] = float(summ["overall_acc"])
                    tgt_f1s[key] = float(summ["macro_f1"])
                    for cname, rec_map in summ["per_condition_class_recall"].items():
                        combined_recall[cname] = dict(rec_map)

            hardest = summarize_hardest_class(combined_recall)
            diag_ep = {
                "epoch": ep,
                "target_avg_acc": float(np.mean(list(tgt_accs.values()))),
                "worst_target_acc": float(min(tgt_accs.values())),
                "target_gap": summarize_target_gap(tgt_accs),
                "macro_f1": float(np.mean(list(tgt_f1s.values()))),
                "val_macro_f1": val_macro_f1 if val_macro_f1 is not None else float(np.mean(list(tgt_f1s.values()))),
                "hardest_recall": float(hardest["recall"]),
                "hardest_name": f"{hardest['condition_name']}:{hardest['label_name']}",
                "per_target_acc": tgt_accs,
            }
            epoch_history.append(diag_ep)
            sel = dg_selection_tuple({
                "target_avg_acc": diag_ep["target_avg_acc"],
                "worst_target_acc": diag_ep["worst_target_acc"],
                "target_gap": diag_ep["target_gap"],
                "val_macro_f1": diag_ep["val_macro_f1"],
            })
            if best_tuple is None or sel > best_tuple:
                best_tuple = sel
                best_diag = diag_ep

        tail = epoch_history[-budget.last_k :]
        fisher, proto_dist = compute_fisher_and_domain_dist(
            model, sx_d, bundle.sy, bundle.targets, nc, device
        )
        per_tgt_l10 = {
            k: float(np.mean([h["per_target_acc"][k] for h in tail]))
            for k in tail[0]["per_target_acc"]
        }
        seed_records.append({
            "seed": seed,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": budget.stop_epoch * steps_per_epoch,
            "best_avg": best_diag["target_avg_acc"],
            "best_worst": best_diag["worst_target_acc"],
            "best_macro_f1": best_diag["macro_f1"],
            "best_hardest": best_diag["hardest_recall"],
            "l10_avg": float(np.mean([h["target_avg_acc"] for h in tail])),
            "l10_worst": float(np.mean([h["worst_target_acc"] for h in tail])),
            "l10_macro_f1": float(np.mean([h["macro_f1"] for h in tail])),
            "l10_hardest": float(np.mean([h["hardest_recall"] for h in tail])),
            "l10_gap": float(np.mean([h["target_gap"] for h in tail])),
            "l10_per_target": per_tgt_l10,
            "hardest_name": tail[-1]["hardest_name"],
            "fisher_ratio": fisher,
            "proto_dist": proto_dist,
        })

    return _aggregate_seeds(bundle.name, seed_records, steps_per_epoch * budget.stop_epoch)


def _mean_std_ci(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    # Normal / t-approx 95% CI (t_{0.975, df=2}=4.303, df=4=2.776)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(arr), 1.96)
    ci95 = float(t_crit * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": ci95}


def _aggregate_seeds(task_name: str, recs: List[Dict[str, Any]], total_steps: int) -> Dict[str, Any]:
    metrics = [
        "l10_avg", "best_avg", "l10_worst", "l10_macro_f1",
        "l10_hardest", "l10_gap", "fisher_ratio", "proto_dist",
    ]
    agg = {m: _mean_std_ci([r[m] for r in recs]) for m in metrics}
    tgt_keys = list(recs[0]["l10_per_target"].keys())
    per_tgt = {
        k: _mean_std_ci([r["l10_per_target"][k] for r in recs])
        for k in tgt_keys
    }
    return {
        "task": task_name,
        "num_seeds": len(recs),
        "total_optimizer_steps": total_steps,
        "summary": agg,
        "per_target_l10": per_tgt,
        "hardest_example": recs[0]["hardest_name"],
        "seeds": recs,
    }
