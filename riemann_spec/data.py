"""Recording-disjoint PU@8192 window reconstructor and unified 9-task loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch

from L2D.dataset import amplitude_spectrum_np
from L2D.eval_protocol import ALL_9_TASKS, DEFAULT_DATA_ROOT, load_task_bundle

PU_CONDS = ("C1", "C2", "C3")
PU_CLASSES = ("healthy_k001", "inner_ki04", "inner_ki16", "outer_ka04", "outer_ka16")
DEFAULT_PU_CACHE_REL = Path("PU/formal_manifests_r5/cache")


@dataclass
class RiemannSpecTaskData:
    """Container for a single cross-condition bearing SDG task."""

    name: str
    sx: torch.Tensor
    sy: torch.Tensor
    targets: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    num_classes: int
    segment_length: int


def build_pu_window_tasks(
    data_root: Path = DEFAULT_DATA_ROOT,
    segment_length: int = 8192,
    samples_per_class: int = 200,
    split_seed: int = 0,
) -> Dict[str, RiemannSpecTaskData]:
    """Reconstruct recording-disjoint PU tasks at ``segment_length`` (default 8192) from raw cached slices."""
    seg_len = int(segment_length)
    total_pts = 124 * 2048
    if seg_len < 2048 or seg_len % 2 != 0 or total_pts % seg_len != 0:
        raise ValueError(
            f"segment_length must be even, >=2048, and divide {total_pts}; got {seg_len}."
        )

    cache_root = Path(data_root) / DEFAULT_PU_CACHE_REL
    if not cache_root.is_dir():
        raise FileNotFoundError(f"PU cache directory not found: {cache_root}")

    recordings: Dict[Tuple[str, int, int], np.ndarray] = {}
    for cond in PU_CONDS:
        for ci, cname in enumerate(PU_CLASSES):
            cdir = cache_root / cond / cname
            by_meas: Dict[int, list[Tuple[int, Path]]] = {}
            for f in sorted(cdir.glob("*.npy")):
                parts = f.stem.rsplit("_", 2)
                by_meas.setdefault(int(parts[1]), []).append((int(parts[2]), f))
            for mid in sorted(by_meas.keys()):
                files = [f for _, f in sorted(by_meas[mid])[:124]]
                recordings[(cond, ci, mid)] = np.concatenate(
                    [np.load(f) for f in files], axis=0
                ).astype(np.float32)

    rng_pu = np.random.default_rng(split_seed)
    n_win_pu = total_pts // seg_len
    pu_ds: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for cond in PU_CONDS:
        tr_s, tr_y, te_s, te_y = [], [], [], []
        for ci in range(len(PU_CLASSES)):
            pool_tr = np.concatenate(
                [recordings[(cond, ci, mid)].reshape(n_win_pu, seg_len) for mid in range(1, 17)],
                axis=0,
            )
            for w in pool_tr[rng_pu.choice(len(pool_tr), samples_per_class, replace=False)]:
                tr_s.append(amplitude_spectrum_np(w))
                tr_y.append(ci)

            pool_te = np.concatenate(
                [recordings[(cond, ci, mid)].reshape(n_win_pu, seg_len) for mid in range(1, 21)],
                axis=0,
            )
            for w in pool_te[rng_pu.choice(len(pool_te), samples_per_class, replace=False)]:
                te_s.append(amplitude_spectrum_np(w))
                te_y.append(ci)

        pu_ds[cond] = (
            torch.from_numpy(np.stack(tr_s)[:, None, :]),
            torch.tensor(tr_y, dtype=torch.long),
            torch.from_numpy(np.stack(te_s)[:, None, :]),
            torch.tensor(te_y, dtype=torch.long),
        )

    tasks: Dict[str, RiemannSpecTaskData] = {}
    for cond in PU_CONDS:
        sx, sy, _, _ = pu_ds[cond]
        tgts = {f"test_{tc}": (pu_ds[tc][2], pu_ds[tc][3]) for tc in PU_CONDS if tc != cond}
        tasks[f"PU-{cond}"] = RiemannSpecTaskData(
            name=f"PU-{cond}",
            sx=sx,
            sy=sy,
            targets=tgts,
            num_classes=len(PU_CLASSES),
            segment_length=seg_len,
        )
    return tasks


def load_all_9_tasks(
    data_root: Path = DEFAULT_DATA_ROOT,
    pu_segment_length: int = 8192,
    pu_split_seed: int = 0,
    task_names: Sequence[str] = ALL_9_TASKS,
) -> Dict[str, RiemannSpecTaskData]:
    """Load the unified 9-benchmark suite (PU@8192 + HUST/JNU@2048) with raw physical spectra."""
    root = Path(data_root)
    pu_tasks: Dict[str, RiemannSpecTaskData] | None = None
    if any(t.startswith("PU-") for t in task_names):
        pu_tasks = build_pu_window_tasks(
            data_root=root,
            segment_length=pu_segment_length,
            split_seed=pu_split_seed,
        )

    out: Dict[str, RiemannSpecTaskData] = {}
    for tname in task_names:
        if tname.startswith("PU-"):
            assert pu_tasks is not None
            if tname not in pu_tasks:
                raise ValueError(f"Unknown PU task {tname}")
            out[tname] = pu_tasks[tname]
        else:
            bundle = load_task_bundle(tname, data_root=root)
            out[tname] = RiemannSpecTaskData(
                name=tname,
                sx=bundle.sx,
                sy=bundle.sy,
                targets={k: (tx, ty) for k, (tx, ty, _) in bundle.targets.items()},
                num_classes=bundle.num_classes,
                segment_length=2048,
            )
    return out
