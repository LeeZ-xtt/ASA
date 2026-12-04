"""CLI and reproducible benchmark runner for RiemannSpec."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from L2D.eval_protocol import ALL_9_TASKS, DEFAULT_DATA_ROOT
from L2D.riemann_spec.data import RiemannSpecTaskData, load_all_9_tasks
from L2D.riemann_spec.trainer import ALL_MODES, RiemannSpecConfig, run_riemann_spec_arm

BENCHMARK_PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "default": {},
    "gam_0.38": {
        "*": {"gamma_scale": 0.38},
    },
    "per_ds_v2": {
        "PU": {
            "h1_lc": 0.12,
            "gamma_scale": 0.38,
            "auto_sigma0_kappa": 0.25,
            "auto_sigma0_max": 0.35,
        },
        "HUST": {
            "h1_lc": 0.30,
            "k_add": 24,
            "auto_sigma0_kappa": 0.17,
        },
        "JNU": {
            "auto_sigma0_kappa": 0.35,
            "auto_sigma0_max": 0.40,
            "gamma_scale": 0.38,
        },
    },
}


def resolve_task_config(
    task_name: str,
    base_config: RiemannSpecConfig,
    preset: Optional[str] = None,
) -> RiemannSpecConfig:
    """Resolve task-level ``RiemannSpecConfig`` from ``base_config`` and optional ``preset``."""
    preset_name = "default" if preset is None else str(preset)
    if preset_name not in BENCHMARK_PRESETS:
        raise ValueError(
            f"Unknown preset {preset_name!r}. Expected one of {tuple(BENCHMARK_PRESETS.keys())}."
        )
    table = BENCHMARK_PRESETS[preset_name]
    if not table:
        return base_config
    prefix = task_name.split("-", 1)[0]
    overrides: Dict[str, Any] = {}
    if "*" in table:
        overrides.update(table["*"])
    if prefix in table:
        overrides.update(table[prefix])
    if not overrides:
        return base_config
    return replace(base_config, **overrides)


def aggregate_results(
    results: Dict[str, Dict[str, List[Dict[str, Any]]]],
    seeds: Sequence[int],
    modes: Sequence[str],
    tasks: Sequence[str],
) -> Dict[str, Any]:
    """Aggregate per-task, per-dataset (PU/HUST/JNU), and ALL-N summaries with ``ddof=0`` std."""
    n_seeds = len(seeds)
    per_task: Dict[str, Dict[str, Any]] = {}

    for t in tasks:
        entry: Dict[str, Any] = {}
        for m in modes:
            vals = [float(r["last_l10"]) for r in results[m][t]]
            bests = [float(r["best"]) for r in results[m][t]]
            entry[m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "best_mean": float(np.mean(bests)),
                "per_seed": vals,
            }
        if "riemann_spec" in modes and "pure_erm" in modes:
            entry["delta_vs_erm"] = float(entry["riemann_spec"]["mean"] - entry["pure_erm"]["mean"])
        if "riemann_spec" in modes and "static_16d" in modes:
            entry["delta_vs_static16d"] = float(
                entry["riemann_spec"]["mean"] - entry["static_16d"]["mean"]
            )
        per_task[t] = entry

    groups_def: List[Tuple[str, List[str]]] = []
    pu_t = [t for t in tasks if t.startswith("PU-")]
    hu_t = [t for t in tasks if t.startswith("HUST-")]
    jn_t = [t for t in tasks if t.startswith("JNU-")]
    if pu_t:
        groups_def.append(("PU-AVG", pu_t))
    if hu_t:
        groups_def.append(("HUST-AVG", hu_t))
    if jn_t:
        groups_def.append(("JNU-AVG", jn_t))
    groups_def.append((f"ALL-{len(tasks)}", list(tasks)))

    groups: Dict[str, Dict[str, Any]] = {}
    for lbl, grp in groups_def:
        g_entry: Dict[str, Any] = {}
        for m in modes:
            seed_means = [
                float(np.mean([results[m][t][i]["last_l10"] for t in grp])) for i in range(n_seeds)
            ]
            seed_bests = [
                float(np.mean([results[m][t][i]["best"] for t in grp])) for i in range(n_seeds)
            ]
            g_entry[m] = {
                "mean": float(np.mean(seed_means)),
                "std": float(np.std(seed_means, ddof=0)),
                "best_mean": float(np.mean(seed_bests)),
                "per_seed": seed_means,
            }
        if "riemann_spec" in modes and "pure_erm" in modes:
            g_entry["delta_vs_erm"] = float(
                g_entry["riemann_spec"]["mean"] - g_entry["pure_erm"]["mean"]
            )
        if "riemann_spec" in modes and "static_16d" in modes:
            g_entry["delta_vs_static16d"] = float(
                g_entry["riemann_spec"]["mean"] - g_entry["static_16d"]["mean"]
            )
        groups[lbl] = g_entry

    mode_diag: Dict[str, Dict[str, Any]] = {}
    all_key = f"ALL-{len(tasks)}"
    for m in modes:
        mode_diag[m] = {
            "per_seed_all": groups[all_key][m]["per_seed"],
            "ep_std": float(
                np.mean([results[m][t][i]["std"] for t in tasks for i in range(n_seeds)])
            ),
            "osc": float(
                np.mean([results[m][t][i]["osc"] for t in tasks for i in range(n_seeds)])
            ),
            "hard": float(
                np.mean([results[m][t][i]["hard"] for t in tasks for i in range(n_seeds)])
            ),
            "tr_m_inv_add": float(
                np.mean([results[m][t][i]["tr_m_inv_add"] for t in tasks for i in range(n_seeds)])
            ),
            "delta_add_rms": float(
                np.mean([results[m][t][i]["delta_add_rms"] for t in tasks for i in range(n_seeds)])
            ),
            "gamma_rms": float(
                np.mean([results[m][t][i]["gamma_rms"] for t in tasks for i in range(n_seeds)])
            ),
        }

    return {
        "per_task": per_task,
        "groups": groups,
        "mode_diagnostics": mode_diag,
    }


def save_benchmark_artifacts(out_dir: Path, payload: Dict[str, Any]) -> Dict[str, Path]:
    """Persist ``config.json``, ``results.json``, ``summary.csv``, and ``report.md``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config_path = out_dir / "config.json"
    results_path = out_dir / "results.json"
    csv_path = out_dir / "summary.csv"
    report_path = out_dir / "report.md"

    config_obj = {
        "seeds": payload["seeds"],
        "modes": payload["modes"],
        "tasks": payload["tasks"],
        "pu_segment_length": payload["pu_segment_length"],
        "preset": payload.get("preset", "default"),
        "per_dataset_overrides": payload.get("per_dataset_overrides", {}),
        "config": payload["config"],
    }
    config_path.write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = payload["summary"]
    modes: List[str] = payload["modes"]
    tasks: List[str] = payload["tasks"]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["row_type", "name"]
        for m in modes:
            header.extend([f"{m}_mean", f"{m}_std", f"{m}_best_mean"])
        if "riemann_spec" in modes and "pure_erm" in modes:
            header.append("delta_vs_erm")
        if "riemann_spec" in modes and "static_16d" in modes:
            header.append("delta_vs_static16d")
        writer.writerow(header)

        for rtype, block in [("group", summary["groups"]), ("task", summary["per_task"])]:
            for name, entry in block.items():
                row: List[Any] = [rtype, name]
                for m in modes:
                    row.extend([
                        round(entry[m]["mean"], 4),
                        round(entry[m]["std"], 4),
                        round(entry[m]["best_mean"], 4),
                    ])
                if "riemann_spec" in modes and "pure_erm" in modes:
                    row.append(round(entry["delta_vs_erm"], 4))
                if "riemann_spec" in modes and "static_16d" in modes:
                    row.append(round(entry["delta_vs_static16d"], 4))
                writer.writerow(row)

    lines: List[str] = [
        "# RiemannSpec Benchmark Report",
        "",
        f"- **Seeds**: `{payload['seeds']}`",
        f"- **Modes**: `{payload['modes']}`",
        f"- **Tasks ({len(tasks)})**: `{', '.join(tasks)}`",
        f"- **Preset**: `{payload.get('preset', 'default')}`",
        f"- **PU Segment Length**: `{payload['pu_segment_length']}`",
        f"- **Total Runtime**: `{payload['total_seconds']:.1f}s`",
        "",
        "## Per-Dataset & Overall Summary (Native Last l10, Mean ± Std, ddof=0)",
        "",
    ]
    cols = ["Group/Task"] + list(modes)
    if "riemann_spec" in modes and "pure_erm" in modes:
        cols.append("Δ(vs ERM)")
    if "riemann_spec" in modes and "static_16d" in modes:
        cols.append("Δ(vs Static16D)")
    if "riemann_spec" in modes:
        cols.append("RiemannSpec best")
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")

    def _fmt_row(label: str, entry: Dict[str, Any]) -> str:
        cells = [label]
        for m in modes:
            cells.append(f"{entry[m]['mean']:.2f} ± {entry[m]['std']:.2f}")
        if "riemann_spec" in modes and "pure_erm" in modes:
            cells.append(f"{entry['delta_vs_erm']:+.2f}")
        if "riemann_spec" in modes and "static_16d" in modes:
            cells.append(f"{entry['delta_vs_static16d']:+.2f}")
        if "riemann_spec" in modes:
            cells.append(f"{entry['riemann_spec']['best_mean']:.2f}")
        return "| " + " | ".join(cells) + " |"

    for gname, gentry in summary["groups"].items():
        lines.append(_fmt_row(f"**{gname}**", gentry))

    lines.extend(["", "## Per-Task Table (Native Last l10, Mean ± Std, ddof=0)", ""])
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for t in tasks:
        lines.append(_fmt_row(t, summary["per_task"][t]))

    lines.extend([
        "",
        "## Mode Diagnostics",
        "",
        "| Mode | Per-seed ALL | ep_std | osc | hard | tr(M^-1) | delta_add_rms | gamma_rms |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for m in modes:
        d = summary["mode_diagnostics"][m]
        ps = [round(x, 2) for x in d["per_seed_all"]]
        lines.append(
            f"| {m} | `{ps}` | {d['ep_std']:.2f} | {d['osc']:.2f} | {d['hard']:.1f} | "
            f"{d['tr_m_inv_add']:.2f} | {d['delta_add_rms']:.4f} | {d['gamma_rms']:.4f} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "config": config_path,
        "results": results_path,
        "summary_csv": csv_path,
        "report": report_path,
    }


def run_benchmark(
    seeds: Sequence[int] = (0, 1, 2),
    modes: Sequence[str] = ("riemann_spec",),
    tasks: Sequence[str] = ALL_9_TASKS,
    config: Optional[RiemannSpecConfig] = None,
    preset: Optional[str] = None,
    out_dir: Optional[Path | str] = None,
    data_root: Path = DEFAULT_DATA_ROOT,
    pu_segment_length: int = 8192,
    device: torch.device | str | None = None,
    tasks_data: Optional[Dict[str, RiemannSpecTaskData]] = None,
) -> Dict[str, Any]:
    """Run the RiemannSpec benchmark across ``seeds``, ``modes``, and ``tasks``."""
    cfg = config or RiemannSpecConfig()
    preset_name = "default" if preset is None else str(preset)
    if preset_name not in BENCHMARK_PRESETS:
        raise ValueError(
            f"Unknown preset {preset_name!r}. Expected one of {tuple(BENCHMARK_PRESETS.keys())}."
        )
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    t_load = time.perf_counter()
    if tasks_data is None:
        loaded = load_all_9_tasks(
            data_root=data_root,
            pu_segment_length=pu_segment_length,
            pu_split_seed=0,
            task_names=tasks,
        )
    else:
        loaded = tasks_data
    print(f"Loaded {len(tasks)} tasks in {time.perf_counter() - t_load:.1f}s (device={dev}, preset={preset_name})", flush=True)

    results: Dict[str, Dict[str, List[Dict[str, Any]]]] = {m: {t: [] for t in tasks} for m in modes}
    t_all = time.perf_counter()

    for seed in seeds:
        t_s = time.perf_counter()
        print(f"\n==================== SEED {seed} ====================", flush=True)
        for mode in modes:
            t_m = time.perf_counter()
            seed_l10, seed_best, seed_std, seed_h = [], [], [], []
            for tname in tasks:
                task_cfg = resolve_task_config(tname, cfg, preset=preset_name)
                r = run_riemann_spec_arm(loaded[tname], mode=mode, seed=int(seed), config=task_cfg, device=dev)
                results[mode][tname].append(r)
                seed_l10.append(r["last_l10"])
                seed_best.append(r["best"])
                seed_std.append(r["std"])
                seed_h.append(r["hard"])
            avg_all = float(np.mean(seed_l10))
            print(
                f"  [s{seed} {mode:14s}] ({time.perf_counter() - t_m:5.1f}s) | "
                f"ALL={avg_all:5.2f} (best={np.mean(seed_best):5.2f}, "
                f"std={np.mean(seed_std):4.2f}, h={np.mean(seed_h):4.1f})",
                flush=True,
            )
            print(
                "    tasks: " + "  ".join(f"{t}={results[mode][t][-1]['last_l10']:4.2f}" for t in tasks),
                flush=True,
            )
        print(f"  -- Seed {seed} finished in {time.perf_counter() - t_s:.1f}s --", flush=True)

    total_seconds = time.perf_counter() - t_all
    summary = aggregate_results(results, seeds=seeds, modes=modes, tasks=tasks)
    payload: Dict[str, Any] = {
        "seeds": [int(s) for s in seeds],
        "modes": list(modes),
        "tasks": list(tasks),
        "pu_segment_length": int(pu_segment_length),
        "preset": preset_name,
        "per_dataset_overrides": BENCHMARK_PRESETS[preset_name],
        "total_seconds": float(total_seconds),
        "config": asdict(cfg),
        "summary": summary,
        "runs": results,
    }
    if out_dir is not None:
        paths = save_benchmark_artifacts(Path(out_dir), payload)
        print(f"\nSaved artifacts to {Path(out_dir)}: {[p.name for p in paths.values()]}", flush=True)
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RiemannSpec cross-condition bearing SDG benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--modes", type=str, nargs="+", default=["riemann_spec"], choices=list(ALL_MODES))
    parser.add_argument("--tasks", type=str, nargs="+", default=list(ALL_9_TASKS))
    parser.add_argument("--preset", type=str, default="default", choices=list(BENCHMARK_PRESETS.keys()))
    parser.add_argument("--sigma0-sq", type=float, default=None)
    parser.add_argument("--pu-segment-length", type=int, default=8192)
    parser.add_argument("--out-dir", type=str, default="outputs/riemann_spec/riemann_spec_3seed")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--stop-epoch", type=int, default=80)
    parser.add_argument("--warmup-epoch", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = _parse_args(argv)
    cfg = RiemannSpecConfig(
        stop_epoch=args.stop_epoch,
        warmup_epoch=args.warmup_epoch,
        sigma0_sq=args.sigma0_sq,
    )
    return run_benchmark(
        seeds=args.seeds,
        modes=args.modes,
        tasks=args.tasks,
        config=cfg,
        preset=args.preset,
        out_dir=args.out_dir,
        data_root=Path(args.data_root),
        pu_segment_length=args.pu_segment_length,
        device=args.device,
    )


if __name__ == "__main__":
    main()
