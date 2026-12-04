"""RiemannSpec: Parameter-Free Fisher-Sobolev + Sobolev-H1 Spectral Augmentation for Bearing SDG."""

from __future__ import annotations

from typing import Any

from L2D.riemann_spec.codec import LogSpecCodec
from L2D.riemann_spec.data import RiemannSpecTaskData, build_pu_window_tasks, load_all_9_tasks
from L2D.riemann_spec.geometry import RiemannSpecSampler, precompute_fisher_sobolev_metric
from L2D.riemann_spec.trainer import (
    ALL_MODES,
    RiemannSpecConfig,
    compute_auto_sigma0_sq,
    evaluate_classifier,
    resolve_sigma0_sq,
    run_riemann_spec_arm,
    trades_kl_loss,
    train_pure_erm,
    train_riemann_spec,
    train_static_16d,
)

_BENCHMARK_EXPORTS = frozenset({
    "BENCHMARK_PRESETS",
    "aggregate_results",
    "resolve_task_config",
    "run_benchmark",
    "save_benchmark_artifacts",
})


def __getattr__(name: str) -> Any:
    if name in _BENCHMARK_EXPORTS:
        from L2D.riemann_spec import benchmark

        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_MODES",
    "BENCHMARK_PRESETS",
    "LogSpecCodec",
    "RiemannSpecConfig",
    "RiemannSpecSampler",
    "RiemannSpecTaskData",
    "aggregate_results",
    "build_pu_window_tasks",
    "compute_auto_sigma0_sq",
    "evaluate_classifier",
    "load_all_9_tasks",
    "precompute_fisher_sobolev_metric",
    "resolve_sigma0_sq",
    "resolve_task_config",
    "run_benchmark",
    "run_riemann_spec_arm",
    "save_benchmark_artifacts",
    "trades_kl_loss",
    "train_pure_erm",
    "train_riemann_spec",
    "train_static_16d",
]
