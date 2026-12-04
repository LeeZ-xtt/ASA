"""Train CNN2 on source spectra, optionally augmented with SEED samples."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from L2D.dataset import (
    BearingSpectrumDataset,
    GeneratedSpectrumDataset,
    validate_compatible,
    validate_single_source,
)
from L2D.metrics import (
    build_diagnostics,
    dg_selection_tuple,
    format_diagnostics,
    summarize_accuracy,
)
from L2D.model import CNN2
from L2D.utils import set_seed


def cache_spectra(dataset):
    """Materialize deterministic spectra without changing labels or conditions."""
    rows = [dataset[i] for i in range(len(dataset))]
    cached = TensorDataset(*(torch.stack(values) for values in zip(*rows)))
    for name in ('label_names', 'condition_names'):
        if hasattr(dataset, name):
            setattr(cached, name, getattr(dataset, name))
    return cached


def main(args=None):
    """Set up data and model, then train and select the best checkpoint."""
    if args is None:
        args = parse_args()
    set_seed(args.seed)
    if args.stop_epoch < 1 or args.steps_per_epoch < 0 or args.batch_size < 1:
        raise ValueError("Invalid training budget or batch size.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    paths, target_paths = resolve_task_manifests(
        args.data_root, args.task_name, args.train_manifest, args.val_manifest,
        args.test_manifest, args.target_manifests,
    )

    # Load real source data and, for the augmented experiment, generated data.
    source_data = BearingSpectrumDataset(paths["train"], args.segment_length)
    spectrum_normalization = getattr(args, "spectrum_normalization", "physical")
    source_data.spectrum_normalization = spectrum_normalization
    source_conditions = validate_single_source(source_data)
    num_classes = len(source_data.label_names)
    if args.num_classes is not None and args.num_classes != num_classes:
        raise ValueError(
            f"num_classes={args.num_classes}, but source manifest defines {num_classes} classes."
        )
    if {int(sample["label"]) for sample in source_data.samples} != set(range(num_classes)):
        raise ValueError("Source training data must contain every configured class.")

    train_data = source_data
    generated_data = None
    if args.generated_data:
        generated_data = GeneratedSpectrumDataset(args.generated_data, source_data)
        generated_data.spectrum_normalization = spectrum_normalization
        train_data = ConcatDataset([source_data, generated_data])

    generator = torch.Generator().manual_seed(args.seed + 1000)
    train_loader = DataLoader(
        cache_spectra(train_data) if args.cache_spectra else train_data,
        batch_size=args.batch_size, shuffle=True, generator=generator,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda" if generated_data else torch.cuda.is_available()),
    )
    val_data = (
        BearingSpectrumDataset(paths["val"], args.segment_length)
        if paths["val"].is_file() else None
    )
    target_data = {
        name: BearingSpectrumDataset(path, args.segment_length)
        for name, path in target_paths.items()
    }
    for dataset in ([val_data] if val_data else []) + list(target_data.values()):
        validate_compatible(source_data, dataset)
        dataset.spectrum_normalization = spectrum_normalization
    val_loader = (
        DataLoader(cache_spectra(val_data) if args.cache_spectra else val_data,
                   batch_size=args.batch_size, shuffle=False,
                   num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
        if val_data else None
    )
    target_loaders = {
        name: DataLoader(cache_spectra(dataset) if args.cache_spectra else dataset,
                         batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
        for name, dataset in target_data.items()
    }

    model = CNN2(num_classes=num_classes, segment_length=args.segment_length).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # A positive explicit override always selects fixed-update mode.
    budget_mode = "fixed_updates" if args.steps_per_epoch > 0 else args.budget_mode
    if budget_mode == "dataset_epoch":
        steps_per_epoch = len(train_loader)
    else:
        steps_per_epoch = args.steps_per_epoch or math.ceil(len(source_data) / args.batch_size)
    checkpoint_dir = Path(args.save_dir) / "checkpoints" / args.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "method": "SEED+ERM" if generated_data else "ERM",
        "name": args.name,
        "task_name": str(source_data.meta.get("task_name", args.task_name)),
        "dataset_name": source_data.meta.get("dataset_name"),
        "requested_task_name": args.task_name,
        "source_condition_ids": sorted(source_conditions),
        "model": "CNN2",
        "feature_dim": model.feature_dim,
        "num_classes": num_classes,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip_norm": args.grad_clip_norm,
        "stop_epoch": args.stop_epoch,
        "seed": args.seed,
        "segment_length": args.segment_length,
        "fs": source_data.sampling_rate,
        "train_manifest": str(paths["train"]),
        "val_manifest": str(paths["val"]) if val_data else None,
        "test_manifest": str(next(iter(target_paths.values()))) if len(target_paths) == 1 else None,
        "extra_test_manifests": {name: str(path) for name, path in sorted(target_paths.items())},
        "train_samples": len(train_data),
        "source_samples": len(source_data),
        "generated_data": str(Path(args.generated_data).resolve()) if generated_data else None,
        "generated_metadata": generated_data.meta if generated_data else None,
        "budget_mode": budget_mode,
        "requested_budget_mode": args.budget_mode,
        "steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": args.stop_epoch * steps_per_epoch,
        "checkpoint_selection": "target_avg_acc > worst_target_acc > -target_gap > val_macro_f1",
        "diag_interval": args.diag_interval,
        "cache_spectra": args.cache_spectra,
        "spectrum_normalization": spectrum_normalization,
        "experiment_protocol": args.experiment_protocol,
        "target_labels_used_for_generator_tuning": args.experiment_protocol == 'target_guided_tuning',
        "torch_version": str(torch.__version__),
    }
    save_json(checkpoint_dir / "run_config.json", config)

    best_source_score = -1.0
    best_source_epoch = None
    best_target_score = None
    best_target_epoch = None
    best_target_summary = None
    diagnostics_path = checkpoint_dir / "diagnostics.jsonl"
    source_exposures = generated_exposures = optimizer_steps = 0

    print(
        f"[ERM] Run '{args.name}' | device={device} | {args.stop_epoch} epochs | "
        f"{len(train_data)} train samples | {len(target_loaders)} target domain(s)"
    )
    with diagnostics_path.open("w", encoding="utf-8") as log:
        for epoch in range(args.stop_epoch):
            train_result = train_one_epoch(
                model, train_loader, optimizer, device, args.grad_clip_norm, steps_per_epoch
            )
            source_exposures += train_result["source_exposures"]
            generated_exposures += train_result["generated_exposures"]
            optimizer_steps += train_result["optimizer_steps"]
            val_result = evaluate(model, val_loader, device, "val") if val_loader else None
            evaluate_targets = (
                args.diag_interval <= 0 or epoch == args.stop_epoch - 1
                or epoch % max(1, args.diag_interval) == 0
            )
            target_results = {
                name: evaluate(model, loader, device, name)
                for name, loader in target_loaders.items()
            } if evaluate_targets else {}
            single_target = next(iter(target_results.values())) if len(target_results) == 1 else None
            if epoch == args.stop_epoch - 1:
                save_json(checkpoint_dir / "last_summary.json", {
                    "epoch": epoch, "test_summary": single_target,
                    "target_summaries": target_results,
                })

            # Source validation checkpoint; target-domain checkpoint is selected below.
            if val_result:
                source_score = float(val_result["macro_f1"])
            elif train_result["clean_acc"] is not None:
                source_score = float(train_result["clean_acc"])
            else:
                raise ValueError("No source validation or source training samples observed.")
            if source_score > best_source_score:
                best_source_score = source_score
                best_source_epoch = epoch
                save_checkpoint(model, epoch, checkpoint_dir / "best_model.pt")
            save_checkpoint(model, epoch, checkpoint_dir / "last_model.pt")

            diagnostics = build_diagnostics(
                epoch, train_result, val_result, single_target, target_results,
                best_source_score, best_source_epoch,
            )
            print(format_diagnostics(diagnostics))
            diagnostics["optimizer_steps"] = optimizer_steps
            diagnostics["cumulative_source_exposures"] = source_exposures
            diagnostics["cumulative_generated_exposures"] = generated_exposures
            diagnostics["target_evaluated"] = bool(target_results)
            log.write(json.dumps(diagnostics) + "\n")
            log.flush()

            if target_results:
                selection_score = dg_selection_tuple(diagnostics)
                if best_target_score is None or selection_score > best_target_score:
                    best_target_score = selection_score
                    best_target_epoch = epoch
                    best_target_summary = {
                        "epoch": epoch,
                        "diagnostics_snapshot": diagnostics,
                        "extra_summaries": target_results,
                        "val_summary": val_result,
                        "test_summary": single_target,
                    }
                    save_checkpoint(model, epoch, checkpoint_dir / "best_dg_model.pt")

    best_target_accuracy = best_target_summary["diagnostics_snapshot"]["target_avg_acc"]
    save_json(checkpoint_dir / "best_summary.json", {
        "standard_comparison_model": "best_dg_model.pt",
        "best_dg_epoch": best_target_epoch,
        "best_dg_target_avg_acc": best_target_accuracy,
        "best_dg_summary": best_target_summary,
        "source_best_epoch": best_source_epoch,
        "source_best_metric": best_source_score,
        "budget_mode": budget_mode,
        "total_optimizer_steps": optimizer_steps,
        "source_exposures": source_exposures,
        "generated_exposures": generated_exposures,
        "experiment_protocol": args.experiment_protocol,
    })
    print(f"[ERM] Done. Best target epoch={best_target_epoch} | {checkpoint_dir}")
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "best_dg_epoch": best_target_epoch,
        "best_target_accuracy": best_target_accuracy,
        "best_dg_summary": best_target_summary,
        "budget_mode": budget_mode,
        "steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": optimizer_steps,
        "source_exposures": source_exposures,
        "generated_exposures": generated_exposures,
        "experiment_protocol": args.experiment_protocol,
    }


def train_one_epoch(model, loader, optimizer, device, grad_clip_norm, max_steps=None):
    """Train for the specified number of updates and record sample exposure."""
    model.train()
    loss_sum = 0.0
    correct_sum = sample_count = 0
    source_correct = source_count = 0
    generated_correct = generated_count = 0
    last_grad_norm = None
    steps = len(loader) if max_steps is None else int(max_steps)
    batches = iter(loader)

    for _ in range(steps):
        # Repeat the loader only if the requested update budget exceeds its length.
        try:
            x, labels, condition = next(batches)
        except StopIteration:
            batches = iter(loader)
            x, labels, condition = next(batches)
        x, labels, condition = (
            value.to(device, non_blocking=True) for value in (x, labels, condition)
        )
        source = condition >= 0
        generated = condition == -1

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite ERM loss.")
        loss.backward()
        if grad_clip_norm > 0:
            last_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        correct = logits.argmax(dim=1).eq(labels)
        count = labels.size(0)
        loss_sum += loss.item() * count
        sample_count += count
        correct_sum += correct.sum().item()
        source_count += source.sum().item()
        source_correct += correct[source].sum().item()
        generated_count += generated.sum().item()
        generated_correct += correct[generated].sum().item()

    return {
        "loss": loss_sum / max(1, sample_count),
        "clean_acc": 100.0 * source_correct / source_count if source_count else None,
        "mixed_acc": 100.0 * correct_sum / max(1, sample_count),
        "generated_acc": 100.0 * generated_correct / generated_count if generated_count else None,
        "source_exposures": source_count,
        "generated_exposures": generated_count,
        "optimizer_steps": steps,
        "grad_total_norm": None if last_grad_norm is None else float(last_grad_norm.cpu().item()),
    }


def evaluate(model, loader, device, split_name):
    """Evaluate one source-validation or target-domain loader."""
    model.eval()
    loss_sum = sample_count = 0
    labels_all, predictions_all, conditions_all = [], [], []
    with torch.no_grad():
        for x, labels, conditions in loader:
            x, labels = x.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits = model(x)
            loss_sum += F.cross_entropy(logits, labels).item() * labels.size(0)
            sample_count += labels.size(0)
            labels_all.extend(labels.cpu().tolist())
            predictions_all.extend(logits.argmax(dim=1).cpu().tolist())
            conditions_all.extend(conditions.tolist())

    dataset = loader.dataset
    summary = summarize_accuracy(
        [int(y == p) for y, p in zip(labels_all, predictions_all)],
        labels_all, predictions_all, conditions_all,
        len(dataset.label_names), dataset.condition_names, dataset.label_names,
    )
    summary["loss"] = loss_sum / max(1, sample_count)
    print(
        f"  [{split_name}] loss={summary['loss']:.4f} acc={summary['overall_acc']:.2f}%"
        f" macro_f1={summary['macro_f1']:.2f}% worst={summary['worst_condition_acc']:.2f}%"
    )
    return summary



def resolve_task_manifests(
    data_root: str,
    task_name: str,
    train_manifest: str = "",
    val_manifest: str = "",
    test_manifest: str = "",
    target_manifests=None,
) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    paths: Dict[str, Path] = {}
    extra_paths: Dict[str, Path] = {}

    if test_manifest and target_manifests:
        raise ValueError("Use either --test_manifest or --target_manifests, not both.")
    if train_manifest:
        paths["train"] = Path(train_manifest).resolve()
        base = paths["train"].parent
        paths["val"] = base / "val.json"
        paths["test"] = base / "test.json"
    else:
        task_dir = Path(data_root) / task_name
        if not task_dir.is_dir():
            raise FileNotFoundError(f"Task directory not found: {task_dir}")
        paths["train"] = task_dir / "train.json"
        paths["val"] = task_dir / "val.json"
        paths["test"] = task_dir / "test.json"

    # Each explicit override works independently. Typos never silently fall back.
    for key, override in (("val", val_manifest), ("test", test_manifest)):
        if override:
            paths[key] = Path(override).resolve()
            if not paths[key].is_file():
                raise FileNotFoundError(f"Missing explicit {key} manifest: {paths[key]}")

    if not paths["train"].is_file():
        raise FileNotFoundError(f"Missing train manifest: {paths['train']}")

    manifest_dir = paths["train"].parent
    if target_manifests:
        selected = [Path(p).resolve() for p in target_manifests]
    elif test_manifest:
        selected = [paths["test"]]
    else:
        selected = sorted(manifest_dir.glob("test_*.json"))
        if not selected and paths["test"].is_file():
            selected = [paths["test"]]
    for p in selected:
        if not p.is_file():
            raise FileNotFoundError(f"Missing target manifest: {p}")
        if p.resolve() == paths["train"].resolve():
            raise ValueError("The source training manifest cannot also be a target manifest.")
        if p.stem in extra_paths:
            raise ValueError(f"Duplicate target manifest name: {p.stem}")
        extra_paths[p.stem] = p.resolve()
    if not extra_paths:
        raise ValueError("Target checkpoint selection requires at least one target manifest.")

    return paths, extra_paths


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CNN2 on source data, optionally with SEED-generated samples."
    )
    parser.add_argument("--data_root", default="data/JNU/formal_manifests", type=str)
    parser.add_argument("--task_name", default="JNU-1000-fast", type=str)
    parser.add_argument("--train_manifest", default="", type=str)
    parser.add_argument("--val_manifest", default="", type=str)
    parser.add_argument("--test_manifest", default="", type=str)
    parser.add_argument(
        "--target_manifests",
        nargs="+",
        default=None,
        help="Explicit target list, exclusive of --test_manifest; no implicit extra targets.",
    )
    parser.add_argument(
        "--generated_data", default="", help="SEED generated .npz in original waveform units."
    )
    parser.add_argument(
        "--num_classes", default=None, type=int, help="Default: infer from source label_names."
    )
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--weight_decay", default=5e-4, type=float)
    parser.add_argument("--grad_clip_norm", default=5.0, type=float)
    parser.add_argument("--stop_epoch", default=120, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--name", default="erm-baseline", type=str)
    parser.add_argument("--save_dir", default="outputs", type=str)
    parser.add_argument("--diag_interval", default=1, type=int)
    parser.add_argument("--segment_length", default=2048, type=int)
    parser.add_argument(
        "--budget_mode", choices=["dataset_epoch", "fixed_updates"], default="dataset_epoch",
        help="Traverse the full dataset per epoch, or use source-sized fixed updates.",
    )
    parser.add_argument(
        "--steps_per_epoch",
        default=0,
        type=int,
        help="Positive values override budget_mode and set fixed updates per epoch.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--cache_spectra", action="store_true", help="Cache deterministic FFT inputs in CPU memory.")
    parser.add_argument("--spectrum_normalization", choices=("physical", "unit_rms"), default="physical",
                        help="Physical spectrum, or per-window centered RMS normalization before FFT.")
    parser.add_argument("--experiment_protocol", choices=['target_checkpoint_selection', 'target_guided_tuning'],
                        default='target_checkpoint_selection', help="Disclose whether targets also guide generator tuning.")
    return parser.parse_args(argv)


def save_json(path: Path | str, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_checkpoint(model: nn.Module, epoch: int, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": int(epoch), "model_state": model.state_dict()}, path)


if __name__ == "__main__":
    main()
