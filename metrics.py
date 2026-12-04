"""L2D/metrics.py — Self-contained evaluation metrics for bearing fault diagnosis.

Aligned with SAReL metrics.py architecture. Decoupled from training logic.
Provides:
  - summarize_accuracy(): overall_acc, per-condition, Macro-F1, Macro-Recall
  - summarize_target_gap(): cross-condition generalization gap
  - summarize_hardest_class(): worst per-class recall across target domains
  - dg_selection_tuple(): standard DG multi-objective ranking tuple
  - build_diagnostics(): combine train, source and target results
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Any, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Label family helpers (for hardest-class reporting)
# ---------------------------------------------------------------------------

_FAMILY_BY_LABEL: Dict[str, str] = {
    "normal": "healthy",
    "healthy": "healthy",
    "healthy_k001": "healthy",
    "inner": "inner",
    "inner_ki04": "inner",
    "inner_ki16": "inner",
    "inner_moderate": "inner",
    "inner_severe": "inner",
    "outer": "outer",
    "outer_ka04": "outer",
    "outer_ka16": "outer",
    "outer_moderate": "outer",
    "outer_severe": "outer",
    "ball": "ball",
    "ball_moderate": "ball",
    "ball_severe": "ball",
}


def normalize_label_family(label_name: str) -> str:
    label_name = str(label_name).strip().lower()
    if label_name in _FAMILY_BY_LABEL:
        return _FAMILY_BY_LABEL[label_name]
    if "health" in label_name or "normal" in label_name:
        return "healthy"
    if "inner" in label_name:
        return "inner"
    if "outer" in label_name:
        return "outer"
    if "ball" in label_name:
        return "ball"
    return label_name


# ---------------------------------------------------------------------------
# Core accuracy summarizer
# ---------------------------------------------------------------------------


def _safe_divide(num: float, den: float) -> float:
    return float(num) / float(den) if float(den) > 0 else 0.0


def _resolve_condition_key(cid: int, condition_names: Optional[List[str]]) -> str:
    if condition_names and int(cid) < len(condition_names):
        return str(condition_names[int(cid)])
    return str(cid)


def _resolve_label_key(lid: int, label_names: Optional[List[str]]) -> str:
    if label_names and int(lid) < len(label_names):
        return str(label_names[int(lid)])
    return str(lid)


def summarize_accuracy(
    correct_list: List[int],
    label_list: List[int],
    pred_list: List[int],
    condition_list: List[int],
    num_classes: int,
    condition_names: Optional[List[str]] = None,
    label_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute a full accuracy summary dict from prediction lists.

    Returns:
      overall_acc, average_condition_acc, worst_condition_acc,
      worst_condition_name, condition_acc, macro_recall, macro_f1,
      per_class_recall, per_class_f1, per_condition_class_recall, label_names
    """
    total_correct = int(sum(correct_list))
    total_count = len(correct_list)

    # Per-condition accuracy
    grouped_cond: Dict[int, Dict[str, int]] = defaultdict(lambda: {"correct": 0, "count": 0})
    for correct, cid in zip(correct_list, condition_list):
        grouped_cond[int(cid)]["correct"] += int(correct)
        grouped_cond[int(cid)]["count"] += 1

    overall_acc = 100.0 * total_correct / max(1, total_count)
    condition_acc: Dict[str, float] = {}
    for cid, stats in grouped_cond.items():
        ckey = _resolve_condition_key(cid, condition_names)
        condition_acc[ckey] = 100.0 * stats["correct"] / max(1, stats["count"])

    # Per-class precision/recall/F1
    per_class_recall: Dict[str, float] = {}
    per_class_f1: Dict[str, float] = {}
    per_class_count: Dict[str, int] = {}
    recall_values: List[float] = []
    f1_values: List[float] = []
    confusion_matrix = [[0] * int(num_classes) for _ in range(int(num_classes))]
    for label, prediction in zip(label_list, pred_list):
        confusion_matrix[int(label)][int(prediction)] += 1

    for class_id in range(int(num_classes)):
        tp = fp = fn = 0
        for lbl, pred in zip(label_list, pred_list):
            l, p = int(lbl), int(pred)
            if l == class_id and p == class_id:
                tp += 1
            elif l != class_id and p == class_id:
                fp += 1
            elif l == class_id and p != class_id:
                fn += 1
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2.0 * precision * recall, precision + recall)
        lkey = _resolve_label_key(class_id, label_names)
        per_class_recall[lkey] = 100.0 * recall
        per_class_f1[lkey] = 100.0 * f1
        per_class_count[lkey] = tp + fn
        recall_values.append(recall)
        f1_values.append(f1)

    # Per-condition per-class recall
    grouped_class: Dict[int, Dict[int, Dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"tp": 0, "fn": 0})
    )
    for lbl, pred, cid in zip(label_list, pred_list, condition_list):
        l, p, c = int(lbl), int(pred), int(cid)
        if p == l:
            grouped_class[c][l]["tp"] += 1
        else:
            grouped_class[c][l]["fn"] += 1

    per_condition_class_recall: Dict[str, Dict[str, float]] = {}
    for cid, c_stats in grouped_class.items():
        ckey = _resolve_condition_key(cid, condition_names)
        per_condition_class_recall[ckey] = {}
        for class_id in range(int(num_classes)):
            lkey = _resolve_label_key(class_id, label_names)
            stat = c_stats.get(class_id, {"tp": 0, "fn": 0})
            denom = stat["tp"] + stat["fn"]
            per_condition_class_recall[ckey][lkey] = 100.0 * stat["tp"] / max(1, denom)

    return {
        "overall_acc": overall_acc,
        "average_condition_acc": (
            float(np.mean(list(condition_acc.values()))) if condition_acc else overall_acc
        ),
        "worst_condition_acc": min(condition_acc.values()) if condition_acc else overall_acc,
        "worst_condition_name": min(condition_acc, key=condition_acc.get) if condition_acc else "",
        "condition_acc": condition_acc,
        "macro_recall": 100.0 * float(np.mean(recall_values)) if recall_values else overall_acc,
        "macro_f1": 100.0 * float(np.mean(f1_values)) if f1_values else overall_acc,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "per_class_count": per_class_count,
        "confusion_matrix": confusion_matrix,
        "per_condition_class_recall": per_condition_class_recall,
        "label_names": list(label_names or []),
    }


# ---------------------------------------------------------------------------
# Cross-domain gap & hardest class
# ---------------------------------------------------------------------------


def summarize_target_gap(target_acc_map: Dict[str, float]) -> float:
    """Max - min accuracy across target domains."""
    values = [float(v) for v in (target_acc_map or {}).values()]
    return float(max(values) - min(values)) if len(values) >= 2 else 0.0


def summarize_hardest_class(
    per_condition_class_recall: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    """Return the (condition, label) pair with the lowest recall across all target conditions."""
    hardest: Optional[Dict[str, Any]] = None
    for cond_name, class_report in (per_condition_class_recall or {}).items():
        for label_name, recall in (class_report or {}).items():
            candidate = {
                "condition_name": str(cond_name),
                "label_name": str(label_name),
                "family_name": normalize_label_family(label_name),
                "recall": float(recall),
            }
            if (
                hardest is None
                or candidate["recall"] < hardest["recall"]
                or (
                    candidate["recall"] == hardest["recall"]
                    and candidate["label_name"] < hardest["label_name"]
                )
            ):
                hardest = candidate
    return hardest or {"condition_name": "", "label_name": "", "family_name": "", "recall": 0.0}


# ---------------------------------------------------------------------------
# DG model selection
# ---------------------------------------------------------------------------


def dg_selection_tuple(diagnostics: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Standard multi-objective DG ranking tuple (higher is better).

    Priority: target_avg_acc > worst_target_acc > -target_gap > val_macro_f1
    """
    return (
        float(diagnostics.get("target_avg_acc", 0.0)),
        float(diagnostics.get("worst_target_acc", 0.0)),
        -float(diagnostics.get("target_gap", 0.0)),
        float(diagnostics.get("val_macro_f1", 0.0)),
    )


def build_diagnostics(
    epoch: int,
    train_summary: Dict[str, Any],
    val_summary: Optional[Dict[str, Any]],
    test_summary: Optional[Dict[str, Any]],
    extra_summaries: Optional[Dict[str, Any]],
    best_metric: float,
    best_epoch: Optional[int],
) -> Dict[str, Any]:
    diag: Dict[str, Any] = {
        "epoch": int(epoch),
        "selection_metric": "target_avg_acc",
        "source_selection_metric": (
            "macro_f1" if val_summary is not None else "online_source_train_accuracy"
        ),
        "source_best_metric": float(best_metric),
        "source_best_epoch": None if best_epoch is None else int(best_epoch),
        "train_loss": float(train_summary["loss"]),
        "train_clean_acc": train_summary["clean_acc"],
        "train_mixed_acc": train_summary.get("mixed_acc", train_summary["clean_acc"]),
        "train_generated_acc": train_summary.get("generated_acc"),
        "train_accuracy_semantics": "online training-mode predictions before each optimizer step",
        "train_source_exposures": train_summary.get("source_exposures"),
        "train_generated_exposures": train_summary.get("generated_exposures"),
        "train_grad_total_norm": train_summary.get("grad_total_norm"),
    }

    if val_summary is not None:
        diag.update(
            {
                "val_loss": float(val_summary["loss"]),
                "val_overall_acc": float(val_summary["overall_acc"]),
                "val_macro_f1": float(val_summary["macro_f1"]),
                "val_worst_condition_acc": float(val_summary["worst_condition_acc"]),
            }
        )

    if test_summary is not None:
        diag.update(
            {
                "test_loss": float(test_summary["loss"]),
                "test_overall_acc": float(test_summary["overall_acc"]),
                "test_macro_f1": float(test_summary["macro_f1"]),
                "test_worst_condition_acc": float(test_summary["worst_condition_acc"]),
            }
        )

    target_acc_map: Dict[str, float] = {}
    target_macro_f1_map: Dict[str, float] = {}
    combined_class_recall: Dict[str, Dict[str, float]] = {}

    for split_name, summary in sorted((extra_summaries or {}).items()):
        target = split_name.split("_", 1)[1] if "_" in split_name else split_name
        condition_acc = summary.get("condition_acc", {})
        if len(condition_acc) > 1:
            # A combined test.json is still a collection of target conditions.
            # Use the unweighted domain mean, consistent with separate test files.
            for condition, accuracy in condition_acc.items():
                if condition in target_acc_map:
                    raise ValueError(f"Target condition appears twice: {condition}")
                target_acc_map[condition] = float(accuracy)
        else:
            if target in target_acc_map:
                raise ValueError(f"Target condition appears twice: {target}")
            target_acc_map[target] = float(summary["overall_acc"])
            target_macro_f1_map[target] = float(summary["macro_f1"])
        diag[f"{split_name.lower()}_overall_acc"] = float(summary["overall_acc"])
        diag[f"{split_name.lower()}_macro_f1"] = float(summary["macro_f1"])
        per_cond = summary.get("per_condition_class_recall", {})
        for cond_name, recalls in per_cond.items():
            combined_class_recall[cond_name] = dict(recalls)

    if target_acc_map:
        diag["test_target_names"] = sorted(target_acc_map)
        diag["test_target_acc_map"] = {k: target_acc_map[k] for k in sorted(target_acc_map)}
        diag["test_target_macro_f1_map"] = {
            k: target_macro_f1_map[k] for k in sorted(target_macro_f1_map)
        }
        diag["target_avg_acc"] = float(np.mean(list(target_acc_map.values())))
        diag["worst_target_acc"] = float(min(target_acc_map.values()))
        diag["worst_target_name"] = min(target_acc_map, key=target_acc_map.get)
        diag["target_gap"] = summarize_target_gap(target_acc_map)
        hardest = summarize_hardest_class(combined_class_recall)
        diag["hardest_code_name"] = hardest["label_name"]
        diag["hardest_code_family"] = hardest["family_name"]
        diag["hardest_code_condition"] = hardest["condition_name"]
        diag["hardest_code_recall"] = hardest["recall"]
    elif test_summary is not None:
        diag["target_avg_acc"] = diag.get("test_overall_acc", 0.0)
        diag["worst_target_acc"] = diag.get("test_worst_condition_acc", 0.0)
        diag["target_gap"] = 0.0
    else:
        diag.update(target_avg_acc=None, worst_target_acc=None, target_gap=None)

    return diag


def format_diagnostics(d: Dict[str, Any]) -> str:
    val_str = f"val(f1={d.get('val_macro_f1', 0.0):.2f}%)" if "val_macro_f1" in d else "val=N/A"
    train_acc = d.get("train_clean_acc")
    train_str = "source_train=N/A" if train_acc is None else f"source_train={train_acc:.2f}%"
    if d.get("target_avg_acc") is None:
        return f"[epoch {d['epoch']:02d}] {train_str} | {val_str} | target not evaluated"
    return (
        f"[epoch {d['epoch']:02d}] {train_str} | {val_str}"
        f" | tgt_avg={d.get('target_avg_acc', 0.0):.2f}%"
        f" (worst={d.get('worst_target_acc', 0.0):.2f}%"
        f", gap={d.get('target_gap', 0.0):.2f}%)"
    )
