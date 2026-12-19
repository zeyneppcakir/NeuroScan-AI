"""İkili sınıflandırma: 0 = hemorrhage, 1 = no_hemorrhage (sabit indeks)."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

IDX_HEM = 0
IDX_NO = 1


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    cm = confusion_matrix(y_true, y_pred, labels=[IDX_HEM, IDX_NO])
    tp = int(cm[0, 0])
    fn = int(cm[0, 1])
    fp = int(cm[1, 0])
    tn = int(cm[1, 1])
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def full_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    cm = confusion_matrix(y_true, y_pred, labels=[IDX_HEM, IDX_NO])
    counts = confusion_counts(y_true, y_pred)
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=IDX_HEM, average="binary", zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=IDX_HEM, average="binary", zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=IDX_HEM, average="binary", zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": float(acc),
        "precision_hemorrhage": float(prec),
        "recall_hemorrhage": float(rec),
        "f1_hemorrhage": float(f1),
        "specificity": float(spec),
        "false_positive_rate": float(fpr),
        "confusion_matrix": cm.tolist(),
        **{f"cm_{k}": v for k, v in counts.items()},
    }


def predict_labels_from_threshold(p_hem: np.ndarray, t: float) -> np.ndarray:
    """p_hem: P(class=hemorrhage). t üzerindeyse sınıf 0 (hemorrhage)."""
    return np.where(p_hem >= t, IDX_HEM, IDX_NO)


def sweep_thresholds(
    y_true: np.ndarray,
    p_hem: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).ravel()
    p_hem = np.asarray(p_hem).ravel()
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    best_f1_t, best_f1 = 0.5, -1.0
    best_prec_t, best_prec = 0.5, -1.0
    best_rec_t, best_rec = 0.5, -1.0

    rows = []
    min_recall = 0.82
    min_precision = 0.82
    prec_constrained: tuple[float, float, float] | None = None
    rec_constrained: tuple[float, float, float] | None = None

    for t in thresholds:
        y_pred = predict_labels_from_threshold(p_hem, float(t))
        m = full_metrics(y_true, y_pred)
        f1v = m["f1_hemorrhage"]
        pv = m["precision_hemorrhage"]
        rv = m["recall_hemorrhage"]
        rows.append(
            {
                "threshold": float(t),
                "f1": f1v,
                "precision": pv,
                "recall": rv,
                "fpr": m["false_positive_rate"],
                "specificity": m["specificity"],
            }
        )
        if f1v > best_f1:
            best_f1, best_f1_t = f1v, float(t)
        if pv > best_prec:
            best_prec, best_prec_t = pv, float(t)
        if rv > best_rec:
            best_rec, best_rec_t = rv, float(t)
        if rv >= min_recall and (prec_constrained is None or pv > prec_constrained[0]):
            prec_constrained = (pv, float(t), rv)
        if pv >= min_precision and (rec_constrained is None or rv > rec_constrained[2]):
            rec_constrained = (pv, float(t), rv)

    out: dict[str, Any] = {
        "f1_optimal": {"threshold": best_f1_t, "f1": best_f1},
        "max_precision_threshold": best_prec_t,
        "max_recall_threshold": best_rec_t,
        "rows": rows,
    }
    if prec_constrained is not None:
        out["precision_priority"] = {
            "threshold": prec_constrained[1],
            "precision": prec_constrained[0],
            "recall": prec_constrained[2],
            "min_recall_constraint": min_recall,
        }
    else:
        out["precision_priority"] = None
    if rec_constrained is not None:
        out["recall_priority"] = {
            "threshold": rec_constrained[1],
            "precision": rec_constrained[0],
            "recall": rec_constrained[2],
            "min_precision_constraint": min_precision,
        }
    else:
        out["recall_priority"] = None

    # FP baskısı: önce min_recall şartını sağlayanlardan en düşük FPR (yoksa en iyi F1 satırı)
    min_recall_fpr = 0.92
    cands_fpr = [r for r in rows if r["recall"] >= min_recall_fpr]
    pool_fpr = cands_fpr if cands_fpr else rows
    best_fpr_row = min(pool_fpr, key=lambda r: (r["fpr"], -r["f1"]))
    out["fpr_constrained"] = {
        "threshold": best_fpr_row["threshold"],
        "f1": best_fpr_row["f1"],
        "precision": best_fpr_row["precision"],
        "recall": best_fpr_row["recall"],
        "fpr": best_fpr_row["fpr"],
        "min_recall_constraint": min_recall_fpr,
        "had_recall_candidates": bool(cands_fpr),
    }
    return out


def class_weights_from_counts(counts: list[int]) -> list[float] | None:
    """Inverse frequency; dengeli veride None döner (ağırlık kullanma)."""
    counts = [max(1, int(c)) for c in counts]
    n = sum(counts)
    k = len(counts)
    w = [n / (k * c) for c in counts]
    mx, mn = max(w), min(w)
    if mx / mn < 1.08:
        return None
    m = min(w)
    return [float(x / m) for x in w]
