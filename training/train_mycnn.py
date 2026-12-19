"""
MyCNN eğitimi — dengesiz veride otomatik sınıf ağırlığı; val üzerinde eşik arama;
checkpoint: model_state + chosen_threshold + metrikler (0=hemorrhage, 1=no_hemorrhage).

Çalıştırma (proje kökünden):
  python training/train_mycnn.py

Env:
  TRAIN_DATA_DIR — varsayılan: <root>/split_dataset
  MYCNN_OUT_PTH    — varsayılan: <root>/best_mycnn_v3.pth
  SEED             — varsayılan: 42
"""
from __future__ import annotations

import json
import os
import random
import copy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from training.metrics_binary import (
    IDX_HEM,
    full_metrics,
    sweep_thresholds,
    class_weights_from_counts,
    predict_labels_from_threshold,
)

OUT_DIR = _ROOT / "training_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = int(os.environ.get("SEED", "42"))
data_dir = Path(os.environ.get("TRAIN_DATA_DIR", str(_ROOT / "split_dataset")))
model_save_path = Path(os.environ.get("MYCNN_OUT_PTH", str(_ROOT / "best_mycnn_v3.pth")))

IMG_SIZE = 224
BATCH_SIZE = 16
LR = 5e-5
EPOCHS = 40
PATIENCE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_pin = device.type == "cuda"
_workers = min(4, max(0, (os.cpu_count() or 2) - 1))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _count_per_class(ds: datasets.ImageFolder) -> list[int]:
    counts = [0, 0]
    for _, y in ds.samples:
        counts[int(y)] += 1
    return counts


class MyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _gather_val_probs(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: list[int] = []
    ps: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1)[:, IDX_HEM].cpu().numpy()
            ys.extend(y.numpy().tolist())
            ps.extend(prob.tolist())
    return np.array(ys, dtype=np.int64), np.array(ps, dtype=np.float64)


def main() -> None:
    _set_seed(SEED)
    print("Device:", device, "| data:", data_dir.resolve(), "| seed:", SEED)

    train_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
        ]
    )
    val_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()])

    train_ds = datasets.ImageFolder(str(data_dir / "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(str(data_dir / "val"), transform=val_tf)
    test_ds = datasets.ImageFolder(str(data_dir / "test"), transform=val_tf)

    class_names = list(train_ds.classes)
    assert class_names == ["hemorrhage", "no_hemorrhage"], f"Beklenen sıra: {class_names}"

    train_counts = _count_per_class(train_ds)
    val_counts = _count_per_class(val_ds)
    test_counts = _count_per_class(test_ds)
    print("Train sınıf sayıları [hem, no_hem]:", train_counts)
    print("Val:", val_counts, "Test:", test_counts)

    cw_list = class_weights_from_counts(train_counts)
    if cw_list is None:
        print("Sınıf ağırlığı kullanılmıyor (dağılım dengeli veya hafif sapma).")
        criterion = nn.CrossEntropyLoss()
    else:
        print("Otomatik sınıf ağırlıkları:", cw_list)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw_list, device=device, dtype=torch.float32))

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=_workers,
        pin_memory=_pin,
        persistent_workers=_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=_workers,
        pin_memory=_pin,
        persistent_workers=_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=_workers,
        pin_memory=_pin,
        persistent_workers=_workers > 0,
    )

    model = MyCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    val_f1_primary: list[float] = []
    val_argmax_metrics: list[dict[str, float]] = []

    best_primary = -1.0
    best_wts = copy.deepcopy(model.state_dict())
    best_epoch = 0
    early = 0
    best_threshold = 0.5
    best_sweep: dict | None = None

    for epoch in range(EPOCHS):
        model.train()
        tl, tc, tt = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            pred = out.argmax(1)
            tl += loss.item() * x.size(0)
            tc += (pred == y).sum().item()
            tt += y.size(0)
        train_losses.append(tl / tt)
        train_accs.append(tc / tt)

        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                out = model(x)
                loss = criterion(out, y)
                pred = out.argmax(1)
                vl += loss.item() * x.size(0)
                vc += (pred == y).sum().item()
                vt += y.size(0)
        val_losses.append(vl / vt)
        val_accs.append(vc / vt)

        y_val, p_val = _gather_val_probs(model, val_loader)
        with torch.no_grad():
            argmax_preds: list[int] = []
            for x, _y in val_loader:
                x = x.to(device, non_blocking=True)
                pr = model(x).argmax(1).cpu().numpy()
                argmax_preds.extend(pr.tolist())
        y_val_pred_argmax = np.array(argmax_preds, dtype=np.int64)
        m_arg = full_metrics(y_val, y_val_pred_argmax)
        val_argmax_metrics.append({k: m_arg[k] for k in ("accuracy", "f1_hemorrhage", "false_positive_rate")})

        sw = sweep_thresholds(y_val, p_val)
        f1_row = sw["f1_optimal"]
        t_star = float(f1_row["threshold"])
        y_at_t = predict_labels_from_threshold(p_val, t_star)
        m_t = full_metrics(y_val, y_at_t)
        primary = float(m_t["f1_hemorrhage"])
        val_f1_primary.append(primary)

        print(
            f"Ep{epoch+1}/{EPOCHS} val_loss={val_losses[-1]:.4f} val_acc_argmax={val_accs[-1]:.4f} "
            f"val_F1@f1opt={primary:.4f} t*={t_star:.3f} val_FPR@t*={m_t['false_positive_rate']:.4f} "
            f"val_rec@t*={m_t['recall_hemorrhage']:.4f}"
        )

        if primary > best_primary + 1e-6:
            best_primary = primary
            best_epoch = epoch
            best_wts = copy.deepcopy(model.state_dict())
            best_threshold = t_star
            best_sweep = sw
            early = 0
        else:
            early += 1
            if early >= PATIENCE:
                print("Early stopping (val F1 @ F1-optimal probability threshold).")
                break

    model.load_state_dict(best_wts)
    model.eval()

    # Final val + test with best threshold
    y_val, p_val = _gather_val_probs(model, val_loader)
    if best_sweep is None:
        best_sweep = sweep_thresholds(y_val, p_val)
    best_threshold = float(best_sweep["f1_optimal"]["threshold"])

    y_test, p_test = _gather_val_probs(model, test_loader)
    pred_val = predict_labels_from_threshold(p_val, best_threshold)
    pred_test = predict_labels_from_threshold(p_test, best_threshold)

    val_metrics = full_metrics(y_val, pred_val)
    test_metrics = full_metrics(y_test, pred_test)

    training_config = {
        "seed": SEED,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "epochs_ran": len(train_losses),
        "best_epoch_1based": best_epoch + 1,
        "early_stopping_metric": "val_f1_hemorrhage_at_f1_optimal_threshold",
        "class_weights_auto": cw_list,
        "train_counts": train_counts,
        "val_counts": val_counts,
        "test_counts": test_counts,
        "threshold_alternatives": {
            "f1_optimal_on_validation_probs": float(best_threshold),
            "softmax_argmax_equivalent": 0.5,
        },
        "note": "Val/test küçük (ör. 30); eşik üretimde daha fazla veriyle yeniden taranmalı. "
        "Düşük yanlış pozitif için ortam: NEUROSCAN_MYCNN_THRESHOLD=0.5 (softmax ile argmax eşdeğeri).",
    }

    label_map = {"0": "hemorrhage", "1": "no_hemorrhage"}
    sweep_summary = {
        "f1_optimal": best_sweep["f1_optimal"],
        "fpr_constrained_recall_ge_0.92": best_sweep.get("fpr_constrained"),
        "precision_priority": best_sweep.get("precision_priority"),
        "recall_priority": best_sweep.get("recall_priority"),
    }
    checkpoint: dict = {
        "model_state": best_wts,
        "class_names": class_names,
        "label_map": label_map,
        "chosen_threshold": best_threshold,
        "threshold_selection_metric": "f1_hemorrhage_optimal_on_validation_probabilities",
        "threshold_sweep_summary": sweep_summary,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training_config": training_config,
    }

    torch.save(checkpoint, str(model_save_path))
    print("Checkpoint:", model_save_path.resolve())

    with (OUT_DIR / "mycnn_v3_training_config.json").open("w", encoding="utf-8") as f:
        json.dump({**training_config, "chosen_threshold": best_threshold}, f, indent=2)

    with (OUT_DIR / "mycnn_v3_threshold_sweep.json").open("w", encoding="utf-8") as f:
        json.dump(best_sweep, f, indent=2)

    # Plots
    ep = range(1, len(train_losses) + 1)
    pfx = "mycnn_v3"
    for name, a, b, ylab, ttl in (
        ("_train_val_loss.png", train_losses, val_losses, "Loss", "MyCNN v3 — Loss"),
        ("_train_val_accuracy.png", train_accs, val_accs, "Accuracy (argmax)", "MyCNN v3 — Accuracy"),
    ):
        plt.figure(figsize=(9, 5))
        plt.plot(ep, a, label="Train", marker="o", markersize=3)
        plt.plot(ep, b, label="Val", marker="s", markersize=3)
        plt.xlabel("Epoch")
        plt.ylabel(ylab)
        plt.title(ttl)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"{pfx}{name}", dpi=150)
        plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(ep, val_f1_primary, label="Val F1 (hem.) @ optimal threshold", marker="o", markersize=3)
    plt.xlabel("Epoch")
    plt.ylabel("F1")
    plt.title("MyCNN v3 — Validation F1 (threshold tuned per epoch)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{pfx}_val_f1_primary.png", dpi=150)
    plt.close()

    cm = np.array(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap=plt.cm.Blues)
    plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(2))
    ax.set_yticks(range(2))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    th = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="w" if cm[i, j] > th else "k")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"MyCNN v3 — Test CM (t={best_threshold:.3f})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{pfx}_confusion_matrix.png", dpi=150)
    plt.close()

    report_lines = [
        "MyCNN v3 (training/train_mycnn.py)",
        f"Classes (0=hemorrhage, 1=no_hemorrhage): {class_names}",
        f"Chosen threshold (F1-optimal on validation probabilities): {best_threshold:.6f}",
        "",
        "=== Validation @ chosen threshold ===",
        json.dumps(val_metrics, indent=2),
        "",
        "=== Test @ chosen threshold ===",
        json.dumps(test_metrics, indent=2),
        "",
        classification_report(
            y_test,
            pred_test,
            target_names=class_names,
            digits=4,
        ),
    ]
    mp = OUT_DIR / f"{pfx}_test_metrics.txt"
    mp.write_text("\n".join(report_lines), encoding="utf-8")
    print("Özet:", mp.resolve())

    curves_path = OUT_DIR / "mycnn_v3_curves.json"
    with curves_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "MyCNN",
                "train_losses": train_losses,
                "val_losses": val_losses,
                "train_accs": train_accs,
                "val_accs": val_accs,
                "val_f1_primary": val_f1_primary,
                "confusion_matrix_test": test_metrics["confusion_matrix"],
                "class_names": class_names,
                "chosen_threshold": best_threshold,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
