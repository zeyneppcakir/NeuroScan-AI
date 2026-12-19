"""
ResNet18 ve MyCNN eğitim eğrileri + test confusion matrix karşılaştırması.
Girdi: training_outputs/resnet18_curves.json, mycnn_v3_curves.json (eğitim scriptleri üretir)

Çalıştırma (proje kökünden): python training/plot_model_comparison.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
OUT = _ROOT / "training_outputs"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_curves(name: str) -> dict | None:
    p = OUT / name
    if not p.is_file():
        print("Eksik:", p)
        return None
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def _plot_loss_side_by_side(r: dict, m: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, title in (
        (ax1, r, "ResNet-18"),
        (ax2, m, "MyCNN v3"),
    ):
        ep = range(1, len(data["train_losses"]) + 1)
        ax.plot(ep, data["train_losses"], label="Train", marker="o", markersize=3)
        ax.plot(ep, data["val_losses"], label="Val", marker="s", markersize=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"{title} — Train / Val loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle("Loss: ResNet-18 vs MyCNN", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "combined_train_val_loss_resnet_mycnn.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Yazıldı:", OUT / "combined_train_val_loss_resnet_mycnn.png")


def _plot_accuracy_side_by_side(r: dict, m: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, title in (
        (ax1, r, "ResNet-18"),
        (ax2, m, "MyCNN v3"),
    ):
        ep = range(1, len(data["train_accs"]) + 1)
        ax.plot(ep, data["train_accs"], label="Train acc", marker="o", markersize=3)
        ax.plot(ep, data["val_accs"], label="Val acc", marker="s", markersize=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{title} — Train / Val accuracy (argmax)")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle("Accuracy: ResNet-18 vs MyCNN", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "combined_train_val_accuracy_resnet_mycnn.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Yazıldı:", OUT / "combined_train_val_accuracy_resnet_mycnn.png")


def _plot_confusion_side_by_side(r: dict, m: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    class_names = r.get("class_names") or m.get("class_names") or ["hemorrhage", "no_hemorrhage"]
    for ax, data, title in (
        (ax1, r, "ResNet-18 (test)"),
        (ax2, m, "MyCNN v3 (test)"),
    ):
        cm = np.array(data["confusion_matrix_test"])
        im = ax.imshow(cm, cmap=plt.cm.Blues)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        th = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(int(cm[i, j])),
                    ha="center",
                    va="center",
                    color="w" if cm[i, j] > th else "k",
                )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
    plt.suptitle("Confusion matrices (test set)", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "combined_confusion_matrices_resnet_mycnn.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Yazıldı:", OUT / "combined_confusion_matrices_resnet_mycnn.png")


def main() -> None:
    r = _load_curves("resnet18_curves.json")
    m = _load_curves("mycnn_v3_curves.json")
    if r is None or m is None:
        print(
            "Önce eğitimleri çalıştırın: python training/train_resnet18.py && python training/train_mycnn.py"
        )
        sys.exit(1)
    _plot_loss_side_by_side(r, m)
    _plot_accuracy_side_by_side(r, m)
    _plot_confusion_side_by_side(r, m)


if __name__ == "__main__":
    main()
