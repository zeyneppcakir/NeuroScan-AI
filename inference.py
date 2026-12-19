"""
Çıkarım — ResNet18 (pretrained) ve MyCNN (custom).
MyCNN: checkpoint içindeki chosen_threshold ile karar (argmax yok); düz .pth için uyarı + eşik 0.5.

Standart indeksler: 0 = hemorrhage, 1 = no_hemorrhage (class_labels.py ile uyumlu).
"""
from __future__ import annotations

import base64
import io
import math
import os
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from class_labels import (
    INDEX_HEMORRHAGE,
    INDEX_NO_HEMORRHAGE,
    CLASS_NAMES_ORDERED,
    hemorrhage_index_from_checkpoint,
    label_map_default,
)

_ROOT = Path(__file__).resolve().parent


def _default_resnet_weights_path() -> Path:
    """Eğitim çıktısı best_resnet18.pth; alternatif ad resnet18_brain.pth."""
    for name in ("resnet18_brain.pth", "best_resnet18.pth"):
        p = _ROOT / name
        if p.is_file():
            return p
    return _ROOT / "resnet18_brain.pth"


RESNET_PATH = Path(
    os.environ.get("NEUROSCAN_RESNET_PATH", str(_default_resnet_weights_path()))
)


def _default_mycnn_weights_path() -> Path:
    v3 = _ROOT / "best_mycnn_v3.pth"
    v2 = _ROOT / "best_mycnn_v2.pth"
    if v3.is_file():
        return v3
    if v2.is_file():
        return v2
    return v3


MYCNN_PATH = Path(os.environ.get("NEUROSCAN_MYCNN_PATH", str(_default_mycnn_weights_path())))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224
ApiModelId = Literal["pretrained", "custom"]

UNCERTAIN_MARGIN = 0.08


def api_id_to_model_key(api_model: ApiModelId) -> Literal["ResNet18", "MyCNN"]:
    return "ResNet18" if api_model == "pretrained" else "MyCNN"


resnet_model: nn.Module | None = None
mycnn_model: nn.Module | None = None
mycnn_calib: dict[str, Any] | None = None


class MyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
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


def _strip_module_prefix(state: dict[str, Any]) -> dict[str, Any]:
    if not state:
        return state
    if any(k.startswith("module.") for k in state):
        return {k.replace("module.", "", 1): v for k, v in state.items()}
    return state


def _load_checkpoint(path: Path) -> Any:
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


def _state_dict_from_blob(blob: Any) -> dict[str, Any]:
    if isinstance(blob, dict):
        if "model_state" in blob:
            return _strip_module_prefix(blob["model_state"])
        if "state_dict" in blob:
            return _strip_module_prefix(blob["state_dict"])
    if isinstance(blob, dict) and all(isinstance(k, str) for k in blob):
        return _strip_module_prefix(blob)  # type: ignore[arg-type]
    raise ValueError("Checkpoint formatı tanınmadı.")


def build_resnet18_binary() -> models.ResNet:
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def load_resnet() -> None:
    """best_resnet18.pth / resnet18_brain.pth — düz state_dict veya model_state sözlüğü (eski repo ile uyumlu)."""
    global resnet_model
    resnet_model = None
    if not RESNET_PATH.is_file():
        return
    try:
        m = build_resnet18_binary()
        blob = _load_checkpoint(RESNET_PATH)
        if isinstance(blob, dict) and "model_state" in blob:
            state = _strip_module_prefix(blob["model_state"])
        elif isinstance(blob, dict) and all(isinstance(k, str) for k in blob):
            state = _strip_module_prefix(blob)  # type: ignore[arg-type]
        else:
            state = _state_dict_from_blob(blob)
        m.load_state_dict(state, strict=True)
        resnet_model = m.to(device).eval()
    except Exception:
        resnet_model = None


def load_mycnn() -> None:
    global mycnn_model, mycnn_calib
    mycnn_model = None
    mycnn_calib = None
    if not MYCNN_PATH.is_file():
        return
    try:
        m = MyCNN()
        blob = _load_checkpoint(MYCNN_PATH)
        if isinstance(blob, dict) and "model_state" in blob:
            state = _strip_module_prefix(blob["model_state"])
            m.load_state_dict(state, strict=True)
            hem_idx = hemorrhage_index_from_checkpoint(blob)
            t = float(blob.get("chosen_threshold", 0.5))
            src = str(blob.get("threshold_selection_metric", "checkpoint"))
            mycnn_calib = {
                "chosen_threshold": t,
                "threshold_source": src,
                "class_names": list(blob.get("class_names", list(CLASS_NAMES_ORDERED))),
                "label_map": blob.get("label_map") or label_map_default(),
                "hemorrhage_class_index": hem_idx,
                "legacy_plain_state_dict": False,
                "validation_metrics": blob.get("validation_metrics"),
            }
        else:
            state = _state_dict_from_blob(blob)
            m.load_state_dict(state, strict=True)
            mycnn_calib = {
                "chosen_threshold": 0.5,
                "threshold_source": "legacy_plain_state_dict_default_0.5",
                "class_names": list(CLASS_NAMES_ORDERED),
                "label_map": label_map_default(),
                "hemorrhage_class_index": INDEX_HEMORRHAGE,
                "legacy_plain_state_dict": True,
                "validation_metrics": None,
            }
            warnings.warn(
                "MyCNN checkpoint yalnızca ağırlık içeriyor; karar eşiği 0.5 kullanıldı. "
                "Kalibre model için best_mycnn_v3.pth (training/train_mycnn.py) kullanın.",
                UserWarning,
            )
        mycnn_model = m.to(device).eval()
        env_t = os.environ.get("NEUROSCAN_MYCNN_THRESHOLD")
        if mycnn_calib is not None and env_t is not None and str(env_t).strip() != "":
            mycnn_calib["chosen_threshold"] = float(env_t)
            mycnn_calib["threshold_source"] = "env_NEUROSCAN_MYCNN_THRESHOLD"
    except Exception:
        mycnn_model = None
        mycnn_calib = None


def model_for_key(key: Literal["ResNet18", "MyCNN"]) -> nn.Module | None:
    if key == "ResNet18":
        return resnet_model
    if key == "MyCNN":
        return mycnn_model
    return None


# training/train_resnet18.py ve MyCNN eğitimi: yalnızca Resize + ToTensor (ImageNet normalize YOK).
# Eski NeuroScanBT inference ile aynı; aksi halde ResNet tahminleri eğitim dağılımından sapar.
_IMAGE_EVAL = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ]
)


def _transform_for_key(key: Literal["ResNet18", "MyCNN"]):
    return _IMAGE_EVAL


def wilson_ci(p: float, n: int = 80, z: float = 1.96) -> tuple[float, float]:
    p = max(0.0, min(1.0, float(p)))
    if n <= 0:
        return p, p
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    inner = (p * (1.0 - p) / n) + (z2 / (4.0 * n * n))
    margin = (z / denom) * math.sqrt(max(inner, 0.0))
    return max(0.0, center - margin), min(1.0, center + margin)


def risk_level_from_probs(hemorrhage_probability: float) -> Literal["low", "medium", "high"]:
    h = float(hemorrhage_probability)
    if h >= 0.65:
        return "high"
    if h >= 0.35:
        return "medium"
    return "low"


def mycnn_inference_debug() -> dict[str, Any]:
    out: dict[str, Any] = {
        "weights_path": str(MYCNN_PATH),
        "exists": MYCNN_PATH.is_file(),
        "device": str(device),
    }
    if mycnn_calib:
        out["calibration"] = dict(mycnn_calib)
    return out


def _other_class_index(hem_idx: int) -> int:
    return INDEX_NO_HEMORRHAGE if hem_idx == INDEX_HEMORRHAGE else INDEX_HEMORRHAGE


def predict_image_pil(
    pil: Image.Image,
    key: Literal["ResNet18", "MyCNN"],
    *,
    debug_raw_logits: bool = False,
) -> dict[str, Any]:
    model = model_for_key(key)
    if model is None:
        raise RuntimeError(f"Model yüklü değil: {key}")

    tfm = _transform_for_key(key)
    x = tfm(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    if key == "ResNet18":
        conf, pred_idx_t = torch.max(probs, 0)
        p_hem = float(probs[INDEX_HEMORRHAGE].item())
        no_p = float(probs[INDEX_NO_HEMORRHAGE].item())
        pred_class = CLASS_NAMES_ORDERED[int(pred_idx_t.item())]
        t_applied = None
        t_src = "argmax_multiclass"
        uncertain = False
        conf_pct = float(conf.item() * 100.0)
        decision_idx = int(pred_idx_t.item())
        hem_idx = INDEX_HEMORRHAGE
    else:
        cal = mycnn_calib or {}
        hem_idx = int(cal.get("hemorrhage_class_index", INDEX_HEMORRHAGE))
        other_idx = _other_class_index(hem_idx)
        p_hem = float(probs[hem_idx].item())
        no_p = float(probs[other_idx].item())
        t_applied = float(cal.get("chosen_threshold", 0.5))
        t_src = str(cal.get("threshold_source", "default"))
        is_hem = p_hem >= t_applied
        pred_class = "hemorrhage" if is_hem else "no_hemorrhage"
        uncertain = abs(p_hem - t_applied) < UNCERTAIN_MARGIN
        conf_pct = max(p_hem, no_p) * 100.0
        decision_idx = hem_idx if is_hem else other_idx

    lo, hi = wilson_ci(p_hem)

    out: dict[str, Any] = {
        "predicted_class": pred_class,
        "confidence_percent": conf_pct,
        "hemorrhage_probability": p_hem,
        "no_hemorrhage_probability": no_p,
        "confidence_interval_low": lo,
        "confidence_interval_high": hi,
        "risk_level": risk_level_from_probs(p_hem),
        "applied_threshold": t_applied,
        "threshold_source": t_src,
        "uncertain": uncertain,
        "decision_class_index": decision_idx,
    }
    if key == "MyCNN":
        out["hemorrhage_class_index"] = hem_idx

    if debug_raw_logits and key == "MyCNN":
        out["mycnn_debug"] = {
            "logits": logits[0].detach().cpu().tolist(),
            "softmax": probs.detach().cpu().tolist(),
            "applied_threshold": t_applied,
            "threshold_source": t_src,
            "uncertain": uncertain,
        }
    return out


def _overlay_heatmap_on_pil(pil_rgb: Image.Image, saliency_hw: np.ndarray) -> bytes:
    pil_rgb = pil_rgb.convert("RGB")
    w, h = pil_rgb.size
    smap = np.clip(saliency_hw, 0.0, 1.0)
    smap = (smap * 255.0).astype(np.uint8)
    smap_img = Image.fromarray(smap).resize((w, h), Image.Resampling.BILINEAR)
    sal = np.asarray(smap_img).astype(np.float32) / 255.0
    orig = np.asarray(pil_rgb).astype(np.float32) / 255.0
    heat = np.zeros_like(orig)
    heat[:, :, 0] = sal
    heat[:, :, 1] = sal * 0.2
    alpha = 0.42
    blend = orig * (1.0 - alpha * sal[..., None]) + heat * (alpha * sal[..., None])
    blend = (np.clip(blend, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(blend).save(buf, format="PNG")
    return buf.getvalue()


def grad_saliency_overlay_png(
    pil: Image.Image,
    key: Literal["ResNet18", "MyCNN"],
    target_class_index: int | None = None,
) -> str | None:
    model = model_for_key(key)
    if model is None:
        return None
    pil_rgb = pil.convert("RGB")
    tfm = _transform_for_key(key)
    x = tfm(pil_rgb).unsqueeze(0).to(device).clone().detach().requires_grad_(True)
    model.eval()
    logits = model(x)
    if target_class_index is None:
        pred = int(logits.argmax(dim=1).item())
    else:
        pred = int(target_class_index)
    score = logits[0, pred]
    model.zero_grad(set_to_none=True)
    if x.grad is not None:
        x.grad.detach_()
        x.grad.zero_()
    score.backward()
    if x.grad is None:
        return None
    g = x.grad[0]
    saliency = g.abs().mean(dim=0).detach().cpu().numpy()
    smin, smax = float(saliency.min()), float(saliency.max())
    if smax - smin < 1e-8:
        saliency = np.zeros_like(saliency)
    else:
        saliency = (saliency - smin) / (smax - smin)
    png = _overlay_heatmap_on_pil(pil_rgb, saliency)
    return base64.b64encode(png).decode("ascii")
