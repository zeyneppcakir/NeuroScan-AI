"""
Tek doğru standart (ImageFolder alfabetik sıra):
  0 = hemorrhage
  1 = no_hemorrhage

Checkpoint içinde `label_map` varsa indeks buradan doğrulanır; yoksa 0/1 yukarıdaki gibidir.
"""
from __future__ import annotations

import warnings
from typing import Any

INDEX_HEMORRHAGE = 0
INDEX_NO_HEMORRHAGE = 1
CLASS_NAMES_ORDERED: tuple[str, ...] = ("hemorrhage", "no_hemorrhage")


def label_map_default() -> dict[str, str]:
    return {"0": "hemorrhage", "1": "no_hemorrhage"}


def class_name_from_index(pred_idx: int, hem_idx: int | None = None) -> str:
    """hem_idx None ise kanama her zaman 0 kabul edilir."""
    h = INDEX_HEMORRHAGE if hem_idx is None else hem_idx
    return "hemorrhage" if int(pred_idx) == h else "no_hemorrhage"


def hemorrhage_index_from_checkpoint(ck: dict[str, Any]) -> int:
    """Checkpoint'te label_map varsa kanama sınıfının indeksini döndürür."""
    lm = ck.get("label_map")
    if isinstance(lm, dict):
        for k, v in lm.items():
            if v == "hemorrhage":
                return int(k)
    return INDEX_HEMORRHAGE


def load_state_dict_and_hemorrhage_index(blob: Any) -> tuple[Any, int]:
    """
    Dönüş: (state_dict veya ham blob, hemorrhage_class_index).
    Düz state_dict: kanama = 0.
    """
    if isinstance(blob, dict) and "model_state" in blob:
        return blob["model_state"], hemorrhage_index_from_checkpoint(blob)
    return blob, INDEX_HEMORRHAGE


def warn_if_legacy_inverted_index(hem_idx: int) -> None:
    if hem_idx != INDEX_HEMORRHAGE:
        warnings.warn(
            f"Checkpoint label_map kanama indeksini {hem_idx} olarak bildiriyor; "
            f"standart ImageFolder düzeni 0=hemorrhage olmalı. Çıkarım bu haritayı kullanır.",
            UserWarning,
            stacklevel=2,
        )
