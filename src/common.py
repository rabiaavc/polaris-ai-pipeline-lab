from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List
import os
import re
import cv2
import numpy as np


@dataclass
class Observation:
    kind: str          # "attribute" veya "event"
    key: str           # attribute: tip/renk/plaka | event: sofor_eylemi/nesneler/yolcular
    value: str         # tahmin etiketi/değeri
    confidence: float  # 0-1
    t: float           # zaman saniye


class BaseModule(ABC):
    name: str = "base"
    region: str = "arac"  # "arac" veya "on_cam"

    @abstractmethod
    def run(self, crop: np.ndarray, t: float) -> List[Observation]:
        pass


def normalize_text(x: str) -> str:
    if x is None:
        return ""
    x = str(x).strip().lower()
    x = x.replace("ı", "i").replace("ğ", "g").replace("ü", "u")
    x = x.replace("ş", "s").replace("ö", "o").replace("ç", "c")
    x = re.sub(r"\s+", "_", x)
    return x


def clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w))
    y2 = max(0, min(int(y2), h))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def save_debug_image(path, image):
    if path is None:
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)

    if image is not None and image.size > 0:
        cv2.imwrite(path, image)


def get_model_name(model, cls_id: int) -> str:
    names = model.names

    if isinstance(names, dict):
        return normalize_text(names[int(cls_id)])

    return normalize_text(names[int(cls_id)])