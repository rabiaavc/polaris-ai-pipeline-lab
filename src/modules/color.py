import os
import numpy as np

from src.common import BaseModule, Observation, normalize_text, get_model_name, clamp_box, save_debug_image
from src.plate_utils import normalize_tr_plate


class ColorModule(BaseModule):
    name, region = "renk", "arac"

    LABEL_MAP = {
        "gumus": "gri",
        "gümüş": "gri",
        "lacivert": "mavi",
    }

    def __init__(self, model_path: str):
        from ultralytics import YOLO

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Renk modeli bulunamadı: {model_path}")

        self.model = YOLO(model_path)

    def run(self, crop, t):
        result = self.model(crop, verbose=False)[0]

        if not hasattr(result, "probs") or result.probs is None:
            return [Observation("attribute", "renk", "", 0.0, t)]

        cls_id = int(result.probs.top1)
        conf = float(result.probs.top1conf)

        label = get_model_name(self.model, cls_id)
        label = self.LABEL_MAP.get(label, label)

        return [Observation("attribute", "renk", label, conf, t)]
