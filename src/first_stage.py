import os
from typing import Optional, Dict
import numpy as np

from src.common import clamp_box, get_model_name


class FirstStage:
    """
    Tam kareden arac ve on_cam crop uretir.
    + Slalom icin: aracin bbox konumunu da dondurur (out["arac_box"]).

    ÖNEMLİ - on_cam crop genisletmesi:
      on_cam modeli, EGITIMDE windshield kutusunun SÜRÜCÜ TARAFINA (sag) %20
      genisletilmis halinde etiketlenmistir. Train/inference uyumlulugu icin
      windshield crop'u burada AYNI sekilde genisletiyoruz (sadece sag, %20).


    """

    LABEL_MAP = {
        "car": "arac",
        "vehicle": "arac",
        "arac": "arac",
        "araba": "arac",

        "windshield": "on_cam",
        "front_window": "on_cam",
        "front_cam": "on_cam",
        "on_cam": "on_cam",
        "oncam": "on_cam",
    }

    # on_cam crop'u surucu tarafina (sag) bu oranda genislet (egitimle ayni: %20)
    ON_CAM_EXPAND = 0.20
    ON_CAM_EXPAND_SIDE = "sag"   # surucu goruntude sagda

    def __init__(self, weights_path: str, conf: float = 0.15):
        from ultralytics import YOLO

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"FirstStage agirligi bulunamadi: {weights_path}")

        self.model = YOLO(weights_path)
        self.conf = conf

    def normalize_stage_label(self, label):
        return self.LABEL_MAP.get(label, label)

    def _expand_oncam(self, x1, y1, x2, y2, w, h):
        """windshield kutusunu surucu tarafina genislet (egitimle ayni cerceve)."""
        genislik = x2 - x1
        ek = genislik * self.ON_CAM_EXPAND
        if self.ON_CAM_EXPAND_SIDE == "sag":
            x2 = x2 + ek
        else:
            x1 = x1 - ek
        return clamp_box(x1, y1, x2, y2, w, h)

    def detect(self, frame: np.ndarray) -> Dict[str, Optional[np.ndarray]]:
        out = {
            "arac": None,
            "on_cam": None,
            "arac_box": None,
            "on_cam_box": None,
        }

        h, w = frame.shape[:2]
        result = self.model(frame, conf=self.conf, verbose=False)[0]

        # (conf, crop, box)
        best = {
            "arac": (-1.0, None, None),
            "on_cam": (-1.0, None, None),
        }

        for box in result.boxes:
            cls_id = int(box.cls)
            raw_name = get_model_name(self.model, cls_id)
            name = self.normalize_stage_label(raw_name)
            conf = float(box.conf)

            if name not in best:
                continue

            if conf > best[name][0]:
                x1, y1, x2, y2 = map(float, box.xyxy[0])

                if name == "on_cam":

                    clipped = self._expand_oncam(x1, y1, x2, y2, w, h)
                else:
                    clipped = clamp_box(x1, y1, x2, y2, w, h)

                if clipped is None:
                    continue

                x1, y1, x2, y2 = clipped
                crop = frame[y1:y2, x1:x2].copy()
                best[name] = (conf, crop, (x1, y1, x2, y2))

        out["arac"] = best["arac"][1]
        out["arac_box"] = best["arac"][2]
        out["on_cam"] = best["on_cam"][1]
        out["on_cam_box"] = best["on_cam"][2]

        return out