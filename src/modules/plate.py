import os
import numpy as np

from src.common import BaseModule, Observation, normalize_text, get_model_name, clamp_box, save_debug_image
from src.plate_utils import normalize_tr_plate


class PlateModule(BaseModule):
    """
    Araç crop -> plaka_detector.pt -> plaka crop.
    OCR okuyucu ile plaka metni de okunur.
    """

    name, region = "plaka", "arac"

    def __init__(self, detector_path: str, ocr_reader=None, conf: float = 0.25, debug_dir=None):
        from ultralytics import YOLO

        if not os.path.exists(detector_path):
            raise FileNotFoundError(f"Plaka detector modeli bulunamadı: {detector_path}")

        self.detector = YOLO(detector_path)
        self.ocr = ocr_reader
        self.conf = conf
        self.debug_dir = debug_dir
        self.plate_counter = 0

    def run(self, crop, t):
        result = self.detector(crop, conf=self.conf, verbose=False)[0]

        h, w = crop.shape[:2]
        best_box = None
        best_conf = -1.0

        for box in result.boxes:
            conf = float(box.conf)

            if conf > best_conf:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                clipped = clamp_box(x1, y1, x2, y2, w, h)

                if clipped is None:
                    continue

                best_box = clipped
                best_conf = conf

        if best_box is None:
            return [Observation("attribute", "plaka", "tespit edilemedi", 0.0, t)]

        x1, y1, x2, y2 = best_box
        plate_crop = crop[y1:y2, x1:x2].copy()

        if self.debug_dir is not None:
            self.plate_counter += 1
            save_debug_image(
                os.path.join(self.debug_dir, "plate_crops", f"plate_{self.plate_counter:05d}_{t:.1f}s.png"),
                plate_crop,
            )

        raw_text = self.ocr(plate_crop) if self.ocr is not None else ""
        normalized = normalize_tr_plate(raw_text)

        if normalized:
            return [Observation("attribute", "plaka", normalized, round(min(best_conf, 0.99), 4), t)]

        return [Observation("attribute", "plaka", "tespit edilemedi", round(min(best_conf, 0.99), 4), t)]
