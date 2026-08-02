import os
import numpy as np

from src.common import BaseModule, Observation, normalize_text, get_model_name
from src.seat_position import assign_seats


class OnCamDetectionModule(BaseModule):
    """
     Bu On Cam modelimizde:
    - sürücü davranışı (sofor_eylemi)
    - araç içi nesne (nesneler)
    - kişi tespiti (yolcu_yuzu) -> geometriyle koltuk/sürücü atanır
    - emniyet_kemeri (kemer takılı) -> ihlal ÇIKARIMLA üretilir

    Ekstra olarak
    Koltuk sınıfları (on_koltuk/arka_koltuk_1/2) MODELDEN gelmez; yolcu_yuzu
    kutularından geometri (seat_position) ile çıkarılır.
    emniyet_kemeri_ihlali de modelden gelmez; "sürücü var + kemer yok" çıkarımıyla üretilir.
    """

    name, region = "on_cam_tespit", "on_cam"

    DIREKSIYON_TARAFI = "sag"

    KAT = {
        "arkaya_bakma": "sofor_eylemi",
        "esneme": "sofor_eylemi",
        "etrafa_bakinma": "sofor_eylemi",
        "sigara_icme": "sofor_eylemi",
        "su_icme": "sofor_eylemi",
        "telefonla_konusma": "sofor_eylemi",
        "teknocan": "nesneler",
        "bilgisayar": "nesneler",
    }

    LABEL_MAP = {
        "saga_bakma": "etrafa_bakinma",
        "sola_bakma": "etrafa_bakinma",
    }

    YUZ_LABEL = "yolcu_yuzu"
    KEMER_LABEL = "emniyet_kemeri"
    SKIP_LABELS = {"normal", "yok"}

    KEMER_IHLAL_MIN_ARDISIK = 2

    def __init__(self, detector_path: str, conf: float = 0.25):
        from ultralytics import YOLO

        if not os.path.exists(detector_path):
            raise FileNotFoundError(f"on_cam modeli bulunamadı: {detector_path}")

        self.detector = YOLO(detector_path)
        self.conf = conf
        self._kemer_ihlal_ardisik = 0

    def normalize_label(self, label):
        label = normalize_text(label)
        return self.LABEL_MAP.get(label, label)

    def run(self, crop, t):
        observations = []

        h, w = crop.shape[:2]
        result = self.detector(crop, conf=self.conf, verbose=False)[0]

        yuz_kutulari = []
        kemer_var = False

        for box in result.boxes:
            raw_label = get_model_name(self.detector, int(box.cls))
            label = self.normalize_label(raw_label)
            conf = float(box.conf)

            if label == self.YUZ_LABEL:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                yuz_kutulari.append((x1, y1, x2, y2, conf))
                continue

            if label == self.KEMER_LABEL:
                kemer_var = True
                continue

            if label in self.SKIP_LABELS:
                continue

            kategori = self.KAT.get(label)
            if kategori is None:
                continue

            observations.append(
                Observation(kind="event", key=kategori, value=label, confidence=conf, t=t)
            )

        surucu_conf = None
        if yuz_kutulari:
            atamalar = assign_seats(
                yuz_kutulari, frame_w=w, frame_h=h,
                direksiyon_tarafi=self.DIREKSIYON_TARAFI,
            )
            for kutu, atama in zip(yuz_kutulari, atamalar):
                if atama["koltuk"] is not None:
                    observations.append(
                        Observation(
                            kind="event",
                            key="yolcular",
                            value=atama["koltuk"],
                            confidence=kutu[4],
                            t=t,
                        )
                    )
                if atama["surucu"]:
                    surucu_conf = kutu[4]

        if surucu_conf is not None and not kemer_var:
            self._kemer_ihlal_ardisik += 1
        else:
            self._kemer_ihlal_ardisik = 0

        if self._kemer_ihlal_ardisik >= self.KEMER_IHLAL_MIN_ARDISIK:
            observations.append(
                Observation(
                    kind="event",
                    key="sofor_eylemi",
                    value="emniyet_kemeri_ihlali",
                    confidence=surucu_conf,
                    t=t,
                )
            )

        return observations