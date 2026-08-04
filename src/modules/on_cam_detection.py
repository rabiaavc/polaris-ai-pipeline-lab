import os
import numpy as np

from src.common import BaseModule, Observation, normalize_text, get_model_name
from src.seat_position import assign_seats, surucu_conf


class OnCamDetectionModule(BaseModule):
    """
    On Cam modeli:
    - surucu davranisi (sofor_eylemi)
    - arac ici nesne (nesneler)
    - kisi tespiti (yolcu_yuzu) -> geometri+SAYIM ile koltuk atanir
    - emniyet_kemeri (kemer takili) -> ihlal CIKARIMLA uretilir

    KOLTUK MANTIGI (YENI - SAYIM):
      arka_koltuk_1/2 = arkadaki YOLCU SAYISI (pozisyon degil).
      on_koltuk = surucu disinda on yolcu var.

    KEMER MANTIGI (YENI - "once net gor, sonra karar ver"):
      Eski: her karede "kemer yok -> hemen ihlal" (model kacirinca sahte ihlal).
      Yeni: kemer gorulme kanitini VIDEO BOYUNCA topla, karari finalize()'a ertele.
      - Kemer YUKSEK GUVENLE (>=0.60, yansimaya karsi) N kez gorulduyse
        -> surucu kemer takiyor kabul -> TUM ihlal adaylari elenir.
      - Aksi halde adaylar gecerli ihlal olur.
    """

    name, region = "on_cam_tespit", "on_cam"
    DIREKSIYON_TARAFI = "sag"

    # Kemer karar parametreleri (faz2'de kalibre edilecek)
    KEMER_GORULME_ESIGI = 0.35   # DUSURULDU (0.60 cok yuksekti, model kemeri hic yakalayamiyordu)
    KEMER_MIN_GORULME = 1        # DUSURULDU (bir kez bile net gorulse yeter)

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
    LABEL_MAP = {"saga_bakma": "etrafa_bakinma", "sola_bakma": "etrafa_bakinma"}

    YUZ_LABEL = "yolcu_yuzu"
    KEMER_LABEL = "emniyet_kemeri"
    SKIP_LABELS = {"normal", "yok"}

    def __init__(self, detector_path: str, conf: float = 0.25):
        from ultralytics import YOLO
        if not os.path.exists(detector_path):
            raise FileNotFoundError(f"on_cam modeli bulunamadı: {detector_path}")
        self.detector = YOLO(detector_path)
        self.conf = conf
        # video boyunca kemer kaniti (instance state)
        self._kemer_net_gorulme = 0
        self._ihlal_adaylari = []   # [(t, conf), ...]
        self._kemer_tum_conflar = []   # DEBUG: gorulen tum kemer conf'lari

    def normalize_label(self, label):
        label = normalize_text(label)
        return self.LABEL_MAP.get(label, label)

    def run(self, crop, t):
        observations = []
        h, w = crop.shape[:2]
        result = self.detector(crop, conf=self.conf, verbose=False)[0]

        yuz_kutulari = []
        kemer_var = False
        kemer_conf_bu_kare = 0.0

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
                kemer_conf_bu_kare = max(kemer_conf_bu_kare, conf)
                continue

            if label in self.SKIP_LABELS:
                continue

            kategori = self.KAT.get(label)
            if kategori is None:
                continue

            observations.append(
                Observation(kind="event", key=kategori, value=label, confidence=conf, t=t)
            )

        # --- kemer NET goruldu mu? (yansimaya karsi yuksek esik) ---
        if kemer_var:
            self._kemer_tum_conflar.append((t, kemer_conf_bu_kare))  # DEBUG
        if kemer_var and kemer_conf_bu_kare >= self.KEMER_GORULME_ESIGI:
            self._kemer_net_gorulme += 1

        # --- KOLTUK: sayim etiketleri (kare-basina) ---
        s_conf = None
        if yuz_kutulari:
            etiketler = assign_seats(yuz_kutulari,frame_w=w,frame_h=h,direksiyon_tarafi=self.DIREKSIYON_TARAFI,)
            # yolcu etiketleri icin temsili guven: en buyuk yuz kutusunun guveni
            temsili_conf = max(k[4] for k in yuz_kutulari)
            for etiket in etiketler:
                observations.append(
                    Observation(kind="event", key="yolcular", value=etiket,
                                confidence=temsili_conf, t=t)
                )
            s_conf = surucu_conf(yuz_kutulari, frame_w=w, direksiyon_tarafi=self.DIREKSIYON_TARAFI)

        # --- ihlal: HEMEN uretme, ADAY olarak sakla (karar finalize'da) ---
        if s_conf is not None and not kemer_var:
            self._ihlal_adaylari.append((t, s_conf))

        return observations

    def finalize(self):
        """Video sonunda cagrilir. Kemer yeterince net gorulduyse ihlal adaylarini eler."""
        # ===== DEBUG: kemer conf istatistigi =====
        confs = [c for (t, c) in self._kemer_tum_conflar]
        print(f"[KEMER DEBUG] Kemer toplam {len(confs)} karede goruldu")
        if confs:
            confs_sorted = sorted(confs, reverse=True)
            print(f"[KEMER DEBUG] En yuksek 10 conf: {[round(c,3) for c in confs_sorted[:10]]}")
            print(f"[KEMER DEBUG] max={max(confs):.3f} ort={sum(confs)/len(confs):.3f} min={min(confs):.3f}")
            for esik in [0.30, 0.40, 0.50, 0.60]:
                sayi = sum(1 for c in confs if c >= esik)
                print(f"[KEMER DEBUG]   conf>={esik}: {sayi} kare")
        print(f"[KEMER DEBUG] Ihlal adayi sayisi: {len(self._ihlal_adaylari)}")
        print(f"[KEMER DEBUG] KEMER_GORULME_ESIGI={self.KEMER_GORULME_ESIGI}, net gorulme={self._kemer_net_gorulme}, MIN={self.KEMER_MIN_GORULME}")
        # ===== DEBUG SONU =====
        surucu_kemer_takiyor = self._kemer_net_gorulme >= self.KEMER_MIN_GORULME
        if surucu_kemer_takiyor:
            return []   # tum sahte ihlaller elendi
        return [
            Observation(kind="event", key="sofor_eylemi",
                        value="emniyet_kemeri_ihlali", confidence=conf, t=t)
            for (t, conf) in self._ihlal_adaylari
        ]
