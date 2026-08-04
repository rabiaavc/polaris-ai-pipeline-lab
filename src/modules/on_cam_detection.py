import os

from src.common import (
    BaseModule,
    Observation,
    get_model_name,
    normalize_text,
)
from src.seat_position import (
    RearSeatTemporalCounter,
    analyze_seats,
    surucu_conf,
)


class OnCamDetectionModule(BaseModule):
    """
    On-cam modeli:
      - sürücü davranışları
      - araç içi nesneler
      - ön yolcu
      - x-konumu tabanlı zamansal arka yolcu sayımı
      - video geneli kemer kararı
    """

    name = "on_cam_tespit"
    region = "on_cam"
    DIREKSIYON_TARAFI = "sag"

    KEMER_GORULME_ESIGI = 0.35
    KEMER_MIN_GORULME = 1

    # Yalnızca yolcu yüzü sınıfı için kullanılacak düşük eşik.
    YUZ_CONF_ESIGI = 0.10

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

    def __init__(self, detector_path: str, conf: float = 0.25):
        from ultralytics import YOLO

        if not os.path.exists(detector_path):
            raise FileNotFoundError(
                f"on_cam modeli bulunamadı: {detector_path}"
            )

        self.detector = YOLO(detector_path)

        # Diğer sınıfların mevcut eşiği.
        self.conf = conf

        # Kemer için video boyunca tutulan durumlar.
        self._kemer_net_gorulme = 0
        self._ihlal_adaylari = []
        self._kemer_tum_conflar = []

        # X-konumu tabanlı arka yolcu takibi.
        self._arka_sayac = RearSeatTemporalCounter(
            min_hits=2,
            hit_window=1.5,
            memory_seconds=5.0,
            single_wait_seconds=1.5,
            min_conf=self.YUZ_CONF_ESIGI,
            match_distance=0.18,
            separate_distance=0.25,
            strong_single_conf=0.65,
            max_tracks=2,
        )

    def normalize_label(self, label):
        label = normalize_text(label)
        return self.LABEL_MAP.get(label, label)

    def run(self, crop, t):
        observations = []
        h, w = crop.shape[:2]

        # YOLO bütün sınıfları 0.10 eşikten itibaren döndürür.
        # Sınıf bazlı filtreleme aşağıda yapılır.
        result = self.detector(
            crop,
            conf=self.YUZ_CONF_ESIGI,
            verbose=False,
        )[0]

        # 0.10 ve üzeri yüzler yalnızca arka yolcu x-track için.
        yuz_kutulari_xtrack = []

        # 0.25 ve üzeri yüzler ön yolcu ve sürücü işlemleri için.
        yuz_kutulari_normal = []

        kemer_var = False
        kemer_conf_bu_kare = 0.0

        for box in result.boxes:
            raw_label = get_model_name(
                self.detector,
                int(box.cls),
            )

            label = self.normalize_label(raw_label)
            confidence = float(box.conf)

            if label == self.YUZ_LABEL:
                if confidence < self.YUZ_CONF_ESIGI:
                    continue

                x1, y1, x2, y2 = map(
                    float,
                    box.xyxy[0],
                )

                yuz_kutusu = (
                    x1,
                    y1,
                    x2,
                    y2,
                    confidence,
                )

                # Düşük confidence yüzler x-track sistemine girer.
                yuz_kutulari_xtrack.append(yuz_kutusu)

                # Ön yolcu ve sürücü tarafında eski eşik korunur.
                if confidence >= self.conf:
                    yuz_kutulari_normal.append(yuz_kutusu)

                continue

            if label == self.KEMER_LABEL:
                # Kemer tarafında eski 0.25 eşik korunur.
                if confidence < self.conf:
                    continue

                kemer_var = True
                kemer_conf_bu_kare = max(
                    kemer_conf_bu_kare,
                    confidence,
                )
                continue

            # Sürücü eylemleri ve nesneler 0.25'te kalır.
            if confidence < self.conf:
                continue

            if label in self.SKIP_LABELS:
                continue

            kategori = self.KAT.get(label)

            if kategori is None:
                continue

            observations.append(
                Observation(
                    kind="event",
                    key=kategori,
                    value=label,
                    confidence=confidence,
                    t=t,
                )
            )

        # Kemer sinyalini video boyunca biriktir.
        if kemer_var:
            self._kemer_tum_conflar.append(
                (
                    t,
                    kemer_conf_bu_kare,
                )
            )

        if (
            kemer_var
            and kemer_conf_bu_kare
            >= self.KEMER_GORULME_ESIGI
        ):
            self._kemer_net_gorulme += 1

        # 0.10 ve üzeri yüzler yalnızca arka yolcu takibi için.
        xtrack_seat_info = analyze_seats(
            boxes=yuz_kutulari_xtrack,
            frame_w=w,
            frame_h=h,
            direksiyon_tarafi=self.DIREKSIYON_TARAFI,
        )

        # 0.25 ve üzeri yüzler ön yolcu ve sürücü için.
        normal_seat_info = analyze_seats(
            boxes=yuz_kutulari_normal,
            frame_w=w,
            frame_h=h,
            direksiyon_tarafi=self.DIREKSIYON_TARAFI,
        )

        # Ön yolcu kare bazlı ve 0.25 eşikte kalır.
        if normal_seat_info["on_yolcu"]:
            on_yolcu_conf = normal_seat_info[
                "on_yolcu_conf"
            ]

            if on_yolcu_conf is not None:
                observations.append(
                    Observation(
                        kind="event",
                        key="yolcular",
                        value="on_koltuk",
                        confidence=float(on_yolcu_conf),
                        t=t,
                    )
                )

        # Arka yolcular 0.10 ve üzeri yüzlerle takip edilir.
        arka_label, arka_conf = self._arka_sayac.update(
            t=t,
            rear_candidates=xtrack_seat_info[
                "arka_adaylari"
            ],
        )

        if xtrack_seat_info["arka_adaylari"]:
            aday_ozeti = [
                (
                    round(candidate["x_norm"], 3),
                    round(candidate["confidence"], 3),
                )
                for candidate
                in xtrack_seat_info["arka_adaylari"]
            ]

            print(
                f"[ARKA X DEBUG] t={t:.2f} | "
                f"adaylar={aday_ozeti} | "
                f"izler={self._arka_sayac.debug_state(t)} | "
                f"sonuc={arka_label}"
            )

        if (
            arka_label is not None
            and arka_conf is not None
        ):
            observations.append(
                Observation(
                    kind="event",
                    key="yolcular",
                    value=arka_label,
                    confidence=float(arka_conf),
                    t=t,
                )
            )

        # Kemer akışında eski 0.25 yüzleri kullanılır.
        s_conf = None

        if yuz_kutulari_normal:
            s_conf = surucu_conf(
                yuz_kutulari_normal,
                frame_w=w,
                direksiyon_tarafi=self.DIREKSIYON_TARAFI,
            )

        if s_conf is not None and not kemer_var:
            self._ihlal_adaylari.append(
                (
                    t,
                    s_conf,
                )
            )

        return observations

    def finalize(self):
        """Video sonunda kemer adayları için mevcut kararı uygular."""

        confs = [
            confidence
            for _, confidence in self._kemer_tum_conflar
        ]

        print(
            "[KEMER DEBUG] "
            f"Kemer toplam {len(confs)} karede goruldu"
        )

        if confs:
            confs_sorted = sorted(
                confs,
                reverse=True,
            )

            print(
                "[KEMER DEBUG] En yuksek 10 conf: "
                f"{[round(c, 3) for c in confs_sorted[:10]]}"
            )

            print(
                "[KEMER DEBUG] "
                f"max={max(confs):.3f} "
                f"ort={sum(confs) / len(confs):.3f} "
                f"min={min(confs):.3f}"
            )

            for esik in [
                0.30,
                0.40,
                0.50,
                0.60,
            ]:
                sayi = sum(
                    1
                    for confidence in confs
                    if confidence >= esik
                )

                print(
                    "[KEMER DEBUG] "
                    f"conf>={esik}: {sayi} kare"
                )

        print(
            "[KEMER DEBUG] "
            f"Ihlal adayi sayisi: "
            f"{len(self._ihlal_adaylari)}"
        )

        print(
            "[KEMER DEBUG] "
            f"KEMER_GORULME_ESIGI="
            f"{self.KEMER_GORULME_ESIGI}, "
            f"net gorulme={self._kemer_net_gorulme}, "
            f"MIN={self.KEMER_MIN_GORULME}"
        )

        surucu_kemer_takiyor = (
            self._kemer_net_gorulme
            >= self.KEMER_MIN_GORULME
        )

        if surucu_kemer_takiyor:
            return []

        return [
            Observation(
                kind="event",
                key="sofor_eylemi",
                value="emniyet_kemeri_ihlali",
                confidence=confidence,
                t=t,
            )
            for t, confidence in self._ihlal_adaylari
        ]
