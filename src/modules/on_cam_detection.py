import os

from src.common import (
    BaseModule,
    Observation,
    get_model_name,
    normalize_text,
)
from src.seat_position import (
    RearSeatTwoPassengerTracker,
    assign_seats,
    extract_rear_candidates,
    surucu_conf,
)


class OnCamDetectionModule(BaseModule):
    """
    Yusuf'un kare-bazlı yolcu sayımı korunur.

    Ek olarak:
      - düşük confidence yüzler yalnızca arka yolcu takibine girer
      - aynı karedeki yakın yüz kutuları tekilleştirilir
      - farklı karelerdeki uzak iki arka yüz arka_koltuk_2 desteği verir
    """

    name = "on_cam_tespit"
    region = "on_cam"
    DIREKSIYON_TARAFI = "sag"

    KEMER_GORULME_ESIGI = 0.30
    KEMER_MIN_GORULME = 2

    NORMAL_CONF_ESIGI = 0.25
    YUZ_TAKIP_CONF_ESIGI = 0.10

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

    def __init__(
        self,
        detector_path: str,
        conf: float = 0.25,
    ):
        from ultralytics import YOLO

        if not os.path.exists(detector_path):
            raise FileNotFoundError(
                f"on_cam modeli bulunamadı: {detector_path}"
            )

        self.detector = YOLO(detector_path)

        # Pipeline dışarıdan farklı değer vermedikçe Yusuf eşiği 0.25'tir.
        self.conf = max(float(conf), self.NORMAL_CONF_ESIGI)

        self._kemer_net_gorulme = 0
        self._ihlal_adaylari = []
        self._kemer_tum_conflar = []

        # Yalnızca arka_koltuk_2 desteği üretir.
        self._arka_iki_takip = RearSeatTwoPassengerTracker(
            min_conf=self.YUZ_TAKIP_CONF_ESIGI,
            normal_conf=self.NORMAL_CONF_ESIGI,
            repeat_peak_conf=0.15,
            min_hits=2,
            hit_window=1.5,
            pending_memory_seconds=3.0,
            confirmed_memory_seconds=5.0,
            match_distance=0.15,
            separate_distance=0.25,
            strong_single_conf=0.65,
            max_tracks=6,
        )

    def normalize_label(self, label):
        label = normalize_text(label)
        return self.LABEL_MAP.get(label, label)

    def run(self, crop, t):
        observations = []
        h, w = crop.shape[:2]

        # 0.10'dan başlayan kutular alınır.
        # Sınıf bazlı gerçek filtre aşağıda uygulanır.
        result = self.detector(
            crop,
            conf=self.YUZ_TAKIP_CONF_ESIGI,
            verbose=False,
        )[0]

        # Yusuf'un normal sayımı ve sürücü/kemer mantığı.
        normal_yuz_kutulari = []

        # Düşük güvenli yüzler dahil; yalnızca zamansal arka takipte.
        tum_yuz_kutulari = []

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
                x1, y1, x2, y2 = map(
                    float,
                    box.xyxy[0],
                )
                face_box = (
                    x1,
                    y1,
                    x2,
                    y2,
                    confidence,
                )

                tum_yuz_kutulari.append(face_box)

                if confidence >= self.conf:
                    normal_yuz_kutulari.append(face_box)

                continue

            if label == self.KEMER_LABEL:
                if confidence < self.conf:
                    continue

                kemer_var = True
                kemer_conf_bu_kare = max(
                    kemer_conf_bu_kare,
                    confidence,
                )
                continue

            # Sürücü eylemleri ve nesneler Yusuf'taki 0.25 eşiğinde kalır.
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

        # Kemer davranışı aynen korunur.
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

        # 1) Yusuf'un kare-bazlı sayım sonucu.
        yusuf_labels = assign_seats(
            boxes=normal_yuz_kutulari,
            frame_w=w,
            direksiyon_tarafi=self.DIREKSIYON_TARAFI,
        )

        # 2) Düşük güvenli yüzler dahil arka adayları çıkar.
        rear_candidates = extract_rear_candidates(
            boxes=tum_yuz_kutulari,
            frame_w=w,
            frame_h=h,
            direksiyon_tarafi=self.DIREKSIYON_TARAFI,
            dedup_x_distance=0.10,
        )

        temporal_two, temporal_conf = (
            self._arka_iki_takip.update(
                t=t,
                rear_candidates=rear_candidates,
            )
        )

        final_labels = list(yusuf_labels)

        # Zamansal kanıt iki yolcu diyorsa arka_koltuk_1 yerine arka_koltuk_2.
        if temporal_two:
            final_labels = [
                label
                for label in final_labels
                if label != "arka_koltuk_1"
            ]

            if "arka_koltuk_2" not in final_labels:
                final_labels.append("arka_koltuk_2")

        normal_conf = max(
            (
                box[4]
                for box in normal_yuz_kutulari
            ),
            default=0.0,
        )

        for label in final_labels:
            if (
                label == "arka_koltuk_2"
                and temporal_two
                and temporal_conf is not None
            ):
                output_conf = float(temporal_conf)
            else:
                output_conf = float(normal_conf)

            observations.append(
                Observation(
                    kind="event",
                    key="yolcular",
                    value=label,
                    confidence=output_conf,
                    t=t,
                )
            )

        if rear_candidates or temporal_two:
            candidate_summary = [
                (
                    round(candidate["x_norm"], 3),
                    round(candidate["confidence"], 3),
                )
                for candidate in rear_candidates
            ]

            print(
                f"[ARKA HIBRIT DEBUG] t={t:.2f} | "
                f"yusuf={yusuf_labels} | "
                f"adaylar={candidate_summary} | "
                f"izler={self._arka_iki_takip.debug_state(t)} | "
                f"temporal_two={temporal_two} | "
                f"final={final_labels}"
            )

        s_conf = surucu_conf(
            boxes=normal_yuz_kutulari,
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
        """Video sonunda Yusuf'un mevcut kemer kararını uygular."""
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
