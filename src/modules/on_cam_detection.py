import os
import numpy as np

from src.common import (
    BaseModule,
    Observation,
    normalize_text,
    get_model_name,
)

from src.seat_position import (
    RearSeatTemporalCounter,
    analyze_seats,
    surucu_conf,
)


class OnCamDetectionModule(BaseModule):
    """
    On Cam modeli:

    - Sürücü davranışlarını tespit eder.
    - Araç içindeki nesneleri tespit eder.
    - Yolcu yüzlerini tespit eder.
    - Ön yolcuyu kare bazlı belirler.
    - Arka-sol ve arka-sağ yolcuları zaman içinde hatırlayarak
      arka yolcu sayısını üretir.
    - Emniyet kemeri sinyalini video boyunca değerlendirir.

    YOLCU ETİKETLERİ:

      on_koltuk:
        Sürücü dışında ön koltukta yolcu var.

      arka_koltuk_1:
        Arka koltukta bir yolcu var.

      arka_koltuk_2:
        Arka koltukta iki yolcu var.

    Arka yolcuların aynı karede birlikte görünmesi gerekmez.
    Arka-sol ve arka-sağ bölgeleri zamansal hafızada tutulur.
    """

    name = "on_cam_tespit"
    region = "on_cam"

    DIREKSIYON_TARAFI = "sag"

    # ---------------------------------------------------------
    # Kemer karar parametreleri
    # ---------------------------------------------------------

    KEMER_GORULME_ESIGI = 0.35
    KEMER_MIN_GORULME = 1

    # ---------------------------------------------------------
    # Model etiketlerinin yarışma kategorileri
    # ---------------------------------------------------------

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

    SKIP_LABELS = {
        "normal",
        "yok",
    }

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
        self.conf = conf

        # -----------------------------------------------------
        # Kemer için video boyunca tutulan durumlar
        # -----------------------------------------------------

        self._kemer_net_gorulme = 0
        self._ihlal_adaylari = []
        self._kemer_tum_conflar = []

        # -----------------------------------------------------
        # Arka yolcu zamansal hafızası
        # -----------------------------------------------------
        #
        # min_hits:
        #   Bir fiziksel bölgenin doğrulanması için gereken
        #   minimum tespit sayısı.
        #
        # hit_window:
        #   Bu tespitlerin kaç saniyelik aralıkta olması gerektiği.
        #
        # memory_seconds:
        #   Doğrulanan arka bölgenin kaç saniye hatırlanacağı.
        #
        # single_wait_seconds:
        #   Bir kişi doğrulandığında ikinci kişinin biraz sonra
        #   görünmesi için beklenecek süre.
        #
        self._arka_sayac = RearSeatTemporalCounter(
            min_hits=2,
            hit_window=1.5,
            memory_seconds=5.0,
            single_wait_seconds=1.5,
            min_conf=self.conf,
        )

    def normalize_label(self, label):
        label = normalize_text(label)

        return self.LABEL_MAP.get(
            label,
            label,
        )

    def run(self, crop, t):
        observations = []

        h, w = crop.shape[:2]

        result = self.detector(
            crop,
            conf=self.conf,
            verbose=False,
        )[0]

        yuz_kutulari = []

        kemer_var = False
        kemer_conf_bu_kare = 0.0

        # -----------------------------------------------------
        # Model kutularını işle
        # -----------------------------------------------------

        for box in result.boxes:
            raw_label = get_model_name(
                self.detector,
                int(box.cls),
            )

            label = self.normalize_label(raw_label)
            conf = float(box.conf)

            # -------------------------------------------------
            # Yolcu yüzü
            # -------------------------------------------------

            if label == self.YUZ_LABEL:
                x1, y1, x2, y2 = map(
                    float,
                    box.xyxy[0],
                )

                yuz_kutulari.append(
                    (
                        x1,
                        y1,
                        x2,
                        y2,
                        conf,
                    )
                )

                continue

            # -------------------------------------------------
            # Emniyet kemeri
            # -------------------------------------------------

            if label == self.KEMER_LABEL:
                kemer_var = True

                kemer_conf_bu_kare = max(
                    kemer_conf_bu_kare,
                    conf,
                )

                continue

            # -------------------------------------------------
            # Kullanılmayan sınıflar
            # -------------------------------------------------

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
                    confidence=conf,
                    t=t,
                )
            )

        # -----------------------------------------------------
        # Kemer sinyalini video boyunca biriktir
        # -----------------------------------------------------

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

        # -----------------------------------------------------
        # KOLTUK ANALİZİ
        # -----------------------------------------------------
        #
        # analyze_seats:
        #   - Ön yolcuyu belirler.
        #   - Arka yüzleri fiziksel sol/sağ bölgelere ayırır.
        #
        # RearSeatTemporalCounter:
        #   - Bu bölgeleri farklı karelerde de hatırlar.
        #   - Bir bölge varsa arka_koltuk_1 üretir.
        #   - İki farklı bölge varsa arka_koltuk_2 üretir.
        #

        seat_info = analyze_seats(
            boxes=yuz_kutulari,
            frame_w=w,
            frame_h=h,
            direksiyon_tarafi=self.DIREKSIYON_TARAFI,
        )
        if seat_info["arka_adaylari"]:
                print(
            f"[ARKA DEBUG] "
            f"t={t:.2f} | "
            f"adaylar={seat_info['arka_adaylari']} | "
            f"kutular={[(round((b[0] + b[2]) / 2, 1), round(b[4], 3)) for b in yuz_kutulari]}"
    )

        # -----------------------------------------------------
        # Ön yolcu
        # -----------------------------------------------------
        #
        # Ön yolcu, aynı karede sürücüden ayrılabildiği için
        # kare bazlı üretilmeye devam eder.
        #

        if seat_info["on_yolcu"]:
            on_yolcu_conf = seat_info["on_yolcu_conf"]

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

        # -----------------------------------------------------
        # Arka yolcu zamansal sayımı
        # -----------------------------------------------------

        arka_label, arka_conf = self._arka_sayac.update(
            t=t,
            rear_candidates=seat_info["arka_adaylari"],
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

        # -----------------------------------------------------
        # Sürücü güven skoru
        # -----------------------------------------------------
        #
        # Kemer davranışını değiştirmemek için mevcut
        # surucu_conf fonksiyonu kullanılmaya devam eder.
        #

        s_conf = None

        if yuz_kutulari:
            s_conf = surucu_conf(
                yuz_kutulari,
                frame_w=w,
                direksiyon_tarafi=self.DIREKSIYON_TARAFI,
            )

        # -----------------------------------------------------
        # Kemer ihlal adayını sakla
        # -----------------------------------------------------

        if (
            s_conf is not None
            and not kemer_var
        ):
            self._ihlal_adaylari.append(
                (
                    t,
                    s_conf,
                )
            )

        return observations

    def finalize(self):
        """
        Video sonunda çağrılır.

        Kemer video boyunca yeterince güvenli şekilde görülmüşse
        bütün kemer ihlali adayları silinir.

        Aksi durumda saklanan adaylar kemer ihlali olarak döndürülür.
        """

        # -----------------------------------------------------
        # Kemer debug bilgileri
        # -----------------------------------------------------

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
            f"net gorulme="
            f"{self._kemer_net_gorulme}, "
            f"MIN="
            f"{self.KEMER_MIN_GORULME}"
        )

        # -----------------------------------------------------
        # Kemer kararı
        # -----------------------------------------------------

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
                confidence=conf,
                t=t,
            )
            for t, conf in self._ihlal_adaylari
        ]