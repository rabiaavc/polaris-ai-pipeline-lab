"""
seat_position.py — Zamansal yolcu sayımı için koltuk analizi
============================================================

Yarışma etiketleri:
  - on_koltuk     = sürücü dışında ön yolcu var
  - arka_koltuk_1 = arka koltukta 1 yolcu var
  - arka_koltuk_2 = arka koltukta 2 yolcu var

Önemli fark:
  Bu dosya arka_koltuk_1 / arka_koltuk_2 sonucunu yalnızca
  tek kareden üretmez.

  Önce fiziksel kanıt üretir:
    - arka_sol
    - arka_sag

  Sonra RearSeatTemporalCounter bu bölgeleri zaman boyunca
  hatırlayarak kişi sayısını oluşturur.
"""

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple


Box = Tuple[float, float, float, float, float]


def _merkez_x(box: Box) -> float:
    """Bounding box yatay merkezini döndürür."""
    return (box[0] + box[2]) / 2.0


def _alan(box: Box) -> float:
    """Bounding box alanını döndürür."""
    genislik = max(0.0, box[2] - box[0])
    yukseklik = max(0.0, box[3] - box[1])

    return genislik * yukseklik


def _arka_bolge(box: Box, frame_w: int) -> str:
    """
    Arka yüzün fiziksel olarak görüntünün hangi tarafında
    olduğunu belirler.

    Bunlar yarışma etiketi değildir.
    Yalnızca geçici iç durumdur.
    """
    merkez_x = _merkez_x(box)

    if merkez_x < frame_w / 2.0:
        return "sol"

    return "sag"


def analyze_seats(
    boxes: List[Box],
    frame_w: int,
    frame_h: Optional[int] = None,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
    on_min_alan_orani: float = 0.02,
) -> Dict:
    """
    Bir karedeki yüzleri analiz eder.

    Dönen yapı örneği:

    {
        "on_yolcu": True,
        "on_yolcu_conf": 0.85,
        "arka_adaylari": {
            "sol": 0.78,
            "sag": 0.82,
        },
        "arka_kutu_sayisi": 2,
        "surucu_conf": 0.94,
    }

    arka_adaylari doğrudan yarışma sonucu değildir.
    Zamansal sayaca gönderilecek fiziksel kanıttır.
    """

    result = {
        "on_yolcu": False,
        "on_yolcu_conf": None,
        "arka_adaylari": {},
        "arka_kutu_sayisi": 0,
        "surucu_conf": None,
    }

    n = len(boxes)

    if n == 0:
        return result

    alanlar = [_alan(box) for box in boxes]
    merkezler = [_merkez_x(box) for box in boxes]

    # ---------------------------------------------------------
    # TEK YÜZ
    # ---------------------------------------------------------
    # Tek yüz görüldüğünde başka yüzlerle büyüklük
    # karşılaştırması yapılamaz.
    #
    # Küçük tek yüz hemen arka_koltuk_1 yapılmaz.
    # Yalnızca zamansal sayaca "arka bölge adayı" gönderilir.
    if n == 1 and frame_h is not None:
        goruntu_alani = max(
            1.0,
            float(frame_w) * float(frame_h),
        )

        yuz_alan_orani = alanlar[0] / goruntu_alani

        if yuz_alan_orani < on_min_alan_orani:
            bolge = _arka_bolge(boxes[0], frame_w)

            result["arka_adaylari"][bolge] = float(boxes[0][4])
            result["arka_kutu_sayisi"] = 1

            return result

        # Büyük tek yüz sürücü kabul edilir.
        result["surucu_conf"] = float(boxes[0][4])

        return result

    # ---------------------------------------------------------
    # BİRDEN FAZLA YÜZ: ÖN / ARKA AYRIMI
    # ---------------------------------------------------------
    idx = list(range(n))
    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    on_idx = [
        i
        for i in idx
        if alanlar[i] >= on_arka_oran * max_alan
    ]

    arka_idx = [
        i
        for i in idx
        if i not in on_idx
    ]

    # Ön sırada en fazla sürücü ve bir ön yolcu bulunur.
    if len(on_idx) > 2:
        on_sirali = sorted(
            on_idx,
            key=lambda i: alanlar[i],
            reverse=True,
        )

        arka_idx += on_sirali[2:]
        on_idx = on_sirali[:2]

    # ---------------------------------------------------------
    # SÜRÜCÜ
    # ---------------------------------------------------------
    surucu_idx = None

    if on_idx:
        if direksiyon_tarafi == "sag":
            surucu_idx = max(
                on_idx,
                key=lambda i: merkezler[i],
            )
        else:
            surucu_idx = min(
                on_idx,
                key=lambda i: merkezler[i],
            )

        result["surucu_conf"] = float(
            boxes[surucu_idx][4]
        )

    # ---------------------------------------------------------
    # ÖN YOLCU
    # ---------------------------------------------------------
    on_yolcu_idx = [
        i
        for i in on_idx
        if i != surucu_idx
    ]

    if on_yolcu_idx:
        result["on_yolcu"] = True
        result["on_yolcu_conf"] = max(
            float(boxes[i][4])
            for i in on_yolcu_idx
        )

    # ---------------------------------------------------------
    # ARKA FİZİKSEL BÖLGELER
    # ---------------------------------------------------------
    result["arka_kutu_sayisi"] = len(arka_idx)

    for i in arka_idx:
        bolge = _arka_bolge(
            boxes[i],
            frame_w,
        )

        conf = float(boxes[i][4])

        # Aynı bölgede birden fazla kutu oluşursa
        # en güvenli olanı kullan.
        eski_conf = result["arka_adaylari"].get(
            bolge,
            0.0,
        )

        result["arka_adaylari"][bolge] = max(
            eski_conf,
            conf,
        )

    return result


def assign_seats(
    boxes: List[Box],
    frame_w: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> List[str]:
    """
    Eski çağrılarla uyumluluk için kare bazlı sayım.

    Yeni OnCamDetectionModule bu fonksiyonu kullanmayacak.
    Zamansal sayım için analyze_seats kullanılacak.
    """

    seat_info = analyze_seats(
        boxes=boxes,
        frame_w=frame_w,
        frame_h=None,
        direksiyon_tarafi=direksiyon_tarafi,
        on_arka_oran=on_arka_oran,
    )

    labels = []

    if seat_info["on_yolcu"]:
        labels.append("on_koltuk")

    arka_sayisi = min(
        int(seat_info["arka_kutu_sayisi"]),
        2,
    )

    if arka_sayisi == 1:
        labels.append("arka_koltuk_1")

    elif arka_sayisi >= 2:
        labels.append("arka_koltuk_2")

    return labels


def surucu_conf(
    boxes: List[Box],
    frame_w: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> Optional[float]:
    """
    Mevcut kemer deneyinin davranışını değiştirmemek için
    arkadaşının sürücü bulma mantığını korur.
    """

    n = len(boxes)

    if n == 0:
        return None

    idx = list(range(n))
    alanlar = [_alan(boxes[i]) for i in idx]
    merkezler = [_merkez_x(boxes[i]) for i in idx]

    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    on_idx = [
        i
        for i in idx
        if alanlar[i] >= on_arka_oran * max_alan
    ]

    if len(on_idx) > 2:
        on_idx = sorted(
            on_idx,
            key=lambda i: alanlar[i],
            reverse=True,
        )[:2]

    if not on_idx:
        return None

    if direksiyon_tarafi == "sag":
        surucu_idx = max(
            on_idx,
            key=lambda i: merkezler[i],
        )
    else:
        surucu_idx = min(
            on_idx,
            key=lambda i: merkezler[i],
        )

    return float(boxes[surucu_idx][4])


class RearSeatTemporalCounter:
    """
    Arka-sol ve arka-sağ bölgelerini zaman içinde hatırlar.

    Kurallar:
      1. Bir bölge tek karede görülünce hemen kabul edilmez.
      2. hit_window içinde min_hits kez görülmesi gerekir.
      3. Onaylanan bölge memory_seconds boyunca hatırlanır.
      4. İki farklı bölge onaylıysa arka_koltuk_2 üretilir.
      5. Yalnız bir bölge varsa kısa süre ikinci kişi beklenir.
    """

    REGIONS = ("sol", "sag")

    def __init__(
        self,
        min_hits: int = 2,
        hit_window: float = 1.5,
        memory_seconds: float = 5.0,
        single_wait_seconds: float = 1.5,
        min_conf: float = 0.25,
    ):
        self.min_hits = min_hits
        self.hit_window = hit_window
        self.memory_seconds = memory_seconds
        self.single_wait_seconds = single_wait_seconds
        self.min_conf = min_conf

        self._hits: Dict[
            str,
            Deque[Tuple[float, float]],
        ] = {
            "sol": deque(),
            "sag": deque(),
        }

        self._confirmed_until = {
            "sol": -1.0,
            "sag": -1.0,
        }

        self._confirmed_since = {
            "sol": None,
            "sag": None,
        }

        self._confirmed_conf = {
            "sol": 0.0,
            "sag": 0.0,
        }

    def _remove_old_hits(
        self,
        region: str,
        t: float,
    ) -> None:
        while self._hits[region]:
            hit_t, _ = self._hits[region][0]

            if t - hit_t <= self.hit_window:
                break

            self._hits[region].popleft()

    def reset(self) -> None:
        """Yeni video veya yeni sahne için hafızayı temizler."""
        for region in self.REGIONS:
            self._hits[region].clear()
            self._confirmed_until[region] = -1.0
            self._confirmed_since[region] = None
            self._confirmed_conf[region] = 0.0

    def update(
        self,
        t: float,
        rear_candidates: Dict[str, float],
    ) -> Tuple[Optional[str], Optional[float]]:
        """
        Bu karede görülen arka bölgeleri hafızaya ekler.

        Dönen değer:
          (None, None)
          ("arka_koltuk_1", confidence)
          ("arka_koltuk_2", confidence)
        """

        # Eski tekil tespitleri temizle.
        for region in self.REGIONS:
            self._remove_old_hits(region, t)

        # Bu karede aynı bölgeden yalnızca en iyi confidence gelir.
        for region, confidence in rear_candidates.items():
            if region not in self.REGIONS:
                continue

            confidence = float(confidence)

            if confidence < self.min_conf:
                continue

            self._hits[region].append(
                (float(t), confidence)
            )

            self._remove_old_hits(region, t)

            # Aynı bölge yeterli sayıda görülünce onayla.
            if len(self._hits[region]) >= self.min_hits:
                was_active = (
                    self._confirmed_until[region] >= t
                )

                if not was_active:
                    # Bölgenin ilk doğrulanmış serisinin başlangıcı.
                    self._confirmed_since[region] = (
                        self._hits[region][0][0]
                    )

                self._confirmed_until[region] = (
                    t + self.memory_seconds
                )

                self._confirmed_conf[region] = max(
                    conf
                    for _, conf in self._hits[region]
                )

        # Süresi biten bölgeleri pasif hale getir.
        for region in self.REGIONS:
            if self._confirmed_until[region] < t:
                self._confirmed_since[region] = None
                self._confirmed_conf[region] = 0.0

        active_regions = [
            region
            for region in self.REGIONS
            if self._confirmed_until[region] >= t
        ]

        # İki farklı fiziksel arka bölge zaman içinde doğrulandı.
        if len(active_regions) >= 2:
            confidence = min(
                self._confirmed_conf[region]
                for region in active_regions
            )

            return "arka_koltuk_2", confidence

        # Yalnızca bir arka bölge doğrulandı.
        if len(active_regions) == 1:
            region = active_regions[0]
            confirmed_since = self._confirmed_since[region]

            # İkinci kişinin biraz sonra görünme ihtimali için
            # arka_koltuk_1 hemen üretilmez.
            if (
                confirmed_since is not None
                and t - confirmed_since
                >= self.single_wait_seconds
            ):
                return (
                    "arka_koltuk_1",
                    self._confirmed_conf[region],
                )

        return None, None


if __name__ == "__main__":
    counter = RearSeatTemporalCounter(
        min_hits=2,
        hit_window=1.5,
        memory_seconds=5.0,
        single_wait_seconds=1.5,
    )

    test_sequence = [
        # Sol arka kişi iki kez görülüyor ve doğrulanıyor.
        (5.00, {"sol": 0.80}),
        (5.25, {"sol": 0.82}),

        # Kısa süre hiç kimse görünmüyor.
        (5.50, {}),
        (6.00, {}),

        # İkinci kişi daha sonra sağda görülüyor.
        (6.50, {"sag": 0.78}),
        (6.75, {"sag": 0.81}),
        (7.00, {}),
    ]

    for t, candidates in test_sequence:
        label, confidence = counter.update(
            t=t,
            rear_candidates=candidates,
        )

        print(
            f"{t:>5.2f} | "
            f"{str(candidates):<30} | "
            f"{label} | {confidence}"
        )