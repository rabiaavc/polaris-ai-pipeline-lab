"""
seat_position.py — Konumla doğrulanmış yolcu sayımı
===================================================

Yarışma etiketlerinin anlamı:
  - arka_koltuk_1 = arka koltukta 1 yolcu
  - arka_koltuk_2 = arka koltukta 2 yolcu
  - on_koltuk     = sürücü dışında ön yolcu var

Çalışma mantığı:
  1. Yüzler bounding box büyüklüğüne göre ön/arka ayrılır.
  2. Direksiyon tarafına göre sürücü belirlenir.
  3. Sürücü yolcu sayımından çıkarılır.
  4. Ön ve arka yolcular sayılarak yarışma etiketi üretilir.
  5. Yalnızca tek yüz görüldüğünde, yüzün tüm görüntüye oranı
     kullanılarak ön/arka kararı verilir.

KAMERA:
  Sürücü görüntüde SAĞDA:
  direksiyon_tarafi = "sag"
"""

from typing import List, Optional, Tuple


Box = Tuple[float, float, float, float, float]


def _merkez_x(box: Box) -> float:
    """Bounding box'ın yatay merkezini döndürür."""
    return (box[0] + box[2]) / 2.0


def _alan(box: Box) -> float:
    """Bounding box alanını döndürür."""
    genislik = max(0.0, box[2] - box[0])
    yukseklik = max(0.0, box[3] - box[1])

    return genislik * yukseklik


def assign_seats(
    boxes: List[Box],
    frame_w: int,
    frame_h: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
    on_min_alan_orani: float = 0.02,
) -> List[str]:
    """
    Bu karede raporlanacak yolcu etiketlerini döndürür.

    Örnek çıktılar:
      []                              -> yalnızca sürücü
      ["on_koltuk"]                   -> sürücü + ön yolcu
      ["arka_koltuk_1"]               -> bir arka yolcu
      ["arka_koltuk_2"]               -> iki arka yolcu
      ["on_koltuk", "arka_koltuk_2"]  -> ön yolcu + iki arka yolcu
    """

    n = len(boxes)

    if n == 0:
        return []

    # ---------------------------------------------------------
    # ÖZEL DURUM: Yalnızca tek yüz tespit edildi
    # ---------------------------------------------------------
    # Tek yüz olduğunda başka bir yüzle göreli büyüklük
    # karşılaştırması yapılamaz. Bu nedenle yüzün tüm görüntü
    # içinde kapladığı alan kullanılır.
    if n == 1:
        goruntu_alani = max(
            1.0,
            float(frame_w) * float(frame_h),
        )

        yuz_alan_orani = _alan(boxes[0]) / goruntu_alani

        # Büyük yüz ön sıradadır ve sürücü kabul edilir.
        # Sürücü yolcu olmadığı için etiket üretilmez.
        if yuz_alan_orani >= on_min_alan_orani:
            return []

        # Küçük yüz arka sıradaki tek yolcu kabul edilir.
        return ["arka_koltuk_1"]

    # ---------------------------------------------------------
    # BİRDEN FAZLA YÜZ: Geometrik ön/arka ayrımı
    # ---------------------------------------------------------
    idx = list(range(n))

    alanlar = [
        _alan(boxes[i])
        for i in idx
    ]

    merkezler = [
        _merkez_x(boxes[i])
        for i in idx
    ]

    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    # Büyük yüzler ön, küçük yüzler arka kabul edilir.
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

    # Ön sırada en fazla iki kişi olabilir:
    # sürücü + ön yolcu.
    #
    # Daha fazla büyük kutu varsa en büyük iki kutu ön sırada
    # bırakılır, diğerleri arka adaylarına aktarılır.
    if len(on_idx) > 2:
        on_sirali = sorted(
            on_idx,
            key=lambda i: alanlar[i],
            reverse=True,
        )

        arka_idx += on_sirali[2:]
        on_idx = on_sirali[:2]

    # ---------------------------------------------------------
    # Sürücüyü belirle
    # ---------------------------------------------------------
    surucu_idx: Optional[int] = None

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

    labels: List[str] = []

    # ---------------------------------------------------------
    # Ön yolcu sayımı
    # ---------------------------------------------------------
    # Sürücü ön sıradaki kişi sayımından çıkarılır.
    on_yolcu_sayisi = len(
        [
            i
            for i in on_idx
            if i != surucu_idx
        ]
    )

    if on_yolcu_sayisi >= 1:
        labels.append("on_koltuk")

    # ---------------------------------------------------------
    # Arka yolcu sayımı
    # ---------------------------------------------------------
    # Yarışma şemasında arka_koltuk_3 bulunmadığı için
    # en fazla iki arka yolcu raporlanır.
    arka_yolcu_sayisi = min(
        len(arka_idx),
        2,
    )

    if arka_yolcu_sayisi == 1:
        labels.append("arka_koltuk_1")

    elif arka_yolcu_sayisi >= 2:
        labels.append("arka_koltuk_2")

    return labels


def surucu_conf(
    boxes: List[Box],
    frame_w: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> Optional[float]:
    """
    Bu karede sürücü tespit edildiyse güven skorunu döndürür.

    Sürücü bulunamazsa None döndürür.

    Bu fonksiyon mevcut kemer deneyinin davranışını değiştirmemek
    için arkadaşının sürümündeki mantıkla korunmuştur.
    """

    n = len(boxes)

    if n == 0:
        return None

    idx = list(range(n))

    alanlar = [
        _alan(boxes[i])
        for i in idx
    ]

    merkezler = [
        _merkez_x(boxes[i])
        for i in idx
    ]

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


if __name__ == "__main__":
    W, H = 1280, 720

    tests = {
        "sadece surucu": [
            (900, 200, 1050, 400, 0.95),
        ],

        "surucu + on yolcu": [
            (900, 200, 1050, 400, 0.95),
            (500, 210, 640, 410, 0.93),
        ],

        "surucu + arkada 1": [
            (900, 200, 1050, 400, 0.95),
            (560, 150, 630, 250, 0.78),
        ],

        "surucu + arkada 2": [
            (900, 200, 1050, 400, 0.95),
            (560, 150, 630, 250, 0.78),
            (850, 150, 930, 250, 0.80),
        ],

        "surucu + on + arka 2": [
            (900, 200, 1050, 400, 0.95),
            (500, 210, 640, 410, 0.93),
            (560, 150, 630, 250, 0.78),
            (850, 150, 930, 250, 0.80),
        ],

        "arkada 3 aday": [
            (900, 200, 1050, 400, 0.95),
            (560, 150, 630, 250, 0.78),
            (700, 150, 770, 250, 0.75),
            (850, 150, 930, 250, 0.80),
        ],

        # Hibrit yaklaşım için özel testler
        "tek buyuk yuz": [
            (900, 200, 1050, 400, 0.95),
        ],

        "tek kucuk yuz": [
            (850, 150, 910, 240, 0.80),
        ],
    }

    for ad, test_boxes in tests.items():
        sonuc = assign_seats(
            test_boxes,
            frame_w=W,
            frame_h=H,
            direksiyon_tarafi="sag",
        )

        print(f"{ad:25s} -> {sonuc}")