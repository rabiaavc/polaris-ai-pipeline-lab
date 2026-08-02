"""
seat_position.py — Geometri tabanli koltuk/surucu atama modulu
================================================================
on_cam modeli herkesi tek 'yolcu_yuzu' sinifiyla tespit eder (kim oldugunu ayirt etmez).
Bu modul, yolcu_yuzu kutularini GEOMETRIK kurallarla koltuklara atarız:
  - on/arka ayrimi  -> YUZ BOYUTUNA gore (buyuk=on, kucuk=arka; perspektif)
  - surucu          -> on siradan DIREKSIYON TARAFININ ucundaki kutu
  - arka numaralama -> SURUCU TARAFINA gore

KAMERA: surucu goruntude SAGDA -> direksiyon_tarafi="sag".
"""
from typing import List, Tuple, Dict


def _merkez_x(box):
    return (box[0] + box[2]) / 2.0


def _alan(box):
    return max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))


def assign_seats(
    boxes: List[Tuple[float, float, float, float, float]],
    frame_w: int,
    frame_h: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
    on_min_alan_orani: float = 0.02,
) -> List[Dict]:
    n = len(boxes)
    if n == 0:
        return []

    crop_alani = max(1.0, float(frame_w) * float(frame_h))

    if n == 1:
        alan_orani = _alan(boxes[0]) / crop_alani
        if alan_orani >= on_min_alan_orani:
            return [{"koltuk": "on_koltuk", "surucu": True}]
        merkez_orta = frame_w / 2.0
        merkez_x = _merkez_x(boxes[0])
        surucu_tarafinda = (
            (merkez_x > merkez_orta) if direksiyon_tarafi == "sag"
            else (merkez_x < merkez_orta)
        )
        koltuk = "arka_koltuk_2" if surucu_tarafinda else "arka_koltuk_1"
        return [{"koltuk": koltuk, "surucu": False}]

    idx = list(range(n))
    alanlar = [_alan(boxes[i]) for i in idx]
    merkezler = [_merkez_x(boxes[i]) for i in idx]
    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    on_idx = [i for i in idx if alanlar[i] >= on_arka_oran * max_alan]
    arka_idx = [i for i in idx if i not in on_idx]

    if len(on_idx) > 2:
        on_sirali = sorted(on_idx, key=lambda i: alanlar[i], reverse=True)
        arka_idx += on_sirali[2:]
        on_idx = on_sirali[:2]

    sonuc = [{"koltuk": None, "surucu": False} for _ in range(n)]

    if direksiyon_tarafi == "sag":
        surucu_i = max(on_idx, key=lambda i: merkezler[i])
    else:
        surucu_i = min(on_idx, key=lambda i: merkezler[i])

    for i in on_idx:
        sonuc[i] = {"koltuk": "on_koltuk", "surucu": (i == surucu_i)}

    if len(arka_idx) > 2:
        arka_idx = sorted(arka_idx, key=lambda i: alanlar[i], reverse=True)[:2]

    if direksiyon_tarafi == "sag":
        arka_sirali = sorted(arka_idx, key=lambda i: merkezler[i])
    else:
        arka_sirali = sorted(arka_idx, key=lambda i: merkezler[i], reverse=True)

    for sira, i in enumerate(arka_sirali, start=1):
        sonuc[i] = {"koltuk": f"arka_koltuk_{sira}", "surucu": False}

    return sonuc


if __name__ == "__main__":
    W, H = 1280, 720

    test = [
        (900,200,1050,400,0.95),
        (500,210,640,410,0.93),
        (560,150,630,250,0.78),
        (850,150,930,250,0.80),
        (700,160,740,210,0.50),
    ]
    for b, r in zip(test, assign_seats(test, W, H, "sag")):
        print(f"merkez_x={_merkez_x(b):6.0f} alan={_alan(b):8.0f} -> {r}")

    tek_testler = [
        (900, 200, 1050, 400, 0.95),
        (900, 200, 950, 260, 0.80),
        (350, 200, 400, 260, 0.80),
    ]
    for b in tek_testler:
        r = assign_seats([b], W, H, "sag")[0]
        alan_orani = _alan(b) / (W * H)
        print(f"alan_orani={alan_orani:.4f} -> {r}")