"""
seat_position.py — Yolcu SAYIMI tabanli koltuk atama
====================================================
YENI MANTIK (yarisma netlestirmesi):
  - arka_koltuk_1 = arka koltukta 1 yolcu
  - arka_koltuk_2 = arka koltukta 2 yolcu   (POZISYON DEGIL, SAYI)
  - on_koltuk     = SURUCU DISINDA on yolcu var

Yuzler geometriyle on/arka ayrilir, surucu belirlenir, sonra SAYILIR.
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
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> List[str]:
    """
    Bu KAREDEKI yolcu etiketlerini doner: ["on_koltuk", "arka_koltuk_2"] gibi.
    Bos liste = raporlanacak yolcu yok (or. sadece surucu var).
    """
    n = len(boxes)
    if n == 0:
        return []

    idx = list(range(n))
    alanlar = [_alan(boxes[i]) for i in idx]
    merkezler = [_merkez_x(boxes[i]) for i in idx]
    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    # 1) ON / ARKA ayrimi: boyuta gore (buyuk=on, kucuk=arka)
    on_idx = [i for i in idx if alanlar[i] >= on_arka_oran * max_alan]
    arka_idx = [i for i in idx if i not in on_idx]

    # ON en fazla 2; fazlasi arkaya
    if len(on_idx) > 2:
        on_sirali = sorted(on_idx, key=lambda i: alanlar[i], reverse=True)
        arka_idx += on_sirali[2:]
        on_idx = on_sirali[:2]

    # 2) SURUCU: on siradan direksiyon tarafinin ucundaki
    surucu_idx = None
    if on_idx:
        if direksiyon_tarafi == "sag":
            surucu_idx = max(on_idx, key=lambda i: merkezler[i])
        else:
            surucu_idx = min(on_idx, key=lambda i: merkezler[i])

    labels = []

    # 3) ON KOLTUK: surucu DISINDA on yolcu var mi?
    on_yolcu_sayisi = len([i for i in on_idx if i != surucu_idx])
    if on_yolcu_sayisi >= 1:
        labels.append("on_koltuk")

    # 4) ARKA: SAY (arka_koltuk_3 YOK -> max 2)
    arka_sayisi = min(len(arka_idx), 2)
    if arka_sayisi == 1:
        labels.append("arka_koltuk_1")
    elif arka_sayisi >= 2:
        labels.append("arka_koltuk_2")

    return labels


def surucu_conf(
    boxes: List[Tuple[float, float, float, float, float]],
    frame_w: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> float:
    """Bu karede surucu tespit edildiyse guven skorunu, yoksa None doner (kemer icin)."""
    n = len(boxes)
    if n == 0:
        return None
    idx = list(range(n))
    alanlar = [_alan(boxes[i]) for i in idx]
    merkezler = [_merkez_x(boxes[i]) for i in idx]
    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0
    on_idx = [i for i in idx if alanlar[i] >= on_arka_oran * max_alan]
    if len(on_idx) > 2:
        on_idx = sorted(on_idx, key=lambda i: alanlar[i], reverse=True)[:2]
    if not on_idx:
        return None
    if direksiyon_tarafi == "sag":
        s = max(on_idx, key=lambda i: merkezler[i])
    else:
        s = min(on_idx, key=lambda i: merkezler[i])
    return boxes[s][4]


if __name__ == "__main__":
    W = 1280
    tests = {
        "sadece surucu": [(900,200,1050,400,0.95)],
        "surucu+on yolcu": [(900,200,1050,400,0.95),(500,210,640,410,0.93)],
        "surucu+arkada 2": [(900,200,1050,400,0.95),(560,150,630,250,0.78),(850,150,930,250,0.80)],
        "surucu+on+arka2": [(900,200,1050,400,0.95),(500,210,640,410,0.93),(560,150,630,250,0.78),(850,150,930,250,0.80)],
        "arkada 3": [(900,200,1050,400,0.95),(560,150,630,250,0.78),(700,150,770,250,0.75),(850,150,930,250,0.80)],
    }
    for ad, boxes in tests.items():
        print(f"{ad:20s} -> {assign_seats(boxes, W, 'sag')}")
