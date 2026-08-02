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
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> List[Dict]:

    n = len(boxes)
    if n == 0:
        return []
    if n == 1:
        return [{"koltuk": "on_koltuk", "surucu": True}]

    idx = list(range(n))
    alanlar = [_alan(boxes[i]) for i in idx]
    merkezler = [_merkez_x(boxes[i]) for i in idx]
    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    # --- 1) ON / ARKA ayrimi: BOYUTA gore ---
    on_idx = [i for i in idx if alanlar[i] >= on_arka_oran * max_alan]
    arka_idx = [i for i in idx if i not in on_idx]

    # ON en fazla 2 (surucu + on yolcu); fazlasi en buyuk 2 ile sinirli, gerisi arkaya
    if len(on_idx) > 2:
        on_sirali = sorted(on_idx, key=lambda i: alanlar[i], reverse=True)
        arka_idx += on_sirali[2:]
        on_idx = on_sirali[:2]

    sonuc = [{"koltuk": None, "surucu": False} for _ in range(n)]

    # --- 2) SURUCU: on siradan direksiyon tarafinin ucundaki ---
    if direksiyon_tarafi == "sag":
        surucu_i = max(on_idx, key=lambda i: merkezler[i])
    else:
        surucu_i = min(on_idx, key=lambda i: merkezler[i])

    # --- 3) ON sira: hepsi on_koltuk ---
    for i in on_idx:
        sonuc[i] = {"koltuk": "on_koltuk", "surucu": (i == surucu_i)}

    # --- 4) ARKA sira: SEMA GEREGI en fazla 2 ---
    #   arka_koltuk_1 = on yolcunun arkasi (surucu tarafindan UZAK)
    #   arka_koltuk_2 = surucunun arkasi    (surucu tarafina YAKIN)
    # Fazla arka aday varsa, en BUYUK (kameraya yakin, en guvenilir) 2'sini al.
    if len(arka_idx) > 2:
        arka_idx = sorted(arka_idx, key=lambda i: alanlar[i], reverse=True)[:2]

    # secilen arka kutularini yanal konuma gore numaralandir
    if direksiyon_tarafi == "sag":
        arka_sirali = sorted(arka_idx, key=lambda i: merkezler[i])           # soldan saga: sol=1, sag=2
    else:
        arka_sirali = sorted(arka_idx, key=lambda i: merkezler[i], reverse=True)  # sagdan sola

    for sira, i in enumerate(arka_sirali, start=1):
        sonuc[i] = {"koltuk": f"arka_koltuk_{sira}", "surucu": False}

    # geri kalan kutular koltuk=None (semaya sigmadi) -> cagiran taraf raporlamaz
    return sonuc


if __name__ == "__main__":
    W = 1280
    # 5 yuz: 2 on + 3 arka aday -> arka SADECE 2 olmali, 3.su None
    test = [
        (900,200,1050,400,0.95),  # on-sag -> surucu
        (500,210,640,410,0.93),   # on-sol -> on yolcu
        (560,150,630,250,0.78),   # arka-sol  (buyuk)  -> arka_koltuk_1
        (850,150,930,250,0.80),   # arka-sag  (buyuk)  -> arka_koltuk_2
        (700,160,740,210,0.50),   # arka-orta (kucuk)  -> None (semaya sigmadi)
    ]
    for b,r in zip(test, assign_seats(test, W, "sag")):
        print(f"merkez_x={_merkez_x(b):6.0f} alan={_alan(b):8.0f} -> {r}")