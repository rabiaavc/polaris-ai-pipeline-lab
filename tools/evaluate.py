#!/usr/bin/env python3
"""
evaluate.py — results.json'i ground truth ile karsilastirir.

Kullanim:
    python evaluate.py results.json faz2_gt.json [--tol 2.0]

Eslesme kurali (hakem scriptinin muhtemel davranisi):
  - (kategori, etiket) ayni olmali
  - |t_pred - t_gt| <= tol
  - BIRE BIR: her GT en fazla 1 tahminle, her tahmin en fazla 1 GT ile eslesir
  - En yakin zaman farkindan baslayarak greedy eslestirme (Hungarian'a cok yakin sonuc)

Cikti: genel P/R/F1 + sinif bazinda kirilim + eslesmemis GT ve FP listesi.
"""
import json
import sys
import argparse
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def match(preds, gts, tol=2.0):
    """Greedy bire-bir eslestirme. Doner: (tp_ciftleri, eslesmemis_pred, eslesmemis_gt)"""
    aday = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if p["kategori"] != g["kategori"] or p["etiket"] != g["etiket"]:
                continue
            dt = abs(float(p["zaman_saniye"]) - float(g["zaman_saniye"]))
            if dt <= tol:
                aday.append((dt, i, j))
    aday.sort()

    kullanilan_p, kullanilan_g, ciftler = set(), set(), []
    for dt, i, j in aday:
        if i in kullanilan_p or j in kullanilan_g:
            continue
        kullanilan_p.add(i)
        kullanilan_g.add(j)
        ciftler.append((i, j, dt))

    fp = [i for i in range(len(preds)) if i not in kullanilan_p]
    fn = [j for j in range(len(gts)) if j not in kullanilan_g]
    return ciftler, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("gt")
    ap.add_argument("--tol", type=float, default=2.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    res, gt = load(args.results), load(args.gt)
    preds, gts = res.get("tespitler", []), gt.get("tespitler", [])

    ciftler, fp_idx, fn_idx = match(preds, gts, args.tol)
    tp = len(ciftler)
    P, R, F1 = prf(tp, len(fp_idx), len(fn_idx))

    print("=" * 62)
    print(f"TESPITLER   TP={tp}  FP={len(fp_idx)}  FN={len(fn_idx)}   "
          f"(tahmin={len(preds)}, gt={len(gts)}, tol=±{args.tol}s)")
    print(f"Precision={P:.3f}  Recall={R:.3f}  F1={F1:.3f}")
    print("=" * 62)

    # --- sinif bazinda kirilim ---
    siniflar = sorted({(x["kategori"], x["etiket"]) for x in preds + gts})
    say = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    for i, j, _ in ciftler:
        say[(preds[i]["kategori"], preds[i]["etiket"])][0] += 1
    for i in fp_idx:
        say[(preds[i]["kategori"], preds[i]["etiket"])][1] += 1
    for j in fn_idx:
        say[(gts[j]["kategori"], gts[j]["etiket"])][2] += 1

    print(f"{'kategori':14s} {'etiket':24s} {'TP':>3s} {'FP':>3s} {'FN':>3s}   F1")
    print("-" * 62)
    for k in siniflar:
        t, f_, n = say[k]
        _, _, f1 = prf(t, f_, n)
        print(f"{k[0]:14s} {k[1]:24s} {t:3d} {f_:3d} {n:3d}   {f1:.3f}")

    # --- arac bilgisi ---
    ab_p, ab_g = res.get("arac_bilgisi", {}), gt.get("arac_bilgisi", {})
    print("-" * 62)
    print("ARAC BILGISI")
    for alan in ("tip", "renk", "plaka"):
        pv, gv = str(ab_p.get(alan, "")), str(ab_g.get(alan, ""))
        isaret = "OK " if pv.upper().replace(" ", "") == gv.upper().replace(" ", "") else "YANLIS"
        print(f"  {alan:6s}: {pv:20s} (gt: {gv:12s}) {isaret}")

    if not args.quiet:
        print("-" * 62)
        print("KACIRILAN GT (FN):")
        for j in fn_idx:
            g = gts[j]
            print(f"  {g['zaman_saniye']:7.2f}s  {g['kategori']:14s} {g['etiket']}")
        print("YANLIS POZITIF (FP):")
        for i in fp_idx:
            p = preds[i]
            print(f"  {p['zaman_saniye']:7.2f}s  {p['kategori']:14s} {p['etiket']:22s} "
                  f"conf={p.get('confidence_score')}")

    return F1


if __name__ == "__main__":
    main()
