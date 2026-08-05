"""
eval_faz2.py — results.json'i ground truth (faz2_gt.json) ile karsilastirir.
=============================================================================
Kullanim:
    python3 eval_faz2.py --gt faz2_gt.json --pred data/output/results.json
    python3 eval_faz2.py --gt faz2_gt.json --pred results.json --tolerance 2.0

Ne olcer:
  1) arac_bilgisi: tip / renk / plaka dogru mu
  2) tespitler: her (kategori, etiket) icin precision / recall / F1
     - Eslestirme: ayni kategori+etiket ve |zaman farki| <= tolerance (varsayilan 2.0s)
     - Her GT event'i EN FAZLA BIR tahminle eslesir (ac-gozlu, en yakin zaman once)
  3) ZAMANLAMA ANALIZI: eslesen ciftlerde (tahmin_t - gt_t) istatistigi.
     Pozitif ortalama = sistematik GEC tespit (hakem geri bildirimi!).
     fusion.py'deki ilk-gorulme duzeltmesinin etkisi burada gorulur.

Cikti: konsol tablosu + istege bagli JSON raporu (--out rapor.json)

NOT: Bu script resmi degerlendirme scripti DEGILDIR; resmi kriterler
hakem tarafinda. Amaci gelistirme sirasinda yon gostermek.
"""
import argparse
import json
import sys
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def match_events(gt_events, pred_events, tolerance):
    """
    Ayni (kategori, etiket) icindeki GT ve tahmin event'lerini zaman yakinligina
    gore ac-gozlu esler. Doner: eslesme listesi + eslesmeyen gt + eslesmeyen pred.
    """
    by_key_gt = defaultdict(list)
    by_key_pred = defaultdict(list)

    for e in gt_events:
        by_key_gt[(e["kategori"], e["etiket"])].append(e)
    for e in pred_events:
        by_key_pred[(e["kategori"], e["etiket"])].append(e)

    all_keys = set(by_key_gt) | set(by_key_pred)

    matches = []       # (key, gt_event, pred_event, delta_t)
    missed_gt = []     # eslesmeyen GT (kacirma / false negative)
    extra_pred = []    # eslesmeyen tahmin (yanlis pozitif)

    for key in all_keys:
        gts = sorted(by_key_gt.get(key, []), key=lambda e: e["zaman_saniye"])
        preds = sorted(by_key_pred.get(key, []), key=lambda e: e["zaman_saniye"])

        # tum aday ciftleri zaman farkina gore sirala, ac-gozlu esle
        candidates = []
        for gi, g in enumerate(gts):
            for pi, p in enumerate(preds):
                d = p["zaman_saniye"] - g["zaman_saniye"]
                if abs(d) <= tolerance:
                    candidates.append((abs(d), gi, pi, d))
        candidates.sort(key=lambda c: c[0])

        used_g, used_p = set(), set()
        for _absd, gi, pi, d in candidates:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            matches.append((key, gts[gi], preds[pi], d))

        for gi, g in enumerate(gts):
            if gi not in used_g:
                missed_gt.append((key, g))
        for pi, p in enumerate(preds):
            if pi not in used_p:
                extra_pred.append((key, p))

    return matches, missed_gt, extra_pred


def per_class_stats(matches, missed_gt, extra_pred):
    stats = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0, "deltas": []})

    for key, _g, _p, d in matches:
        stats[key]["tp"] += 1
        stats[key]["deltas"].append(d)
    for key, _g in missed_gt:
        stats[key]["fn"] += 1
    for key, _p in extra_pred:
        stats[key]["fp"] += 1

    rows = []
    for key in sorted(stats):
        s = stats[key]
        tp, fn, fp = s["tp"], s["fn"], s["fp"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        mean_d = sum(s["deltas"]) / len(s["deltas"]) if s["deltas"] else None
        rows.append({
            "kategori": key[0], "etiket": key[1],
            "gt": tp + fn, "tp": tp, "fn": fn, "fp": fp,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "ort_gecikme_s": round(mean_d, 2) if mean_d is not None else None,
        })
    return rows


def eval_arac_bilgisi(gt, pred):
    g, p = gt.get("arac_bilgisi", {}), pred.get("arac_bilgisi", {})
    out = {}
    for k in ("tip", "renk", "plaka"):
        out[k] = {"gt": g.get(k), "pred": p.get(k), "dogru": g.get(k) == p.get(k)}
    return out


def main():
    ap = argparse.ArgumentParser(description="faz2 GT ile results.json karsilastirma")
    ap.add_argument("--gt", required=True, help="ground truth json yolu (faz2_gt.json)")
    ap.add_argument("--pred", required=True, help="pipeline ciktisi (results.json)")
    ap.add_argument("--tolerance", type=float, default=2.0,
                    help="eslesme icin izinli |zaman farki| saniye (varsayilan 2.0)")
    ap.add_argument("--out", default=None, help="istege bagli JSON rapor cikti yolu")
    args = ap.parse_args()

    gt = load(args.gt)
    pred = load(args.pred)

    # --- arac bilgisi ---
    ab = eval_arac_bilgisi(gt, pred)
    print("=" * 78)
    print("ARAC BILGISI")
    print("=" * 78)
    for k, v in ab.items():
        isaret = "OK " if v["dogru"] else "XX "
        print(f"  [{isaret}] {k:6s}  gt={v['gt']!r:20s} pred={v['pred']!r}")

    # --- eventler ---
    matches, missed_gt, extra_pred = match_events(
        gt.get("tespitler", []), pred.get("tespitler", []), args.tolerance
    )
    rows = per_class_stats(matches, missed_gt, extra_pred)

    print()
    print("=" * 78)
    print(f"TESPITLER  (tolerans: +/-{args.tolerance}s)")
    print("=" * 78)
    hdr = f"{'kategori':14s} {'etiket':22s} {'GT':>3s} {'TP':>3s} {'FN':>3s} {'FP':>3s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'OrtGec':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        gec = f"{r['ort_gecikme_s']:+.2f}s" if r["ort_gecikme_s"] is not None else "  -  "
        print(f"{r['kategori']:14s} {r['etiket']:22s} {r['gt']:>3d} {r['tp']:>3d} "
              f"{r['fn']:>3d} {r['fp']:>3d} {r['precision']:>6.3f} {r['recall']:>6.3f} "
              f"{r['f1']:>6.3f} {gec:>7s}")

    # --- toplam ---
    tp = sum(r["tp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    deltas = [d for _k, _g, _p, d in matches]
    mean_delay = sum(deltas) / len(deltas) if deltas else None

    print("-" * len(hdr))
    print(f"{'TOPLAM':37s} {tp+fn:>3d} {tp:>3d} {fn:>3d} {fp:>3d} "
          f"{prec:>6.3f} {rec:>6.3f} {f1:>6.3f} "
          f"{(f'{mean_delay:+.2f}s' if mean_delay is not None else '  -  '):>7s}")

    if mean_delay is not None:
        print()
        if mean_delay > 0.5:
            print(f"UYARI: ortalama gecikme {mean_delay:+.2f}s -> tahminler GT'den sistematik GEC.")
            print("       (fusion._peak ilk-gorulme duzeltmesinin etkisini burada izleyin)")
        elif mean_delay < -0.5:
            print(f"NOT: ortalama {mean_delay:+.2f}s -> tahminler GT'den ERKEN (genelde sorun degil).")
        else:
            print(f"Zamanlama iyi: ortalama sapma {mean_delay:+.2f}s.")

    # --- kacirilanlarin dokumu (hangi anlar?) ---
    if missed_gt:
        print()
        print("KACIRILAN GT EVENT'LERI (FN):")
        for key, g in sorted(missed_gt, key=lambda x: x[1]["zaman_saniye"]):
            print(f"  t={g['zaman_saniye']:>7.2f}s  {key[0]}/{key[1]}")

    if extra_pred:
        print()
        print("FAZLADAN TAHMINLER (FP):")
        for key, p in sorted(extra_pred, key=lambda x: x[1]["zaman_saniye"]):
            print(f"  t={p['zaman_saniye']:>7.2f}s  {key[0]}/{key[1]}  conf={p.get('confidence_score')}")

    if args.out:
        rapor = {
            "tolerance": args.tolerance,
            "arac_bilgisi": ab,
            "siniflar": rows,
            "toplam": {"tp": tp, "fn": fn, "fp": fp,
                       "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
                       "ortalama_gecikme_s": round(mean_delay, 2) if mean_delay is not None else None},
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rapor, f, ensure_ascii=False, indent=2)
        print(f"\nJSON rapor yazildi: {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
