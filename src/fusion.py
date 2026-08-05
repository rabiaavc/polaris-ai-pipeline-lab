"""
fusion.py — observation'lari results.json'a indirger.

BU SURUMDEKI YENILIKLER (v2):
  1) YENIDEN-YAYIN (re-emit): Ground truth, SUREKLI DURUMLARI (ozellikle
     'yolcular') ~9 saniyede bir TEKRAR isaretliyor. Eski kod bir olay
     grubunu TEK tespite indirgiyordu -> 12 GT girdisine karsi 1 tahmin
     uretiyordu, recall yapisal olarak sifira yakin kaliyordu.
     Artik surekli bir durum devam ettigi surece, KATEGORI_YENIDEN_YAYIN'da
     tanimli periyotla tekrar tespit uretiliyor.
     4.0s periyot, ±2s tolerans ile GT'nin HER isaretini garanti kapsar.

  2) KALICILIK (persistence) filtresi: bir etiket, bir grup icinde en az
     MIN_KARE kez gorulmediyse elenir. Tek karelik titremeleri (on_koltuk
     ve dusuk cozunurlukteki esneme FP'leri) yok eder.

  3) ETIKET BAZINDA gurultu esigi: tek bir 0.35 yerine etikete ozel esik.

  4) PLAKA: karakter-pozisyonu oylamasi (dusuk cozunurluk icin).

Tum parametreler bu dosyanin basinda; faz2 uzerinde tools/evaluate.py ile
olcerek ayarlayin.
"""
from collections import defaultdict, Counter
from typing import List

from src.common import Observation

# ==========================================================================
# AYAR BLOGU  (tek yerden kalibrasyon)
# ==========================================================================

# --- 1) Yeniden-yayin periyodu (saniye). 0.0 = kapali (eski davranis) ---
# GT 'yolcular'i ~8.5-9.9s araliklarla tekrar isaretliyor. 4.0s periyot,
# ±2s tolerans ile herhangi bir GT anini garanti yakalar (max mesafe 2.0s).
KATEGORI_YENIDEN_YAYIN = {
    "yolcular":     4.0,
    "sofor_eylemi": 0.0,   # once yolcular'i olcun; sonra 6.0-8.0 deneyin
    "nesneler":     0.0,   # teknocan surekli goruluyorsa FP patlar, dikkat
}
# Etiket bazinda ozel periyot (kategori ayarini ezer)
ETIKET_YENIDEN_YAYIN = {
    "slalom": 0.0,                  # tek olay, asla tekrarlanmamali
    "emniyet_kemeri_ihlali": 0.0,   # kendi mantigi var (on_cam_detection)
}

# --- 2) Grup icinde en az kac kare gorulmeli (titreme filtresi) ---
KATEGORI_MIN_KARE = {
    "yolcular":     2,
    "sofor_eylemi": 1,
    "nesneler":     1,
}
MIN_KARE_MUAF = {"slalom", "emniyet_kemeri_ihlali"}   # tek karelik uretiliyorlar

# --- 3) Gurultu esikleri ---
GURULTU_ESIGI = 0.35                       # varsayilan
GURULTU_UYGULANAN_KATEGORILER = {"sofor_eylemi", "nesneler"}
GURULTU_MUAF_ETIKETLER = {"slalom", "emniyet_kemeri_ihlali"}
ETIKET_ESIGI = {
    # dusuk cozunurlukte 0.35-0.50 bandinda patlayan FP'ler icin
    "esneme": 0.50,
    "etrafa_bakinma": 0.40,
    "arkaya_bakma": 0.50,
    "sigara_icme": 0.40,
    "su_icme": 0.45,
    "bilgisayar": 0.50,
}

# --- Gruplama boslugu (saniye) ---
KATEGORI_GAP = {
    "yolcular": 2.0,      # kisa tespit kesintileri seriyi bolmesin
}
VARSAYILAN_GAP = 1.5


# ==========================================================================
# ARAC BILGISI
# ==========================================================================

def _plaka_karakter_oylamasi(degerler):
    """
    Kare-bazli plaka okumalarindan karakter-pozisyonu oylamasiyla tek plaka uretir.
    Dusuk cozunurlukte tek kare yanilsa bile cogunluk dogruyu verebilir.
    Sadece EN SIK UZUNLUKTAKI okumalar oylanir (format karismasin diye).
    """
    if not degerler:
        return None
    uzunluk = Counter(len(v) for v in degerler).most_common(1)[0][0]
    ayni_boy = [v for v in degerler if len(v) == uzunluk]
    if len(ayni_boy) < 3:
        return None
    sonuc = "".join(
        Counter(v[i] for v in ayni_boy).most_common(1)[0][0]
        for i in range(uzunluk)
    )
    try:
        from src.plate_utils import normalize_tr_plate
        return normalize_tr_plate(sonuc)
    except Exception:
        return sonuc


def fuse_attributes(attrs: List[Observation]) -> dict:
    by_field = defaultdict(list)
    for obs in attrs:
        by_field[obs.key].append(obs)

    result, confs = {}, []

    for field in ("tip", "renk", "plaka"):
        field_obs = by_field.get(field, [])
        if not field_obs:
            result[field] = "tespit edilemedi" if field == "plaka" else ""
            confs.append(0.0)
            continue

        if field == "plaka":
            valid = [o for o in field_obs if o.value and o.value != "tespit edilemedi"]
            if not valid:
                result[field] = "tespit edilemedi"
                confs.append(0.0)
                continue

            degerler = [o.value for o in valid]
            counts = Counter(degerler)
            cogunluk = max(
                counts,
                key=lambda v: (counts[v], sum(o.confidence for o in valid if o.value == v)),
            )

            # karakter oylamasi: cogunluk zayifsa (okumalar dagilmissa) devreye girer
            oylanan = None  # KAPALI: yuksek cozunurlukte dogru plakayi bozuyordu
            en_iyi = cogunluk
            if oylanan and oylanan != cogunluk:
                # cogunluk toplam okumalarin yarisindan azsa oylamaya guven
                if counts[cogunluk] < 0.5 * len(degerler):
                    en_iyi = oylanan

            iliskili = [o.confidence for o in valid if o.value == en_iyi]
            result[field] = en_iyi
            confs.append(max(iliskili) if iliskili else max(o.confidence for o in valid))
        else:
            score = defaultdict(float)
            for obs in field_obs:
                if obs.value:
                    score[obs.value] += obs.confidence
            if not score:
                result[field] = ""
                confs.append(0.0)
                continue
            best_value = max(score, key=score.get)
            best_confs = [o.confidence for o in field_obs if o.value == best_value]
            result[field] = best_value
            confs.append(sum(best_confs) / len(best_confs) if best_confs else 0.0)

    result["confidence_score"] = round(sum(confs) / len(confs), 4) if confs else 0.0
    return result


# ==========================================================================
# OLAYLAR
# ==========================================================================

def _tespit(kategori, etiket, t, conf):
    return {
        "zaman_saniye": round(float(t), 1),
        "kategori": kategori,
        "etiket": etiket,
        "confidence_score": round(float(conf), 4),
    }


def _periyot(kategori, etiket):
    if etiket in ETIKET_YENIDEN_YAYIN:
        return ETIKET_YENIDEN_YAYIN[etiket]
    return KATEGORI_YENIDEN_YAYIN.get(kategori, 0.0)


def _min_kare(kategori, etiket):
    if etiket in MIN_KARE_MUAF:
        return 1
    return KATEGORI_MIN_KARE.get(kategori, 1)


def _grubu_yaz(kategori, etiket, grup, cikti):
    """Bir surekli gozlem serisini bir veya birden cok tespite cevirir."""
    if len(grup) < _min_kare(kategori, etiket):
        return                                   # titreme -> ele

    t_bas = grup[0].t
    t_son = grup[-1].t
    en_iyi_conf = max(o.confidence for o in grup)

    periyot = _periyot(kategori, etiket)
    if periyot <= 0.0 or (t_son - t_bas) < periyot:
        cikti.append(_tespit(kategori, etiket, t_bas, en_iyi_conf))
        return

    # seri boyunca periyodik yeniden-yayin
    t = t_bas
    while t <= t_son + 1e-6:
        # o ana en yakin gozlemin guveni
        yakin = min(grup, key=lambda o: abs(o.t - t))
        cikti.append(_tespit(kategori, etiket, t, yakin.confidence))
        t += periyot


def group_events(events: List[Observation], gap: float = None) -> List[dict]:
    if not events:
        return []

    grouped = defaultdict(list)
    for obs in events:
        grouped[(obs.key, obs.value)].append(obs)

    output = []
    for (kategori, etiket), obs_list in grouped.items():
        obs_list.sort(key=lambda o: o.t)
        bu_gap = gap if gap is not None else KATEGORI_GAP.get(kategori, VARSAYILAN_GAP)

        current = [obs_list[0]]
        for obs in obs_list[1:]:
            if obs.t - current[-1].t <= bu_gap:
                current.append(obs)
            else:
                _grubu_yaz(kategori, etiket, current, output)
                current = [obs]
        _grubu_yaz(kategori, etiket, current, output)

    output.sort(key=lambda x: x["zaman_saniye"])
    return output


def filter_noise(events: List[Observation]) -> List[Observation]:
    temiz = []
    for o in events:
        if o.value in GURULTU_MUAF_ETIKETLER:
            temiz.append(o)
            continue
        esik = ETIKET_ESIGI.get(o.value, GURULTU_ESIGI)
        if o.key in GURULTU_UYGULANAN_KATEGORILER and o.confidence < esik:
            continue
        temiz.append(o)
    return temiz


def fuse(observations: List[Observation], video_id: str) -> dict:
    attrs = [o for o in observations if o.kind == "attribute"]
    events = [o for o in observations if o.kind == "event"]
    events = filter_noise(events)
    return {
        "video_id": video_id,
        "arac_bilgisi": fuse_attributes(attrs),
        "tespitler": group_events(events),
    }
