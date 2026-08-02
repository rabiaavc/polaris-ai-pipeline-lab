
import re

# --- Kapalı listeler
TIP_DEGERLERI  = {"sedan", "suv", "hatchback", "pickup", "minibus", "panelvan", "kamyon"}
RENK_DEGERLERI = {"beyaz", "siyah", "gri", "kirmizi", "mavi", "sari", "yesil", "turuncu", "kahverengi"}

SOFOR_EYLEMI = {"arkaya_bakma", "esneme", "sigara_icme", "su_icme",
                "telefonla_konusma", "slalom", "etrafa_bakinma", "emniyet_kemeri_ihlali"}
NESNELER = {"teknocan", "bilgisayar"}
YOLCULAR = {"arka_koltuk_1", "arka_koltuk_2", "on_koltuk"}


KATEGORI_ETIKETLERI = {
    "sofor_eylemi": SOFOR_EYLEMI,
    "nesneler": NESNELER,
    "yolcular": YOLCULAR,
}

PLAKA_REGEX = re.compile(
    r"^(0[1-9]|[1-7][0-9]|8[01])"
    r"((\s?[A-Za-z]\s?)(\d{4,5})|(\s?[A-Za-z]{2}\s?)(\d{3,4})|(\s?[A-Za-z]{3}\s?)(\d{2,3}))$"
)
PLAKA_BULUNAMADI = "tespit edilemedi"


def _ascii_only(s):
    try:
        str(s).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _is_float01(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= float(x) <= 1.0


def validate_results(data):
    """Hata listesi döndürür. Boş liste = şemaya tam uyumlu."""
    e = []

    for k in ("video_id", "arac_bilgisi", "tespitler"):
        if k not in data:
            e.append(f"Eksik üst anahtar: '{k}'")
    if e:
        return e

    if not isinstance(data["video_id"], str):
        e.append("video_id string olmalı")

    # --- arac_bilgisi ---
    ab = data["arac_bilgisi"]
    if not isinstance(ab, dict):
        e.append("arac_bilgisi nesne (dict) olmalı")
    else:
        for k in ("tip", "plaka", "renk", "confidence_score"):
            if k not in ab:
                e.append(f"arac_bilgisi içinde eksik anahtar: '{k}'")

        if ab.get("tip") not in TIP_DEGERLERI:
            e.append(f"Geçersiz tip: {ab.get('tip')!r} (izinli: {sorted(TIP_DEGERLERI)})")

        if ab.get("renk") not in RENK_DEGERLERI:
            e.append(f"Geçersiz renk: {ab.get('renk')!r} (izinli: {sorted(RENK_DEGERLERI)})")

        plaka = ab.get("plaka", "")
        if plaka != PLAKA_BULUNAMADI and not PLAKA_REGEX.match(str(plaka)):
            e.append(f"Plaka regex'e uymuyor ve 'tespit edilemedi' de değil: {plaka!r}")
        if plaka and not _ascii_only(plaka):
            e.append(f"Plaka ASCII olmalı (Türkçe karakter var): {plaka!r}")

        if not _is_float01(ab.get("confidence_score")):
            e.append("arac_bilgisi.confidence_score 0.0-1.0 arası float olmalı")

    # --- tespitler ---
    ts = data["tespitler"]
    if not isinstance(ts, list):
        e.append("tespitler liste olmalı")
    else:
        for i, t in enumerate(ts):
            p = f"tespitler[{i}]"
            if not isinstance(t, dict):
                e.append(f"{p} nesne olmalı")
                continue

            for k in ("zaman_saniye", "kategori", "etiket", "confidence_score"):
                if k not in t:
                    e.append(f"{p} eksik anahtar: '{k}'")

            kat, et = t.get("kategori"), t.get("etiket")
            if kat not in KATEGORI_ETIKETLERI:
                e.append(f"{p} geçersiz kategori: {kat!r} (izinli: {sorted(KATEGORI_ETIKETLERI)})")
            elif et not in KATEGORI_ETIKETLERI[kat]:
                e.append(f"{p} '{kat}' için geçersiz etiket: {et!r} "
                         f"(izinli: {sorted(KATEGORI_ETIKETLERI[kat])})")

            if isinstance(et, str) and not _ascii_only(et):
                e.append(f"{p} etiket ASCII olmalı: {et!r}")

            zs = t.get("zaman_saniye")
            if not isinstance(zs, (int, float)) or isinstance(zs, bool):
                e.append(f"{p} zaman_saniye sayı olmalı")

            if not _is_float01(t.get("confidence_score")):
                e.append(f"{p} confidence_score 0.0-1.0 arası float olmalı")
    return e



if __name__ == "__main__":
    ornek = {
        "video_id": "video.mp4",
        "arac_bilgisi": {"tip": "sedan", "plaka": "34ABC123", "renk": "beyaz", "confidence_score": 0.94},
        "tespitler": [
            {"zaman_saniye": 14.5, "kategori": "sofor_eylemi", "etiket": "telefonla_konusma", "confidence_score": 0.89},
            {"zaman_saniye": 22.1, "kategori": "nesneler", "etiket": "teknocan", "confidence_score": 0.95},
        ],
    }
    errs = validate_results(ornek)
    print("TEMİZ ✅" if not errs else errs)
