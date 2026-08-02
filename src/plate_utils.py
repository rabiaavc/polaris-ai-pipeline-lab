import re

TR_PLATE_RE = re.compile(
    r"^(0[1-9]|[1-7][0-9]|8[01])"
    r"((\s?[A-Z]\s?)(\d{4,5})|(\s?[A-Z]{2}\s?)(\d{3,4})|(\s?[A-Z]{3}\s?)(\d{2,3}))$"
)
PROV_RE = re.compile(r"^(0[1-9]|[1-7][0-9]|8[01])$")

TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "J": "1",
            "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8", "P": "9"}
TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B", "9": "P"}


def _coerce(s, mapping):
    return "".join(mapping.get(c, c) for c in s)


def _try_plate(s):

    if len(s) < 5 or len(s) > 8:
        return None
    prov = _coerce(s[:2], TO_DIGIT)
    if not PROV_RE.match(prov):
        return None
    prov_cost = sum(1 for a, b in zip(s[:2], prov) if a != b)
    rest = s[2:]

    lengths = []
    i = 0
    while i < len(rest) and i < 3 and rest[i].isalpha():
        i += 1
    lengths.append(i)
    for k in (1, 2, 3):
        if k not in lengths:
            lengths.append(k)

    best = None
    best_cost = 10 ** 9
    for letter_len in lengths:
        if letter_len < 1 or len(rest) - letter_len < 1:
            continue
        letters = _coerce(rest[:letter_len], TO_ALPHA)
        digits = _coerce(rest[letter_len:], TO_DIGIT)
        if not letters.isalpha() or not digits.isdigit():
            continue
        cand = prov + letters + digits
        if TR_PLATE_RE.match(cand):
            cost = prov_cost \
                   + sum(1 for a, b in zip(rest[:letter_len], letters) if a != b) \
                   + sum(1 for a, b in zip(rest[letter_len:], digits) if a != b)
            if cost < best_cost:
                best, best_cost = cand, cost
    if best is None:
        return None
    return best, best_cost


def normalize_tr_plate(raw):

    s = "".join(c for c in str(raw).upper() if c.isalnum())
    if len(s) < 5:
        return None

    adaylar = []  # (cost, -uzunluk, plaka)

    # doğrudan (ham + baştaki TR/TRL bandı temizlenmiş)
    for d in (s, re.sub(r"^TR[LI1]?", "", s)):
        r = _try_plate(d)
        if r:
            adaylar.append((r[1], -len(d), r[0]))

    # alt-dizi araması
    if 5 <= len(s) <= 25:
        for i in range(len(s)):
            for L in (8, 7, 6, 5):
                if i + L > len(s):
                    continue
                r = _try_plate(s[i:i + L])
                if r:
                    adaylar.append((r[1], -L, r[0]))

    if not adaylar:
        return None
    adaylar.sort()  # en düşük maliyet, sonra en uzun
    return adaylar[0][2]