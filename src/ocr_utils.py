import cv2
import re
import numpy as np

from src.plate_utils import normalize_tr_plate


class EasyOCRPlateReader:
    """
    Plaka crop alır, OCR ham metnini döndürür.
    PlateModule bu ham metni normalize_tr_plate() ile düzenler.


    """

    def __init__(self, gpu=True):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        # Türk plakalarında Q, W, X yoktur -> daraltılmış allowlist yanlış okumayı azaltır
        self.allowlist = "0123456789ABCDEFGHIJKLMNOPRSTUVYZ"

    def clean_raw_text(self, text):
        return re.sub(r"[^A-Z0-9]", "", str(text).upper())

    def _variants(self, crop):
        big = crop
        if max(crop.shape[:2]) < 300:
            big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        yield big
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        yield cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
        den = cv2.bilateralFilter(gray, 11, 17, 17)
        otsu = cv2.threshold(den, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        yield cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)

    def _read_one(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.reader.readtext(rgb, detail=1, paragraph=False, allowlist=self.allowlist)
        boxes = []
        for bbox, text, conf in results:
            t = self.clean_raw_text(text)
            if not t:
                continue
            ys = [p[1] for p in bbox]
            xs = [p[0] for p in bbox]
            boxes.append({"yc": sum(ys) / len(ys), "xc": sum(xs) / len(xs),
                          "h": max(ys) - min(ys), "text": t, "conf": float(conf)})
        if not boxes:
            return "", False, 0.0

        # Y'ye göre satırlara grupla
        boxes.sort(key=lambda b: b["yc"])
        lines, cur, ref = [], [], None
        for b in boxes:
            if ref is None or abs(b["yc"] - ref) < max(b["h"], 8) * 0.8:
                cur.append(b)
                ref = b["yc"] if ref is None else ref
            else:
                lines.append(cur)
                cur = [b]
                ref = b["yc"]
        if cur:
            lines.append(cur)

        # her satır + tüm-kutular-tek-satır = adaylar
        cands = []
        for ln in lines:
            ln.sort(key=lambda b: b["xc"])
            cands.append(("".join(b["text"] for b in ln),
                          float(np.mean([b["conf"] for b in ln]))))
        cands.append(("".join(b["text"] for b in sorted(boxes, key=lambda b: b["xc"])),
                      float(np.mean([b["conf"] for b in boxes]))))

        # geçerli plaka veren adayı tercih et (yoksa en güvenli ham metni döndür)
        best_txt, best_valid, best_score = "", False, -1.0
        for txt, conf in cands:
            valid = normalize_tr_plate(txt) is not None
            score = conf + (2.0 if valid else 0.0)
            if score > best_score:
                best_txt, best_valid, best_score = txt, valid, conf
        return best_txt, best_valid, best_score

    def __call__(self, plate_crop):
        if plate_crop is None or plate_crop.size == 0:
            return ""
        best_txt, best_conf = "", -1.0
        for img in self._variants(plate_crop):
            txt, valid, conf = self._read_one(img)
            if valid:
                return txt                      # erken çıkış: geçerli plaka bulundu
            if conf > best_conf:
                best_txt, best_conf = txt, conf
        return best_txt
