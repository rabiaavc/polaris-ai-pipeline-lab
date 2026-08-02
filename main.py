import os
import json

# src klasorundeki modullere erisim icin
import sys
sys.path.append(os.path.abspath(os.path.dirname(__file__)))


INPUT_VIDEO = "/app/data/input/video.mp4"
OUTPUT_JSON = "/app/data/output/results.json"
WEIGHTS_DIR = "/app/models"


def bos_sonuc(video_adi):

    return {
        "video_id": video_adi,
        "arac_bilgisi": {
            "tip": "",
            "plaka": "tespit edilemedi",
            "renk": "",
            "confidence_score": 0.0,
        },
        "tespitler": [],
    }


def guvenli_yaz(result, output_json):
    """Cikti dizinini olusturup sonucu diske yazar (bu adim da korunur)."""
    try:
        os.makedirs(os.path.dirname(output_json), exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("Yazildi:", output_json)
    except Exception as e:
        print("Cikti yazma hatasi:", e)


def main():
    video_adi = os.path.basename(INPUT_VIDEO)

    # 1) Girdi videosu var mi? Yoksa cokmeden bos sonuc yaz.
    if not os.path.exists(INPUT_VIDEO):
        print(f"Hata: Girdi videosu bulunamadi -> {INPUT_VIDEO}")
        guvenli_yaz(bos_sonuc(video_adi), OUTPUT_JSON)
        return

    # 2) Cikarim - her turlu hata yakalanir, sistem asla cokmez.
    try:
        from src.predict import run_inference
        result = run_inference(
            video_path=INPUT_VIDEO,
            weights_dir=WEIGHTS_DIR,
            output_json=OUTPUT_JSON,
            debug_dir=None,
            target_fps=4.0,
        )

        if not isinstance(result, dict) or "arac_bilgisi" not in result:
            print("Uyari: gecersiz sonuc, bos sonuc yaziliyor.")
            guvenli_yaz(bos_sonuc(video_adi), OUTPUT_JSON)

    except Exception as e:
        # Hasarli video, model yukleme hatasi, vb. -> cokme, gecerli bos cikti yaz.
        print("Cikarim hatasi:", e)
        guvenli_yaz(bos_sonuc(video_adi), OUTPUT_JSON)


if __name__ == "__main__":
    main()