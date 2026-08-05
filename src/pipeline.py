"""
pipeline.py (v2)

DEGISENLER
----------
1) MODUL BASINA KARE ATLAMA (HER_N_KARE):
   tip ve renk her karede calismak zorunda degil (video boyunca sabit
   nitelikler). Bu moduller 5 karede bir calistirilinca 10 dakikalik
   inference butcesinde ciddi yer acilir; sonuc degismez (fusion zaten
   toplam guvene gore oyluyor).
   Bir modul sinifina `HER_N_KARE = 5` yazmak yeterli; yazilmayanlar 1 kabul
   edilir (geriye tam uyumlu).

2) VIDEO BILGISI LOGU: cozunurluk, fps, kare sayisi, ornekleme adimi
   basta yazdirilir. "dusuk ve yuksek cozunurluk ayni sonucu verdi"
   supheciligi bununla 5 saniyede cozulur — log'da 1920x1080 mi 480x270 mi
   yaziyor, dogrudan gorursunuz.

3) SURE OLCUMU: toplam sure ve modul basina harcanan sure yazdirilir.
   Final kurali: her inference icin MAKSIMUM 10 DAKIKA.
"""
import os
import time
from typing import List, Optional
import cv2

from src.common import Observation, BaseModule, save_debug_image
from src.slalom import SlalomAnalyzer


def video_bilgisi(video_path: str, target_fps: float):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video acilamadi: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    step = max(1, round(fps / target_fps))
    return {"genislik": w, "yukseklik": h, "fps": fps, "kare": n, "adim": step,
            "sure": (n / fps) if fps else 0.0}


def iter_sampled_frames(video_path: str, target_fps: float = 4.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video acilamadi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0

    step = max(1, round(fps / target_fps))
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            yield idx, idx / fps, frame
        idx += 1
    cap.release()


class Pipeline:
    def __init__(
        self,
        first_stage,
        modules: List[BaseModule],
        target_fps: float = 4.0,
        debug_dir: Optional[str] = None,
        slalom_analyzer: Optional[SlalomAnalyzer] = None,
    ):
        self.first_stage = first_stage
        self.modules = modules
        self.target_fps = target_fps
        self.debug_dir = debug_dir
        self.slalom_analyzer = slalom_analyzer or SlalomAnalyzer()

    def process_video(self, video_path: str) -> List[Observation]:
        t_bas = time.time()
        bilgi = video_bilgisi(video_path, self.target_fps)
        print(f">>> VIDEO: {os.path.basename(video_path)} | "
              f"{bilgi['genislik']}x{bilgi['yukseklik']} | {bilgi['fps']:.2f} fps | "
              f"{bilgi['kare']} kare (~{bilgi['sure']:.1f}s) | "
              f"ornekleme: her {bilgi['adim']}. kare (~{self.target_fps} fps)")

        observations: List[Observation] = []
        trajectory = []
        sure = {m.name: 0.0 for m in self.modules}
        sure["first_stage"] = 0.0
        ornek_no = 0

        for frame_idx, t, frame in iter_sampled_frames(video_path, self.target_fps):
            t0 = time.time()
            regions = self.first_stage.detect(frame)
            sure["first_stage"] += time.time() - t0

            if regions["arac"] is None and regions["on_cam"] is None:
                ornek_no += 1
                continue

            box = regions.get("arac_box")
            if box is not None:
                x1, y1, x2, y2 = box
                trajectory.append((t, (x1 + x2) / 2.0, max(1.0, x2 - x1)))

            if self.debug_dir is not None:
                for ad in ("arac", "on_cam"):
                    if regions[ad] is not None:
                        save_debug_image(
                            os.path.join(self.debug_dir, f"{ad}_crops",
                                         f"frame_{frame_idx:06d}_{t:.1f}s.png"),
                            regions[ad],
                        )

            for module in self.modules:
                n = max(1, int(getattr(module, "HER_N_KARE", 1)))
                if ornek_no % n != 0:
                    continue

                crop = regions.get(module.region)
                if crop is None or crop.size == 0:
                    continue

                t0 = time.time()
                try:
                    observations.extend(module.run(crop, t))
                except Exception as e:
                    print(f"[UYARI] {module.name} modulu {t:.1f}s karesinde hata verdi: {e}")
                sure[module.name] += time.time() - t0

            ornek_no += 1

        # --- video bitti: gecikmeli kararlar (or. kemer) ---
        for module in self.modules:
            if hasattr(module, "finalize"):
                try:
                    observations.extend(module.finalize())
                except Exception as e:
                    print(f"[UYARI] {module.name} finalize hata verdi: {e}")

        # --- yorunge uzerinden slalom ---
        try:
            observations.extend(self.slalom_analyzer.analyze(trajectory))
        except Exception as e:
            print(f"[UYARI] Slalom analizi hata verdi: {e}")

        toplam = time.time() - t_bas
        print(f">>> SURE: toplam {toplam:.1f}s ({toplam/60:.1f} dk) | "
              + " | ".join(f"{k}={v:.0f}s" for k, v in sure.items()))
        if toplam > 480:
            print("!!! UYARI: 10 dakika sinirina yaklasildi (>8 dk). "
                  "target_fps dusurmeyi veya HER_N_KARE artirmayi degerlendirin.")

        return observations
