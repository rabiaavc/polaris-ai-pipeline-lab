import os
from typing import List, Optional
import cv2

from src.common import Observation, BaseModule, save_debug_image
from src.slalom import SlalomAnalyzer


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
            t = idx / fps
            yield idx, t, frame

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
        observations: List[Observation] = []
        trajectory = []  # (t, center_x, box_width) - slalom icin arac yorungesi

        for frame_idx, t, frame in iter_sampled_frames(video_path, self.target_fps):
            regions = self.first_stage.detect(frame)

            if regions["arac"] is None and regions["on_cam"] is None:
                continue

            box = regions.get("arac_box")
            if box is not None:
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2.0
                width = max(1.0, x2 - x1)
                trajectory.append((t, center_x, width))

            if self.debug_dir is not None:
                if regions["arac"] is not None:
                    save_debug_image(
                        os.path.join(self.debug_dir, "arac_crops", f"frame_{frame_idx:06d}_{t:.1f}s.png"),
                        regions["arac"],
                    )
                if regions["on_cam"] is not None:
                    save_debug_image(
                        os.path.join(self.debug_dir, "on_cam_crops", f"frame_{frame_idx:06d}_{t:.1f}s.png"),
                        regions["on_cam"],
                    )

            for module in self.modules:
                crop = regions.get(module.region)

                if crop is None or crop.size == 0:
                    continue

                try:
                    module_observations = module.run(crop, t)
                    observations.extend(module_observations)

                except Exception as e:
                    print(f"[UYARI] {module.name} modulu {t:.1f}s karesinde hata verdi: {e}")

        # --- video bitti: modullerin finalize'ini cagir (or. kemer karari) ---
        # Bazi moduller (on_cam kemer mantigi) karari kare-kare degil, video
        # BUTUNUNE bakarak verir. finalize() bu geciktirilmis karari uretir.
        # hasattr kontrolu: finalize'i olmayan moduller (color/plate/vehicle) atlanir.
        for module in self.modules:
            if hasattr(module, "finalize"):
                try:
                    observations.extend(module.finalize())
                except Exception as e:
                    print(f"[UYARI] {module.name} finalize hata verdi: {e}")

        # --- video bitti: yorunge uzerinden slalom analizi (tek event) ---
        try:
            observations.extend(self.slalom_analyzer.analyze(trajectory))
        except Exception as e:
            print(f"[UYARI] Slalom analizi hata verdi: {e}")

        return observations
