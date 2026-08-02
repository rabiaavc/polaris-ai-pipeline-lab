import os
import json
import torch
from typing import Optional

from src.first_stage import FirstStage
from src.modules import VehicleTypeModule, ColorModule, PlateModule, OnCamDetectionModule
from src.pipeline import Pipeline
from src.fusion import fuse
from src.ocr_utils import EasyOCRPlateReader


def build_pipeline(
    weights_dir: str,
    target_fps: float = 4.0,
    debug_dir=None,
) -> Pipeline:

    first_stage = FirstStage(
        os.path.join(weights_dir, "first_stage.pt"),
        conf=0.25,
    )

    #ocr_reader = EasyOCRPlateReader(gpu=True)
    ocr_reader = EasyOCRPlateReader(gpu=torch.cuda.is_available())

    modules = [
        VehicleTypeModule(os.path.join(weights_dir, "govde_tipi.pt")),
        ColorModule(os.path.join(weights_dir, "renk.pt")),

        PlateModule(
            os.path.join(weights_dir, "plaka_detector.pt"),
            ocr_reader=ocr_reader,
            conf=0.25,
            debug_dir=debug_dir,
        ),

        OnCamDetectionModule(
            os.path.join(weights_dir, "on_cam.pt"),
            conf=0.25,
        ),
    ]

    return Pipeline(
        first_stage=first_stage,
        modules=modules,
        target_fps=target_fps,
        debug_dir=debug_dir,
    )

def run_inference(
    video_path: str,
    weights_dir: str,
    output_json: Optional[str] = None,
    debug_dir: Optional[str] = None,
    target_fps: float = 4.0,
) -> dict:

    pipeline = build_pipeline(
        weights_dir=weights_dir,
        target_fps=target_fps,
        debug_dir=debug_dir,
    )

    observations = pipeline.process_video(video_path)
    result = fuse(observations, video_id=os.path.basename(video_path))

    if output_json is not None:
        os.makedirs(os.path.dirname(output_json), exist_ok=True)

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    # --- Şema doğrulaması (teslim öncesi güvenlik) ---
    try:
        from src.results_schema import validate_results
        errors = validate_results(result)
        if errors:
            print("⚠️ ŞEMA UYARISI:")
            for er in errors:
                print("   -", er)
        else:
            print("✅ Şema doğrulaması temiz — yarışma formatına uygun.")
    except Exception as ex:
            print("Şema doğrulayıcı çalıştırılamadı:", ex)

    return result