# Notebook Kodları - Modüler Aynı Mantık

Bu paket, `TümModellerPipeline.ipynb` içindeki çalışan kod mantığı korunarak modüler hale getirilmiştir.

Değiştirilmeyen ana noktalar:

- `first_stage.py` içindeki `car -> arac`, `windshield -> on_cam` label mapping korunmuştur.
- `conf=0.25` eşikleri korunmuştur.
- `VehicleTypeModule`, `ColorModule`, `PlateModule`, `OnCamDetectionModule` davranışları korunmuştur.
- EasyOCR plaka okuma akışı korunmuştur.
- `fusion.py` karar/fusion mantığı korunmuştur.

Yapılan tek düzenleme:

- Notebooktaki tek `src/modules.py` dosyası aşağıdaki parçalara ayrılmıştır:
  - `src/modules/vehicle_type.py`
  - `src/modules/color.py`
  - `src/modules/plate.py`
  - `src/modules/on_cam_detection.py`

Gerekli model dosyaları:

```text
models/first_stage.pt
models/govde_tipi.pt
models/renk.pt
models/plaka_detector.pt
models/on_cam.pt
```

Çalıştırma örneği:

```bash
pip install -r requirements.txt
python main.py
```

`main.py` içinde varsayılan yarışma/docker yolları korunmuştur:

```text
/app/data/input/video.mp4
/app/data/output/results.json
/app/models
```
