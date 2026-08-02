# Yarışma şartnamesine göre zorunlu temel imaj
FROM nvidia/cuda:12.1.0-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Sistem paketleri (Python + OpenCV/video bağımlılıkları)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Yarışmanın beklediği klasör yapısı
RUN mkdir -p /app/data/input /app/data/output /app/models /app/src

# Bağımlılıklar (BUILD aşamasında, çünkü çalışma anında internet KAPALI)
COPY requirements.txt .
RUN pip3 install --no-cache-dir --upgrade pip \
 && pip3 install --no-cache-dir -r requirements.txt

# *** KRİTİK: EasyOCR modellerini BUILD sırasında imaja göm ***
# Çalışma anında internet kapalı olacağı için modeller önceden indirilmeli.
# Bu komut ~/.EasyOCR/model/ altına detection + recognition modellerini indirir.
RUN python3 -c "import easyocr; easyocr.Reader(['en'], gpu=False)"

# Proje dosyalarını kopyala (seçici COPY: imaj boyutunu küçük tutar)
COPY models/ /app/models/
COPY src/ /app/src/
COPY main.py .

# Konteyner ayağa kalkınca otomatik çalışır
CMD ["python3", "main.py"]
