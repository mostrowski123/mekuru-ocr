FROM nvidia/cuda:12.6.0-runtime-ubuntu22.04

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive
ENV COMIC_TEXT_DETECTOR_MODEL_PATH=/models/comictextdetector.pt
ENV COMIC_TEXT_DETECTOR_MODEL_URL=https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt
ENV COMIC_TEXT_DETECTOR_COMMIT=293ae8060b08f2ed323693019f9bd0c173af4eab
ENV MANGA_OCR_MODEL_NAME=kha-white/manga-ocr-base

# Install Python 3.10 and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu126 \
    && pip install --no-cache-dir -r requirements.txt

# comic-text-detector is not on PyPI; install from GitHub
RUN git clone https://github.com/kha-white/comic-text-detector.git /tmp/ctd \
    && cd /tmp/ctd \
    && git checkout ${COMIC_TEXT_DETECTOR_COMMIT} \
    && cp -r /tmp/ctd $(python -c "import site; print(site.getsitepackages()[0])")/comic_text_detector \
    && rm -rf /tmp/ctd

# Download comic-text-detector weights
RUN python -c "import os, pathlib, urllib.request; p = pathlib.Path(os.environ['COMIC_TEXT_DETECTOR_MODEL_PATH']); p.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(os.environ['COMIC_TEXT_DETECTOR_MODEL_URL'], p)"

# Download and cache model weights at build time
RUN python -c "import json, os, pathlib; from huggingface_hub import snapshot_download; model_dir = pathlib.Path(snapshot_download(repo_id=os.environ['MANGA_OCR_MODEL_NAME'])); config_path = model_dir / 'config.json'; cfg = json.loads(config_path.read_text(encoding='utf-8')); cfg['tie_word_embeddings'] = False; config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); from manga_ocr import MangaOcr; MangaOcr(pretrained_model_name_or_path=str(model_dir))" \
    && python -c "import os; from comic_text_detector.inference import TextDetector; TextDetector(model_path=os.environ['COMIC_TEXT_DETECTOR_MODEL_PATH'], input_size=1024, device='cpu', act='leaky')"

# Copy application code
COPY app/ app/

# Expose port
EXPOSE 8000

# Run the server
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
