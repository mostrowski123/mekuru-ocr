# Mekuru OCR Server

OCR backend for Mekuru. It accepts one manga page image at a time and returns mokuro-compatible text blocks.

Run this server alongside Mekuru and give both sides the same shared bearer key (`AUTH_API_KEY`).

## What Mekuru Needs

Point Mekuru at this server and give both sides the same shared key:

1. Run this server somewhere Mekuru can reach it, such as `http://192.168.1.50:8000`.
2. Set `AUTH_API_KEY` to a secret string.
3. Configure Mekuru to use the same secret as its OCR bearer key.

In shared-key mode, Mekuru only needs to send `POST /ocr` with an image file and `Authorization: Bearer <your-shared-key>`.

## Quick Start (Local)

### Prerequisites

- Python 3.10
- Git
- Enough RAM for the OCR models
- Internet access on first startup so `manga-ocr` can download its model from Hugging Face

A GPU is optional. If you have one, install the PyTorch build that matches your CUDA version. If you do not, a CPU-only PyTorch install also works, but OCR will be slower.

### 1. Create a virtual environment and install PyTorch

**Windows (PowerShell):**

```powershell
py -3.10 -m venv .venv
. .\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Then install PyTorch. Pick the command that matches your hardware:

```bash
# CUDA 12.6 (NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# CPU-only (no GPU)
pip install torch torchvision
```

### 2. Install dependencies and set up models

```bash
pip install -r requirements.txt
python setup_models.py
```

The setup script installs `comic-text-detector` and downloads the detector weights automatically. It is safe to rerun if a previous attempt was interrupted.

### 3. Run the server

Set `AUTH_API_KEY` to a secret string that matches your Mekuru config, and point `COMIC_TEXT_DETECTOR_MODEL_PATH` to the downloaded weights (the setup script prints the path for you).

**Windows (PowerShell):**

```powershell
$env:AUTH_API_KEY = "replace-this-with-a-long-random-secret"
$env:COMIC_TEXT_DETECTOR_MODEL_PATH = (Resolve-Path ".\models\comictextdetector.pt")
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**macOS / Linux:**

```bash
export AUTH_API_KEY="replace-this-with-a-long-random-secret"
export COMIC_TEXT_DETECTOR_MODEL_PATH="$PWD/models/comictextdetector.pt"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The first startup can take a while because `manga-ocr` downloads and initializes its model.

## Check That It Works

Health check:

```bash
curl http://{your server ip and port such as 192.168.1.50:8000}/health
```

Expected health response:

```json
{"status":"ok","models_loaded":true}
```

`models_loaded` is `false` until the models finish loading (startup preload or the first OCR request when `LOAD_MODELS_ON_STARTUP=false`).

## Docker (NVIDIA GPU)

The provided Docker image is built on NVIDIA CUDA and is meant for GPU-backed hosts.

```bash
docker build -t mekuru-ocr .
docker run --gpus all -p 8000:8000 \
  -e AUTH_API_KEY=replace-this-with-a-long-random-secret \
  mekuru-ocr
```

The image already installs `comic-text-detector` and downloads the detector weights during build.

## API

### `POST /ocr`

Process a single manga page image.

Headers:
- `Authorization: Bearer <shared-key>`

Body:
- `multipart/form-data`
- File field name: `image`
- Supported types: JPEG, PNG

Response:

```json
{
  "img_width": 1700,
  "img_height": 2400,
  "blocks": [
    {
      "box": [100.0, 200.0, 500.0, 800.0],
      "vertical": true,
      "font_size": 36.5,
      "lines_coords": [[[100, 200], [500, 200], [500, 800], [100, 800]]],
      "lines": ["recognized text"]
    }
  ]
}
```

### `GET /health`

No auth required. Returns:

```json
{"status":"ok","models_loaded":true}
```

## Configuration

Most local Mekuru setups only need these:

| Variable | Default | What you should do |
| - | - | - |
| `AUTH_API_KEY` | unset | Set this. Mekuru must use the same value. |
| `AUTH_API_KEY_UID` | `api-key-user` | Optional. Synthetic user id attached to shared-key requests. |
| `COMIC_TEXT_DETECTOR_MODEL_PATH` | `/models/comictextdetector.pt` | Set this to the local path of `comictextdetector.pt` when running outside Docker. |
| `MANGA_OCR_MODEL_NAME` | `kha-white/manga-ocr-base` | Usually leave this alone. |
| `HOST` | `0.0.0.0` | Server bind host. |
| `PORT` | `8000` | Server bind port. |
| `LOAD_MODELS_ON_STARTUP` | `true` | Leave enabled for normal use. With `false` the server boots fast and models lazy-load on the first OCR request instead. |
| `MAX_IMAGE_SIZE_BYTES` | `10485760` | Maximum upload size in bytes (10 MB by default). |
| `MAX_IMAGE_PIXELS` | `25000000` | Maximum decoded image size (25 MP by default). |

Uploads are parsed in memory and decoded directly from RAM. The server does not persist incoming image payloads as part of the OCR request flow.

## Hosting for other people

The current defaults assume personal use. Before exposing a deployment to users other than yourself:

- Set `BILLING_ENFORCED=true` (Firebase-token mode). With the default `false`, any authenticated Firebase user can omit `job_id`/`page_index` and OCR for free on your hardware.
- There is no rate limiting; add one at the deployment layer or in front of the server.
- The server does not verify Firebase App Check tokens; consider adding that if the client sends them.
- On Modal, `scaledown_window=2` minimizes cost but means a cold start (container boot + model load) after almost every idle gap. Raise it if request latency matters more than cost.

## Testing

```bash
pytest tests/
```

## Attribution

This project uses or builds on GPL-licensed upstream work and includes the required attribution:

- [mokuro](https://github.com/kha-white/mokuro) (GPL-3.0)
- [comic-text-detector](https://github.com/dmMaze/comic-text-detector) (GPL-3.0)

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE](LICENSE) for the full text.
