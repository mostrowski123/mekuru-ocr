# Mekuru OCR Server

Manga OCR server for the [Mekuru](https://github.com/your-username/mekuru) Japanese manga reader. Accepts manga page images and returns detected text blocks with recognized Japanese text in mokuro-compatible format.

## Stack

- **Python 3.10** + **FastAPI**
- **manga-ocr** — Japanese text recognition optimized for manga
- **comic-text-detector** — Text region detection (speech bubbles, narration boxes)
- **Firebase Auth** — Cryptographic ID token verification
- **Modal** — Serverless GPU deployment (L4)

## API

### `POST /ocr`

Process a single manga page image.

**Headers:** `Authorization: Bearer <firebase-id-token>` or `Authorization: Bearer <auth-api-key>` when `AUTH_API_KEY` is configured
**Body:** `multipart/form-data` with field `image` (JPEG, PNG, or WebP)

**Response:**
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

Health check (no auth required). Returns `{"status": "ok"}`.

## Setup

### Local Development

```bash
# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install dependencies
pip install -r requirements.txt

# Firebase mode (default): set up Firebase credentials
export GOOGLE_APPLICATION_CREDENTIALS=firebase-service-account.json

# Self-hosted mode: use a shared bearer key instead of Firebase
# export AUTH_API_KEY=your-shared-secret

# Run server
python -m uvicorn app.main:app --reload
```

### Docker

```bash
docker build -t mekuru-ocr .
docker run --gpus all -p 8000:8000 \
  -v /path/to/firebase-service-account.json:/app/firebase-service-account.json \
  -e GOOGLE_APPLICATION_CREDENTIALS=/app/firebase-service-account.json \
  mekuru-ocr

# Or launch in self-hosted API-key mode without Firebase auth
docker run --gpus all -p 8000:8000 \
  -e AUTH_API_KEY=your-shared-secret \
  mekuru-ocr
```

### Modal Deployment

1. Install Modal: `pip install modal`
2. Set up Modal account: `modal setup`
3. Create a secret named `firebase-service-account` in Modal dashboard with key `GOOGLE_APPLICATION_CREDENTIALS_JSON` containing your Firebase service account JSON
4. Deploy: `modal deploy modal_app.py`

### GitHub Actions Deploy

A workflow is included at `.github/workflows/deploy-modal.yml` and deploys on pushes to `main` (or manually via Actions tab).

Required repository secrets:
- `MODAL_TOKEN_ID`
- `MODAL_TOKEN_SECRET`

## Configuration

Environment variables:

| Variable | Default | Description |
|-|-|-|
| `GOOGLE_APPLICATION_CREDENTIALS` | `firebase-service-account.json` | Path to Firebase service account |
| `AUTH_API_KEY` | unset | If set, switches auth from Firebase ID tokens to this shared bearer key |
| `AUTH_API_KEY_UID` | `api-key-user` | Synthetic user id used for rate limiting when `AUTH_API_KEY` is set |
| `COMIC_TEXT_DETECTOR_MODEL_PATH` | `/models/comictextdetector.pt` | Path to `comictextdetector.pt` model |
| `MANGA_OCR_MODEL_NAME` | `kha-white/manga-ocr-base` | Hugging Face model name/path for manga-ocr |
| `RATE_LIMIT_PER_UID` | `100` | Max requests per user per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `86400` | Rate limit window (default: 24h) |
| `MAX_IMAGE_SIZE_BYTES` | `10485760` | Max upload size (default: 10 MB) |
| `MAX_IMAGE_PIXELS` | `25000000` | Max decoded image area (default: 25 MP) |
| `HOST` | `0.0.0.0` | Server bind host |
| `PORT` | `8000` | Server bind port |

When `AUTH_API_KEY` is set, the server uses that shared bearer key for authorization. If `AUTH_API_KEY` is unset, the server uses standard Firebase ID token verification.

## Testing

```bash
pytest tests/
```

## Attribution

This project uses or builds on GPL-licensed upstream work and includes the required attribution:

- [mokuro](https://github.com/kha-white/mokuro) (GPL-3.0)
- [comic-text-detector](https://github.com/dmMaze/comic-text-detector) (GPL-3.0)

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
See [LICENSE](LICENSE) for the full text.
