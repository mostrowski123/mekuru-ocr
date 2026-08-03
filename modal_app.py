"""Modal deployment configuration for Mekuru OCR Server.

Deploy with:
    modal deploy modal_app.py

Test locally with:
    modal serve modal_app.py
"""

import modal

CTD_MODEL_PATH = "/models/comictextdetector.pt"
CTD_MODEL_URL = (
    "https://github.com/zyddnys/manga-image-translator/releases/download/"
    "beta-0.2.1/comictextdetector.pt"
)
CTD_COMMIT = "293ae8060b08f2ed323693019f9bd0c173af4eab"
MANGA_OCR_MODEL_NAME = "kha-white/manga-ocr-base"

# Define the container image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch",
        "torchvision",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    # Keep these pins in sync with requirements.txt — dependabot only
    # updates requirements.txt and cannot see the copies here.
    .pip_install(
        "fastapi==0.141.1",
        "uvicorn[standard]==0.34.0",
        "starlette==1.3.1",
        "python-multipart==0.0.31",
        "manga-ocr==0.1.16",
        # transformers is a transitive dep of manga-ocr but unpinned upstream — pin it
        # exactly so a cache-busted image rebuild can't silently pick up a breaking release.
        "transformers==5.14.1",
        "firebase-admin==6.6.0",
        "requests>=2.31.0",
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
        "pyclipper",
        "shapely",
        "opencv-python-headless>=4.1.2",
        "torchsummary",
    )
    # comic-text-detector is not on PyPI; clone from GitHub into site-packages
    .run_commands(
        "git clone https://github.com/kha-white/comic-text-detector.git /tmp/ctd"
        f" && cd /tmp/ctd && git checkout {CTD_COMMIT}"
        " && cp -r /tmp/ctd $(python -c 'import site; print(site.getsitepackages()[0])')/comic_text_detector"
        " && rm -rf /tmp/ctd"
    )
    # Download and cache model weights in the image
    .run_commands(
        f'python -c "import pathlib, urllib.request; '
        f"p = pathlib.Path('{CTD_MODEL_PATH}'); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        f"urllib.request.urlretrieve('{CTD_MODEL_URL}', p)\""
    )
    .run_commands(
        f'python -c "import json, pathlib; '
        "from huggingface_hub import snapshot_download; "
        f"model_dir = pathlib.Path(snapshot_download(repo_id='{MANGA_OCR_MODEL_NAME}')); "
        "config_path = model_dir / 'config.json'; "
        "cfg = json.loads(config_path.read_text(encoding='utf-8')); "
        "cfg['tie_word_embeddings'] = False; "
        "config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8'); "
        "from manga_ocr import MangaOcr; "
        "MangaOcr(pretrained_model_name_or_path=str(model_dir))\"",
        f'python -c "from comic_text_detector.inference import TextDetector; '
        f"TextDetector(model_path='{CTD_MODEL_PATH}', input_size=1024, device='cpu', act='leaky')\"",
    )
    .add_local_dir("app", remote_path="/root/app")
)

app = modal.App(
    name="mekuru-ocr",
    image=image,
    secrets=[
        # Mount Firebase service account as a secret.
        # Create this in Modal dashboard: Settings → Secrets → New Secret
        # Name: "firebase-service-account"
        # Key: GOOGLE_APPLICATION_CREDENTIALS_JSON
        # Value: (paste the contents of firebase-service-account.json)
        modal.Secret.from_name("firebase-service-account"),
    ],
)


# NOTE: this deployment runs in Firebase-token mode with BILLING_ENFORCED
# unset (false): any authenticated Firebase user can OCR without a billing
# job. Deliberate while the server is personal-use only — set
# BILLING_ENFORCED=true before hosting for others (see README).
@app.function(
    gpu="L4",
    timeout=300,
    # Fastest cost-focused scale-down (Modal minimum: 2 seconds).
    scaledown_window=2,
    min_containers=0,
    max_containers=1,
)
@modal.asgi_app()
def fastapi_app():
    """Serve the FastAPI app on Modal with an L4 GPU."""
    import json
    import os
    import tempfile

    # Write Firebase credentials from secret to a temp file
    creds_json = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS_JSON")
    if creds_json:
        creds_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        creds_file.write(creds_json)
        creds_file.close()
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_file.name
    os.environ.setdefault("COMIC_TEXT_DETECTOR_MODEL_PATH", CTD_MODEL_PATH)
    os.environ.setdefault("MANGA_OCR_MODEL_NAME", MANGA_OCR_MODEL_NAME)

    # Import and return the FastAPI app
    import sys

    sys.path.insert(0, "/root")
    from app.main import app as _app

    return _app
