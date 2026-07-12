"""Automated setup for comic-text-detector and model weights.

Run once after installing requirements.txt to prepare all models
needed by the OCR server.
"""

import os
import stat
import shutil
import subprocess
import sysconfig
import urllib.request
from pathlib import Path

CTD_REPO = "https://github.com/kha-white/comic-text-detector.git"
CTD_COMMIT = "293ae8060b08f2ed323693019f9bd0c173af4eab"
MODEL_URL = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "comictextdetector.pt"
VENDOR_DIR = Path(".vendor")


def _retry_with_write_permission(func, path, exc_info):
    exc = exc_info[1]
    if not isinstance(exc, PermissionError):
        raise exc

    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    func(path)


def remove_tree(path: Path):
    if not path.exists():
        return

    shutil.rmtree(path, onerror=_retry_with_write_permission)


def install_comic_text_detector():
    # sysconfig purelib is the actual site-packages dir on every platform;
    # site.getsitepackages()[0] is the venv root on Windows.
    site_packages = Path(sysconfig.get_paths()["purelib"])
    dest = site_packages / "comic_text_detector"

    if dest.exists():
        print(f"  comic_text_detector already installed at {dest}, reinstalling...")
        remove_tree(dest)

    clone_dir = VENDOR_DIR / "comic-text-detector"
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    remove_tree(clone_dir)

    print(f"  Cloning comic-text-detector ({CTD_COMMIT[:8]})...")
    subprocess.run(
        ["git", "clone", CTD_REPO, str(clone_dir)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["git", "-C", str(clone_dir), "checkout", CTD_COMMIT],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    print(f"  Copying to {dest}...")
    shutil.copytree(clone_dir, dest, ignore=shutil.ignore_patterns(".git"))
    remove_tree(clone_dir)

    print("  Done.")


def download_model():
    if MODEL_PATH.exists():
        print(f"  Model already exists at {MODEL_PATH}, skipping.")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  Downloading comictextdetector.pt...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    print("  Done.")


def main():
    print("[1/2] Installing comic-text-detector into site-packages...")
    install_comic_text_detector()

    print("[2/2] Downloading detector model weights...")
    download_model()

    model_abs = MODEL_PATH.resolve()
    print()
    print("Setup complete. Set these before starting the server:")
    print()
    print(f'  AUTH_API_KEY="<your-secret-key>"')
    print(f'  COMIC_TEXT_DETECTOR_MODEL_PATH="{model_abs}"')


if __name__ == "__main__":
    main()
