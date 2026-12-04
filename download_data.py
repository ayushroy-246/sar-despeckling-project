"""Download clean images.
   python download_data.py          -> BSDS500 (500 photos) into data/images
   python download_data.py cifar    -> CIFAR-10 fallback (tiny 32x32) into data/images_cifar
"""
import sys
import shutil
import tarfile
import urllib.request
from pathlib import Path
import config

BSDS_URL = ("https://www.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/"
            "BSR/BSR_bsds500.tgz")


def get_bsds500():
    tgz = config.ROOT / "data" / "BSR_bsds500.tgz"
    if not tgz.exists():
        print("Downloading BSDS500 (~70 MB)...")
        req = urllib.request.Request(BSDS_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(tgz, "wb") as f:
            shutil.copyfileobj(resp, f)
    print("Extracting...")
    with tarfile.open(tgz) as tar:
        tar.extractall(config.ROOT / "data")
    src = config.ROOT / "data" / "BSR" / "BSDS500" / "data" / "images"
    n = 0
    for split in ("train", "val", "test"):
        for p in (src / split).glob("*.jpg"):
            shutil.copy(p, config.DATA_DIR / p.name)
            n += 1
    print(f"Copied {n} images to {config.DATA_DIR}")


def get_cifar():
    from torchvision.datasets import CIFAR10
    out = config.ROOT / "data" / "images_cifar"
    out.mkdir(parents=True, exist_ok=True)
    ds = CIFAR10(root=str(config.ROOT / "data" / "cifar"), train=True, download=True)
    for i in range(3000):
        ds[i][0].save(out / f"cifar_{i:05d}.png")
    print(f"Saved 3000 images to {out}. Use: --data_dir data/images_cifar --patch 32")


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "cifar":
            get_cifar()
        else:
            get_bsds500()
    except Exception as e:
        print("Download failed:", e)
        print("Download BSDS500 manually (Kaggle) and put the .jpg files in data/images/")