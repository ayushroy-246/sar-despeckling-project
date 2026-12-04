"""Shared settings. Everyone imports from here so paths and constants never disagree."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "images"
CACHE_DIR = ROOT / "data" / "cache"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

for d in (DATA_DIR, CACHE_DIR, CKPT_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

PATCH = 64            # patch size (use 32 if you use the CIFAR fallback)
LOW, HIGH = 0.05, 1.0 # clean image value range
BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
BASE_CH = 32          # U-Net width (use 16 on CPU)
SEED = 42
TEST_SEED = 999       # fixed noise for the test set
LOSS_NAMES = ["naive", "corrected", "gamma"]


def make_tag(loss_name, L, corr_sigma=0.0):
    """Name used for checkpoint / curve files, e.g. gamma_L1 or gamma_L1_corr1."""
    tag = f"{loss_name}_L{L}"
    if corr_sigma > 0:
        tag += f"_corr{corr_sigma:g}"
    return tag