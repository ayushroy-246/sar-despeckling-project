
"""Shared settings. Everyone imports from here so paths and constants never disagree."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent

# Use Kaggle dataset path when running on Kaggle;
# otherwise, use the local project data folder.
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    DATA_DIR = Path("/kaggle/input/datasets/ayushroynitjsr/sar-bsds500-images/images")
    OUTPUT_DIR = Path("/kaggle/working/sar_despeckle_outputs")
else:
    DATA_DIR = ROOT / "data" / "images"
    OUTPUT_DIR = ROOT

CACHE_DIR = OUTPUT_DIR / "data" / "cache"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"

for d in (CACHE_DIR, CKPT_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

PATCH = 64
LOW, HIGH = 0.05, 1.0
BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
BASE_CH = 32
SEED = 42
TEST_SEED = 999
LOSS_NAMES = ["naive", "corrected", "gamma"]


def make_tag(loss_name, L, corr_sigma=0.0):
    """Name used for checkpoint / curve files, e.g. gamma_L1 or gamma_L1_corr1."""
    tag = f"{loss_name}_L{L}"
    if corr_sigma > 0:
        tag += f"_corr{corr_sigma:g}"
    return tag
