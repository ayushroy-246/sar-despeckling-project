"""Data loading, speckle simulation, Dataset.
All arrays are float32 with shape (N, 1, H, W), clean values in [0.05, 1]."""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset
import config


def list_images(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)


def _crop_patches(img, patch, rng):
    """Cut non-overlapping patch x patch tiles from one 2D image (random grid offset)."""
    H, W = img.shape
    ny, nx = H // patch, W // patch
    if ny == 0 or nx == 0:
        return []
    oy = rng.integers(0, H - ny * patch + 1)
    ox = rng.integers(0, W - nx * patch + 1)
    return [img[oy + i * patch: oy + (i + 1) * patch,
                ox + j * patch: ox + (j + 1) * patch]
            for i in range(ny) for j in range(nx)]


def load_clean_patches(folder, patch=64, seed=42):
    """Split IMAGES 80/10/10 first, then crop patches (no image is in two splits).
    Returns dict {'train','val','test'} of arrays (N,1,patch,patch)."""
    files = list_images(folder)
    if len(files) == 0:
        raise FileNotFoundError(f"No images found in {folder}. Run download_data.py first.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    n_train, n_val = int(0.8 * len(files)), int(0.1 * len(files))
    groups = {"train": order[:n_train],
              "val": order[n_train:n_train + n_val],
              "test": order[n_train + n_val:]}
    out = {}
    for name, idxs in groups.items():
        patches = []
        for k in idxs:
            img = Image.open(files[k]).convert("L")
            arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = config.LOW + (config.HIGH - config.LOW) * arr   # scale to [0.05, 1]
            patches.extend(_crop_patches(arr, patch, rng))
        out[name] = np.stack(patches)[:, None, :, :].astype(np.float32)
        print(f"{name}: {len(idxs)} images -> {len(out[name])} patches")
    return out


def get_splits(folder=None, patch=64, max_train_patches=None):
    """Cached version of load_clean_patches (so the images are read only once)."""
    folder = Path(folder) if folder else config.DATA_DIR
    cache = config.CACHE_DIR / f"{folder.name}_p{patch}.npz"
    if cache.exists():
        d = np.load(cache)
        splits = {k: d[k] for k in ("train", "val", "test")}
    else:
        splits = load_clean_patches(folder, patch, config.SEED)
        np.savez_compressed(cache, **splits)
    if max_train_patches and len(splits["train"]) > max_train_patches:
        rng = np.random.default_rng(config.SEED)
        idx = rng.choice(len(splits["train"]), max_train_patches, replace=False)
        splits["train"] = splits["train"][idx]
    return splits


def _speckle(shape, L, rng, corr_sigma=0.0):
    """Gamma speckle S with mean 1. If corr_sigma>0, smooth it (spatially correlated
    speckle, stretch task A) and renormalise the mean to 1."""
    S = rng.gamma(shape=L, scale=1.0 / L, size=shape).astype(np.float32)
    if corr_sigma > 0:
        sigma = [0] * (len(shape) - 2) + [corr_sigma, corr_sigma]
        S = gaussian_filter(S, sigma=sigma)
        S = S / S.mean()
    return S.astype(np.float32)


def make_speckle_pair(R, L, seed=None, corr_sigma=0.0):
    """Two INDEPENDENT noisy copies I1, I2 of R:  I = R * Gamma(shape=L, scale=1/L)."""
    rng = np.random.default_rng(seed)
    I1 = R * _speckle(R.shape, L, rng, corr_sigma)
    I2 = R * _speckle(R.shape, L, rng, corr_sigma)
    return I1.astype(np.float32), I2.astype(np.float32)


def make_fixed_set(R, L, seed=config.TEST_SEED, corr_sigma=0.0):
    """Reproducible noisy test set. Returns I1, I2, R."""
    I1, I2 = make_speckle_pair(R, L, seed=seed, corr_sigma=corr_sigma)
    return I1, I2, R


class SpeckleDataset(Dataset):
    """Returns (I1, I2, R). train=True -> fresh speckle on every access.
    train=False -> fixed seed per item (reproducible validation)."""

    def __init__(self, R, L, train=True, seed=10_000, corr_sigma=0.0):
        self.R, self.L, self.train = R, L, train
        self.seed, self.corr_sigma = seed, corr_sigma

    def __len__(self):
        return len(self.R)

    def __getitem__(self, idx):
        r = self.R[idx]                                   # (1, H, W)
        seed = None if self.train else self.seed + idx    # None = fresh random noise
        I1, I2 = make_speckle_pair(r, self.L, seed, self.corr_sigma)
        return torch.from_numpy(I1), torch.from_numpy(I2), torch.from_numpy(r)


def neighbor_correlation(S):
    """Correlation between horizontally neighbouring pixels of a noise field
    (use S = I / R). ~0 for white speckle, >0 for correlated speckle."""
    a, b = S[..., :-1].ravel(), S[..., 1:].ravel()
    return float(np.corrcoef(a, b)[0, 1])


def save_speckle_figure(R, path):
    """Figure: clean R, I1, I2 for L=1 and L=4 (check that it looks like radar grain)."""
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for row, L in enumerate((1, 4)):
        I1, I2 = make_speckle_pair(R[:1], L, seed=0)
        for ax, img, title in zip(axes[row], [R[0, 0], I1[0, 0], I2[0, 0]],
                                  ["Clean R", f"I1 (L={L})", f"I2 (L={L})"]):
            ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    print("Saved", path)


if __name__ == "__main__":
    s = get_splits(config.DATA_DIR, config.PATCH)
    save_speckle_figure(s["test"], config.RESULTS_DIR / "speckle_examples.png")
    R = s["test"][:200]
    for sig in (0, 1.0):
        I1, _ = make_speckle_pair(R, 1, seed=1, corr_sigma=sig)
        print(f"corr_sigma={sig}: neighbour correlation of noise = {neighbor_correlation(I1 / R):.3f}")