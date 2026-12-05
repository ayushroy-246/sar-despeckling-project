"""P4: classical baselines. Inputs are intensity arrays of shape (N,1,H,W)."""
import numpy as np
from scipy.ndimage import uniform_filter, median_filter


def lee_filter(I, L, win=7):
    """Lee filter for multiplicative speckle.
    out = local_mean + W * (I - local_mean),  W = 1 - Cu^2 / Ci^2,  Cu^2 = 1/L."""
    size = (1, 1, win, win)
    mean = uniform_filter(I, size=size, mode="reflect")
    sq_mean = uniform_filter(I * I, size=size, mode="reflect")
    var = np.maximum(sq_mean - mean ** 2, 0)
    ci2 = var / (mean ** 2 + 1e-12)
    cu2 = 1.0 / L
    W = np.clip(1.0 - cu2 / (ci2 + 1e-12), 0.0, 1.0)
    return (mean + W * (I - mean)).astype(np.float32)


def median_filter_batch(I, size=5):
    return median_filter(I, size=(1, 1, size, size), mode="reflect").astype(np.float32)