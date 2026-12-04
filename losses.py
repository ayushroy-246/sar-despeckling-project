"""The three losses (+ blind-spot helpers for the stretch task).
g = network output (log domain). I2 = second noisy intensity image. L = number of looks."""
import numpy as np
import torch
from scipy.special import digamma

EPS = 1e-6   # keeps log() away from zero


def bias_const(L):
    """c = E[log S] = digamma(L) - log(L).  L=1 -> -0.577, L=4 -> -0.130"""
    return float(digamma(L) - np.log(L))


def loss_naive(g, I2):
    """Plain MSE in the log domain. Learns log R + c  -> output too dark by exp(c)."""
    return torch.mean((g - torch.log(I2.clamp(min=EPS))) ** 2)


def loss_corrected(g, I2, L):
    """Same MSE but the known bias c is subtracted from the target -> learns log R."""
    target = torch.log(I2.clamp(min=EPS)) - bias_const(L)
    return torch.mean((g - target) ** 2)


def loss_gamma(g, I2, L):
    """Gamma negative log-likelihood (up to constants), r = exp(g):
       L * (g + I2 / r). Expected value is minimised exactly at r = R."""
    g = g.clamp(-20, 20)                      # numerical safety
    return torch.mean(L * (g + I2 * torch.exp(-g)))


def compute_loss(name, g, I2, L):
    if name == "naive":
        return loss_naive(g, I2)
    if name == "corrected":
        return loss_corrected(g, I2, L)
    if name == "gamma":
        return loss_gamma(g, I2, L)
    raise ValueError(f"unknown loss {name}")


# ---------- stretch task A: blind-spot (Noise2Void-style) baseline ----------
def make_blindspot_input(x, frac=0.02):
    """x = log(I1), shape (N,1,H,W). Replace ~2% random pixels by a neighbour's value.
    Returns (modified input, boolean mask of replaced pixels)."""
    mask = torch.rand_like(x) < frac
    dy, dx = 0, 0
    while dy == 0 and dx == 0:
        dy, dx = int(torch.randint(-1, 2, (1,))), int(torch.randint(-1, 2, (1,)))
    neighbour = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
    return torch.where(mask, neighbour, x), mask


def loss_blindspot(g, I1, mask, L):
    """Gamma loss using I1 itself as the target, evaluated only at masked pixels."""
    g = g.clamp(-20, 20)
    per_pixel = L * (g + I1 * torch.exp(-g))
    m = mask.float()
    return (per_pixel * m).sum() / m.sum().clamp(min=1.0)