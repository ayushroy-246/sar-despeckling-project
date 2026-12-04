"""P4: metrics, model inference, and the comparison table/figure."""
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import config

EPS = 1e-6


def psnr(Rhat, R):
    """Mean PSNR over images (data_range = 1.0). Arrays (N,1,H,W)."""
    return float(np.mean([peak_signal_noise_ratio(R[i, 0], Rhat[i, 0], data_range=1.0)
                          for i in range(len(R))]))


def ssim(Rhat, R):
    return float(np.mean([structural_similarity(R[i, 0], Rhat[i, 0], data_range=1.0)
                          for i in range(len(R))]))


def bias_ratio(Rhat, R):
    """Radiometric bias: mean(Rhat)/mean(R). 1.0 = unbiased."""
    return float(np.mean(Rhat) / np.mean(R))


@torch.no_grad()
def predict_rhat(model, I, device=None, bs=256):
    """Run the U-Net on intensity images I (N,1,H,W) and return Rhat = exp(g)."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(I), bs):
        x = torch.from_numpy(I[i:i + bs]).to(device)
        g = model(torch.log(x.clamp(min=EPS))).clamp(-20, 20)
        out.append(torch.exp(g).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def compare_all(methods, I_test, R_test, L, tag="", n_fig=3):
    """methods: dict name -> function(I) -> Rhat. Returns DataFrame
    (method, PSNR, SSIM, bias_ratio) and saves a comparison figure."""
    methods = {"Noisy input": (lambda I: I), **methods}
    outputs = {name: fn(I_test) for name, fn in methods.items()}

    rows = []
    for name, Rhat in outputs.items():
        rows.append({"method": name,
                     "PSNR": round(psnr(Rhat, R_test), 3),
                     "SSIM": round(ssim(Rhat, R_test), 4),
                     "bias_ratio": round(bias_ratio(Rhat, R_test), 4)})
    df = pd.DataFrame(rows)

    cols = ["Clean R"] + list(outputs.keys())
    fig, axes = plt.subplots(n_fig, len(cols), figsize=(2.2 * len(cols), 2.3 * n_fig))
    for r in range(n_fig):
        imgs = [R_test[r, 0]] + [outputs[n][r, 0] for n in outputs]
        for c, (ax, img) in enumerate(zip(axes[r], imgs)):
            ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if r == 0:
                ax.set_title(cols[c], fontsize=8)
    plt.suptitle(f"L = {L}", y=1.0)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / f"comparison_L{L}{tag}.png", dpi=130)
    plt.close()
    return df