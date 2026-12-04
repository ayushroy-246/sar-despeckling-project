"""P3: numerical sanity checks of the losses. Run: python test_losses.py"""
import numpy as np
import torch
from losses import bias_const, loss_naive, loss_corrected, loss_gamma

print("bias_const(1) =", round(bias_const(1), 4), "(expected about -0.577)")
print("bias_const(4) =", round(bias_const(4), 4), "(expected about -0.130)")
print("exp(c): L=1 ->", round(np.exp(bias_const(1)), 3), "| L=4 ->", round(np.exp(bias_const(4)), 3))

rng = np.random.default_rng(0)
R_true = 0.5
grid = np.linspace(np.log(0.05), np.log(1.5), 500)

for L in (1, 4):
    I2 = torch.tensor(R_true * rng.gamma(L, 1.0 / L, size=200_000), dtype=torch.float32)
    print(f"\n--- L={L}: mean of I2 = {I2.mean():.4f} (true R = {R_true}) ---")
    fns = {
        "naive":     lambda g: loss_naive(g, I2),
        "corrected": lambda g: loss_corrected(g, I2, L),
        "gamma":     lambda g: loss_gamma(g, I2, L),
    }
    for name, fn in fns.items():
        vals = [fn(torch.tensor(float(g))).item() for g in grid]
        best_r = np.exp(grid[int(np.argmin(vals))])
        print(f"{name:9s}: loss minimised at r = {best_r:.3f}  (ratio r/R = {best_r / R_true:.3f})")
    expect_naive = np.exp(bias_const(L))
    print(f"expected ratio: naive ~ {expect_naive:.3f}, corrected ~ 1, gamma ~ 1")