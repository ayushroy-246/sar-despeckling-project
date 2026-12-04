"""Training loop.
   python train.py --loss gamma --L 1 --epochs 25
   python train.py --loss gamma --L 1 --overfit      (sanity check on 10 patches)"""
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

import config
from data import get_splits, SpeckleDataset, make_speckle_pair
from model import UNet
from losses import compute_loss, make_blindspot_input, loss_blindspot, EPS
from evaluate import psnr


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_loss(model, loss_name, I1, I2, L):
    x = torch.log(I1.clamp(min=EPS))
    if loss_name == "blindspot":
        x_in, mask = make_blindspot_input(x)
        return loss_blindspot(model(x_in), I1, mask, L)
    return compute_loss(loss_name, model(x), I2, L)


def train(loss_name, L, epochs=config.EPOCHS, lr=config.LR, device=None,
          batch_size=config.BATCH_SIZE, base=config.BASE_CH, patch=config.PATCH,
          data_dir=None, max_patches=None, corr_sigma=0.0,
          overfit_small=False, force=False):
    device = device or get_device()
    tag = config.make_tag(loss_name, L, corr_sigma) + ("_overfit" if overfit_small else "")
    ckpt_path = config.CKPT_DIR / f"{tag}.pt"
    if ckpt_path.exists() and not force and not overfit_small:
        print(f"[skip] {ckpt_path.name} exists (use --force to retrain)")
        return ckpt_path

    splits = get_splits(data_dir, patch, max_patches)
    R_train, R_val = splits["train"], splits["val"]
    if overfit_small:
        R_train = R_train[:10]
        R_val = R_train
        epochs, batch_size = 300, 10
    print(f"=== training {tag} | device={device} | train patches={len(R_train)} ===")

    train_ds = SpeckleDataset(R_train, L, train=True, corr_sigma=corr_sigma)
    val_ds = SpeckleDataset(R_val, L, train=False, corr_sigma=corr_sigma)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = UNet(1, 1, base).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train": [], "val": []}
    best = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for I1, I2, _ in tqdm(train_loader, leave=False, disable=overfit_small):
            I1, I2 = I1.to(device), I2.to(device)
            loss = run_loss(model, loss_name, I1, I2, L)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(I1)
            n += len(I1)
        train_loss = total / n

        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for I1, I2, _ in val_loader:
                I1, I2 = I1.to(device), I2.to(device)
                vt += run_loss(model, loss_name, I1, I2, L).item() * len(I1)
                vn += len(I1)
        val_loss = vt / vn

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        if not np.isfinite(train_loss):
            print("Loss is NaN/inf -> lower --lr (try 1e-4) and rerun.")
            break
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), ckpt_path)
        if (not overfit_small) or epoch % 20 == 0:
            print(f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f}")

    # save history + loss curve
    with open(config.RESULTS_DIR / f"history_{tag}.json", "w") as f:
        json.dump(history, f)
    plt.figure(figsize=(5, 3.5))
    plt.plot(history["train"], label="train")
    plt.plot(history["val"], label="val")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title(tag); plt.legend()
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / f"curve_{tag}.png", dpi=120)
    plt.close()

    if overfit_small:   # quick learning check
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        I1, _ = make_speckle_pair(R_train, L, seed=0, corr_sigma=corr_sigma)
        with torch.no_grad():
            x = torch.log(torch.from_numpy(I1).clamp(min=EPS)).to(device)
            Rhat = torch.exp(model(x).clamp(-20, 20)).cpu().numpy()
        print(f"PSNR noisy input: {psnr(I1, R_train):.2f} dB | "
              f"PSNR network output: {psnr(Rhat, R_train):.2f} dB "
              f"(output should be clearly higher)")
    return ckpt_path


def load_model(loss_name, L, base=config.BASE_CH, device=None, corr_sigma=0.0):
    device = device or get_device()
    path = config.CKPT_DIR / f"{config.make_tag(loss_name, L, corr_sigma)}.pt"
    model = UNet(1, 1, base)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", default="gamma",
                    choices=["naive", "corrected", "gamma", "blindspot"])
    ap.add_argument("--L", type=float, default=1)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--base", type=int, default=config.BASE_CH)
    ap.add_argument("--patch", type=int, default=config.PATCH)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--max_patches", type=int, default=None)
    ap.add_argument("--corr_sigma", type=float, default=0.0)
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    L = int(a.L) if float(a.L).is_integer() else a.L
    train(a.loss, L, a.epochs, a.lr, None, a.batch_size, a.base, a.patch,
          a.data_dir, a.max_patches, a.corr_sigma, a.overfit, a.force)