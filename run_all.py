"""Day-2 integration script. Trains all losses for each L, evaluates on the fixed
test set, saves tables + figures in results/.
   python run_all.py --looks 1 4 --epochs 25
   python run_all.py --looks 1 --stretch --corr_sigma 1.0    (correlated speckle + blind-spot)"""
import argparse
from functools import partial
import pandas as pd

import config
from data import get_splits, make_fixed_set, save_speckle_figure, neighbor_correlation
from train import train, load_model, get_device
from evaluate import compare_all, predict_rhat
from baselines import lee_filter, median_filter_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--looks", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--base", type=int, default=config.BASE_CH)
    ap.add_argument("--patch", type=int, default=config.PATCH)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--max_patches", type=int, default=None)
    ap.add_argument("--corr_sigma", type=float, default=0.0)
    ap.add_argument("--stretch", action="store_true", help="also train the blind-spot model")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    device = get_device()
    print("device:", device)
    splits = get_splits(a.data_dir, a.patch, a.max_patches)
    save_speckle_figure(splits["test"], config.RESULTS_DIR / "speckle_examples.png")

    losses = list(config.LOSS_NAMES) + (["blindspot"] if a.stretch else [])
    all_tables = []

    for L in a.looks:
        for name in losses:
            train(name, L, a.epochs, a.lr, device, a.batch_size, a.base, a.patch,
                  a.data_dir, a.max_patches, a.corr_sigma, False, a.force)

        I1, I2, R = make_fixed_set(splits["test"], L, corr_sigma=a.corr_sigma)
        print(f"L={L}: neighbour correlation of test noise = "
              f"{neighbor_correlation(I1 / R):.3f}")

        methods = {}
        for name in losses:
            model = load_model(name, L, a.base, device, a.corr_sigma)
            methods[f"U-Net {name}"] = partial(predict_rhat, model, device=device)
        methods["Lee 7x7"] = partial(lee_filter, L=L, win=7)
        methods["Median 5x5"] = partial(median_filter_batch, size=5)

        tag = f"_corr{a.corr_sigma:g}" if a.corr_sigma > 0 else ""
        df = compare_all(methods, I1, R, L, tag=tag)
        df.insert(0, "L", L)
        print(f"\n===== Results, L={L} =====")
        print(df.to_string(index=False))
        df.to_csv(config.RESULTS_DIR / f"results_L{L}{tag}.csv", index=False)
        all_tables.append(df)

    full = pd.concat(all_tables, ignore_index=True)
    full.to_csv(config.RESULTS_DIR / f"results_all{tag}.csv", index=False)
    print("\nSaved tables and figures to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()