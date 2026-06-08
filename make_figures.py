"""
Figures for the report: Qini curves and uplift-by-decile bar charts, built from
the saved out-of-fold predictions (outputs/oof_<problem>.npy) of the winning
models.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import data as D
import metrics as Q

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(ROOT, "data", "dazone_sample.csv")
TEST_CSV = os.path.join(ROOT, "data", "dazone_sample_test.csv")
OUTPUTS = os.path.join(ROOT, "outputs")
FIGS = os.path.join(ROOT, "reports", "figures")

PROBLEMS = {"cash": ("cash", "cash_sign_30d"), "card": ("card", "card_sign_30d")}


def main():
    os.makedirs(FIGS, exist_ok=True)
    train, _ = D.load_raw(TRAIN_CSV, TEST_CSV)

    for pname, (treated_strategy, ycol) in PROBLEMS.items():
        oof_path = os.path.join(OUTPUTS, f"oof_{pname}.npy")
        if not os.path.exists(oof_path):
            print(f"skip {pname}: {oof_path} missing (run train.py first)")
            continue
        oof = np.load(oof_path)
        tflag = (train[D.TREATMENT_COL] == treated_strategy).astype(int).values
        y = train[ycol].astype(int).values

        # --- Qini curve ---
        x, q = Q.qini_curve(y, tflag, oof)
        qcoef = Q.qini_coefficient(y, tflag, oof)
        plt.figure(figsize=(6, 5))
        plt.plot(x, q, label=f"model (Qini={qcoef:+.4f})", lw=2)
        plt.plot([0, 1], [0, q[-1]], "--", color="grey", label="random")
        plt.xlabel("fraction of customers targeted (by predicted uplift)")
        plt.ylabel("cumulative incremental responders")
        plt.title(f"Qini curve — {pname.upper()} uplift")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(FIGS, f"qini_{pname}.png"), dpi=130)
        plt.close()

        # --- decile bar chart ---
        dec = Q.uplift_by_decile(y, tflag, oof)
        plt.figure(figsize=(7, 4.5))
        plt.bar(dec["decile"], dec["observed_uplift"] * 100, color="#2b8cbe")
        plt.axhline(0, color="k", lw=0.8)
        plt.xlabel("predicted-uplift decile (1 = highest)")
        plt.ylabel("observed uplift (treated − control), pp")
        plt.title(f"Observed uplift by predicted decile — {pname.upper()}")
        plt.xticks(dec["decile"]); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(FIGS, f"decile_{pname}.png"), dpi=130)
        plt.close()
        print(f"{pname}: wrote qini_{pname}.png, decile_{pname}.png")


if __name__ == "__main__":
    main()
