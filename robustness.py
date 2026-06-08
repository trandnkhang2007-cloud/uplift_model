"""
Multi-seed robustness of the chosen learners.

Qini is noisy when positives are rare, so a single CV number can mislead. We
re-run the full stratified CV under several seeds and report mean +/- std Qini
for every learner (incl. the rank-average ensemble), per problem.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(__file__))
import data as D
import models as M
import metrics as Q

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(ROOT, "data", "dazone_sample.csv")
TEST_CSV = os.path.join(ROOT, "data", "dazone_sample_test.csv")
REPORTS = os.path.join(ROOT, "reports")

PROBLEMS = {"cash": ("cash", "cash_sign_30d"), "card": ("card", "card_sign_30d")}
SEEDS = [42, 7, 2024]
N_SPLITS = 5


def oof_for_seed(Xtr, cat_cols, tflag, y, mname, seed):
    oof = np.zeros(len(Xtr))
    strat = tflag.astype(str) + "_" + y.astype(str)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(Xtr, strat)):
        mdl = M.MODELS[mname]().fit(Xtr.iloc[tr], tflag[tr], y[tr], cat_cols,
                                    seed=seed + fold)
        oof[va] = mdl.predict_uplift(Xtr.iloc[va])
    return oof


def main():
    train, test = D.load_raw(TRAIN_CSV, TEST_CSV)
    Xtr, Xte, feat_cols, cat_cols = D.build_features(train, test)

    rows = []
    for pname, (treated_strategy, ycol) in PROBLEMS.items():
        tflag = (train[D.TREATMENT_COL] == treated_strategy).astype(int).values
        y = train[ycol].astype(int).values
        per_model = {m: [] for m in list(M.MODELS) + ["ensemble_rankavg"]}
        for seed in SEEDS:
            oof_store = {}
            for mname in M.MODELS:
                oof = oof_for_seed(Xtr, cat_cols, tflag, y, mname, seed)
                oof_store[mname] = oof
                per_model[mname].append(Q.qini_coefficient(y, tflag, oof))
            ens = np.mean([pd.Series(oof_store[m]).rank(pct=True).values
                           for m in M.MODELS], axis=0)
            per_model["ensemble_rankavg"].append(Q.qini_coefficient(y, tflag, ens))
        for mname, vals in per_model.items():
            rows.append({"problem": pname, "model": mname,
                         "qini_mean": np.mean(vals), "qini_std": np.std(vals),
                         "n_seeds": len(vals)})
            print(f"{pname:5s} {mname:18s} Qini = {np.mean(vals):+.4f} "
                  f"+/- {np.std(vals):.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(REPORTS, "robustness.csv"), index=False)
    print(f"\nSaved -> {os.path.join(REPORTS, 'robustness.csv')}")


if __name__ == "__main__":
    main()
