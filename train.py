"""
Cross-validated comparison of uplift meta-learners for the two sub-problems:

    CASH problem : T = (strategy == cash), Y = cash_sign_30d
                   -> "does the Cash push lift cash-loan signing?"
    CARD problem : T = (strategy == card), Y = card_sign_30d
                   -> "does the Card push lift credit-card opening?"

For each problem we produce out-of-fold (OOF) uplift predictions with stratified
K-fold CV (stratifying on the treatment x outcome cell so every fold preserves
the rare-positive / arm balance), then score with Qini and normalised AUUC.

Outputs
-------
reports/cv_results.csv          model x problem leaderboard
reports/decile_<prob>_<m>.csv   uplift-by-decile for the winning model
outputs/oof_<problem>.npy       OOF uplift (for plotting / ensembling)
"""

import json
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
OUTPUTS = os.path.join(ROOT, "outputs")

PROBLEMS = {
    # name : (treated strategy, outcome column)
    "cash": ("cash", "cash_sign_30d"),
    "card": ("card", "card_sign_30d"),
}

N_SPLITS = 5
SEED = 42


def stratify_key(treatment_flag, y):
    return treatment_flag.astype(str) + "_" + y.astype(str)


def run_cv(Xtr, cat_cols, treatment_flag, y, model_name, n_splits=N_SPLITS):
    """Return OOF uplift predictions for one meta-learner."""
    oof = np.zeros(len(Xtr))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    strat = stratify_key(treatment_flag, y)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xtr, strat)):
        model = M.MODELS[model_name]()
        model.fit(
            Xtr.iloc[tr_idx], treatment_flag[tr_idx], y[tr_idx], cat_cols,
            seed=SEED + fold,
        )
        oof[va_idx] = model.predict_uplift(Xtr.iloc[va_idx])
    return oof


def main():
    os.makedirs(REPORTS, exist_ok=True)
    os.makedirs(OUTPUTS, exist_ok=True)

    train, test = D.load_raw(TRAIN_CSV, TEST_CSV)
    Xtr, Xte, feat_cols, cat_cols = D.build_features(train, test)
    print(f"Features: {len(feat_cols)} | categorical: {cat_cols}")
    print(f"Train rows: {len(Xtr)} | Test rows: {len(Xte)}")

    leaderboard = []
    best = {}

    for pname, (treated_strategy, ycol) in PROBLEMS.items():
        print(f"\n{'='*60}\nPROBLEM: {pname}  (treated={treated_strategy}, y={ycol})\n{'='*60}")
        treatment_flag = (train[D.TREATMENT_COL] == treated_strategy).astype(int).values
        y = train[ycol].astype(int).values
        # raw ATE for reference
        ate = y[treatment_flag == 1].mean() - y[treatment_flag == 0].mean()
        print(f"  raw ATE (treated-control) = {ate:+.5f} | "
              f"treated n={int(treatment_flag.sum())}, control n={int((1-treatment_flag).sum())}")

        results_this = []
        oof_store = {}
        for mname in M.MODELS:
            oof = run_cv(Xtr, cat_cols, treatment_flag, y, mname)
            oof_store[mname] = oof
            qini = Q.qini_coefficient(y, treatment_flag, oof)
            auuc = Q.auuc_score(y, treatment_flag, oof)
            print(f"  {mname:16s}  Qini={qini:+.4f}  AUUC(norm)={auuc:+.4f}")
            leaderboard.append({"problem": pname, "model": mname,
                                "qini": qini, "auuc_norm": auuc, "raw_ate": ate})
            results_this.append((mname, qini, oof))

        # rank-average ensemble of all meta-learners (rank-based -> robust to
        # the different output scales of class_transform vs the others)
        def rankavg(names):
            ranks = [pd.Series(oof_store[n]).rank(pct=True).values for n in names]
            return np.mean(ranks, axis=0)
        ens_all = rankavg(list(M.MODELS.keys()))
        q_ens = Q.qini_coefficient(y, treatment_flag, ens_all)
        a_ens = Q.auuc_score(y, treatment_flag, ens_all)
        print(f"  {'ensemble_rankavg':16s}  Qini={q_ens:+.4f}  AUUC(norm)={a_ens:+.4f}")
        leaderboard.append({"problem": pname, "model": "ensemble_rankavg",
                            "qini": q_ens, "auuc_norm": a_ens, "raw_ate": ate})
        results_this.append(("ensemble_rankavg", q_ens, ens_all))

        # winner by Qini
        results_this.sort(key=lambda r: r[1], reverse=True)
        win_name, win_qini, win_oof = results_this[0]
        best[pname] = win_name
        print(f"  --> winner: {win_name} (Qini={win_qini:+.4f})")
        np.save(os.path.join(OUTPUTS, f"oof_{pname}.npy"), win_oof)

        dec = Q.uplift_by_decile(y, treatment_flag, win_oof)
        dec.to_csv(os.path.join(REPORTS, f"decile_{pname}_{win_name}.csv"), index=False)
        print(dec[["decile", "n", "resp_treated", "resp_control",
                   "observed_uplift", "pred_uplift_mean"]].to_string(index=False))

    lb = pd.DataFrame(leaderboard)
    lb.to_csv(os.path.join(REPORTS, "cv_results.csv"), index=False)
    with open(os.path.join(REPORTS, "best_models.json"), "w") as f:
        json.dump(best, f, indent=2)
    print(f"\nSaved leaderboard -> {os.path.join(REPORTS, 'cv_results.csv')}")
    print("Best models:", best)


if __name__ == "__main__":
    main()
