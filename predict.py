"""
Fit the chosen model(s) on the FULL training set and write per-customer uplift
predictions for the test set.

Reads reports/best_models.json (written by train.py) to know the winning learner
per problem. If the winner is the rank-average ensemble, all learners are fit
and rank-averaged.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import data as D
import models as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(ROOT, "data", "dazone_sample.csv")
TEST_CSV = os.path.join(ROOT, "data", "dazone_sample_test.csv")
REPORTS = os.path.join(ROOT, "reports")
OUTPUTS = os.path.join(ROOT, "outputs")

PROBLEMS = {"cash": ("cash", "cash_sign_30d"), "card": ("card", "card_sign_30d")}
SEED = 42


def fit_predict(Xtr, cat_cols, treatment_flag, y, Xte, model_name):
    if model_name == "ensemble_rankavg":
        ranks = []
        for mname in M.MODELS:
            mdl = M.MODELS[mname]().fit(Xtr, treatment_flag, y, cat_cols, seed=SEED)
            ranks.append(pd.Series(mdl.predict_uplift(Xte)).rank(pct=True).values)
        return np.mean(ranks, axis=0)
    mdl = M.MODELS[model_name]().fit(Xtr, treatment_flag, y, cat_cols, seed=SEED)
    return mdl.predict_uplift(Xte)


def main():
    with open(os.path.join(REPORTS, "best_models.json")) as f:
        best = json.load(f)
    print("Best models:", best)

    train, test = D.load_raw(TRAIN_CSV, TEST_CSV)
    Xtr, Xte, feat_cols, cat_cols = D.build_features(train, test)

    out = pd.DataFrame({"customer_id": test["customer_id"],
                        "treatment": test["treatment"]})
    for pname, (treated_strategy, ycol) in PROBLEMS.items():
        tflag = (train[D.TREATMENT_COL] == treated_strategy).astype(int).values
        y = train[ycol].astype(int).values
        pred = fit_predict(Xtr, cat_cols, tflag, y, Xte, best[pname])
        out[f"uplift_{pname}"] = pred
        print(f"{pname}: model={best[pname]}  mean={pred.mean():+.4f}  "
              f"std={pred.std():.4f}")

    # uplift score on the product matching each customer's assigned strategy.
    # NB: cash uses a rank-ensemble (a percentile, always in [0,1]) while card
    # uses a signed uplift -- the two scores are NOT on a comparable scale, so a
    # naive `> 0` test is meaningless for cash. We therefore express
    # effectiveness as a within-arm percentile and threshold it at the cutoff
    # validated on out-of-fold deciles:
    #   * CASH: OOF uplift stays positive through decile 8, negative in 9-10
    #           -> "effective" = top 80%  (percentile >= 0.20)
    #   * CARD: OOF uplift positive only in deciles 1-4
    #           -> "effective" = top 40%  (percentile >= 0.60)
    # These cutoffs are a business lever (contact-cost vs. conversion-value);
    # they are documented here and easy to re-tune.
    CUTOFF = {"cash": 0.20, "card": 0.60}

    out["assigned_score"] = np.where(out["treatment"] == "cash",
                                     out["uplift_cash"], out["uplift_card"])
    # percentile of the assigned-product uplift within the customer's own arm
    out["assigned_uplift_pctile"] = (
        out.groupby("treatment")["assigned_score"].rank(pct=True)
    )
    thresh = out["treatment"].map(CUTOFF)
    out["effective_flag"] = (out["assigned_uplift_pctile"] >= thresh).astype(int)

    path = os.path.join(OUTPUTS, "predictions.csv")
    out.to_csv(path, index=False)
    print(f"\nWrote {len(out)} predictions -> {path}")
    print(out["effective_flag"].value_counts().rename("effective_flag").to_string())
    print("\nHead:\n", out.head().to_string(index=False))


if __name__ == "__main__":
    main()
