"""
Next-best-action: for every test customer, recommend WHICH product to offer
(cash vs card) to maximise the incremental conversion the push creates.

The two winning models output scores on DIFFERENT scales (cash = rank-ensemble
percentile in [0,1]; card = signed class-transform uplift), so they cannot be
compared directly. We first **calibrate** each score onto a common, meaningful
unit -- estimated incremental conversion in percentage points (pp) -- using the
out-of-fold (OOF) data:

  1. rank the OOF scores into quantile bins;
  2. measure the *observed* uplift (treated_rate - control_rate) in each bin;
  3. fit an isotonic (monotone) curve  percentile -> uplift_pp  (weighted by
     bin size) -- this enforces the ranking assumption and de-noises the bins.

A test customer's score is mapped to its percentile vs. the OOF distribution,
then read off the calibration curve. Now `uplift_cash_pp` and `uplift_card_pp`
are in the same unit and directly comparable, so:

  recommended_product   = argmax(uplift_cash_pp, uplift_card_pp)
  recommended_uplift_pp = that maximum
  recommend_contact     = 1 if the best product still has positive uplift, else 0
                          (if BOTH products have <=0 expected lift, don't contact)

Outputs `outputs/predictions.csv` augmented with the calibrated columns and the
recommendation, plus a short policy summary.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(__file__))
import data as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(ROOT, "data", "dazone_sample.csv")
TEST_CSV = os.path.join(ROOT, "data", "dazone_sample_test.csv")
OUTPUTS = os.path.join(ROOT, "outputs")

PROBLEMS = {"cash": ("cash", "cash_sign_30d"), "card": ("card", "card_sign_30d")}
N_BINS = 20


def build_calibrator(oof_score, treatment, y, n_bins=N_BINS):
    """Return (isotonic_curve, sorted_oof_scores).

    isotonic maps a score-percentile (0..1) to estimated uplift in pp.
    """
    df = pd.DataFrame({"s": oof_score, "t": treatment, "y": y.astype(float)})
    df["pct"] = df["s"].rank(pct=True, method="first")
    df["bin"] = pd.qcut(df["pct"], n_bins, labels=False, duplicates="drop")

    bx, by, bw = [], [], []
    for _, g in df.groupby("bin"):
        t1, t0 = g[g.t == 1], g[g.t == 0]
        if len(t1) == 0 or len(t0) == 0:
            continue
        bx.append(g["pct"].mean())
        by.append((t1.y.mean() - t0.y.mean()) * 100.0)   # pp
        bw.append(len(g))
    bx, by, bw = np.array(bx), np.array(by), np.array(bw)

    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(bx, by, sample_weight=bw)
    return iso, np.sort(oof_score)


def score_to_pp(test_score, iso, sorted_oof):
    """Map raw test scores to calibrated uplift (pp) via their OOF percentile."""
    pct = np.searchsorted(sorted_oof, test_score, side="right") / len(sorted_oof)
    return iso.predict(pct)


def main():
    train, test = D.load_raw(TRAIN_CSV, TEST_CSV)
    preds = pd.read_csv(os.path.join(OUTPUTS, "predictions.csv"))

    calibrated = {}
    for pname, (treated_strategy, ycol) in PROBLEMS.items():
        oof = np.load(os.path.join(OUTPUTS, f"oof_{pname}.npy"))
        tflag = (train[D.TREATMENT_COL] == treated_strategy).astype(int).values
        y = train[ycol].astype(int).values
        iso, sorted_oof = build_calibrator(oof, tflag, y)
        pp = score_to_pp(preds[f"uplift_{pname}"].values, iso, sorted_oof)
        preds[f"uplift_{pname}_pp"] = pp
        calibrated[pname] = pp
        # sanity: calibration should roughly recover the raw ATE on average
        print(f"{pname}: calibrated uplift  mean={pp.mean():+.3f}pp  "
              f"min={pp.min():+.3f}  max={pp.max():+.3f}")

    cash_pp = calibrated["cash"]
    card_pp = calibrated["card"]
    preds["recommended_product"] = np.where(cash_pp >= card_pp, "cash", "card")
    preds["recommended_uplift_pp"] = np.maximum(cash_pp, card_pp)
    preds["recommend_contact"] = (preds["recommended_uplift_pp"] > 0).astype(int)

    # does the model's recommendation differ from the random assignment?
    preds["differs_from_assigned"] = (
        preds["recommended_product"] != preds["treatment"]).astype(int)

    path = os.path.join(OUTPUTS, "predictions.csv")
    preds.to_csv(path, index=False)

    print("\n=== Next-best-action policy summary ===")
    print("recommended_product:",
          preds["recommended_product"].value_counts().to_dict())
    print("recommend_contact:",
          preds["recommend_contact"].value_counts().to_dict())
    print(f"recommendation differs from random assignment for "
          f"{preds['differs_from_assigned'].mean()*100:.1f}% of customers")

    # crude value comparison: expected incremental conversions (sum of pp/100)
    assigned_pp = np.where(preds["treatment"] == "cash", cash_pp, card_pp)
    exp_assigned = np.clip(assigned_pp, 0, None).sum() / 100.0
    exp_nba = preds.loc[preds.recommend_contact == 1,
                        "recommended_uplift_pp"].sum() / 100.0
    print(f"\nExpected incremental conversions on the {len(preds)} test customers:")
    print(f"  follow random assignment (only positive)  : ~{exp_assigned:.0f}")
    print(f"  follow next-best-action recommendation     : ~{exp_nba:.0f}")
    print(f"\nAugmented file written -> {path}")
    print("\nExamples:")
    cols = ["customer_id", "treatment", "uplift_cash_pp", "uplift_card_pp",
            "recommended_product", "recommended_uplift_pp", "recommend_contact"]
    print(preds[cols].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
