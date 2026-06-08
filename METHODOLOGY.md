# Methodology — Implementation Approach

How the uplift model is built, evaluated, and turned into per-customer actions.
Code: [`../src/`](../src/).

## 1. Framing: two uplift sub-problems

Because assignment is random and there is no pure control, each arm is the
quasi-control for the other product (see `EDA_AND_ANALYSIS.md` §4). We define:

| sub-problem | treated (T=1) | control (T=0) | outcome Y |
|-------------|---------------|---------------|-----------|
| **CASH** | strategy = cash | strategy = card | `cash_sign_30d` |
| **CARD** | strategy = card | strategy = cash | `card_sign_30d` |

Goal per sub-problem: estimate **uplift(x) = P(Y=1 | T=1, x) − P(Y=1 | T=0, x)**
and *rank* customers by it.

## 2. Base learner

**LightGBM** (`src/models.py`, `DEFAULT_PARAMS`). The positive class is rare
(3–6%) and the uplift signal is small, so the configuration is deliberately
**heavily regularised** to avoid overfitting noise:

```
n_estimators=600, learning_rate=0.03, num_leaves=31,
min_child_samples=200,            # large leaves -> stable on rare positives
subsample=0.8, colsample_bytree=0.8,
reg_lambda=5.0, reg_alpha=1.0
```

Early stopping on a held-out 15% slice (AUC) within each fit.

## 3. Uplift meta-learners (we compare four + an ensemble)

All expose the same `fit(X, treatment, y, cat_features)` / `predict_uplift(X)`
interface (`src/models.py`).

| learner | idea | strength / weakness |
|---------|------|---------------------|
| **S-learner** | one model with the treatment flag as a feature; `f(x,1) − f(x,0)` | low variance; can under-fit the interaction |
| **T-learner** | one model per arm; difference of the two | flexible; noisy on the rare-positive arm |
| **X-learner** | impute effects on the opposite arm, model the effect directly, propensity-weighted | designed for imbalanced arms + small effects |
| **Class-transform** | Lai/Kane transformed target with propensity weighting (arms are 55/45) → one weighted classifier | robust when the effect is tiny/noisy |
| **Ensemble** | **rank-average** of all four (rank-based → scale-free) | cancels idiosyncratic noise; usually the most robust ranking |

The ensemble averages each learner's **percentile rank** (not raw scores),
because the learners output on different scales (e.g. class-transform returns a
signed `2p−1`). Rank-averaging is the right way to combine heterogeneous-scale
rankers.

## 4. Evaluation — why not accuracy

The individual treatment effect is never observed, and positives are rare, so we
use uplift-specific evaluation (`src/metrics.py`):

* **Qini coefficient** — normalised area between the model's Qini curve and the
  random line, in [−1, 1]. 0 = random targeting; higher = better ranking.
* **Normalised AUUC** — area under the uplift curve vs. random, scale-free.
* **Uplift-by-decile** — the headline diagnostic: rank all customers by predicted
  uplift, cut into 10 equal bins, and within each bin compare the *observed*
  treated-vs-control response gap. A good model is **monotone decreasing**: large
  positive lift in the top decile, ~0 / negative in the bottom.

**Cross-validation.** 5-fold **stratified** CV, stratifying on the
`treatment × outcome` cell so every fold preserves the rare-positive / arm
balance. All metrics are computed on **out-of-fold (OOF)** predictions — data the
model never saw during fitting.

**Robustness.** Because Qini is noisy with rare positives, we repeat the full CV
across **3 seeds** (42, 7, 2024) and report mean ± std (`src/robustness.py`). A
winner must beat rivals by more than the seed-to-seed std.

## 5. Model selection (result)

| sub-problem | winner | Qini (mean ± std) |
|-------------|--------|-------------------|
| CASH | **rank-average ensemble** | +0.0796 ± 0.0033 |
| CARD | **class-transform** | +0.0460 ± 0.0041 |

The ensemble wins cash by ~0.012 Qini (≫ ±0.003 std). On card the
tree-difference learners (S/T/X) are weak *and* high-variance — the effect is too
small for them to learn reliably — so the propensity-weighted class-transform
wins. Winners are written to `reports/best_models.json` and consumed by
`predict.py`.

## 6. From scores to decisions

`src/predict.py` fits the winning model(s) on the **full** training set and
writes per-customer uplift scores for the test set, plus:

* `assigned_uplift_pctile` — within-arm percentile of the uplift score for the
  product matching the customer's assigned strategy.
* `effective_flag` — 1 if that percentile clears the cutoff **validated on the
  OOF deciles** (cash → top 80%, where deciles 1–8 were positive; card → top 40%,
  deciles 1–4 positive). A naive `score > 0` is invalid because cash uses a rank
  score; the percentile cutoff is the correct rule. The cutoff is a business
  lever (contact cost vs. conversion value), set once in `predict.py`.

## 7. Next-best-action (recommend the better product)

`src/next_best_action.py`. The cash and card scores live on different scales, so
to compare them we **calibrate both to a common unit — estimated incremental
conversion in percentage points**:

1. rank the OOF scores into quantile bins;
2. measure the *observed* uplift (treated − control) per bin (in pp);
3. fit an **isotonic** (monotone) curve `percentile → uplift_pp`, weighted by bin
   size — this enforces the ranking assumption and de-noises the bins;
4. map each test score to its OOF percentile, read off the curve.

Now `uplift_cash_pp` and `uplift_card_pp` are comparable, so:

```
recommended_product   = argmax(uplift_cash_pp, uplift_card_pp)
recommended_uplift_pp = that maximum
recommend_contact     = 1 if the best product still has positive lift
```

This produces a per-customer "offer this product" recommendation that, in
expectation, nearly doubles incremental conversions vs. the random assignment
(see `REPORT.md`). The calibrated pp are estimates for **prioritisation**, not
guaranteed outcomes — the test set has no labels.
