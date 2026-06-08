# Results Report

Goal: predict per customer whether the assigned advertising strategy is
**effective** (increases the probability of taking the targeted product). See
`PROBLEM.md` for the brief, `METHODOLOGY.md` for the approach.

## 1. Setup recap

Two randomized arms, each a quasi-control for the *other* product:

| sub-problem | treated | control | outcome | raw ATE |
|-------------|---------|---------|---------|---------|
| **CASH** | cash (75,612) | card (61,380) | `cash_sign_30d` | **+0.76 pp** (6.26% vs 5.50%) |
| **CARD** | card (61,380) | cash (75,612) | `card_sign_30d` | **+0.24 pp** (2.84% vs 2.61%) |

Evaluation: **Qini** + normalised **AUUC** on 5-fold stratified out-of-fold
predictions.

## 2. Model leaderboard (5-fold CV, seed 42)

**CASH**

| model | Qini | AUUC (norm) |
|-------|------|-------------|
| s_learner | +0.0650 | +0.982 |
| t_learner | +0.0532 | +0.803 |
| x_learner | +0.0521 | +0.786 |
| class_transform | +0.0332 | +0.502 |
| **ensemble_rankavg** ⭐ | **+0.0842** | **+1.271** |

**CARD**

| model | Qini | AUUC (norm) |
|-------|------|-------------|
| s_learner | +0.0164 | +0.374 |
| t_learner | +0.0136 | +0.309 |
| x_learner | +0.0068 | +0.155 |
| **class_transform** ⭐ | **+0.0454** | **+1.034** |
| ensemble_rankavg | +0.0422 | +0.961 |

The four cash learners make *different* errors; rank-averaging cancels their
idiosyncratic noise, lifting Qini from 0.065 (best single) to **0.084** (+30%).

## 3. Does the model find persuadable customers?

### CASH — uplift by predicted decile (out-of-fold)

| decile (1=top) | n | treated resp. | control resp. | **observed uplift** |
|---|---|---|---|---|
| 1 | 13,700 | 22.56% | 16.90% | **+5.66 pp** |
| 2 | 13,699 | 12.31% | 9.15% | **+3.17 pp** |
| 3 | 13,699 | 6.16% | 5.37% | +0.79 pp |
| 4 | 13,699 | 4.86% | 4.34% | +0.52 pp |
| 5 | 13,699 | 3.48% | 3.10% | +0.38 pp |
| 6 | 13,699 | 3.47% | 2.63% | +0.84 pp |
| 7 | 13,699 | 2.64% | 2.48% | +0.16 pp |
| 8 | 13,699 | 3.19% | 2.82% | +0.36 pp |
| 9 | 13,699 | 2.71% | 3.15% | **−0.44 pp** |
| 10 | 13,700 | 3.02% | 3.69% | **−0.67 pp** |

Strongly monotone: the top decile lifts **+5.66 pp** (**7.5×** the +0.76 pp
average); the bottom two deciles are **negative** ("sleeping dogs" — the push
lowers conversion).

![Qini cash](../reports/figures/qini_cash.png)
![Decile cash](../reports/figures/decile_cash.png)

The Qini curve peaks at **~785 incremental signers targeting the top ~60%** vs.
**~570 treating everyone** → an uplift-targeted campaign yields **~38% more
incremental cash loans while contacting 40% fewer people**.

### CARD — uplift by predicted decile (out-of-fold)

| decile (1=top) | n | treated resp. | control resp. | **observed uplift** |
|---|---|---|---|---|
| 1 | 13,700 | 2.45% | 1.65% | **+0.80 pp** |
| 2 | 13,699 | 3.78% | 3.10% | +0.68 pp |
| 3 | 13,699 | 4.46% | 3.69% | +0.77 pp |
| 4 | 13,699 | 4.15% | 3.54% | +0.61 pp |
| 5–10 | — | — | — | ≈ 0 / slightly negative |

Card uplift is genuinely small (ATE +0.24 pp), but the model still isolates a
**top ~40% segment with +0.6–0.8 pp lift** (~3× the average).

![Qini card](../reports/figures/qini_card.png)
![Decile card](../reports/figures/decile_card.png)

## 4. Robustness across CV seeds (mean ± std, seeds 42/7/2024)

| model | CASH Qini | CARD Qini |
|-------|-----------|-----------|
| s_learner | +0.0675 ± 0.0023 | +0.0089 ± 0.0063 |
| t_learner | +0.0490 ± 0.0031 | +0.0026 ± 0.0133 |
| x_learner | +0.0439 ± 0.0058 | +0.0100 ± 0.0080 |
| class_transform | +0.0318 ± 0.0037 | **+0.0460 ± 0.0041** ⭐ |
| **ensemble_rankavg** | **+0.0796 ± 0.0033** ⭐ | +0.0392 ± 0.0042 |

Winners are **stable, not lucky**: cash ensemble beats the best single by ~0.012
Qini (≫ its ±0.003 std). On card, class-transform leads consistently while S/T/X
are weak *and* high-variance (t_learner ±0.013 > its mean) — the card effect is
too small for tree-difference learners.

## 5. Test-set predictions (deliverable)

The test set has **no labels** and its `treatment` is random — uplift cannot be
measured on it directly. We trust the predictions because (1) the model is proven
on labeled OOF data and stable across seeds, and (2) train/test are
distributionally identical (**adversarial-validation AUC = 0.5007**, see
`EDA_AND_ANALYSIS.md` §7).

`outputs/predictions.csv` (34,080 rows):

| column | meaning |
|--------|---------|
| `uplift_cash`, `uplift_card` | per-product uplift scores |
| `assigned_score`, `assigned_uplift_pctile` | uplift / percentile of the assigned product |
| `effective_flag` | 1 = keep targeting; 0 = wasted → save spend (cash top 80% / card top 40%) |
| `uplift_cash_pp`, `uplift_card_pp` | scores calibrated to incremental-conversion pp |
| `recommended_product`, `recommended_uplift_pp` | next-best-action |
| `recommend_contact`, `differs_from_assigned` | contact decision / differs from random |

**`effective_flag`:** cash arm 15,120 / 3,779; card arm 6,073 / 9,108; total
**21,193 effective**, 12,887 not.

**Next-best-action:** recommend cash for 24,332 and card for 9,748; only 216 not
worth contacting. The recommendation **differs from the random assignment for
53.3%** of customers (11,798 card→cash, 6,365 cash→card). Estimated incremental
conversions: **~234 (random) → ~431 (next-best-action)** — nearly double, with
**no extra calls** (only the pitched product changes).

## 6. Conclusions & recommendations

1. **Effectiveness is highly heterogeneous.** Average lift is tiny (+0.76 pp
   cash, +0.24 pp card) but concentrated: top cash decile +5.66 pp, bottom
   deciles negative.
2. **Target, don't blanket.** Top ~60% by cash-uplift → ~38% more incremental
   signings than treating everyone, at lower cost.
3. **Suppress sleeping dogs.** Bottom ~20% (cash) have negative uplift —
   `effective_flag = 0` flags them; contacting them wastes spend and lowers
   conversion.
4. **Cash ≫ Card in addressability.** Cash signal strong & stable (Qini ≈ 0.08);
   card weak (≈ 0.045) — card budget should be small and focused on the top
   segment.
5. **Use next-best-action.** Pitching the model-preferred product roughly doubles
   expected incremental conversions vs. random assignment.

### Limitations & next steps
* Calibrated pp are **estimates for prioritisation**, not measured outcomes (test
  is unlabeled).
* **Definitive validation = a live A/B test**: route one group by the model's
  recommendation and a holdout by the current policy, compare 30-day incremental
  signings.
* Further modelling: Optuna/Bayesian hyper-parameter search; a causal-forest /
  DR-learner baseline; magnitude calibration for ROI; a multi-task model sharing
  a representation across cash & card.
