# Exploratory Data Analysis

All numbers below are computed from `data/dazone_sample.csv` (train) and
`data/dazone_sample_test.csv` (test).

## 1. Shapes & columns

| Split | Rows | Columns |
|-------|------|---------|
| train | 136,992 | 45 (incl. id, treatment, 2 targets) |
| test | 34,080 | 45 (targets all null) |

Dtypes: 28 float, 9 int, 8 object (categorical). One stray `Unnamed: 0` index
column is dropped during preprocessing.

## 2. Treatment assignment

| arm | n (train) | share |
|-----|-----------|-------|
| cash | 75,612 | 55.2% |
| card | 61,380 | 44.8% |

Assignment is random but **not 50/50** (≈55/45) — relevant for the
propensity-weighted estimators (class-transform, X-learner).

## 3. Targets — rare positives

| target | rate (train) |
|--------|--------------|
| `cash_sign_30d` = 1 | 5.92% (8,108) |
| `card_sign_30d` = 1 | 2.71% (3,714) |

Signed **both**: 611 customers. Signed **either**: 11,211. **Neither**: 125,781
(91.8%). The positive class is rare → metrics are noisy and models need strong
regularisation; plain accuracy is meaningless (predicting "no one buys" is ~94%
accurate yet useless).

## 4. The key design insight — each arm is a control for the *other* product

There is **no pure "no-contact" control group** (everyone gets a strategy). But
because assignment is random, the two arms are exchangeable, so **each arm is a
valid quasi-control for the other product**:

* The **Card** arm was not pushed toward cash → it is the **control for the cash
  outcome**.
* The **Cash** arm is the **control for the card outcome**.

This yields two well-posed uplift sub-problems and lets us measure the raw
average treatment effect (ATE):

| metric | value |
|--------|-------|
| P(cash \| Cash arm) | 6.257% |
| P(cash \| Card arm) | 5.502% |
| **raw cash uplift (ATE)** | **+0.755 pp** (≈ +14% relative) |
| P(card \| Card arm) | 2.841% |
| P(card \| Cash arm) | 2.605% |
| **raw card uplift (ATE)** | **+0.236 pp** (≈ +9% relative) |

Both pushes work on average, but the lift is small — and (the working
hypothesis) **concentrated in a persuadable sub-segment** that the model must
find. The downstream decile analysis confirms this: the top cash decile shows
+5.66 pp, ~7.5× the average.

## 5. Categorical features

| column | # distinct | notes |
|--------|-----------|-------|
| `cli_job` | 8 | incl. `XNA` |
| `cli_marital_status` | 7 | incl. `XNA`, has NaN |
| `cli_contact_region_level` | 3 | South / North / Central |
| `cli_education` | 5 | **ordinal** (ELEMENTARY→MASTERS) |
| `last_process_channel` | 9 | nominal codes |
| `risk_grp` | 9 | **ordinal** (A→G) |
| `cli_contact_region_population_grp` | 4 | **ordinal** (RURAL→KEY_URBAN) |

All low cardinality → no high-cardinality encoding needed. Three are genuinely
ordinal and are integer-encoded (see `FEATURE_ENGINEERING.md`).

## 6. Missingness — heavy and informative

Columns with the highest missing rates (train):

| column | missing % |
|--------|-----------|
| `cnt_month_from_first_transaction` | 93.6% |
| `cnt_month_from_last_transaction` | 93.6% |
| `ratio_vol_hcvn_cash_appl_12m` | 89.5% |
| `ratio_monthly_amt_l6m_vs_n6m` | 82.6% |
| `max_cntr_len_fi_12m` | 74.1% |
| `f_appointment_3m` | 55.7% |
| `cnt_inbound_tls_12m`, `cnt_fail_tls_3m` | 39.7% |
| credit-bureau block (`cnt_*`, `worst_credit_status`, …) | ~28–30% |

Missingness is **structural and informative** — a customer with no spending
history or no bureau record genuinely behaves differently. We therefore (a) keep
NaNs (LightGBM routes them natively) and (b) add explicit `*_isna` indicator
features. See `FEATURE_ENGINEERING.md`.

## 7. Train vs. test — distribution check (why the model transfers)

The test set has **no labels**, so uplift cannot be measured on it directly. To
justify that a model trained on `train` will rank well on `test`, we verify the
two splits come from the same distribution.

**Treatment split & feature means are nearly identical:**

| | train | test |
|---|---|---|
| cash / card split | 55.2% / 44.8% | 55.5% / 44.5% |
| mean `cli_age` | 35.35 | 35.32 |
| mean `last_offer_limit` | 51.84M | 52.03M |
| mean `cnt_total_payment` | 24.24 | 24.30 |
| mean `avg_sign_vol` | 7.87M | 7.90M |

**Adversarial validation:** a LightGBM classifier trained to tell train rows from
test rows scores **AUC = 0.5007** (3-fold CV) — i.e. **indistinguishable**
(random would be 0.50). This is strong evidence that the ranking learned on
train transfers to test. Definitive confirmation still requires a live A/B test
(see `REPORT.md` §conclusions).
