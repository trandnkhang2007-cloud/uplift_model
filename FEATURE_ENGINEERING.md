# Feature Engineering & Selection

All decisions below are **fitted on the training set only** (encodings,
indicator choices, category levels) and then applied identically to the test set
— so there is no leakage from the test distribution. Implementation:
[`../src/data.py`](../src/data.py).

## 1. Philosophy: let a strong learner use everything, engineer only what helps it

The base learner is **LightGBM**, which:

* handles **missing values natively** (learns the best split direction for NaN),
* handles **categoricals natively** (`category` dtype),
* is **robust to irrelevant / correlated features** (tree splits ignore them).

So aggressive feature *removal* would mostly throw away signal for no gain. We do
**not** drop features for correlation or low variance. Instead we (a) drop only
non-features, (b) make missingness explicit, and (c) encode the few ordinal
categoricals so a single split captures their monotone effect.

## 2. Columns dropped (non-features)

`customer_id`, `treatment`, `cash_sign_30d`, `card_sign_30d`, and the stray
`Unnamed: 0` CSV index column. Treatment and targets are handled by the uplift
framework, not as predictors. Everything else (~40 raw columns) is kept.

## 3. Missing-value indicators (the main engineered feature)

Missingness here is **structural and informative** (94% have no transaction
history, 89% no cash-application ratio, ~28% no bureau block — see
`EDA_AND_ANALYSIS.md` §6). For every column missing **≥ 2%** in train we add a
binary `<col>_isna` flag, so the model can learn from the *absence* of a record,
not only from imputed values. NaNs in the original columns are **kept** (LightGBM
routes them). This took the feature count from 44 raw predictors to **63**.

## 4. Categorical encoding

* **Ordinal** (mapped to ordered integers so one split captures the order):
  * `cli_education`: ELEMENTARY_SCHOOL=1, PTCS=2, PTTH=3, BACHELORS=4, MASTERS=5
  * `risk_grp`: A=1 … G=7
  * `cli_contact_region_population_grp`: RURAL=1, SUB_URBAN=2, URBAN=3, KEY_URBAN=4
* **Nominal** (left as pandas `category`, categories fixed from train, LightGBM
  splits natively): `cli_job`, `cli_marital_status`, `cli_contact_region_level`,
  `last_process_channel`.
* `XNA` is **kept** as its own level (non-disclosure is a signal).

## 5. No leakage, no scaling

* No target encoding / no statistics computed across the train/test boundary.
* No scaling/normalisation — tree models are scale-invariant.
* Indicator thresholds and category levels are decided on train, then frozen.

## 6. Feature importance (which features the model actually uses)

LightGBM gain importance from a single outcome model per product (full list in
[`../reports/feature_importance.csv`](../reports/feature_importance.csv)). Top 15:

| # | CASH outcome | CARD outcome |
|---|--------------|--------------|
| 1 | `cli_emp_period` | `cli_emp_period` |
| 2 | `avg_sign_vol` | `min_sign_vol` |
| 3 | `cnt_month_from_last_appl` | `last_offer_limit` |
| 4 | `last_offer_limit` | `avg_sign_vol` |
| 5 | `min_sign_vol` | `cnt_total_payment` |
| 6 | `cnt_connected_tls` | `cli_age` |
| 7 | `cnt_month_status1` | `cnt_month_status1` |
| 8 | `cnt_total_payment` | `cnt_month_from_last_appl` |
| 9 | `cli_age` | `cnt_fail_tls_3m` |
| 10 | `cnt_fail_tls_3m` | `cnt_connected_tls` |
| 11 | `ratio_monthly_amt_l6m_vs_n6m` | `max_cntr_len_fi_12m` |
| 12 | `max_cntr_len_fi_12m` | `ratio_monthly_amt_l6m_vs_n6m` |
| 13 | `last_process_channel` | `amt_terminated_loan_12m` |
| 14 | `cli_job` | `cnt_month_from_first_transaction` |
| 15 | `ratio_conn_tls_endmonth_12m` | `last_process_channel` |

Reading: signal is dominated by **employment stability** (`cli_emp_period`),
**historical loan size** (`avg/min_sign_vol`), **offered limit**, **recency of
application**, **payment history**, and **telesales engagement** (`cnt_connected_
tls`, `cnt_fail_tls_3m`). Both products lean on the same core drivers, which is
why a single shared preprocessing pipeline serves both sub-problems.

> Note: this importance is for the **outcome** (who buys), used as a sanity check
> on the features. The **uplift** signal (who is *moved* by the push) is a
> subtler interaction the meta-learners model on top of these features — see
> `METHODOLOGY.md`.

## 7. Why not feature selection / dimensionality reduction?

With only ~63 features, no high cardinality, and a regularised gradient-boosting
learner, formal selection (RFE, L1, PCA) adds complexity and leakage risk while
LightGBM already down-weights weak features through its split criterion.
Empirically, keeping the full set gave the best cross-validated Qini, so we keep
it. If a leaner production model were required, the importance table above is the
natural basis for a top-k cut.
