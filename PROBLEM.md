# Problem Statement & Data Dictionary

> English restatement of the original brief in
> [`../data/DATA_DESCRIPTION_round3.pdf`](../data/DATA_DESCRIPTION_round3.pdf)
> (FTU HCM — RCS — DAZONE 2026, Round 3).

## 1. Business setup

A consumer-finance company (House Credit) markets **two products**: a **cash
loan** and a **credit card**. A sample of customers receives **both** offers, and
each customer is **randomly assigned** to one *communication strategy*:

* **Cash** strategy — messaging that promotes the cash loan, or
* **Card** strategy — messaging that promotes the credit card.

The **target** is whether the customer **signs a cash loan OR opens a credit
card (and does not cancel) within 30 days** of the treatment.

A customer may take either product regardless of the assigned strategy. However,
the Cash strategy is expected to lift cash-loan sales and the Card strategy to
lift credit-card sales. Both **treatment** and **outcome** are provided so an
**uplift** model can be developed and evaluated.

## 2. The task

> Predict, per customer, whether the advertising is **effective** — i.e. whether
> the assigned strategy **increases** the probability of taking the targeted
> product, relative to not being pushed toward it.

This is an **uplift** (incremental-effect) problem, not a plain classification
problem: the quantity of interest is the *difference* a treatment makes, which is
never directly observed at the individual level.

## 3. Data structure

| Item | Columns |
|------|---------|
| Treatment | `treatment` ∈ {`cash`, `card`} (random communication strategy) |
| Targets | `cash_sign_30d`, `card_sign_30d` (each 1/0) |
| Features | demographics, behaviour, transactions, campaigns, products (~40 cols) |

| Split | Rows | Treatment | Targets |
|-------|------|-----------|---------|
| `data/dazone_sample.csv` (train) | 136,992 | cash 75,612 / card 61,380 | observed |
| `data/dazone_sample_test.csv` (test) | 34,080 | given | **hidden (to predict)** |

## 4. Data dictionary

All historical/behavioural fields refer to the customer's history **with House
Credit** unless stated as "all institutions and banks".

| Column | Description |
|--------|-------------|
| `customer_id` | Customer ID (1..N) |
| `treatment` | Randomly assigned communication strategy: `cash` or `card` |
| `cash_sign_30d` | **Target** — signed a cash loan within 30 days (1/0) |
| `card_sign_30d` | **Target** — opened a credit card within 30 days (1/0) |
| `min_sign_vol` | Smallest historical loan amount |
| `avg_sign_vol` | Average historical loan amount |
| `cnt_month_from_last_appl` | Months since the most recent application for any product |
| `cli_age` | Customer age at most recent application |
| `cli_job` | Job position |
| `cli_marital_status` | Marital status |
| `cli_contact_region_level` | Contact region: South / North / Central |
| `cli_education` | Education: ELEMENTARY_SCHOOL, PTCS, PTTH, BACHELORS, MASTERS |
| `cli_emp_period` | Months in current job |
| `last_offer_limit` | Most recent credit limit offered |
| `last_process_channel` | Channel that processed the most recent application |
| `f_approve_last_process` | Flag — most recent application approved |
| `cnt_connected_tls` | Count of *connected* outbound telesales calls (all history) |
| `cnt_fail_tls_3m` | Count of *failed* outbound calls |
| `f_appointment_3m` | Flag — booked an appointment in the last 3 months |
| `cnt_total_payment` | Count of payments in history |
| `risk_grp` | Risk group from last offer (A best → G worst) |
| `cli_contact_region_population_grp` | Urbanisation: KEY_URBAN, URBAN, SUB_URBAN, RURAL |
| `ratio_monthly_amt_l6m_vs_n6m` | Monthly due (all lenders) ratio: last 6m vs next 6m |
| `worst_credit_status` | Worst credit status ever (1 Unclassified … 6 Write-off) |
| `cnt_month_status1` | Months at best status (=1) at any lender |
| `ratio_vol_hcvn_cash_appl_12m` | Share of cash-application amount at House Credit vs all lenders |
| `f_ever_default` | Flag — ever defaulted with House Credit |
| `ratio_conn_tls_weekend_12m` | Share of connectable outbound calls on weekends (12m) |
| `ratio_conn_tls_endmonth_12m` | Share of connectable outbound calls at month-end (after 25th) (12m) |
| `cnt_bank_inst_appl_12m` | # banks with an installment-loan application (12m) |
| `cnt_fi_inst_appl_12m` | # financial institutions with an installment application (12m) |
| `cnt_report_bank_6m` | # banks reporting in the last 6 months |
| `cnt_report_institution_12m` | # institutions reporting in the last 12 months |
| `cnt_lender_has2pay_last_24m` | # lenders the customer must repay (24m) |
| `max_cntr_len_fi_12m` | Longest installment-contract length from FIs (12m) |
| `amt_terminated_loan_12m` | Total amount of terminated/early-closed contracts (12m) |
| `cnt_terminated_loan_12m` | # terminated/early-closed contracts (12m) |
| `cnt_month_over3_credit_card_6m` | Months with >3 simultaneous credit cards (6m) |
| `cnt_noinsurance_loan_24m` | # installment applications without insurance at House Credit (24m) |
| `cnt_earlyterminated_cash` | # early-closed cash loans at House Credit |
| `cnt_earlyterminted_pos` | # early-closed installment (POS) loans at House Credit |
| `cnt_inbound_tls_12m` | # inbound calls to House Credit (12m) |
| `cnt_month_from_first_transaction` | Months since first spending transaction |
| `cnt_month_from_last_transaction` | Months since last spending transaction |

> The value **`XNA`** in categorical columns is House Credit's "not available"
> sentinel; it is kept as its own category because non-disclosure itself can be
> informative.
