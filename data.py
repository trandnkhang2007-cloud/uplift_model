"""
Data loading & preprocessing for the DAZONE 2026 round-3 uplift task.

Design choices
--------------
* LightGBM is the base learner, so we keep NaNs (it routes them natively) and
  pass low-cardinality categoricals as pandas 'category' dtype.
* Missingness is highly informative here (e.g. 94% of rows have no spending-
  transaction history, 89% no cash-application ratio). We therefore add binary
  "<col>_isna" indicator features for every column with a non-trivial missing
  rate, so the model can learn from the *absence* of a record, not only its
  value.
* A few categoricals are genuinely ordinal (risk grade, education, urbanisation
  level). We map those to ordered integers so a single split can capture the
  monotone effect; the rest stay nominal categories.
* "XNA" is House-Credit's not-available sentinel; we leave it as its own
  category (it carries signal distinct from a true NaN).
"""

import numpy as np
import pandas as pd

ID_COL = "customer_id"
TREATMENT_COL = "treatment"
TARGETS = ["cash_sign_30d", "card_sign_30d"]

# Nominal categoricals -> pandas 'category'
NOMINAL_CATS = [
    "cli_job",
    "cli_marital_status",
    "cli_contact_region_level",
    "last_process_channel",
]

# Ordinal categoricals -> ordered integer encoding
ORDINAL_MAPS = {
    "cli_education": {
        "ELEMENTARY_SCHOOL": 1, "PTCS": 2, "PTTH": 3, "BACHELORS": 4, "MASTERS": 5,
    },
    "risk_grp": {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7},
    "cli_contact_region_population_grp": {
        "RURAL": 1, "SUB_URBAN": 2, "URBAN": 3, "KEY_URBAN": 4,
    },
}

# Add missing-indicator features for columns missing at least this fraction.
NA_INDICATOR_THRESHOLD = 0.02


def load_raw(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def build_features(train, test, na_indicator_threshold=NA_INDICATOR_THRESHOLD):
    """Return (X_train, X_test, feature_cols, categorical_cols).

    Fits all encoding/indicator decisions on TRAIN only, then applies to both
    frames so there is no leakage from the test distribution.
    """
    drop = [ID_COL, TREATMENT_COL] + TARGETS
    # Drop the unnamed CSV index column(s) that pandas creates on export.
    drop += [c for c in train.columns if c.startswith("Unnamed")]
    feat_cols = [c for c in train.columns if c not in drop]

    Xtr = train[feat_cols].copy()
    Xte = test[feat_cols].copy()

    # 1) NA indicators (decided from train missing-rates)
    na_rates = Xtr.isna().mean()
    na_cols = na_rates[na_rates >= na_indicator_threshold].index.tolist()
    for c in na_cols:
        Xtr[f"{c}_isna"] = Xtr[c].isna().astype("int8")
        Xte[f"{c}_isna"] = Xte[c].isna().astype("int8")

    # 2) Ordinal encoding
    for col, mapping in ORDINAL_MAPS.items():
        if col in Xtr.columns:
            Xtr[col] = Xtr[col].map(mapping).astype("float32")
            Xte[col] = Xte[col].map(mapping).astype("float32")

    # 3) Nominal categoricals -> 'category' with categories fixed from train
    cat_cols = []
    for col in NOMINAL_CATS:
        if col in Xtr.columns:
            cats = pd.Index(Xtr[col].dropna().unique())
            Xtr[col] = pd.Categorical(Xtr[col], categories=cats)
            Xte[col] = pd.Categorical(Xte[col], categories=cats)
            cat_cols.append(col)

    feature_cols = list(Xtr.columns)
    return Xtr, Xte, feature_cols, cat_cols


def make_treatment_flag(df):
    """1 if Cash strategy, 0 if Card strategy."""
    return (df[TREATMENT_COL] == "cash").astype(int).values
