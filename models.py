"""
Uplift estimators on a LightGBM base learner.

We implement four meta-learners and pick the best by cross-validated Qini:

  * SLearner  : one model with the treatment flag as an extra feature.
                uplift(x) = f(x, T=1) - f(x, T=0).  Low variance, can under-fit
                the interaction (the part we actually care about).
  * TLearner  : two independent models, one per arm.
                uplift(x) = f_treated(x) - f_control(x).  Flexible, but each
                model only sees its own arm so variance is higher on the rare
                positive class.
  * XLearner  : impute effects on the opposite arm then model the effect
                directly, propensity-weighted (see class docstring).
  * ClassTransform : Lai/Kane transformed-target trick with propensity
                weighting (arms are not 50/50 here, 55/45), turning uplift into
                a single weighted classification problem.

All learners expose the same fit / predict_uplift interface.
"""

import numpy as np
import lightgbm as lgb

DEFAULT_REG_PARAMS = dict(
    objective="regression",
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    reg_alpha=1.0,
    n_jobs=-1,
    verbosity=-1,
)


DEFAULT_PARAMS = dict(
    objective="binary",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=200,     # the positive class is rare (3-6%): regularise hard
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    reg_alpha=1.0,
    max_depth=-1,
    n_jobs=-1,
    verbosity=-1,
)


def _fit_lgb(X, y, cat_features, params, X_val=None, y_val=None):
    model = lgb.LGBMClassifier(**params)
    fit_kw = dict(categorical_feature=cat_features)
    if X_val is not None:
        model.fit(
            X, y,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(0)],
            **fit_kw,
        )
    else:
        model.fit(X, y, **fit_kw)
    return model


class SLearner:
    def __init__(self, params=None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}

    def fit(self, X, treatment, y, cat_features, eval_frac=0.15, seed=42):
        Xs = X.copy()
        Xs["__treat__"] = treatment
        rng = np.random.RandomState(seed)
        n = len(Xs)
        val_idx = rng.rand(n) < eval_frac
        self.model_ = _fit_lgb(
            Xs[~val_idx], y[~val_idx], cat_features, self.params,
            Xs[val_idx], y[val_idx],
        )
        return self

    def predict_uplift(self, X):
        X1 = X.copy(); X1["__treat__"] = 1
        X0 = X.copy(); X0["__treat__"] = 0
        return (self.model_.predict_proba(X1)[:, 1]
                - self.model_.predict_proba(X0)[:, 1])


class TLearner:
    def __init__(self, params=None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}

    def fit(self, X, treatment, y, cat_features, eval_frac=0.15, seed=42):
        treatment = np.asarray(treatment)
        rng = np.random.RandomState(seed)
        models = {}
        for arm in (0, 1):
            m = treatment == arm
            Xa, ya = X[m], y[m]
            val = rng.rand(len(Xa)) < eval_frac
            models[arm] = _fit_lgb(
                Xa[~val], ya[~val], cat_features, self.params,
                Xa[val], ya[val],
            )
        self.model_treated_ = models[1]
        self.model_control_ = models[0]
        return self

    def predict_uplift(self, X):
        return (self.model_treated_.predict_proba(X)[:, 1]
                - self.model_control_.predict_proba(X)[:, 1])


class ClassTransform:
    """Lai/Kane transformed outcome with propensity weighting.

    Define the favourable class:  z = 1 if (treated & responded) or
    (control & not-responded), else 0.  With propensity e = P(T=1),
    uplift(x) = P(z=1|x)/?  -- we use the weighted form so the estimate is
    unbiased for non-50/50 assignment:
        uplift(x) = 2 * P_w(z=1 | x) - 1
    where each sample is weighted by 1/e (treated) or 1/(1-e) (control),
    normalised to mean 1.
    """

    def __init__(self, params=None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}

    def fit(self, X, treatment, y, cat_features, eval_frac=0.15, seed=42):
        treatment = np.asarray(treatment); y = np.asarray(y)
        e = treatment.mean()                         # global propensity
        z = ((treatment == 1) & (y == 1)) | ((treatment == 0) & (y == 0))
        z = z.astype(int)
        w = np.where(treatment == 1, 1.0 / e, 1.0 / (1.0 - e))
        w = w / w.mean()

        rng = np.random.RandomState(seed)
        val = rng.rand(len(X)) < eval_frac
        params = {**self.params}
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X[~val], z[~val],
            sample_weight=w[~val],
            eval_set=[(X[val], z[val])],
            eval_sample_weight=[w[val]],
            eval_metric="auc",
            categorical_feature=cat_features,
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(0)],
        )
        self.model_ = model
        return self

    def predict_uplift(self, X):
        return 2.0 * self.model_.predict_proba(X)[:, 1] - 1.0


class XLearner:
    """Kuenzel et al. (2019) X-learner -- strong when the arms are imbalanced
    and the effect is small relative to the outcome level (exactly our case).

    1. outcome models per arm:  mu0, mu1               (classifiers)
    2. impute individual effects on the *opposite* model:
         treated:  D1 = Y - mu0(X)
         control:  D0 = mu1(X) - Y
    3. effect models tau1 (on treated D1), tau0 (on control D0)  (regressors)
    4. combine with the propensity e:  tau = e*tau0 + (1-e)*tau1
       (weight the estimate from the larger arm more, as recommended).
    """

    def __init__(self, params=None, reg_params=None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.reg_params = {**DEFAULT_REG_PARAMS, **(reg_params or {})}

    def fit(self, X, treatment, y, cat_features, eval_frac=0.15, seed=42):
        treatment = np.asarray(treatment); y = np.asarray(y, dtype=float)
        self.e_ = treatment.mean()
        rng = np.random.RandomState(seed)

        # stage 1: outcome models per arm
        outcome = {}
        for arm in (0, 1):
            m = treatment == arm
            Xa, ya = X[m], y[m]
            val = rng.rand(len(Xa)) < eval_frac
            outcome[arm] = _fit_lgb(Xa[~val], ya[~val], cat_features,
                                    self.params, Xa[val], ya[val])
        self.mu0_, self.mu1_ = outcome[0], outcome[1]

        # stage 2: imputed effects
        Xt, Xc = X[treatment == 1], X[treatment == 0]
        D1 = y[treatment == 1] - self.mu0_.predict_proba(Xt)[:, 1]
        D0 = self.mu1_.predict_proba(Xc)[:, 1] - y[treatment == 0]

        # stage 3: effect regressors
        self.tau1_ = lgb.LGBMRegressor(**self.reg_params)
        self.tau1_.fit(Xt, D1, categorical_feature=cat_features)
        self.tau0_ = lgb.LGBMRegressor(**self.reg_params)
        self.tau0_.fit(Xc, D0, categorical_feature=cat_features)
        return self

    def predict_uplift(self, X):
        t1 = self.tau1_.predict(X)
        t0 = self.tau0_.predict(X)
        return self.e_ * t0 + (1.0 - self.e_) * t1


MODELS = {
    "s_learner": SLearner,
    "t_learner": TLearner,
    "x_learner": XLearner,
    "class_transform": ClassTransform,
}
