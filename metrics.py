"""
Uplift evaluation metrics for the DAZONE 2026 round-3 task.

The task is an uplift problem: we want to rank customers by how much the
*assigned* communication strategy increases their probability of signing the
*targeted* product. Standard accuracy / AUC are inappropriate because the
ground-truth individual treatment effect is never observed (we only ever see
one of the two potential outcomes per customer).

The right tools are the **uplift / Qini curve** and its summary statistics:

  * Qini curve   : cumulative incremental responders as we target the
                   top-k customers ranked by predicted uplift, corrected for
                   the treated/control group-size imbalance.
  * Qini coeff.  : area between the model's Qini curve and the random line,
                   normalised by the area of the "perfect" curve  ->  in [-1, 1]
                   (higher is better; 0 == random targeting).
  * AUUC         : area under the uplift curve (uplift = treated_rate -
                   control_rate among the targeted top-k). Reported as the
                   normalised version (vs. random) for comparability.

All functions follow the convention treatment in {0,1} (control/treated).
"""

import numpy as np
import pandas as pd


def _qini_points(y_true, treatment, uplift):
    """Return (x, y) of the cumulative Qini curve.

    x : fraction of population targeted (0..1)
    y : cumulative incremental number of responders attributable to treatment,
        rescaling the control responders by N_treated/N_control at each cutoff.
    """
    y_true = np.asarray(y_true, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    uplift = np.asarray(uplift, dtype=float)

    order = np.argsort(-uplift, kind="mergesort")  # stable, highest uplift first
    y, t = y_true[order], treatment[order]

    n_t = np.cumsum(t)                      # treated seen so far
    n_c = np.cumsum(1.0 - t)                # control seen so far
    r_t = np.cumsum(y * t)                  # treated responders so far
    r_c = np.cumsum(y * (1.0 - t))          # control responders so far

    # Qini: treated responders minus control responders rescaled to the
    # treated population size at each cutoff. Guard against div-by-zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = r_t - r_c * np.where(n_c > 0, n_t / n_c, 0.0)

    x = np.arange(1, len(y) + 1) / len(y)
    # prepend the origin
    x = np.concatenate([[0.0], x])
    qini = np.concatenate([[0.0], qini])
    return x, qini


def qini_curve(y_true, treatment, uplift):
    return _qini_points(y_true, treatment, uplift)


def qini_coefficient(y_true, treatment, uplift):
    """Normalised Qini coefficient in [-1, 1].

    coeff = (area_model - area_random) / (area_perfect - area_random)
    """
    x, q = _qini_points(y_true, treatment, uplift)
    q_end = q[-1]                                   # total incremental responders
    area_model = np.trapz(q, x)
    area_random = q_end * x[-1] / 2.0               # straight line 0 -> q_end

    # "Perfect" curve: rank all true positives-under-treatment first. We
    # approximate the optimal ordering by sorting on the realised outcome
    # combined with treatment (treated responders first, then neutral, then
    # control responders last). This yields the theoretical max Qini area used
    # only for normalisation.
    perfect_score = (y_true * (2 * treatment - 1)).astype(float)  # +1 treated-resp, -1 control-resp
    xp, qp = _qini_points(y_true, treatment, perfect_score)
    area_perfect = np.trapz(qp, xp)

    denom = area_perfect - area_random
    if abs(denom) < 1e-12:
        return 0.0
    return float((area_model - area_random) / denom)


def auuc_score(y_true, treatment, uplift):
    """Area Under the Uplift Curve, normalised against random targeting.

    Uplift curve value at cutoff k = (responders_treated/N_treated -
    responders_control/N_control) * k   (cumulative incremental responders,
    same units as Qini but using rate difference scaled by k). We report the
    area gain over the random policy, divided by the random-policy area, so the
    number is scale-free and comparable across the cash / card sub-problems.
    """
    x, q = _qini_points(y_true, treatment, uplift)
    area_model = np.trapz(q, x)
    area_random = q[-1] * x[-1] / 2.0
    if abs(area_random) < 1e-12:
        return 0.0
    return float((area_model - area_random) / abs(area_random))


def uplift_by_decile(y_true, treatment, uplift, n_bins=10):
    """Observed uplift within each predicted-uplift decile.

    The headline business diagnostic: if the model ranks well, the top decile
    should show a large positive treated-minus-control response gap and the
    bottom decile a small/negative one (monotone decreasing).
    """
    df = pd.DataFrame({"y": y_true, "t": treatment, "u": uplift})
    # rank 0 = highest predicted uplift
    df["bin"] = pd.qcut(df["u"].rank(method="first", ascending=False),
                        q=n_bins, labels=False)
    rows = []
    for b in range(n_bins):
        sub = df[df["bin"] == b]
        t1 = sub[sub.t == 1]
        t0 = sub[sub.t == 0]
        rt = t1.y.mean() if len(t1) else np.nan
        rc = t0.y.mean() if len(t0) else np.nan
        rows.append({
            "decile": b + 1,
            "n": len(sub),
            "n_treated": len(t1),
            "n_control": len(t0),
            "resp_treated": rt,
            "resp_control": rc,
            "observed_uplift": rt - rc,
            "pred_uplift_mean": sub.u.mean(),
        })
    return pd.DataFrame(rows)
