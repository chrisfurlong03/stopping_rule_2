"""Calibrated logistic regression with leave-one-year-out cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import evaluate as E
from . import features as F

CAL_METHODS = ("sigmoid", "isotonic")
THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.01), 2)


def base_estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def calibrated(method: str, X, y, groups, n_splits=C.INNER_FOLDS):
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    return CalibratedClassifierCV(base_estimator(), method=method, cv=splits).fit(X, y)


def pss_curve(y, p, thresholds=THRESHOLDS):
    y = np.asarray(y, bool)
    pos, neg = y.sum(), (~y).sum()
    out = []
    for t in thresholds:
        yes = p >= t
        pod = (yes & y).sum() / max(pos, 1)
        pofd = (yes & ~y).sum() / max(neg, 1)
        out.append(pod - pofd)
    return np.asarray(out)


def best_threshold(y, p):
    return float(THRESHOLDS[int(np.argmax(pss_curve(y, p)))])


def train_sample(rows: pd.DataFrame, post_days: int) -> np.ndarray:
    """Pre-onset wet-spell days plus those 1..post_days after the true onset."""
    since = rows["t"] - rows["true_onset"]
    post = (rows["true_onset"] >= 0) & (since > 0) & (since <= post_days)
    return (rows["pre_onset"] | post).to_numpy()


def choose_rules(y, p, pre, seasons: E.Seasons, lams=C.FALSE_ONSET_COST_DAYS_GRID,
                 decays=C.RULE_DECAYS) -> dict[str, tuple[float, float]]:
    """Declaration rules {name: (threshold, decay)} from inner-CV predictions.

    pss: threshold maximizing PSS on pre-onset rows (runs 1-2).
    cost{lam}: constant threshold minimizing the simulated season cost.
    cost{lam}_decay: threshold and decay jointly minimizing it.
    """
    rules = {"pss": (best_threshold(y[pre], p[pre]), 1.0)}
    ps = seasons.sorted(p)
    best = {}
    for decay in decays:
        req = ps / decay ** seasons.k  # declare where req >= threshold
        for thr in THRESHOLDS:
            false, late = seasons.false_and_late(req >= thr)
            for lam in lams:
                c = E.stop_cost(false, late, lam)
                for key, ok in ((f"cost{lam}", decay == 1.0), (f"cost{lam}_decay", True)):
                    if ok and (key not in best or c < best[key][0]):
                        best[key] = (c, float(thr), float(decay))
    rules.update({k: (v[1], v[2]) for k, v in sorted(best.items())})
    return rules


def fit_fold_group(X, y, g, fit, pre, rows):
    """Fit one feature group on the training years.

    X, y, g (year), rows cover every wet-spell day of the training years; the
    model is fitted on `fit` rows only. Calibration method (lowest Brier on
    fit rows) and declaration rules come from year-grouped inner CV, which
    predicts all rows so the stopping rule can be simulated.
    """
    inner = list(GroupKFold(n_splits=C.INNER_FOLDS).split(X, y, g))
    best = None
    for method in CAL_METHODS:
        oof = np.zeros(len(y))
        for tr, va in inner:
            trf = tr[fit[tr]]
            m = calibrated(method, X[trf], y[trf], g[trf], n_splits=C.INNER_FOLDS - 1)
            oof[va] = m.predict_proba(X[va])[:, 1]
        bs = np.mean((oof[fit] - y[fit]) ** 2)
        if best is None or bs < best[1]:
            best = (method, bs, oof)
    method, _, oof = best
    rules = choose_rules(y, oof, pre, E.Seasons(rows))
    model = calibrated(method, X[fit], y[fit], g[fit])
    return model, method, rules


def coefficients(model, cols) -> pd.Series:
    """Mean standardized LR coefficients across the calibration sub-models."""
    coefs = [c.estimator[-1].coef_[0] for c in model.calibrated_classifiers_]
    return pd.Series(np.mean(coefs, axis=0), index=cols)


ROW_COLS = ["year", "t", "ip", "y", "pre_onset", "true_onset"]


def run_fold(base, clim, test_year, groups=F.GROUPS, post_days=C.POST_ONSET_TRAIN_DAYS,
             primary=C.PRIMARY_RULE):
    rows = base["rows"]
    X = F.fold_design(rows, clim, base["ac"], test_year)
    tr = (rows["year"] != test_year).to_numpy()
    test = ~tr
    fit = train_sample(rows, post_days)
    pre = rows["pre_onset"].to_numpy()
    y = rows["y"].to_numpy()
    g = rows["year"].to_numpy()
    rows_tr = rows.loc[tr, ROW_COLS]
    out = rows.loc[test, ROW_COLS].copy()
    out["clim_p_success"] = X.loc[test, "clim_p_success"].to_numpy()
    out["base_rate_train"] = y[tr & pre].mean()  # climatology reference for the pre-onset set
    info, coefs = [], {}
    for name, cols in groups.items():
        Xa = X[cols].to_numpy()
        model, method, rules = fit_fold_group(Xa[tr], y[tr], g[tr], fit[tr], pre[tr], rows_tr)
        out[f"p_{name}"] = model.predict_proba(Xa[test])[:, 1]
        out[f"thr_{name}"], out[f"decay_{name}"] = rules[primary]
        for r, (thr, dec) in rules.items():
            out[f"thr_{name}__{r}"], out[f"decay_{name}__{r}"] = thr, dec
            info.append({"test_year": test_year, "group": name, "method": method, "rule": r,
                         "threshold": thr, "decay": dec, "primary": r == primary})
        coefs[name] = coefficients(model, cols)
    return out, info, coefs


def cross_validate(base, years=C.MODEL_YEARS, n_jobs=-1, post_days=C.POST_ONSET_TRAIN_DAYS,
                   primary=C.PRIMARY_RULE):
    clim = F.Climatology(base["ch"])
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_fold)(base, clim, y, post_days=post_days, primary=primary) for y in years
    )
    oof = pd.concat([r[0] for r in res], ignore_index=True)
    info = pd.DataFrame([i for r in res for i in r[1]])
    coefs = {
        g: pd.concat([r[2][g] for r in res], axis=1, keys=years).T for g in F.GROUPS
    }
    return oof, info, coefs


def fit_final(base, group="climo+obs+aifs", post_days=C.POST_ONSET_TRAIN_DAYS):
    """Operational model trained on all model years (climatology from all years)."""
    clim = F.Climatology(base["ch"])
    rows = base["rows"]
    X = F.fold_design(rows, clim, base["ac"], test_year=-1)
    cols = F.GROUPS[group]
    model, method, rules = fit_fold_group(
        X[cols].to_numpy(), rows["y"].to_numpy(), rows["year"].to_numpy(),
        train_sample(rows, post_days), rows["pre_onset"].to_numpy(), rows[ROW_COLS],
    )
    return model, method, rules, cols
