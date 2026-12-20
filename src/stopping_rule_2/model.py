"""Per-checkpoint, isotonic-calibrated logistic regressions with leave-one-year-out CV.

One model is fitted for each checkpoint c = 0..MAX_CHECKPOINT on the decision
rows of the training years at that checkpoint, so it estimates
P(the asked wet spell is the onset | row features, c) on exactly the
population the stopping rule meets at c. (A single model pooled over all
checkpoints is dominated by the many late-checkpoint rows and ranks the
c = 0 cases worse than climatology alone.) Each model is calibrated
(isotonic, year-grouped folds) so that a fixed threshold means the same at
every checkpoint; nothing is tuned to choose a threshold.

From c = 15 on, most onsets are already settled by observation and leave no
rows, so the last checkpoints are small (c = 20: about 160 rows). Checkpoints
c >= POOLED_TAIL_FROM therefore share one model, fitted on the group's
horizon-free inputs (features.TAIL_FEATURES) plus checkpoint indicators. With
all inputs and a linear c term, the pooled model over-forecast at c = 20 (mean
p 0.45 against an onset share of 0.24) and ranked rows worse than its own AIFS
input alone.
"""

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
from . import features as F

CAL_METHOD = "isotonic"
CHECKPOINTS = range(C.MAX_CHECKPOINT + 1)
# (first, last) checkpoint of each model: one per checkpoint, then the pooled tail
BANDS = [(k, k) for k in range(C.POOLED_TAIL_FROM)] + [(C.POOLED_TAIL_FROM, C.MAX_CHECKPOINT)]


def base_estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def calibrated(X, y, groups, n_splits=C.CAL_FOLDS):
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    return CalibratedClassifierCV(base_estimator(), method=CAL_METHOD, cv=splits).fit(X, y)


class CheckpointModel:
    """One calibrated model per checkpoint band (see BANDS)."""

    def __init__(self, cols):
        self.cols = list(cols)
        self.tail_cols = [k for k in self.cols if k in F.TAIL_FEATURES]
        self._tail_idx = [self.cols.index(k) for k in self.tail_cols]
        self.models = {}  # (first, last) checkpoint -> calibrated model

    @staticmethod
    def _indicator_names(band):
        return [f"is_c{k}" for k in range(band[0] + 1, band[1] + 1)]

    def _design(self, X, c, band):
        """Pooled bands: the tail inputs plus one indicator per checkpoint after the first."""
        if band[0] == band[1]:
            return X
        ind = [(c == k).astype(float) for k in range(band[0] + 1, band[1] + 1)]
        return np.column_stack([X[:, self._tail_idx], *ind])

    def fit(self, X: np.ndarray, y, groups, c):
        for band in BANDS:
            m = (c >= band[0]) & (c <= band[1])
            self.models[band] = calibrated(self._design(X[m], c[m], band), y[m], groups[m])
        return self

    def predict(self, X: np.ndarray, c) -> np.ndarray:
        p = np.full(len(X), np.nan)
        for band, mdl in self.models.items():
            m = (c >= band[0]) & (c <= band[1])
            if m.any():
                p[m] = mdl.predict_proba(self._design(X[m], c[m], band))[:, 1]
        if np.isnan(p).any():
            raise ValueError("rows with a checkpoint that has no model")
        return p

    def coefficients(self) -> pd.DataFrame:
        """Mean standardized LR coefficients across calibration sub-models (rows: checkpoint).

        Checkpoints of a pooled band repeat its coefficients: NaN for inputs the
        band does not use, plus its checkpoint-indicator columns ``is_c<k>``
        (NaN elsewhere).
        """
        out, extra = {}, []
        for (lo, hi), m in self.models.items():
            coef = np.mean([cc.estimator[-1].coef_[0] for cc in m.calibrated_classifiers_], axis=0)
            names = self.cols if lo == hi else self.tail_cols + self._indicator_names((lo, hi))
            extra += [k for k in names if k not in self.cols and k not in extra]
            s = pd.Series(coef, index=names)
            for k in range(lo, hi + 1):
                out[k] = s
        return pd.DataFrame(out).T.reindex(columns=self.cols + extra).rename_axis("c")


ROW_COLS = ["year", "ip", "t", "c", "D", "y", "true_onset", "confirm_c", "fail_c"]


def run_fold(base, clim, test_year, groups=F.GROUPS):
    rows = base["rows"]
    X = F.fold_design(rows, clim, test_year)
    tr = (rows["year"] != test_year).to_numpy()
    test = ~tr
    y = rows["y"].to_numpy()
    g = rows["year"].to_numpy()
    c = rows["c"].to_numpy()
    out = rows.loc[test, ROW_COLS].copy()
    # Climatological verification baselines (each leaves out only the row's year here):
    # the static clim_p_success_c input, EE at c = 0 and at the row's checkpoint, and static.
    for k in ("clim_p_success_c", "clim_p_ee", "clim_p_ee_c", "clim_p_static"):
        out[k] = X.loc[test, k].to_numpy()
    # Reference forecast: training-years share of rows meeting the criteria at the same checkpoint.
    br = pd.Series(y[tr]).groupby(c[tr]).mean()
    out["base_rate_train"] = br.reindex(c[test]).to_numpy()
    info = {"test_year": test_year, "n_train": int(tr.sum()), "n_test": int(test.sum()),
            "base_rate_train": float(y[tr].mean())}
    coefs = {}
    for name, cols in groups.items():
        Xa = X[cols].to_numpy()
        model = CheckpointModel(cols).fit(Xa[tr], y[tr], g[tr], c[tr])
        out[f"p_{name}"] = model.predict(Xa[test], c[test])
        coefs[name] = model.coefficients()
    return out, info, coefs


def cross_validate(base, years=C.MODEL_YEARS, n_jobs=-1):
    clim = F.Climatology(base["ch"])
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_fold)(base, clim, y) for y in years
    )
    oof = pd.concat([r[0] for r in res], ignore_index=True)
    info = pd.DataFrame([r[1] for r in res])
    coefs = {
        g: pd.concat([r[2][g] for r in res], keys=years, names=["test_year"]) for g in F.GROUPS
    }
    return oof, info, coefs


def fit_final(base, group="climo+obs+aifs"):
    """Operational models trained on all model years (climatology leaves out only the row's year)."""
    clim = F.Climatology(base["ch"])
    rows = base["rows"]
    X = F.fold_design(rows, clim, test_year=-1)
    cols = F.GROUPS[group]
    return CheckpointModel(cols).fit(X[cols].to_numpy(), rows["y"].to_numpy(),
                                     rows["year"].to_numpy(), rows["c"].to_numpy())
