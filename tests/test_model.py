import numpy as np

from stopping_rule_2 import config as C
from stopping_rule_2 import features as F
from stopping_rule_2 import model as M


def _synthetic(cols, n_years=6, per=30, seed=0):
    rng = np.random.default_rng(seed)
    c = np.tile(np.repeat(np.arange(C.MAX_CHECKPOINT + 1), per), n_years)
    g = np.repeat(np.arange(n_years), (C.MAX_CHECKPOINT + 1) * per)
    X = rng.normal(size=(len(c), len(cols)))
    logit = X[:, cols.index("ens_logit_dry7")] - 0.1 * c + rng.normal(size=len(c))
    y = (logit > np.median(logit)).astype(int)
    return X, y, g, c


def test_pooled_tail_uses_only_horizon_free_inputs_and_checkpoint_indicators():
    cols = F.GROUPS["climo+obs+aifs"]
    X, y, g, c = _synthetic(cols)
    m = M.CheckpointModel(cols).fit(X, y, g, c)
    assert m.tail_cols == [k for k in cols if k in F.TAIL_FEATURES]
    tail_band = (C.POOLED_TAIL_FROM, C.MAX_CHECKPOINT)
    n_ind = C.MAX_CHECKPOINT - C.POOLED_TAIL_FROM
    est = m.models[tail_band].calibrated_classifiers_[0].estimator
    assert est.n_features_in_ == len(m.tail_cols) + n_ind

    # Changing an input the tail does not use leaves tail predictions unchanged, but not earlier ones.
    j = cols.index("ens_mean_maxdry")
    X2 = X.copy()
    X2[:, j] += 3.0
    tail = c >= C.POOLED_TAIL_FROM
    p, p2 = m.predict(X, c), m.predict(X2, c)
    np.testing.assert_array_equal(p[tail], p2[tail])
    assert not np.allclose(p[~tail], p2[~tail])

    cf = m.coefficients()
    ind = [f"is_c{k}" for k in range(C.POOLED_TAIL_FROM + 1, C.MAX_CHECKPOINT + 1)]
    assert list(cf.columns) == cols + ind
    assert cf.loc[C.MAX_CHECKPOINT, [k for k in cols if k not in F.TAIL_FEATURES]].isna().all()
    assert cf.loc[C.MAX_CHECKPOINT, m.tail_cols + ind].notna().all()
    assert cf.loc[0, ind].isna().all() and cf.loc[0, cols].notna().all()


def test_tail_inputs_exist_in_every_group_that_has_them():
    for k in F.TAIL_FEATURES:
        assert any(k in cols for cols in F.GROUPS.values())
    # the climatology-only model still gets a date and a climatology input in the tail
    assert [k for k in F.GROUPS["climo"] if k in F.TAIL_FEATURES] == ["clim_logit_dry7", "d_idx"]
