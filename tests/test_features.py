import numpy as np
import pandas as pd

from stopping_rule_2 import config as C
from stopping_rule_2 import features as F
from stopping_rule_2 import onset as O


def synthetic_cubes(n_years=6, n_p=3, seed=0):
    rng = np.random.default_rng(seed)
    T = len(F.T_EXT)
    wet = (rng.random((n_years, T, n_p)) < 0.4).astype(float)
    label = wet * (rng.random((n_years, T, n_p)) < 0.6)
    fail = np.where(label == 1, O.NO_FAIL, rng.integers(7, 22, (n_years, T, n_p))).astype(float)
    ch = {
        "wet": wet,
        "label": label,
        "fail_c": fail,
        "dry7": (rng.random((n_years, T, n_p)) < 0.3).astype(float),
        "rain21": rng.gamma(2, 50, (n_years, T, n_p)),
        "rain14": rng.gamma(2, 20, (n_years, T, n_p)),
        "rain30": rng.gamma(2, 40, (n_years, T, n_p)),
        "dry14": rng.integers(0, 14, (n_years, T, n_p)).astype(float),
        "std": rng.gamma(2, 80, (n_years, T, n_p)),
        "onset": rng.integers(-1, C.SEASON_LEN, (n_years, n_p)),
        "years": np.arange(2000, 2000 + n_years),
    }
    return ch


def synthetic_clim_rows(ch, n=400, seed=0):
    """Decision rows of every year (the EE climatology input), drawn at random."""
    rng = np.random.default_rng(seed)
    n_years, n_p = ch["onset"].shape
    return pd.DataFrame({"iy_chirps": rng.integers(0, n_years, n), "t": rng.integers(0, C.SEASON_LEN, n),
                         "ip": rng.integers(0, n_p, n), "c": rng.integers(0, C.MAX_CHECKPOINT + 1, n),
                         "y": rng.integers(0, 2, n)})


def test_climatology_excludes_years_exactly():
    ch = synthetic_cubes()
    rows = synthetic_clim_rows(ch)
    clim = F.Climatology(ch, rows)
    excl = [2001, 2004]
    cl = clim.for_excluding(excl)
    keep = ~np.isin(ch["years"], excl)
    H = F.H
    kept_rows = rows[keep[rows["iy_chirps"]]]
    for t in [0, 17, C.SEASON_LEN - 1]:
        sl = slice(t, t + 2 * H + 1)  # ext indices t-H..t+H
        near = kept_rows[(kept_rows["t"] - t).abs() <= H]
        wet, lab, fail = ch["wet"][keep, sl], ch["label"][keep, sl], ch["fail_c"][keep, sl]
        n_succ = lab.sum(axis=(0, 1))
        for c in [0, 6, 7, 12, C.MAX_CHECKPOINT]:
            n_alive = (wet * (fail > c)).sum(axis=(0, 1))
            np.testing.assert_allclose(cl["p_success_c"][c, t], (n_succ + 0.5) / (n_alive + 1.0))
            r = near[near["c"] == c]
            for p in range(ch["onset"].shape[1]):
                rp = r[r["ip"] == p]
                np.testing.assert_allclose(cl["p_ee_c"][c, t, p], (rp["y"].sum() + 0.5) / (len(rp) + 1.0))
        np.testing.assert_allclose(cl["p_dry7"][t], ch["dry7"][keep, sl].mean(axis=(0, 1)))
        h2 = F.ANOM_HALF_WINDOW
        s2 = slice(t + H - h2, t + H + h2 + 1)
        x = ch["rain14"][keep, s2]
        np.testing.assert_allclose(cl["rain14_mean"][t], x.mean(axis=(0, 1)))
        np.testing.assert_allclose(cl["rain14_sd"][t], x.std(axis=(0, 1)), rtol=1e-6)


def test_success_climatology_rises_with_checkpoint():
    """Surviving more clean watch days can only raise P(success | alive)."""
    ch = synthetic_cubes(seed=3)
    p = F.Climatology(ch, synthetic_clim_rows(ch)).for_excluding([2002])["p_success_c"]
    assert (np.diff(p, axis=0) >= -1e-12).all()
    np.testing.assert_allclose(p[0], p[C.DRY_SPELL_DAYS - 1])  # nothing can fail before c = 7


def test_static_climatology_counts_onsets_over_new_spells():
    ch = synthetic_cubes(seed=2)
    cl = F.Climatology(ch, synthetic_clim_rows(ch)).for_excluding([2003])
    keep = ch["years"] != 2003
    wet = ch["wet"][keep][:, F.H : F.H + C.SEASON_LEN] == 1
    start = wet & ~np.concatenate([np.zeros_like(wet[:, :1]), wet[:, :-1]], axis=1)
    on = ch["onset"][keep]
    for t in [0, 40, C.SEASON_LEN - 1]:
        lo, hi = max(t - F.H, 0), min(t + F.H, C.SEASON_LEN - 1)
        n_on = ((on >= lo) & (on <= hi)).sum(0)
        n_st = start[:, lo : hi + 1].sum((0, 1))
        np.testing.assert_allclose(cl["p_static"][t], (n_on + 0.5) / (n_st + 1.0))


def test_fold_design_leaves_out_test_and_own_year():
    """Each row's climatology excludes both the held-out test year and the row's own year."""
    ch = synthetic_cubes(seed=5)
    clim = F.Climatology(ch, synthetic_clim_rows(ch, seed=5))
    rng = np.random.default_rng(1)
    n = 80
    years = rng.choice(ch["years"], n)
    rows = pd.DataFrame({"year": years, "iy_chirps": np.searchsorted(ch["years"], years),
                         "t": rng.integers(0, C.SEASON_LEN, n), "ip": rng.integers(0, 3, n),
                         "c": rng.integers(0, C.MAX_CHECKPOINT + 1, n)})
    for k in F.WATCH_COLS + F.AIFS_COLS:
        rows[k] = 0.0
    test_year = 2003
    X = F.fold_design(rows, clim, test_year)
    differs = False
    for i in range(n):
        y, iyc, t, ip, c = (int(rows[k].iat[i]) for k in ("year", "iy_chirps", "t", "ip", "c"))
        cl = clim.for_excluding([test_year, y])
        np.testing.assert_allclose(X["clim_p_success_c"].iat[i], cl["p_success_c"][c, t, ip])
        z = (ch["rain14"][iyc, t + F.H, ip] - cl["rain14_mean"][t, ip]) / cl["rain14_sd"][t, ip]
        np.testing.assert_allclose(X["rain14_z"].iat[i], z)
        if y != test_year:
            alt = clim.for_excluding([test_year])["p_success_c"][c, t, ip]
            differs |= not np.isclose(cl["p_success_c"][c, t, ip], alt)
    assert differs  # leaving in the row's own year would change the feature
