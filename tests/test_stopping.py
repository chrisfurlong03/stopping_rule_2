"""Decision rows (gate, settlement), watch/AIFS splicing and the stopping rule."""

import numpy as np
import pandas as pd

from stopping_rule_2 import config as C
from stopping_rule_2 import evaluate as E
from stopping_rule_2 import features as F
from stopping_rule_2 import onset as O

YEARS = [2001, 2002, 2003]


def synthetic_series(seed=0, n_p=8, years=(2000, 2004)):
    """Daily rain with dry spells and wet spells of realistic frequency.

    Woredas 0-3 are wet all season (early onsets), 4-5 stay dry until mid-July
    (late onsets), 6-7 are mostly dry (wet spells but no onset).
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31", freq="D")
    doy = idx.day_of_year.to_numpy()[:, None]
    p = np.full((len(idx), n_p), 0.45)
    p[:, 4:6] = np.where(doy < 192, 0.08, 0.45)
    p[:, 6:8] = 0.07
    wet_day = rng.random((len(idx), n_p)) < p
    r = np.where(wet_day, rng.gamma(0.8, 9.0, (len(idx), n_p)), rng.random((len(idx), n_p)) * 0.9)
    return pd.DataFrame(r, index=idx, columns=[f"P{i}" for i in range(n_p)])


def brute_rows(R_year: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """(t, D) decision rows for one woreda-year, and the checkpoint at which
    observation settles the true onset (-1 without onset), by direct enumeration."""
    def r(o):  # rain on offset o from May 1
        return R_year[o - C.ARRAY_START_OFFSET]

    def has_spell(a, b):  # 7 consecutive dry days within offsets a..b
        run = 0
        for o in range(a, b + 1):
            run = run + 1 if r(o) < C.DRY_DAY_MM else 0
            if run >= C.DRY_SPELL_DAYS:
                return True
        return False

    wet = [all(r(t + i) >= C.WET_DAY_MM for i in range(3))
           and sum(r(t + i) for i in range(3)) > C.WET_SPELL_MM for t in range(C.SEASON_LEN)]
    label = [wet[t] and not has_spell(t + 3, t + 23) for t in range(C.SEASON_LEN)]
    ts = next((t for t in range(C.SEASON_LEN) if label[t]), -1)
    out = []
    confirm = C.CHECK_DAYS if ts >= 0 else -1
    for D in range(3, C.SEASON_LEN + 3 + C.MAX_CHECKPOINT):
        if ts >= 0 and D > ts + 23:
            break
        alive = [t for t in range(C.SEASON_LEN) if wet[t] and 0 <= D - 3 - t <= C.MAX_CHECKPOINT
                 and not has_spell(t + 3, D - 1)]
        if not alive:
            continue
        t0 = min(alive)
        c = D - 3 - t0
        trail = 0  # dry days at the end of the observed watch days t0+3..D-1
        for o in range(D - 1, t0 + 2, -1):
            if r(o) >= C.DRY_DAY_MM:
                break
            trail += 1
        if trail + (C.CHECK_DAYS - c) < C.DRY_SPELL_DAYS:  # no 7-day dry spell can still fit
            assert t0 == ts
            confirm = c
            break
        out.append((t0, D))
    return out, confirm


def test_decision_rows_match_brute_force():
    df = synthetic_series()
    pcodes = list(df.columns)
    ch = F.chirps_cubes(df, pcodes, years=list(range(2000, 2005)))
    rows = F.decision_rows(ch, years=YEARS)
    yi = np.searchsorted(ch["years"], YEARS)
    n_checked, settled_early = 0, 0
    for iy, y in enumerate(YEARS):
        for ip in range(len(pcodes)):
            got = rows[(rows.year == y) & (rows.ip == ip)]
            want, confirm = brute_rows(ch["rain_daily"][yi[iy], :, ip])
            assert list(zip(got.t, got.D)) == want
            if len(got):
                assert (got.confirm_c == confirm).all()
            settled_early += 0 <= confirm < C.CHECK_DAYS
            n_checked += len(want)
    assert n_checked > 100
    # the comparison must cover no-onset seasons, late onsets, late decision days and early settlement
    assert (rows.true_onset < 0).any() and (rows.true_onset > 61).any() and rows.D.max() > 120
    assert settled_early > 0
    # every row is at or before the true onset, and y marks the true onset
    has = rows.true_onset >= 0
    assert (rows.t[has] <= rows.true_onset[has]).all()
    assert ((rows.y == 1) == (has & (rows.t == rows.true_onset))).all()
    assert rows.c.between(0, C.MAX_CHECKPOINT).all()
    # no row is already settled by observation
    w = F.watch_features(rows, ch["rain_daily"])
    assert not F.settled_by_observation(w["watch_trailing_dry"], rows.c.to_numpy()).any()


def test_watch_features_match_brute_force():
    df = synthetic_series(seed=1)
    pcodes = list(df.columns)
    ch = F.chirps_cubes(df, pcodes, years=list(range(2000, 2005)))
    rows = F.decision_rows(ch, years=YEARS)
    w = F.watch_features(rows, ch["rain_daily"])
    rng = np.random.default_rng(0)
    assert len(rows) >= 100
    for i in rng.choice(len(rows), min(300, len(rows)), replace=False):
        row = rows.iloc[i]
        a = row.t + 3 - C.ARRAY_START_OFFSET
        obs = ch["rain_daily"][row.iy_chirps, a : a + row.c, row.ip]
        dry = obs < C.DRY_DAY_MM
        trail = 0
        for d in dry[::-1]:
            if not d:
                break
            trail += 1
        assert w["watch_max_dry"][i] == (O.max_dry_run(dry) if len(dry) else 0)
        assert w["watch_trailing_dry"][i] == trail
        np.testing.assert_allclose(w["watch_log_rain"][i], np.log1p(obs.sum()))


def test_splice_stats_match_concatenation():
    rng = np.random.default_rng(2)
    M, nr = 25, 40
    L = rng.integers(1, C.CHECK_DAYS + 1, nr)
    f = np.where(rng.random((M, L.max(), nr)) < 0.5, 0.0, rng.gamma(1, 5, (M, L.max(), nr)))
    c = C.CHECK_DAYS - L
    obs = np.where(rng.random((nr, C.CHECK_DAYS)) < 0.6, 0.0, 3.0)
    obs_max = np.array([O.max_dry_run(obs[r, : c[r]] < 1) if c[r] else 0 for r in range(nr)])
    trail = np.array([O.dry_run_ending(obs[r, : c[r]] < 1)[-1] if c[r] else 0 for r in range(nr)])
    st = F.splice_stats(f, L, obs_max, trail)
    for r in range(nr):
        full = np.concatenate([np.repeat(obs[r, : c[r]][None], M, 0), f[:, : L[r], r]], axis=1)
        mdr = O.max_dry_run(full.T < 1)
        np.testing.assert_allclose(st["ens_mean_maxdry"][r], mdr.mean())
        np.testing.assert_allclose(st["ens_frac_dry7"][r], (mdr >= 7).mean())
        np.testing.assert_allclose(st["ens_dryfrac"][r], (f[:, : L[r], r] < 1).mean())
        np.testing.assert_allclose(st["ens_log_rain_rem"][r], np.log1p(f[:, : L[r], r].mean()))
        k = min(7, L[r])
        np.testing.assert_allclose(st["ens_log_rain_wk1"][r], np.log1p(f[:, :k, r].mean()))


def toy_rows():
    """Three woreda-years: onset at t=10 (false start at t=2); no onset; onset at t=0."""
    recs = []
    # woreda 0: spell t=2 alive c=0..7 (dies at c=8), then T*=10 from D=13 to D=33
    for D in range(5, 13):
        recs.append((2000, 0, 2, D, 0, 10))
    for D in range(13, 34):
        recs.append((2000, 0, 10, D, 1, 10))
    # woreda 1: no onset, one spell t=5 alive c=0..9
    for D in range(8, 18):
        recs.append((2000, 1, 5, D, 0, -1))
    # woreda 2: T*=0
    for D in range(3, 24):
        recs.append((2000, 2, 0, D, 1, 0))
    df = pd.DataFrame(recs, columns=["year", "ip", "t", "D", "y", "true_onset"])
    df["c"] = df["D"] - 3 - df["t"]
    df["confirm_c"] = np.where(df["true_onset"] >= 0, C.CHECK_DAYS, -1)  # not settled before c = 21
    return df


def test_stopping_rule_backstop_and_delay():
    df = toy_rows()
    S = E.Decisions(df)
    # never accept: onsets confirmed by the backstop at c = 21, no-onset year silent
    o = S.outcome(np.zeros(len(df), bool))
    assert list(o["c"]) == [C.CHECK_DAYS, -1, C.CHECK_DAYS]
    assert list(o["t"]) == [10, -1, 0]
    assert o["backstop"].tolist() == [True, False, True] and o["silent"].tolist() == [False, True, False]
    s = E.stopping_scores(o, S)
    assert s["false_onset_rate"] == 0 and s["mean_delay_correct"] == C.CHECK_DAYS
    # baseline: first row of each season
    o = S.outcome(np.ones(len(df), bool))
    assert o["false"].tolist() == [True, True, False]
    assert list(o["t"]) == [2, 5, 0]
    s = E.stopping_scores(o, S)
    assert np.isclose(s["false_onset_rate"], 2 / 3) and s["MAE_days"] == 4.0
    # accept from c >= 9: woreda 0's false start dies at c = 8, so T* is called at c = 9
    o = S.outcome(S.c >= 9)
    assert o["false"].tolist() == [False, True, False]
    assert list(o["c"]) == [9, 9, 9]
    s = E.stopping_scores(o, S)
    assert s["mean_delay_correct"] == 9 and np.isclose(s["mean_delay_days"], 18 / 3)


def test_policies_cover_baseline_and_confirmation():
    df = toy_rows()
    for g in F.GROUPS:
        df[f"p_{g}"] = 0.5
    S = E.Decisions(df)
    pols = E.policies(df, S, list(F.GROUPS))
    base = E.stopping_scores(S.outcome(pols[E.BASELINE]), S)
    conf = E.stopping_scores(S.outcome(pols[E.CONFIRM]), S)
    assert base["mean_delay_days"] == 0
    assert conf["false_onset_rate"] == 0 and conf["backstop_rate"] == 1
    # p = 0.5 everywhere: accepted at 0.5, never above
    same = lambda a, b: pd.Series(a).equals(pd.Series(b))  # noqa: E731  (NaN-aware)
    assert same(E.stopping_scores(S.outcome(pols[f"{E.FULL}@0.5"]), S), base)
    assert same(E.stopping_scores(S.outcome(pols[f"{E.FULL}@0.7"]), S), conf)
    assert same(E.stopping_scores(S.outcome(pols[f"{E.FULL}@0.5|{E.ONCE}"]), S),
                E.stopping_scores(S.outcome(S.first_ask), S))


def test_backstop_uses_observational_confirmation():
    """Rows stop when observation settles T*; the backstop declares at that checkpoint."""
    df = toy_rows()
    on = df["true_onset"] >= 0
    settle = {0: 16, 2: 15}  # woreda -> checkpoint at which T* is settled
    for ip, k in settle.items():
        df = df[~((df.ip == ip) & (df.y == 1) & (df.c >= k))]
        df.loc[df.ip == ip, "confirm_c"] = k
    S = E.Decisions(df)
    o = S.outcome(np.zeros(len(df), bool))
    assert list(o["c"]) == [16, -1, 15] and o["backstop"].tolist() == [True, False, True]
    s = E.stopping_scores(o, S)
    assert s["mean_delay_correct"] == 15.5 and s["mean_lead_vs_confirmation"] == 0
    # accept from c >= 9: T* called at c = 9, 7 and 6 days before observation would settle it
    s = E.stopping_scores(S.outcome(S.c >= 9), S)
    assert s["mean_delay_correct"] == 9 and s["mean_lead_vs_confirmation"] == 6.5
    assert on.any()


def test_ask_once_policy_asks_blocked_spell_on_its_first_row():
    """A spell first asked after an earlier one failed is asked once, at c > 0."""
    recs = [(2000, 0, 2, D, 0, 10) for D in range(5, 15)]  # false start alive c = 0..9
    recs += [(2000, 0, 10, D, 1, 10) for D in range(15, 34)]  # T* first asked at c = 2
    df = pd.DataFrame(recs, columns=["year", "ip", "t", "D", "y", "true_onset"])
    df["c"] = df["D"] - 3 - df["t"]
    df["confirm_c"] = C.CHECK_DAYS
    for g in F.GROUPS:
        df[f"p_{g}"] = np.where(df["y"] == 1, 0.8, 0.1)
    S = E.Decisions(df)
    assert S.first_ask.sum() == 2 and list(S.c[S.first_ask]) == [0, 2]
    pols = E.policies(df, S, list(F.GROUPS))
    o = S.outcome(pols[f"{E.FULL}@0.7|{E.ONCE}"])
    assert o["c"][0] == 2 and not o["false"][0] and not o["backstop"][0]
    assert S.outcome(pols[f"{E.FULL}@0.7"])["c"][0] == 2


def test_season_grid_counts_rowless_seasons():
    df = toy_rows()
    seasons = pd.DataFrame({"year": 2000, "ip": [0, 1, 2, 3], "true_onset": [10, -1, 0, -1]})
    S = E.Decisions(df, seasons)
    assert S.n == 4 and S.n_with_rows == 3
    o = S.outcome(np.ones(len(df), bool))  # baseline
    assert o["silent"].tolist() == [False, False, False, True]
    s = E.stopping_scores(o, S)
    assert s["n_woreda_years"] == 4 and s["false_onset_rate_no_onset_years"] == 0.5
    so = E.season_outcomes(df.assign(**{f"p_{g}": 1.0 for g in F.GROUPS}), S, {E.BASELINE: np.ones(len(df), bool)})
    assert len(so) == 4 and so["outcome"].iloc[-1] == "silent"
    bad = seasons.assign(true_onset=[10, -1, 0, 5])  # an onset season without rows is impossible
    try:
        E.Decisions(df, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("expected a ValueError")
