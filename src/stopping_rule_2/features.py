"""Decision rows and feature construction.

Two stages:

1. ``build_base`` (fold-independent): per-year CHIRPS "cubes" (year, t, pcode)
   of labels / wet spells / failure checkpoints / antecedent rainfall, the
   table of decision rows (see ``decision_rows``), and for every row the
   observed watch-window features and the AIFS ensemble features spliced onto
   the observed watch days.
2. ``fold_design`` (per CV fold): climatology-based features and anomalies
   computed leaving out both the held-out test year and the row's own year.

Indexing: ``t`` is the candidate onset day (first day of a wet spell) as an
offset from May 1, ``c`` the checkpoint (clean watch days already observed)
and ``D = t + DECISION_LAG + c`` the decision day. The extended range
T_EXT = -CLIM_HALF_WINDOW .. SEASON_LEN-1+CLIM_HALF_WINDOW is kept in the
CHIRPS cubes so climatologies can be smoothed along the season.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import aifs as A
from . import chirps as Ch
from . import config as C
from . import onset as O

H = C.CLIM_HALF_WINDOW
T_EXT = np.arange(-H, C.SEASON_LEN + H)  # offsets kept in cubes
T_SEASON = np.arange(C.SEASON_LEN)
ANOM_HALF_WINDOW = 5
APR1_OFFSET = -30
N_CHECK = C.MAX_CHECKPOINT + 1  # checkpoints c = 0..MAX_CHECKPOINT
N_MEMBERS = 25

# d_idx (candidate day as days since May 1) is a calendar term, not
# climatology; it sits in the first group so every ablation knows the date.
# The checkpoint c is not a feature: there is one model per checkpoint, except
# for the pooled tail (see TAIL_FEATURES), which gets checkpoint indicators.
CLIMO = ["clim_logit_success_c", "clim_logit_dry7", "clim_log_rain21", "d_idx"]
OBS = ["rain14_z", "rain30_z", "std_z", "dry14",
       "watch_log_rain", "watch_trailing_dry", "watch_max_dry"]
AIFS = ["ens_logit_dry7", "ens_mean_maxdry", "ens_dryfrac", "ens_log_rain_rem",
        "ens_log_rain_wk1", "fcst_age"]
GROUPS = {
    "climo": CLIMO,
    "climo+obs": CLIMO + OBS,
    "climo+obs+aifs": CLIMO + OBS + AIFS,
}
# Inputs of the pooled tail model (c >= POOLED_TAIL_FROM; each group uses the ones it
# has). From c = 15 on, an unsettled spell fails only if its trailing observed dry run
# continues for the next 7 - trailing days, so the trailing dry run and the share of AIFS
# members completing a dry spell carry the signal. The other inputs change meaning with
# the forecast horizon 21 - c (AIFS means over the remaining days, the ensemble-mean
# longest dry run) or ignore the dry run in progress (clim_logit_success_c, which rises
# with c while the onset share of the rows falls), and they made the pooled tail
# over-forecast at c = 20.
TAIL_FEATURES = ("clim_logit_dry7", "d_idx", "watch_trailing_dry", "ens_logit_dry7")
# Fold-independent per-row features stored with the decision rows.
WATCH_COLS = ["watch_log_rain", "watch_trailing_dry", "watch_max_dry"]
AIFS_COLS = AIFS + ["ens_frac_dry7"]


def _logit(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _shift_window_sum(r, n, lag):
    """out[i] = sum(r[i+lag : i+lag+n]) (lag may be negative); NaN off-edge."""
    ws = O._window_sum(r, n)
    out = np.full_like(ws, np.nan)
    T = r.shape[0]
    src = np.arange(T) + lag
    ok = (src >= 0) & (src < T)
    out[ok] = ws[src[ok]]
    return out


# --------------------------------------------------------------------------
# Stage 1: fold-independent arrays
# --------------------------------------------------------------------------
def chirps_cubes(df: pd.DataFrame, pcodes, years=C.CHIRPS_YEARS) -> dict:
    """Per-year CHIRPS-derived arrays on T_EXT: shape (year, t, pcode).

    Also keeps the daily rainfall itself ("rain_daily", (year, day, pcode),
    day 0 = ARRAY_START) for the watch-window features.
    """
    R = Ch.season_cube(df, years, pcodes)  # (year, day, pcode), day 0 = Mar 1
    i_ext = T_EXT - C.ARRAY_START_OFFSET
    i_apr1 = APR1_OFFSET - C.ARRAY_START_OFFSET
    keys = ["wet", "label", "fail_c", "dry7", "rain21", "rain14", "rain30", "dry14", "std"]
    out = {k: [] for k in keys}
    for r in R:
        dry = (r < C.DRY_DAY_MM).astype(float)
        cs = np.cumsum(r, axis=0)
        std = np.full(r.shape, np.nan)
        # season-to-date: Apr 1 .. t-1
        std[i_apr1 + 1 :] = cs[i_apr1:-1] - (cs[i_apr1 - 1] if i_apr1 > 0 else 0)
        std[i_apr1] = 0.0
        a = {
            "wet": O.wet_spell(r).astype(float),
            "label": O.onset_label(r),
            "fail_c": O.fail_checkpoint(r),
            "dry7": O.dry_spell_ahead(r),
            "rain21": _shift_window_sum(r, C.CHECK_DAYS, C.WET_SPELL_DAYS),
            "rain14": _shift_window_sum(r, 14, -14),
            "rain30": _shift_window_sum(r, 30, -30),
            "dry14": _shift_window_sum(dry, 14, -14),
            "std": std,
        }
        for k in keys:
            out[k].append(a[k][i_ext])
    cubes = {k: np.stack(v) for k, v in out.items()}
    for k, v in cubes.items():
        if np.isnan(v).any():
            raise ValueError(f"NaN in CHIRPS cube {k}")
    wet = cubes["wet"] == 1
    if not np.array_equal(cubes["label"][wet] == 1, cubes["fail_c"][wet] == O.NO_FAIL):
        raise AssertionError("onset label and failure checkpoint disagree")
    # True onset (first t in season meeting criteria); -1 if none.
    s = slice(H, H + C.SEASON_LEN)
    cubes["onset"] = O.first_true(cubes["label"][:, s] == 1, axis=1)
    cubes["years"] = np.asarray(years)
    cubes["rain_daily"] = R
    return cubes


def settled_by_observation(trail, c):
    """True when the observed watch days alone guarantee the window cannot fail.

    With c watch days observed (no 7-day dry spell among them) and the last
    ``trail`` of them dry, the longest dry spell still possible is
    trail + (CHECK_DAYS - c) days. Once that is below DRY_SPELL_DAYS, i.e.
    c >= 15 + trail, the wet spell is certain to meet the onset criteria.
    """
    return np.asarray(trail) + (C.CHECK_DAYS - np.asarray(c)) < C.DRY_SPELL_DAYS


def decision_rows(ch: dict, years=C.MODEL_YEARS) -> pd.DataFrame:
    """Decision rows: at most one per (woreda-year, decision day D).

    A wet spell starting on t (May 1..Aug 31) is *alive* at checkpoint
    c = D - t - 3 (0 <= c <= MAX_CHECKPOINT) if no 7-day dry spell has been
    observed in its watch window by D-1. On each D the question is put to the
    *earliest* alive wet spell only (gate): a later spell cannot be declared
    while an earlier one might still turn out to be the onset.

    Observation settles the onset as soon as the earliest alive spell can no
    longer fail (``settled_by_observation``: c >= 15 + trailing dry days, or
    c = 21 when the whole window is observed). Such a spell is the true onset
    T*, because every earlier spell has already failed. On that day the onset
    is confirmed without asking the model, so rows stop there; the season's
    ``confirm_c`` is that checkpoint (15..21; -1 without an onset). Every row
    therefore has t <= T* and y = 1 exactly when t = T*, and its outcome is
    still uncertain on D. All of this uses only data observed before D, so the
    rows are the cases an operational system meets.
    """
    yi = np.searchsorted(ch["years"], years)
    if not np.array_equal(ch["years"][yi], years):
        raise ValueError("model years missing from CHIRPS cubes")
    s = slice(H, H + C.SEASON_LEN)
    wet = ch["wet"][yi][:, s] == 1  # (year, t, pcode)
    fail = ch["fail_c"][yi][:, s]
    lab = ch["label"][yi][:, s]
    onset = ch["onset"][yi]  # (year, pcode)
    # dry_end[d]: length of the run of dry days ending on array day d, (day, year, pcode)
    dry_end = O.dry_run_ending(np.moveaxis(ch["rain_daily"][yi] < C.DRY_DAY_MM, 1, 0))
    lag = C.DECISION_LAG
    confirm_c = np.where(onset >= 0, C.CHECK_DAYS, -1)  # 21 unless settled earlier
    settled = np.zeros(onset.shape, bool)
    recs = []
    for D in range(lag, C.SEASON_LEN + lag + C.MAX_CHECKPOINT):
        c = D - lag - T_SEASON  # checkpoint of each candidate day on D
        okc = (c >= 0) & (c <= C.MAX_CHECKPOINT)
        alive = wet & okc[None, :, None] & (c[None, :, None] < fail)
        first = O.first_true(alive, axis=1)  # earliest alive t, (year, pcode)
        c_ask = D - lag - first
        # season still open: T* not yet settled, and its full window not yet observed
        active = (first >= 0) & ~settled & ((onset < 0) | (D < onset + lag + C.CHECK_DAYS))
        trail = np.minimum(dry_end[D - 1 - C.ARRAY_START_OFFSET], c_ask)  # dry days ending D-1
        sure = active & settled_by_observation(trail, c_ask)
        if (sure & (first != onset)).any():
            raise AssertionError("settled spell is not the true onset")
        confirm_c = np.where(sure, c_ask, confirm_c)
        settled |= sure
        keep = active & ~sure
        iy, ip = np.nonzero(keep)
        recs.append((iy, ip, first[iy, ip], np.full(len(iy), D)))
    iy, ip, t, D = (np.concatenate(x) for x in zip(*recs))
    rows = pd.DataFrame({
        "year": np.asarray(years)[iy],
        "iy_model": iy,  # index into MODEL_YEARS
        "iy_chirps": yi[iy],  # index into CHIRPS cube years
        "ip": ip,
        "t": t,
        "c": D - lag - t,
        "D": D,
        "y": lab[iy, t, ip].astype(int),
        "true_onset": onset[iy, ip],
        "confirm_c": confirm_c[iy, ip],  # checkpoint at which observation settles T* (season-level)
        "fail_c": fail[iy, t, ip].astype(int),  # diagnostic only, never a feature
    }).sort_values(["year", "ip", "D"], ignore_index=True)
    has = rows["true_onset"] >= 0
    if (rows.loc[has, "t"] > rows.loc[has, "true_onset"]).any():
        raise AssertionError("decision row after the true onset")
    if not np.array_equal(rows["y"] == 1, has & (rows["t"] == rows["true_onset"])):
        raise AssertionError("row label is not 't is the true onset'")
    if (rows.loc[has & (rows["y"] == 1), "c"] >= rows.loc[has & (rows["y"] == 1), "confirm_c"]).any():
        raise AssertionError("decision row at or after observational confirmation")
    return rows


def watch_features(rows: pd.DataFrame, rain_daily: np.ndarray) -> dict:
    """Observed part of each row's watch window: days t+3 .. D-1 (c days)."""
    t, c = rows["t"].to_numpy(), rows["c"].to_numpy()
    iyc, ip = rows["iy_chirps"].to_numpy(), rows["ip"].to_numpy()
    d0 = t + C.DECISION_LAG - C.ARRAY_START_OFFSET  # array index of the first watch day
    days = d0[:, None] + np.arange(C.CHECK_DAYS)[None, :]
    W = rain_daily[iyc[:, None], days, ip[:, None]]  # (row, 21)
    seen = np.arange(C.CHECK_DAYS)[None, :] < c[:, None]
    dry = (W < C.DRY_DAY_MM) & seen
    run = np.zeros(len(rows), int)
    best = np.zeros(len(rows), int)
    trail = np.zeros(len(rows), int)
    for j in range(C.CHECK_DAYS):
        run = np.where(dry[:, j], run + 1, 0)
        best = np.maximum(best, run)
        trail = np.where(c == j + 1, run, trail)
    if (best >= C.DRY_SPELL_DAYS).any():
        raise AssertionError("decision row whose watch window has already failed")
    return {
        "watch_log_rain": np.log1p(np.where(seen, W, 0.0).sum(axis=1)),
        "watch_trailing_dry": trail,
        "watch_max_dry": best,
    }


def splice_stats(f: np.ndarray, L: np.ndarray, obs_max: np.ndarray, trail: np.ndarray,
                 dry_mm: float = C.DRY_DAY_MM) -> dict:
    """Member forecasts spliced onto the observed watch days.

    f: (member, n, row) forecast rain for days D, D+1, ...; row r uses its
    first L[r] days (the unobserved rest of its watch window). obs_max and
    trail are the longest and the trailing observed dry runs. The spliced
    window's longest dry run per member is
        max(observed longest, forecast longest, trailing observed + leading forecast).
    """
    M, n, nr = f.shape
    dry = f < dry_mm
    run = np.zeros((M, nr), int)
    best = np.zeros((M, nr), int)
    lead = np.zeros((M, nr), int)
    leading = np.ones((M, nr), bool)
    n_dry = np.zeros((M, nr), int)
    rain = np.zeros((M, nr))
    wk1 = np.zeros((M, nr))
    for j in range(int(L.max())):
        use = j < L  # (row,)
        d = dry[:, j] & use
        run = np.where(d, run + 1, 0)
        best = np.maximum(best, run)
        leading &= d | ~use
        lead += leading & use
        n_dry += d
        rain += np.where(use, f[:, j], 0.0)
        wk1 += np.where(use & (j < 7), f[:, j], 0.0)
    spliced = np.maximum(np.maximum(obs_max, best), trail + lead)
    frac7 = (spliced >= C.DRY_SPELL_DAYS).mean(axis=0)
    return {
        "ens_frac_dry7": frac7,
        "ens_logit_dry7": _logit((frac7 * M + 0.5) / (M + 1)),
        "ens_mean_maxdry": spliced.mean(axis=0),
        "ens_dryfrac": (n_dry / L).mean(axis=0),
        "ens_log_rain_rem": np.log1p((rain / L).mean(axis=0)),
        "ens_log_rain_wk1": np.log1p((wk1 / np.minimum(L, 7)).mean(axis=0)),
    }


def aifs_features(rows: pd.DataFrame, pcodes, years=C.MODEL_YEARS,
                  dry_mm=C.DRY_DAY_MM) -> tuple[dict, dict]:
    """AIFS features for every decision row, from the latest init on or before D.

    The forecast covers the unobserved rest of the watch window, D .. t+23
    (21 - c days), i.e. leads age .. age+20-c. Also returns per-year AIFS
    dry-day counts (pcode) over each init's leads 0..20, a diagnostic only.
    """
    n = len(rows)
    out = {k: np.full(n, np.nan) for k in AIFS_COLS}
    year, D, ip = rows["year"].to_numpy(), rows["D"].to_numpy(), rows["ip"].to_numpy()
    L = C.CHECK_DAYS - rows["c"].to_numpy()
    obs_max = rows["watch_max_dry"].to_numpy()
    trail = rows["watch_trailing_dry"].to_numpy()
    dry_count = np.zeros((len(years), len(pcodes)))
    dry_total = np.zeros(len(years))
    for iy, y in enumerate(years):
        a = A.load_year(y, pcodes)
        may1 = pd.Timestamp(y, *C.SEASON_START)
        idx = np.flatnonzero(year == y)
        idx = idx[np.argsort(D[idx], kind="stable")]
        days, starts = np.unique(D[idx], return_index=True)
        for d, rr in zip(days, np.split(idx, starts[1:])):
            i, age = a.latest_init(may1 + pd.Timedelta(days=int(d)))
            l0 = age - C.AIFS_LEAD_OFFSET
            n_need = int(L[rr].max())
            if l0 < 0 or l0 + n_need > len(a.leads):
                raise ValueError(f"{y} D={d}: leads {l0}..{l0 + n_need - 1} unavailable")
            f = a.values[i, :, l0 : l0 + n_need, :][:, :, ip[rr]]  # (member, n, row)
            st = splice_stats(f, L[rr], obs_max[rr], trail[rr], dry_mm)
            for k, v in st.items():
                out[k][rr] = v
            out["fcst_age"][rr] = age
        v = a.values[:, :, : C.CHECK_DAYS, :]  # (init, member, lead, pcode)
        dry_count[iy] = (v < dry_mm).sum(axis=(0, 1, 2))
        dry_total[iy] = v.shape[0] * v.shape[1] * v.shape[2]
    for k, v in out.items():
        if np.isnan(v).any():
            raise ValueError(f"AIFS feature {k} missing for some rows")
    return out, {"dry_count": dry_count, "dry_total": dry_total}


def obs_dry_freq(df: pd.DataFrame, pcodes, years=C.MODEL_YEARS) -> tuple[np.ndarray, np.ndarray]:
    """CHIRPS (<1 mm) dry-day counts on the AIFS verification days: (year, pcode).

    Diagnostic only (compared with AIFS dry-day frequency in the report).
    """
    obs = df[list(pcodes)].to_numpy(dtype=float)
    cnt = np.zeros((len(years), len(pcodes)))
    tot = np.zeros(len(years))
    for iy, y in enumerate(years):
        a = A.load_year(y, pcodes)
        for init in a.inits:
            j = df.index.get_loc(init + pd.Timedelta(days=C.AIFS_LEAD_OFFSET))
            cnt[iy] += (obs[j : j + C.CHECK_DAYS] < C.DRY_DAY_MM).sum(axis=0)
            tot[iy] += C.CHECK_DAYS
    return cnt, tot


# --------------------------------------------------------------------------
# Stage 2: fold-dependent design matrix
# --------------------------------------------------------------------------
def _box(x, h, axis=1):
    """Moving sum over +/-h along axis (output trimmed by h on each side)."""
    cs = np.cumsum(x, axis=axis)
    cs = np.concatenate([np.zeros_like(np.take(cs, [0], axis=axis)), cs], axis=axis)
    n = x.shape[axis]
    hi = np.take(cs, np.arange(2 * h + 1, n + 1), axis=axis)
    lo = np.take(cs, np.arange(0, n - 2 * h), axis=axis)
    return hi - lo


def _season_box(x, axis=-2):
    """Moving sum over +/-H days of a season-only array (t axis = ``axis``), zero outside the season."""
    x = np.asarray(x, dtype="float32")
    shp = list(x.shape)
    shp[axis] = H
    pad = np.zeros(shp, "float32")
    return _box(np.concatenate([pad, x, pad], axis=axis), H, axis=axis % x.ndim)


def climatology_rows(ch: dict) -> pd.DataFrame:
    """Decision rows of every CHIRPS year (no AIFS needed), for the EE climatology."""
    return decision_rows(ch, years=list(np.asarray(ch["years"])))


class Climatology:
    """Leave-years-out climatologies via sums of per-year contributions.

    Model inputs (static climatology):

    * p_success_c[c, t, p]: the climatological chance that a wet spell starting
      near day t meets the onset criteria given that it is still alive at
      checkpoint c (no dry spell in its first c watch days). It uses every wet
      spell of the kept CHIRPS years, smoothed over +/-H days, with an additive
      (+0.5, +1) prior.
    * p_dry7, rain21 and the anomaly statistics: unconditional means over the
      days near t.

    Verification baselines only (Aitken et al. 2026, arXiv:2603.07893; not
    model inputs, because as inputs they did slightly worse, see README):

    * p_ee_c[c, t, p]: evolving-expectations (EE) climatology, the onset share
      of the kept years' decision rows at checkpoint c near day t
      (``climatology_rows``). A row is asked only once every earlier spell has
      visibly failed, so it knows that onset has not happened before t.
    * p_static[t, p]: static climatology, onsets as a share of all new wet
      spells near t (first day of a run of wet-spell days), including those
      after that year's onset.
    """

    def __init__(self, ch: dict, clim_rows: pd.DataFrame | None = None):
        self.ch = ch
        self.years = np.asarray(ch["years"])
        if clim_rows is None:
            clim_rows = climatology_rows(ch)
        nY, nP = ch["onset"].shape
        s = slice(H, H + C.SEASON_LEN)
        # EE baseline: rows of every year, counted by (c, year, t, p)
        n_row = np.zeros((N_CHECK, nY, C.SEASON_LEN, nP), "float32")
        n_row_on = np.zeros_like(n_row)
        idx = tuple(clim_rows[k].to_numpy() for k in ("c", "iy_chirps", "t", "ip"))
        np.add.at(n_row, idx, 1.0)
        np.add.at(n_row_on, idx, clim_rows["y"].to_numpy().astype("float32"))
        self.n_row = _season_box(n_row)  # (c, year, t, p)
        self.n_row_on = _season_box(n_row_on)
        # static inputs: every wet spell, and every day
        wet_e, lab, fail = ch["wet"], ch["label"], ch["fail_c"]
        self.n_succ = _box(lab * wet_e, H)
        self.n_alive = np.stack([_box(wet_e * (fail > c), H) for c in range(N_CHECK)]).astype("float32")
        self.s_dry7 = _box(ch["dry7"], H)
        # static baseline: onsets / new wet spells, season only
        wet = ch["wet"][:, s] == 1
        start = wet & ~np.concatenate([np.zeros_like(wet[:, :1]), wet[:, :-1]], axis=1)
        is_onset = np.arange(C.SEASON_LEN)[None, :, None] == np.where(ch["onset"] >= 0, ch["onset"], -999)[:, None, :]
        self.n_start = _season_box(start)
        self.n_onset = _season_box(is_onset)
        self.s_rain21 = _box(ch["rain21"], H)
        self.n_days = 2 * H + 1
        # anomaly stats on a narrower window
        h2 = ANOM_HALF_WINDOW
        trim = H - h2
        self.anom = {}
        for k in ["rain14", "rain30", "std"]:
            x = ch[k]
            s1 = _box(x, h2)[:, trim : trim + C.SEASON_LEN]
            s2 = _box(x * x, h2)[:, trim : trim + C.SEASON_LEN]
            self.anom[k] = (s1, s2)
        self.n_anom = 2 * h2 + 1
        self.tot = {k: getattr(self, k).sum(axis=-3, dtype="float64")
                    for k in ("n_row", "n_row_on", "n_succ", "n_alive", "n_start", "n_onset")}

    def _kept(self, name, drop):
        """Sum of a per-year count over the kept years (total minus the dropped years)."""
        a = getattr(self, name)
        return self.tot[name] - a[..., drop, :, :].sum(axis=-3, dtype="float64")

    def for_excluding(self, exclude: list[int]) -> dict:
        """Climatology fields ((c,) t, p) using all CHIRPS years except `exclude`."""
        keep = ~np.isin(self.years, exclude)
        drop = np.flatnonzero(~keep)
        nyr = keep.sum()
        out = {
            "p_success_c": (self._kept("n_succ", drop) + 0.5) / (self._kept("n_alive", drop) + 1.0),
            "p_ee_c": (self._kept("n_row_on", drop) + 0.5) / (self._kept("n_row", drop) + 1.0),
            "p_dry7": self.s_dry7[keep].sum(0) / (nyr * self.n_days),
            "p_static": (self._kept("n_onset", drop) + 0.5) / (self._kept("n_start", drop) + 1.0),
            "rain21": self.s_rain21[keep].sum(0) / (nyr * self.n_days),
        }
        n = nyr * self.n_anom
        for k, (s1, s2) in self.anom.items():
            m = s1[keep].sum(0) / n
            v = np.maximum(s2[keep].sum(0) / n - m * m, 1e-6)
            out[f"{k}_mean"], out[f"{k}_sd"] = m, np.sqrt(v)
        return out


def fold_design(rows, clim: Climatology, test_year: int) -> pd.DataFrame:
    """Full feature matrix for all rows, for the CV fold holding out test_year."""
    ch = clim.ch
    t, ip, c = rows["t"].to_numpy(), rows["ip"].to_numpy(), rows["c"].to_numpy()
    iyc = rows["iy_chirps"].to_numpy()
    year = rows["year"].to_numpy()
    cols = ["clim_p_success_c", "clim_p_ee", "clim_p_ee_c", "clim_p_static", "clim_logit_dry7", "clim_log_rain21",
            "rain14_z", "rain30_z", "std_z"]
    F = {k: np.full(len(rows), np.nan) for k in cols}
    for y in np.unique(year):
        m = year == y
        cl = clim.for_excluding([test_year, y])
        tt, pp, cc, yy = t[m], ip[m], c[m], iyc[m]
        F["clim_p_success_c"][m] = cl["p_success_c"][cc, tt, pp]
        F["clim_p_ee"][m] = cl["p_ee_c"][0, tt, pp]  # verification baselines only, not features
        F["clim_p_ee_c"][m] = cl["p_ee_c"][cc, tt, pp]
        F["clim_p_static"][m] = cl["p_static"][tt, pp]
        F["clim_logit_dry7"][m] = _logit(cl["p_dry7"][tt, pp])
        F["clim_log_rain21"][m] = np.log1p(cl["rain21"][tt, pp])
        for k, name in [("rain14", "rain14_z"), ("rain30", "rain30_z"), ("std", "std_z")]:
            x = ch[k][yy, tt + H, pp]
            F[name][m] = (x - cl[f"{k}_mean"][tt, pp]) / cl[f"{k}_sd"][tt, pp]
    X = pd.DataFrame(F, index=rows.index)
    X["clim_logit_success_c"] = _logit(X["clim_p_success_c"].to_numpy())
    X["d_idx"] = t.astype(float)
    X["c"] = c.astype(float)
    X["dry14"] = ch["dry14"][iyc, t + H, ip]
    for k in WATCH_COLS + AIFS_COLS:
        X[k] = rows[k].to_numpy(dtype=float)
    return X


# --------------------------------------------------------------------------
# Orchestration / caching
# --------------------------------------------------------------------------
BASE_FILE = C.PROCESSED_DIR / "base.npz"
ROWS_FILE = C.PROCESSED_DIR / "decision_rows.parquet"


def common_pcodes(df: pd.DataFrame) -> list[str]:
    return [p for p in df.columns if p in set(A.pcodes())]


def build_base(path=BASE_FILE, rows_path=ROWS_FILE):
    df = Ch.load_woreda_series()
    pcodes = common_pcodes(df)
    ch = chirps_cubes(df, pcodes)
    rows = decision_rows(ch)
    for k, v in watch_features(rows, ch["rain_daily"]).items():
        rows[k] = v
    af, ac = aifs_features(rows, pcodes)
    for k, v in af.items():
        rows[k] = v
    obs_cnt, obs_tot = obs_dry_freq(df, pcodes)
    np.savez_compressed(
        path,
        pcodes=np.asarray(pcodes),
        obs_cnt=obs_cnt,
        obs_tot=obs_tot,
        **{f"ch_{k}": v for k, v in ch.items()},
        **{f"ac_{k}": v for k, v in ac.items()},
    )
    rows.to_parquet(rows_path)
    return load_base(path, rows_path)


def load_base(path=BASE_FILE, rows_path=ROWS_FILE):
    z = np.load(path)
    ch = {k[3:]: z[k] for k in z.files if k.startswith("ch_")}
    ac = {k[3:]: z[k] for k in z.files if k.startswith("ac_")}
    return {
        "pcodes": z["pcodes"].astype(str),
        "ch": ch,
        "ac": ac,
        "obs_cnt": z["obs_cnt"],
        "obs_tot": z["obs_tot"],
        "rows": pd.read_parquet(rows_path),
    }
