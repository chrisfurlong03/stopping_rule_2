"""Verification: probabilistic scores by checkpoint and the stopping rule.

Decision rows (see ``features.decision_rows``) ask about the earliest alive
wet spell of a woreda-year on each decision day D, at checkpoint c (clean
watch days already observed). The stopping rule walks through a woreda-year's
rows in order of D and declares onset on the first row it accepts; if it
accepts none and the season has an onset, the onset is confirmed by
observation at the season's ``confirm_c`` (the first checkpoint at which no
7-day dry spell can still fit in T*'s watch window: 15..21, mean about 15.5;
the observational backstop). A season without an onset that is never
declared is a correct silence.

Because every row has t <= T*, a declared date is either the true onset or
earlier (a false onset); it can never be late. What re-asking costs is
decision delay: the checkpoint c at which the true onset is declared, i.e.
the days between the earliest possible call (T*+3) and the call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from . import features as F

BASELINE = "wet_spell"  # declare the first wet spell (p = 1 on every row)
CONFIRM = "confirm"  # declare only when observation settles the onset (c = confirm_c)
ONCE = "once"  # policy suffix: each wet spell asked only on its first row
FULL = "climo+obs+aifs"
C_BANDS = ((0, 0), (1, 3), (4, 7), (8, 10), (11, C.MAX_CHECKPOINT))


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - y) ** 2))


def contingency(y, yes):
    y, yes = np.asarray(y, bool), np.asarray(yes, bool)
    a = int((yes & y).sum())  # hits
    b = int((yes & ~y).sum())  # false alarms
    c = int((~yes & y).sum())  # misses
    d = int((~yes & ~y).sum())  # correct negatives
    pod = a / max(a + c, 1)
    pofd = b / max(b + d, 1)
    far = b / max(a + b, 1)
    return {"hits": a, "false_alarms": b, "misses": c, "correct_neg": d,
            "POD": pod, "POFD": pofd, "FAR": far, "PSS": pod - pofd}


def prob_scores(df: pd.DataFrame, group: str, thresholds=C.FIXED_THRESHOLDS) -> dict:
    y = df["y"].to_numpy()
    p = df[f"p_{group}"].to_numpy()
    bs = brier(y, p)
    bs_yes = brier(y, np.ones_like(p))
    bs_clim = brier(y, df["base_rate_train"].to_numpy())
    out = {
        "n": len(y),
        "base_rate": float(y.mean()),
        "mean_p": float(p.mean()),
        "BS": bs,
        "BS_always_yes": bs_yes,
        "BS_climatology": bs_clim,
        "BSS_vs_always_yes": 1 - bs / bs_yes if bs_yes > 0 else np.nan,
        "BSS_vs_climatology": 1 - bs / bs_clim if bs_clim > 0 else np.nan,
        "AUC": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan,
    }
    for thr in thresholds:
        out[f"at_{thr}"] = contingency(y, p >= thr)
    return out


def prob_by_checkpoint(oof: pd.DataFrame, groups, checkpoints=C.REPORT_CHECKPOINTS) -> dict:
    """Scores on the rows at each reported checkpoint, plus all rows pooled."""
    out = {}
    for k in checkpoints:
        d = oof[oof["c"] == k]
        out[f"c={k}"] = {g: prob_scores(d, g) for g in groups}
    out["all"] = {g: prob_scores(oof, g) for g in groups}
    return out


# Climatological baselines in the OOF file (Aitken et al. 2026): static climatology, the
# evolving-expectations (EE) climatology at c = 0, and EE at the row's checkpoint.
BASELINES = {"static": "clim_p_static", "EE": "clim_p_ee", "EE_c": "clim_p_ee_c"}


def baseline_skill(oof: pd.DataFrame, groups, checkpoints=C.REPORT_CHECKPOINTS,
                   n=C.N_BOOTSTRAP, seed=C.RANDOM_SEED, ci: bool = C.BOOTSTRAP) -> list[dict]:
    """Brier score of the baselines and models, and BSS against static climatology and
    against EE at the row's checkpoint (EE_c), with year-block bootstrap 95% CIs if ``ci``
    (otherwise the ``_lo``/``_hi`` columns are NaN)."""
    rng = np.random.default_rng(seed)
    years = np.unique(oof["year"])
    ny = len(years)
    W = (np.stack([np.bincount(rng.integers(0, ny, ny), minlength=ny) for _ in range(n)]).astype(float)
         if ci else np.zeros((0, ny)))
    cols = {**BASELINES, **{g: f"p_{g}" for g in groups}}
    subsets = [(f"c={k}", oof["c"] == k) for k in checkpoints] + [("all", np.ones(len(oof), bool))]
    recs = []
    for name, m in subsets:
        d = oof[m]
        yi = np.searchsorted(years, d["year"].to_numpy())
        y = d["y"].to_numpy()
        cnt = np.bincount(yi, minlength=ny)
        sse = {k: np.bincount(yi, weights=(d[v].to_numpy() - y) ** 2, minlength=ny) for k, v in cols.items()}
        boot = {k: (W @ v) / (W @ cnt) for k, v in sse.items()}
        for k, v in cols.items():
            r = {"subset": name, "forecast": k, "n": len(d), "base_rate": float(y.mean()),
                 "mean_p": float(d[v].mean()), "BS": float(sse[k].sum() / cnt.sum())}
            for ref in ("static", "EE_c"):
                b = 1 - boot[k] / boot[ref]
                r[f"BSS_vs_{ref}"] = 1 - sse[k].sum() / sse[ref].sum()
                r[f"BSS_vs_{ref}_lo"], r[f"BSS_vs_{ref}_hi"] = (np.nan, np.nan) if k == ref or not ci else (
                    float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)))
            recs.append(r)
    return recs


def baseline_skill_by_year(oof: pd.DataFrame, groups, c: int = 0) -> pd.DataFrame:
    d = oof[oof["c"] == c]
    cols = {**BASELINES, **{g: f"p_{g}" for g in groups}}
    recs = []
    for yr, g in d.groupby("year"):
        y = g["y"].to_numpy()
        bs = {k: brier(y, g[v].to_numpy()) for k, v in cols.items()}
        for k in cols:
            recs.append({"year": int(yr), "forecast": k, "BS": bs[k],
                         "BSS_vs_static": 1 - bs[k] / bs["static"], "BSS_vs_EE_c": 1 - bs[k] / bs["EE_c"]})
    return pd.DataFrame(recs)


def calibration_by_c(oof: pd.DataFrame, groups, thr=C.HEADLINE_THRESHOLD) -> dict:
    """Calibration-in-the-large and precision at thr on the rows of every checkpoint."""
    out = {}
    for g in groups:
        recs = []
        for k, d in oof.groupby("c"):
            y, p = d["y"].to_numpy(), d[f"p_{g}"].to_numpy()
            bs_clim = brier(y, d["base_rate_train"].to_numpy())
            hi = p >= thr
            recs.append({"c": int(k), "n": len(d), "base_rate": float(y.mean()), "mean_p": float(p.mean()),
                         "BSS_vs_climatology": 1 - brier(y, p) / bs_clim if bs_clim > 0 else np.nan,
                         "n_at_thr": int(hi.sum()),
                         "precision_at_thr": float(y[hi].mean()) if hi.any() else np.nan})
        out[g] = recs
    return out


def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": int(m.sum()),
                         "mean_p": float(p[m].mean()), "obs_freq": float(y[m].mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stopping rule
# --------------------------------------------------------------------------
def season_grid(ch: dict, years) -> pd.DataFrame:
    """Every woreda-year of the evaluation, with its true onset (-1 if none).

    Includes woreda-years without a single wet spell, which have no decision
    rows; ``Decisions`` counts them as correctly silent no-onset seasons.
    """
    years = np.sort(np.asarray(list(years)))
    onset = ch["onset"][np.searchsorted(ch["years"], years)]
    n_p = onset.shape[1]
    return pd.DataFrame({"year": np.repeat(years, n_p), "ip": np.tile(np.arange(n_p), len(years)),
                         "true_onset": onset.ravel().astype(int)})


class Decisions:
    """Decision rows grouped into woreda-years, in decision-day order.

    ``seasons`` (optional; see ``season_grid``) lists every woreda-year being
    evaluated. Those without any decision row (no wet spell all season) are
    appended after the others as seasons the rule cannot call.
    """

    def __init__(self, df: pd.DataFrame, seasons: pd.DataFrame | None = None):
        year, ip, D = (df[k].to_numpy() for k in ("year", "ip", "D"))
        order = np.lexsort((D, ip, year))
        self.order = order
        year, ip = year[order], ip[order]
        self.t, self.c, self.D, self.y = (df[k].to_numpy()[order] for k in ("t", "c", "D", "y"))
        new = np.r_[True, (year[1:] != year[:-1]) | (ip[1:] != ip[:-1])]
        if (np.diff(self.D)[~new[1:]] <= 0).any():
            raise ValueError("more than one decision row per woreda-year and day")
        self.gid = np.cumsum(new) - 1
        self.starts = np.flatnonzero(new)
        # a spell's rows are consecutive (it is asked until it fails or is settled)
        self.first_ask = new | np.r_[True, self.t[1:] != self.t[:-1]]
        self.year, self.ip = year[self.starts], ip[self.starts]
        self.true_onset = df["true_onset"].to_numpy()[order][self.starts].astype(int)
        if "confirm_c" in df:
            self.confirm_c = df["confirm_c"].to_numpy()[order][self.starts].astype(int)
        else:  # rows without observational settlement: confirmed once the window is complete
            self.confirm_c = np.where(self.true_onset >= 0, C.CHECK_DAYS, -1)
        self.n_with_rows = len(self.starts)
        if seasons is not None:
            self._add_rowless(seasons)
        self.n = len(self.year)
        self.has_onset = self.true_onset >= 0

    def _add_rowless(self, seasons: pd.DataFrame) -> None:
        have = pd.MultiIndex.from_arrays([self.year, self.ip])
        grid = pd.MultiIndex.from_arrays([seasons["year"].to_numpy(), seasons["ip"].to_numpy()])
        if not have.isin(grid).all():
            raise ValueError("decision rows for woreda-years outside the season grid")
        onset = pd.Series(seasons["true_onset"].to_numpy(), index=grid)
        if (onset.reindex(have).to_numpy() != self.true_onset).any():
            raise ValueError("true onset of the decision rows differs from the season grid")
        miss = ~grid.isin(have)
        if (onset.to_numpy()[miss] >= 0).any():
            raise ValueError("a woreda-year with an onset has no decision rows")
        self.year = np.r_[self.year, grid.get_level_values(0)[miss]]
        self.ip = np.r_[self.ip, grid.get_level_values(1)[miss]]
        self.true_onset = np.r_[self.true_onset, onset.to_numpy()[miss]].astype(int)
        self.confirm_c = np.r_[self.confirm_c, np.full(int(miss.sum()), -1)].astype(int)

    def sorted(self, x) -> np.ndarray:
        return np.asarray(x)[self.order]

    def first(self, decide: np.ndarray) -> np.ndarray:
        """Row (in sorted order) of the first True per woreda-year, -1 if none."""
        idx = np.flatnonzero(decide)
        out = np.full(self.n, -1)
        u, pos = np.unique(self.gid[idx], return_index=True)
        out[u] = idx[pos]
        return out

    def outcome(self, decide: np.ndarray) -> dict:
        """Per woreda-year result of declaring on the first accepted row."""
        f = self.first(decide)
        called = f >= 0
        fi = np.maximum(f, 0)
        false = called & (self.y[fi] == 0)
        backstop = ~called & self.has_onset
        t = np.where(called, self.t[fi], np.where(self.has_onset, self.true_onset, -1))
        c = np.where(called, self.c[fi], np.where(backstop, self.confirm_c, -1))
        if (self.has_onset & (t > self.true_onset)).any():
            raise AssertionError("declared after the true onset")
        return {"called": called, "false": false, "backstop": backstop,
                "silent": ~called & ~self.has_onset, "t": t, "c": c}


def season_parts(o: dict, S: Decisions) -> dict:
    """Per woreda-year numerators/denominators of the stopping-rule scores."""
    on = S.has_onset
    ok = on & ~o["false"]  # onset seasons declared on the right day (by the model or the backstop)
    return {
        "one": np.ones(S.n),
        "on": on.astype(float),
        "off": (~on).astype(float),
        "false": o["false"].astype(float),
        "false_on": (o["false"] & on).astype(float),
        "false_off": (o["false"] & ~on).astype(float),
        "ok": ok.astype(float),
        "delay": np.where(ok, o["c"], 0).astype(float),
        "abs_err": np.where(on, np.abs(o["t"] - S.true_onset), 0).astype(float),
        "early_false": np.where(o["false"] & on, S.true_onset - o["t"], 0).astype(float),
        "backstop": o["backstop"].astype(float),
        "calls": o["called"].astype(float),
        "good_calls": (o["called"] & ~o["false"]).astype(float),
        "lead": np.where(ok, S.confirm_c - o["c"], 0).astype(float),  # days gained on observation
        **{f"ok_by_c{k}": (ok & (o["c"] <= k)).astype(float) for k in (0, 3, 7, 10, C.MAX_CHECKPOINT)},
    }


# score name -> (numerator, denominator) over woreda-years
RATIOS = {
    "false_onset_rate": ("false", "one"),
    "false_onset_rate_onset_years": ("false_on", "on"),
    "false_onset_rate_no_onset_years": ("false_off", "off"),
    "exact_date_rate": ("ok", "on"),
    "mean_delay_days": ("delay", "one"),
    "mean_delay_correct": ("delay", "ok"),
    "backstop_rate": ("backstop", "on"),
    "precision": ("good_calls", "calls"),
    "MAE_days": ("abs_err", "on"),
    "mean_days_early_false": ("early_false", "false_on"),
    "mean_lead_vs_confirmation": ("lead", "ok"),
    **{f"declared_by_c{k}": (f"ok_by_c{k}", "on") for k in (0, 3, 7, 10, C.MAX_CHECKPOINT)},
}


def _ratio(num, den):
    return float(num / den) if den > 0 else np.nan


def stopping_scores(o: dict, S: Decisions) -> dict:
    parts = season_parts(o, S)
    out = {"n_woreda_years": S.n, "n_onset_years": int(S.has_onset.sum())}
    for k, (a, b) in RATIOS.items():
        out[k] = _ratio(parts[a].sum(), parts[b].sum())
    ok = S.has_onset & ~o["false"]
    out["median_delay_correct"] = float(np.median(o["c"][ok])) if ok.any() else np.nan
    return out


def policies(oof: pd.DataFrame, S: Decisions, groups, thresholds=C.FIXED_THRESHOLDS) -> dict:
    """name -> boolean accept mask over the sorted decision rows.

    Every policy falls back on observational settlement (the backstop) when it
    accepts no row, so ``wait{k}`` declares at c = k or at settlement if sooner.
    ``{g}@{thr}|once`` asks each wet spell only on its first row (c = 0 for every
    spell under the ROMP onset rule; under the earlier rule a spell could first be
    asked at c = 6, after an earlier spell failed).
    """
    c = S.c
    out = {BASELINE: np.ones(len(c), bool)}
    for k in C.WAIT_DAYS[1:]:
        name = CONFIRM if k >= C.CHECK_DAYS else f"wait{k}"
        out[name] = c >= k if k < C.CHECK_DAYS else np.zeros(len(c), bool)
    for g in groups:
        p = S.sorted(oof[f"p_{g}"])
        for thr in thresholds:
            out[f"{g}@{thr}"] = p >= thr
            out[f"{g}@{thr}|{ONCE}"] = (p >= thr) & S.first_ask
    return out


GROUP_LABEL = {"climo": "Climatology", "climo+obs": "Climatology + obs",
               "climo+obs+aifs": "Climatology + obs + AIFS"}


def policy_label(name: str) -> str:
    if name == BASELINE:
        return "Wet-spell baseline (first wet spell)"
    if name == CONFIRM:
        return "Wait until observation settles the onset"
    if name.startswith("wait"):
        return f"Observation only: wait {name[4:]} clean days"
    g, rest = name.split("@")
    thr, _, once = rest.partition("|")
    return f"{GROUP_LABEL[g]}, p ≥ {thr}" + (", asked once" if once else "")


def precision_by_band(o: dict, S: Decisions) -> pd.DataFrame:
    """Share of model calls that are correct, by the checkpoint of the call."""
    called = o["called"]
    recs = []
    for lo, hi in C_BANDS:
        m = called & (o["c"] >= lo) & (o["c"] <= hi)
        recs.append({"band": f"{lo}" if lo == hi else f"{lo}-{hi}", "calls": int(m.sum()),
                     "precision": _ratio((m & ~o["false"]).sum(), m.sum())})
    return pd.DataFrame(recs)


def tradeoff_curve(oof: pd.DataFrame, groups, S: Decisions | None = None) -> pd.DataFrame:
    """False-onset rate vs decision delay as the fixed threshold is swept.

    Also traces the observation-only rule (wait k clean days, k = 0..21) and
    the full model asking each wet spell once (kind ``model_once``).
    """
    S = S if S is not None else Decisions(oof)
    rows = []

    def add(kind, group, x, decide):
        o = S.outcome(decide)
        s = stopping_scores(o, S)
        rows.append({"kind": kind, "group": group, "x": x, **{k: s[k] for k in (
            "false_onset_rate", "mean_delay_days", "mean_delay_correct", "backstop_rate",
            "precision", "MAE_days")}})

    thr = np.round(np.arange(0.0, 1.0, 0.01), 2)
    for g in groups:
        p = S.sorted(oof[f"p_{g}"])
        for x in thr:
            add("model", g, x, p >= x)
    p = S.sorted(oof[f"p_{FULL}"])
    for x in thr:
        add("model_once", FULL, x, (p >= x) & S.first_ask)
    for k in range(C.CHECK_DAYS + 1):
        add("wait", "obs_only", k, S.c >= k if k < C.CHECK_DAYS else np.zeros(len(S.c), bool))
    return pd.DataFrame(rows)


def season_outcomes(oof: pd.DataFrame, S: Decisions, pols: dict, pcodes=None) -> pd.DataFrame:
    """Long table: one row per (policy, woreda-year)."""
    frames = []
    for name, decide in pols.items():
        o = S.outcome(decide)
        kind = np.select([o["false"], o["backstop"], o["silent"]], ["false", "backstop", "silent"],
                         "correct_call")
        frames.append(pd.DataFrame({
            "policy": name, "year": S.year, "ip": S.ip, "true_onset": S.true_onset,
            "confirm_c": S.confirm_c, "declared_t": o["t"], "declared_c": o["c"], "outcome": kind,
        }))
    out = pd.concat(frames, ignore_index=True)
    if pcodes is not None:
        out["pcode"] = np.asarray(pcodes)[out["ip"]]
    return out


# --------------------------------------------------------------------------
# Bootstrap by year
# --------------------------------------------------------------------------
BOOT_SCORES = ("false_onset_rate", "mean_delay_days", "mean_delay_correct", "backstop_rate",
               "MAE_days", "precision")


def bootstrap(oof: pd.DataFrame, groups, n=C.N_BOOTSTRAP, seed=C.RANDOM_SEED,
              thr=C.HEADLINE_THRESHOLD, seasons: pd.DataFrame | None = None) -> pd.DataFrame:
    """Year-block bootstrap CIs (25 seasons resampled with replacement).

    Stopping-rule scores at the headline threshold, BSS at c = 0, and paired
    differences on the same resampled years.
    """
    rng = np.random.default_rng(seed)
    S = Decisions(oof, seasons)
    years = np.unique(S.year)
    ny = len(years)
    W = np.stack([np.bincount(rng.integers(0, ny, ny), minlength=ny) for _ in range(n)]).astype(float)
    yi = np.searchsorted(years, S.year)
    pols = policies(oof, S, groups, thresholds=(thr,))
    keep = [BASELINE, "wait7", CONFIRM] + [f"{g}@{thr}" for g in groups] + [f"{FULL}@{thr}|{ONCE}"]
    est = {}
    for name in keep:
        parts = season_parts(S.outcome(pols[name]), S)
        sums = {k: np.bincount(yi, weights=v, minlength=ny) for k, v in parts.items()}
        for sc in BOOT_SCORES:
            a, b = RATIOS[sc]
            with np.errstate(invalid="ignore", divide="ignore"):
                est[f"{sc}[{name}]"] = (W @ sums[a]) / (W @ sums[b])
    c0 = oof[oof["c"] == 0]
    cyi = np.searchsorted(years, c0["year"].to_numpy())
    yv = c0["y"].to_numpy()
    den = W @ np.bincount(cyi, weights=(1.0 - yv) ** 2, minlength=ny)
    for g in groups:
        num = W @ np.bincount(cyi, weights=(c0[f"p_{g}"].to_numpy() - yv) ** 2, minlength=ny)
        est[f"BSS_c0[{g}]"] = 1 - num / den
    for g in groups:
        for sc in ("false_onset_rate", "mean_delay_days", "MAE_days"):
            est[f"{sc}_minus_baseline[{g}@{thr}]"] = est[f"{sc}[{g}@{thr}]"] - est[f"{sc}[{BASELINE}]"]
    for sc in ("false_onset_rate", "mean_delay_days", "mean_delay_correct", "backstop_rate"):
        est[f"{sc}_reask_minus_once[{FULL}@{thr}]"] = (
            est[f"{sc}[{FULL}@{thr}]"] - est[f"{sc}[{FULL}@{thr}|{ONCE}]"])
        est[f"{sc}_full_minus_obs[{thr}]"] = est[f"{sc}[{FULL}@{thr}]"] - est[f"{sc}[climo+obs@{thr}]"]
    B = pd.DataFrame(est)
    return B.quantile([0.025, 0.5, 0.975]).T.rename(columns={0.025: "lo", 0.5: "median", 0.975: "hi"})


def per_woreda_bss(oof: pd.DataFrame, group: str, pcodes, c: int = 0) -> pd.DataFrame:
    """BSS of ``group`` per woreda on the rows at checkpoint ``c``, against EE at that checkpoint.

    NaN where every row was the onset: EE then learns a near-certain yes, its Brier score is
    near zero and the ratio is meaningless (BSS around -100 for a model with BS 0.09)."""
    d = oof[oof["c"] == c]
    rows = []
    for ip, g in d.groupby("ip"):
        y = g["y"].to_numpy()
        bs_ee = brier(y, g[BASELINES["EE_c"]].to_numpy())
        rows.append({
            "pcode": pcodes[ip], "n": len(y), "base_rate": y.mean(),
            "BSS_vs_EE": 1 - brier(y, g[f"p_{group}"]) / bs_ee if bs_ee > 0 and not y.all() else np.nan,
        })
    return pd.DataFrame(rows)


def row_summary(oof: pd.DataFrame, S: Decisions | None = None) -> dict:
    by_c = oof.groupby("c")["y"].agg(["size", "mean"])
    out = {"n_rows": len(oof), "n_woreda_years": int(oof.groupby(["year", "ip"]).ngroups),
           "rows_by_c": {int(k): int(v) for k, v in by_c["size"].items()},
           "base_rate_by_c": {int(k): float(v) for k, v in by_c["mean"].items()},
           "base_rate_all": float(oof["y"].mean())}
    if S is not None:  # all woreda-years scored by the stopping rule, incl. those without a wet spell
        out["n_woreda_years_scored"] = int(S.n)
        out["n_woreda_years_no_wet_spell"] = int(S.n - S.n_with_rows)
    return out


def evaluate_all(oof: pd.DataFrame, groups=tuple(F.GROUPS),
                 seasons: pd.DataFrame | None = None, ci: bool = C.BOOTSTRAP) -> tuple[dict, dict]:
    """Metrics dict plus tables (trade-off curve, season outcomes, precision by band).

    Pass ``seasons`` (``season_grid``) so that woreda-years without a wet spell
    count in the stopping-rule denominators.
    """
    S = Decisions(oof, seasons)
    pols = policies(oof, S, groups)
    out = {"rows": row_summary(oof, S),
           "probabilistic": prob_by_checkpoint(oof, groups),
           "calibration_by_c": calibration_by_c(oof, groups),
           "baseline_skill": baseline_skill(oof, groups, ci=ci),
           "stopping_rule": {name: stopping_scores(S.outcome(d), S) for name, d in pols.items()},
           "headline_threshold": C.HEADLINE_THRESHOLD,
           "fixed_thresholds": list(C.FIXED_THRESHOLDS)}
    head = f"{FULL}@{C.HEADLINE_THRESHOLD}"
    prec = {name: precision_by_band(S.outcome(pols[name]), S)
            for name in (head, f"{head}|{ONCE}", BASELINE, "wait7")}
    out["precision_by_c_band"] = {k: v.to_dict(orient="records") for k, v in prec.items()}
    tables = {"tradeoff_curve": tradeoff_curve(oof, groups, S),
              "season_outcomes": season_outcomes(oof, S, pols)}
    return out, tables
