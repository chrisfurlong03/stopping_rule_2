"""Verification: probabilistic, deterministic and stopping-rule metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from . import features as F

BASELINE = "wet_spell"  # p = 1 for every wet-spell day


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


def prob_scores(df: pd.DataFrame, group: str) -> dict:
    y = df["y"].to_numpy()
    p = df[f"p_{group}"].to_numpy()
    bs = brier(y, p)
    bs_ws = brier(y, np.ones_like(p))
    bs_clim = brier(y, df["base_rate_train"].to_numpy())
    out = {
        "n": len(y),
        "base_rate": float(y.mean()),
        "BS": bs,
        "BS_wet_spell_baseline": bs_ws,
        "BS_climatology": bs_clim,
        "BSS_vs_wet_spell": 1 - bs / bs_ws,
        "BSS_vs_climatology": 1 - bs / bs_clim,
        "AUC": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan,
    }
    yes = p >= df[f"thr_{group}"].to_numpy()
    out.update(contingency(y, yes))
    # The wet-spell baseline always says yes: POD = POFD = 1, PSS = 0.
    out["PSS_wet_spell_baseline"] = contingency(y, np.ones_like(yes))["PSS"]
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
#
# A rule declares onset at the first wet-spell day of a woreda-year with
#     p >= threshold * decay**k,
# where k is the number of earlier, separate wet spells (runs of consecutive
# candidate days) in that woreda-year. decay = 1 is a constant threshold;
# decay < 1 asks for less evidence after each rejected wet spell.
#
# A woreda-year where the rule never declares is scored as declared on the
# last season day (SEASON_LEN), i.e. as late, so a rule cannot look good by
# staying silent.
class Seasons:
    """Candidate rows grouped into woreda-year sequences, for fast simulation."""

    def __init__(self, df: pd.DataFrame):
        d = df[["year", "ip", "t", "y", "true_onset"]]
        order = np.lexsort((d["t"].to_numpy(), d["ip"].to_numpy(), d["year"].to_numpy()))
        self.order = order
        year, ip = d["year"].to_numpy()[order], d["ip"].to_numpy()[order]
        self.t = d["t"].to_numpy()[order]
        self.y = d["y"].to_numpy()[order]
        new_wy = np.r_[True, (year[1:] != year[:-1]) | (ip[1:] != ip[:-1])]
        self.gid = np.cumsum(new_wy) - 1
        self.starts = np.flatnonzero(new_wy)
        self.n = len(self.starts)
        new_spell = new_wy | np.r_[True, np.diff(self.t) != 1]
        cs = np.cumsum(new_spell)
        self.k = cs - cs[self.starts][self.gid]  # spell index within woreda-year
        self.year, self.ip = year[self.starts], ip[self.starts]
        to = d["true_onset"].to_numpy()[order][self.starts].astype(float)
        self.true_onset = np.where(to >= 0, to, np.nan)

    def sorted(self, x) -> np.ndarray:
        return np.asarray(x)[self.order]

    def first(self, decide: np.ndarray) -> np.ndarray:
        """Row (in sorted order) of the first True per woreda-year, -1 if none."""
        idx = np.flatnonzero(decide)
        out = np.full(self.n, -1)
        u, pos = np.unique(self.gid[idx], return_index=True)
        out[u] = idx[pos]
        return out

    def outcome(self, first: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(declared day or NaN, declared_ok or NaN, false-onset flag)."""
        ok = first >= 0
        f = np.maximum(first, 0)
        declared = np.where(ok, self.t[f], np.nan)
        declared_ok = np.where(ok, self.y[f], np.nan)
        return declared, declared_ok, ok & (declared_ok == 0)

    def false_and_late(self, decide: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per woreda-year false-onset flag and days late (never declared = season end)."""
        declared, _, false = self.outcome(self.first(decide))
        eff = np.where(np.isnan(declared), C.SEASON_LEN, declared)
        late = np.nan_to_num(np.clip(eff - self.true_onset, 0, None))
        return false, late


def stop_cost(false, late, lam: float) -> float:
    """Mean season cost: lam days per false onset plus days late."""
    return float(np.mean(lam * np.asarray(false, float) + late))


def simulate_stopping_rule(df: pd.DataFrame, group: str | None, rule: str | None = None,
                           seasons: Seasons | None = None) -> pd.DataFrame:
    """Per woreda-year outcome of a stopping rule.

    group=None -> baseline: declare at the first wet-spell day.
    Otherwise uses p_{group} with per-row columns thr_{group}[__rule] and
    decay_{group}[__rule] (decay defaults to 1).
    """
    S = seasons or Seasons(df)
    if group is None:
        decide = np.ones(len(S.t), bool)
    else:
        sfx = f"__{rule}" if rule else ""
        p = S.sorted(df[f"p_{group}"])
        thr = S.sorted(df[f"thr_{group}{sfx}"])
        dcol = f"decay_{group}{sfx}"
        decay = S.sorted(df[dcol]) if dcol in df else 1.0
        decide = p >= thr * decay ** S.k
    declared, declared_ok, _ = S.outcome(S.first(decide))
    res = pd.DataFrame({"year": S.year, "ip": S.ip, "true_onset": S.true_onset,
                        "declared": declared, "declared_ok": declared_ok})
    res["error"] = res["declared"] - res["true_onset"]
    res["error_eff"] = res["declared"].fillna(C.SEASON_LEN) - res["true_onset"]
    return res


def stopping_scores(sr: pd.DataFrame, lams=C.FALSE_ONSET_COST_DAYS_GRID) -> dict:
    """Season-level scores. Never-declared woreda-years count as declared on the
    last season day (in MAE, bias, late and cost); the false-onset rate is the
    share of all woreda-years."""
    declared = sr["declared"].notna()
    false = (declared & (sr["declared_ok"] == 0)).to_numpy()
    has = sr["true_onset"].notna()
    e = sr.loc[has, "error_eff"]
    late = np.nan_to_num(np.clip(sr["error_eff"].to_numpy(), 0, None))
    out = {
        "n_woreda_years": len(sr),
        "declared_rate": float(declared.mean()),
        "false_onset_rate": float(false.mean()),
        "MAE_days": float(e.abs().mean()),
        "mean_days_late": float(late.mean()),
        "bias_days": float(e.mean()),
        "median_error_days": float(e.median()),
        "within_7d": float((e.abs() <= 7).mean()),
        "early_rate": float((e < 0).mean()),
        "late_rate": float((e > 0).mean()),
        "exact_rate": float((e == 0).mean()),
    }
    for lam in lams:
        out[f"cost_lambda{lam}"] = stop_cost(false, late, lam)
    return out


def tradeoff_curve(oof: pd.DataFrame, groups, thresholds=None) -> pd.DataFrame:
    """False-onset rate vs mean days late over constant thresholds (pooled OOF).

    Thresholds are swept, not tuned, so this traces each model's attainable
    trade-off; the baseline is the single point at threshold 0.
    """
    S = Seasons(oof)
    thresholds = np.round(np.arange(0.0, 0.99, 0.01), 2) if thresholds is None else thresholds
    rows = []
    for g in groups:
        p = S.sorted(oof[f"p_{g}"])
        for thr in thresholds:
            false, late = S.false_and_late(p >= thr)
            rows.append({"group": g, "threshold": thr, "false_onset_rate": false.mean(),
                         "mean_days_late": late.mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Bootstrap by year
# --------------------------------------------------------------------------
def bootstrap(oof: pd.DataFrame, groups, n=C.N_BOOTSTRAP, seed=C.RANDOM_SEED) -> pd.DataFrame:
    """Year-block bootstrap CIs for key scores (pre-onset set + stopping rule)."""
    rng = np.random.default_rng(seed)
    years = np.sort(oof["year"].unique())
    pre = oof[oof["pre_onset"]]
    by_year_pre = {y: g for y, g in pre.groupby("year")}
    S = Seasons(oof)
    sr = {g: simulate_stopping_rule(oof, g, seasons=S) for g in groups}
    sr[BASELINE] = simulate_stopping_rule(oof, None, seasons=S)
    sr_by_year = {k: {y: g for y, g in v.groupby("year")} for k, v in sr.items()}
    recs = []
    for _ in range(n):
        ys = rng.choice(years, size=len(years), replace=True)
        P = pd.concat([by_year_pre[y] for y in ys])
        rec = {}
        yv = P["y"].to_numpy()
        bs_ws = brier(yv, 1.0)
        for g in groups:
            rec[f"BSS_vs_wet_spell[{g}]"] = 1 - brier(yv, P[f"p_{g}"]) / bs_ws
        cost = f"cost_lambda{C.FALSE_ONSET_COST_DAYS}"
        sc = {}
        for k in sr:
            S_ = pd.concat([sr_by_year[k][y] for y in ys])
            sc[k] = s = stopping_scores(S_, lams=[C.FALSE_ONSET_COST_DAYS])
            for key in ("false_onset_rate", "MAE_days", "mean_days_late", cost):
                rec[f"{key}[{k}]"] = s[key]
        for g in groups:  # paired differences vs the baseline (same resampled years)
            for key in ("false_onset_rate", "MAE_days", cost):
                rec[f"{key}_minus_baseline[{g}]"] = sc[g][key] - sc[BASELINE][key]
        recs.append(rec)
    B = pd.DataFrame(recs)
    return B.quantile([0.025, 0.5, 0.975]).T.rename(columns={0.025: "lo", 0.5: "median", 0.975: "hi"})


def per_woreda_bss(oof: pd.DataFrame, group: str, pcodes) -> pd.DataFrame:
    pre = oof[oof["pre_onset"]]
    rows = []
    for ip, g in pre.groupby("ip"):
        y = g["y"].to_numpy()
        bs_ws = brier(y, 1.0)
        rows.append({
            "pcode": pcodes[ip], "n": len(y), "base_rate": y.mean(),
            "BSS_vs_wet_spell": 1 - brier(y, g[f"p_{group}"]) / bs_ws if bs_ws > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def rule_names(oof: pd.DataFrame, group: str) -> list[str]:
    """Alternative rules stored as thr_{group}__{rule} columns."""
    pre = f"thr_{group}__"
    return [c[len(pre):] for c in oof.columns if c.startswith(pre)]


def evaluate_all(oof: pd.DataFrame, groups=tuple(F.GROUPS)) -> dict:
    pre = oof[oof["pre_onset"]]
    S = Seasons(oof)
    out = {"probabilistic_pre_onset": {}, "probabilistic_all_wet_days": {}, "stopping_rule": {},
           "stopping_rule_variants": {}}
    for g in groups:
        out["probabilistic_pre_onset"][g] = prob_scores(pre, g)
        out["probabilistic_all_wet_days"][g] = prob_scores(oof, g)
        out["stopping_rule"][g] = stopping_scores(simulate_stopping_rule(oof, g, seasons=S))
        for r in rule_names(oof, g):
            out["stopping_rule_variants"][f"{g} | {r}"] = stopping_scores(
                simulate_stopping_rule(oof, g, r, seasons=S))
    out["stopping_rule"][BASELINE] = stopping_scores(simulate_stopping_rule(oof, None, seasons=S))
    return out
