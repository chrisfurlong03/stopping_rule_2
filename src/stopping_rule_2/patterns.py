"""Where the stopping rule still goes wrong: false onsets and decision delay by
year, onset type, onset timing and zone (one row per woreda-year)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E

HEAD = f"{E.FULL}@{C.HEADLINE_THRESHOLD}"
TAGS = {"head": HEAD, "once": f"{HEAD}|{E.ONCE}", "base": E.BASELINE}
OK = ("correct_call", "backstop")
RUN3_SEASONS = C.ROOT / "outputs" / "analysis" / "lateness_old" / "prep" / "seasons.parquet"
MONTHS = ["May 1", "May 2–31", "June", "July", "August"]


def season_table(oof: pd.DataFrame, so: pd.DataFrame, woredas: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per woreda-year attributes and outcomes of the headline rule and comparators.

    One row per scored woreda-year (from the season outcomes), including those
    without any wet spell (n_rows = 0).
    """
    tab = so.loc[so["policy"] == HEAD, ["year", "ip", "true_onset", "confirm_c"]].set_index(["year", "ip"])
    g = oof.groupby(["year", "ip"])
    tab["first_t"] = g["t"].min().reindex(tab.index)
    tab["n_rows"] = g["D"].size().reindex(tab.index, fill_value=0)
    pre = oof[(oof["true_onset"] < 0) | (oof["t"] < oof["true_onset"])]
    tab["n_false_starts"] = pre.groupby(["year", "ip"])["t"].nunique().reindex(tab.index, fill_value=0)
    T = tab["true_onset"].to_numpy()  # offsets from May 1: May 0-30, June 31-60, July 61-91, Aug 92-122
    tab["onset_month"] = np.select([T < 0, T == 0, T <= 30, T <= 60, T <= 91],
                                   ["no onset", MONTHS[0], MONTHS[1], MONTHS[2], MONTHS[3]], MONTHS[4])
    for tag, pol in TAGS.items():
        d = so[so["policy"] == pol].set_index(["year", "ip"]).reindex(tab.index)
        tab[f"outcome_{tag}"] = d["outcome"]
        tab[f"c_{tag}"] = d["declared_c"]
    tab = tab.reset_index()
    if woredas is not None:
        tab = tab.merge(woredas, on="ip", how="left")
    return tab


def summarize(tab: pd.DataFrame, by, tag: str = "head") -> pd.DataFrame:
    """False-onset rate and delay of correct declarations per group."""
    out_col, c_col = f"outcome_{tag}", f"c_{tag}"
    on = tab["true_onset"] >= 0
    ok = on & tab[out_col].isin(OK)
    d = tab.assign(false=tab[out_col].eq("false"), ok=ok,
                   delay=np.where(ok, tab[c_col], np.nan),
                   slow=ok & (tab[c_col] > 7), backstop=tab[out_col].eq("backstop"))
    grp = d.groupby(by)
    res = pd.DataFrame({
        "woreda_years": grp.size(),
        "false_onset_rate": grp["false"].mean(),
        "mean_delay_correct": grp["delay"].mean(),
        "share_onsets_declared_after_c7": d[on].groupby(by)["slow"].mean(),
        "backstop_rate": d[on].groupby(by)["backstop"].mean(),
    })
    return res


def run3_by_year() -> pd.DataFrame | None:
    """Run 3 (asked once, threshold tuned on the season cost, lambda = 30) lateness by year."""
    if not RUN3_SEASONS.exists():
        return None
    s = pd.read_parquet(RUN3_SEASONS)
    if "days_late_cost30" not in s:
        return None
    return s.groupby("year").agg(run3_false_onset_rate=("false_cost30", "mean"),
                                 run3_late_rate=("late_cost30", "mean"),
                                 run3_mean_days_late=("days_late_cost30", "mean"))
