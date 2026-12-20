"""Static verification figures (PNG) + CSV table twins.

Palette: reference instance of the dataviz skill (light mode). Categorical
slots 1-3 (blue, orange, aqua) validate all-pairs together with the secondary
ink used for observation-only rules. Declaration checkpoints use a one-hue
ordinal blue ramp (steps 650/500/350/250: monotone lightness, gaps >= 0.06,
light end >= 2:1), with red for false onsets and secondary ink for silent
no-onset seasons; both neighbours clear the categorical floors.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import config as C  # noqa: E402
from . import evaluate as E  # noqa: E402
from . import features as F  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = {"climo": "#257de0", "climo+obs": "#f47230", "climo+obs+aifs": "#00b894"}
LABEL = {**E.GROUP_LABEL, E.BASELINE: "Wet-spell baseline"}
FULL = E.FULL
HEAD = C.HEADLINE_THRESHOLD
NEUTRAL = "#efefef"
DIVERGING = LinearSegmentedColormap.from_list("bss", ["#ec4647", NEUTRAL, "#257de0"])
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
CONFIRMED = "Confirmed by observation"  # observational backstop, c = 15..21
OUTCOME_COLORS = {  # stack order is the legend order
    "False onset": "#ec4647",
    "Declared at c = 0": "#0f4a96",
    "c = 1–7": "#2370cd",
    "c = 8–20": "#519ced",
    CONFIRMED: "#84b9f3",
    "No onset, silent": INK2,
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlecolor": INK,
    "legend.frameon": False, "legend.labelcolor": INK2,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})
DOT = {"ms": 8, "mec": SURFACE, "mew": 2}  # >= 8px markers with a 2px surface ring
REF = {"color": INK2, "lw": 1.5, "ls": (0, (6, 4))}  # reference line


def _out(name):
    d = C.OUTPUT_DIR / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _save(fig, name):
    fig.savefig(_out(name), dpi=150)
    plt.close(fig)


def pct_axis(ax, axis="x", decimals=0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


# --------------------------------------------------------------------------
# Probabilistic skill
# --------------------------------------------------------------------------
TAIL_CHECKPOINTS = tuple(range(15, C.MAX_CHECKPOINT + 1))  # where most onsets are already settled


def reliability_figure(oof, groups, checkpoints=C.REPORT_CHECKPOINTS, name="reliability_by_c",
                       bins=10, min_n=30, ncols=2, title=None):
    nrows = -(-len(checkpoints) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.2 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    tables = []
    for ax, k in zip(axes.flat, checkpoints):
        d = oof[oof["c"] == k]
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, zorder=1)
        for g in groups:
            r = E.reliability(d["y"].to_numpy(), d[f"p_{g}"].to_numpy(), bins=bins)
            r.insert(0, "group", g)
            r.insert(0, "c", k)
            tables.append(r)
            big = r["n"] >= min_n  # bins with too few cases are not drawn
            ax.plot(r.mean_p[big], r.obs_freq[big], color=SERIES[g], marker="o", label=LABEL[g],
                    zorder=3, **DOT)
        ax.set_title(f"c = {k}" + (" (first ask)" if k == 0 else f" ({k} clean days banked)")
                     + f" · {len(d):,} rows", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0, 0].legend(loc="upper left", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Forecast probability of onset")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed frequency")
    fig.suptitle(title or f"Reliability by checkpoint (bins with at least {min_n} rows)", x=0.01, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.tight_layout()
    _save(fig, f"{name}.png")
    pd.concat(tables).to_csv(_out(f"{name}.csv"), index=False)


def roc_figure(oof, groups, metrics, k=0):
    d = oof[oof["c"] == k]
    fig, ax = plt.subplots(figsize=(6.0, 5.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    for g in groups:
        fpr, tpr, _ = roc_curve(d["y"], d[f"p_{g}"])
        auc = metrics["probabilistic"][f"c={k}"][g]["AUC"]
        ax.plot(fpr, tpr, color=SERIES[g], label=f"{LABEL[g]} (AUC {auc:.2f})")
    ax.plot([1], [1], marker="o", ls="none", color=INK2, clip_on=False, label="Wet-spell baseline (always yes)",
            **DOT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("False-alarm rate (POFD)")
    ax.set_ylabel("Hit rate (POD)")
    ax.set_title(f"ROC at c = {k} (no watch days banked yet)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, "roc_c0.png")


def p_by_checkpoint_figure(oof, group=FULL):
    """Forecast probability by checkpoint, for the true onset and for false starts."""
    d = oof.assign(kind=np.where(oof["y"] == 1, "True onset", "False start"))
    q = d.groupby(["kind", "c"])[f"p_{group}"].quantile([0.25, 0.5, 0.75]).unstack()
    above = d.groupby(["kind", "c"])[f"p_{group}"].apply(lambda s: (s >= HEAD).mean())
    tab = q.join(above.rename(f"share_ge_{HEAD}")).reset_index()
    tab.to_csv(_out("p_by_checkpoint.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = {"True onset": SERIES[FULL], "False start": "#ec4647"}
    for kind, col in colors.items():
        r = tab[tab["kind"] == kind]
        ax.fill_between(r["c"], r[0.25], r[0.75], color=col, alpha=0.10, lw=0)
        ax.plot(r["c"], r[0.5], color=col)
        ax.annotate(kind, (r["c"].iloc[-1], r[0.5].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK2)
    ax.axhline(HEAD, **REF)
    ax.annotate(f"p = {HEAD} (headline threshold)", (0, HEAD), xytext=(2, 4),
                textcoords="offset points", fontsize=9, color=INK2)
    settle = C.CHECK_DAYS - C.DRY_SPELL_DAYS + 1  # 15: first checkpoint at which observation can settle
    ax.axvline(settle - 0.5, color=AXIS, lw=1)
    ax.annotate("from here most onsets are\nsettled by observation", (settle - 0.5, 0.04), xytext=(4, 0),
                textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlim(0, C.MAX_CHECKPOINT + 2.5)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, C.MAX_CHECKPOINT + 1, 2))
    ax.set_xlabel("Checkpoint c (clean watch days banked before the ask)")
    ax.set_ylabel("Forecast probability (median, IQR band)")
    ax.set_title("Full model: forecasts for the asked wet spell, by checkpoint")
    fig.tight_layout()
    _save(fig, "p_by_checkpoint.png")


# --------------------------------------------------------------------------
# Stopping rule
# --------------------------------------------------------------------------
def outcome_shares(so: pd.DataFrame) -> pd.DataFrame:
    """Share of woreda-years in each outcome class, per policy."""
    c = so["declared_c"]
    call = so["outcome"] == "correct_call"  # declared by the rule (backstops are separate)
    cls = np.select(
        [so["outcome"] == "false", call & (c == 0), call & c.between(1, 7), call & c.between(8, 20),
         so["outcome"] == "backstop", so["outcome"] == "silent"],
        list(OUTCOME_COLORS), "other")
    if (cls == "other").any():
        raise AssertionError("unclassified season outcome")
    return pd.crosstab(so["policy"], cls, normalize="index").reindex(columns=list(OUTCOME_COLORS),
                                                                     fill_value=0.0)


def outcome_rows():
    rows = [E.BASELINE, "wait7", "wait14", E.CONFIRM, f"climo@{HEAD}", f"climo+obs@{HEAD}"]
    rows += [f"{FULL}@{t}" for t in C.FIXED_THRESHOLDS] + [f"{FULL}@{HEAD}|{E.ONCE}"]
    return rows


def stopping_figure(so):
    shares = outcome_shares(so)
    tab = shares.loc[outcome_rows()]
    tab.index = [E.policy_label(p) for p in tab.index]
    tab.index.name = "rule"
    tab.to_csv(_out("stopping_rule_outcomes.csv"))
    fig, ax = plt.subplots(figsize=(10.2, 0.5 * len(tab) + 1.6))
    ypos = np.arange(len(tab))[::-1]
    gap = 0.002  # surface gap between segments
    for yi, (_, r) in zip(ypos, tab.iterrows()):
        left = 0.0
        for k, v in r.items():
            if v <= 0:
                continue
            ax.barh(yi, max(v - gap, 0), left=left, height=0.56, color=OUTCOME_COLORS[k], lw=0)
            if v >= 0.06:
                txt = INK if k == CONFIRMED else "#ffffff"
                ax.text(left + 0.008, yi, f"{v:.0%}", va="center", ha="left", fontsize=8.5, color=txt)
            left += v
    ax.set_yticks(ypos, tab.index, fontsize=9)
    ax.set_xlim(0, 1)
    pct_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of woreda-years (2000–2024)")
    fig.suptitle("Stopping-rule outcomes: false onsets, and when true onsets are declared",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    handles = [matplotlib.patches.Patch(color=c, label=k) for k, c in OUTCOME_COLORS.items()]
    ax.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.10 - 0.6 / len(tab)),
              fontsize=9)
    fig.tight_layout()
    _save(fig, "stopping_rule_outcomes.png")


def tradeoff_figure(curve: pd.DataFrame, metrics):
    """False-onset rate vs mean decision delay, fixed threshold swept."""
    sr = metrics["stopping_rule"]
    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    for g in F.GROUPS:
        r = curve[(curve["kind"] == "model") & (curve["group"] == g)]
        ax.plot(r["false_onset_rate"], r["mean_delay_days"], color=SERIES[g], label=f"{LABEL[g]}")
    w = curve[curve["kind"] == "wait"]
    ax.plot(w["false_onset_rate"], w["mean_delay_days"], color=INK2, lw=1.5,
            label="Observation only (wait k clean days)")
    for k in (0, 7, 10, 14, 21):
        r = w[w["x"] == k].iloc[0]
        ax.plot(r["false_onset_rate"], r["mean_delay_days"], "o", color=INK2, zorder=5, **DOT)
        txt = "Wet-spell baseline" if k == 0 else ("Wait until settled by observation" if k == 21 else f"k = {k}")
        ax.annotate(txt, (r["false_onset_rate"], r["mean_delay_days"]), xytext=(7, 4),
                    textcoords="offset points", fontsize=8.5, color=INK2)
    for t in C.FIXED_THRESHOLDS:
        s = sr[f"{FULL}@{t}"]
        ax.plot(s["false_onset_rate"], s["mean_delay_days"], "o", color=SERIES[FULL], zorder=6,
                **(DOT | {"ms": 10 if t == HEAD else 8}))
        crowded = t < HEAD  # low thresholds sit where the curves converge: label via a leader line
        ax.annotate(f"p ≥ {t}", (s["false_onset_rate"], s["mean_delay_days"]),
                    xytext=(12, 30) if crowded else (5, 7), ha="left", textcoords="offset points",
                    fontsize=8.5, color=INK if t == HEAD else INK2,
                    fontweight="semibold" if t == HEAD else None,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8} if crowded else None)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    pct_axis(ax)
    ax.set_xlabel("False-onset rate (share of woreda-years)")
    ax.set_ylabel("Mean decision delay (days after T*+3)")
    ax.set_title("Trade-off between false onsets and decision delay")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, fontsize=9)
    ax.text(0.01, 0.01, "Curves sweep a fixed threshold over the pooled leave-one-year-out predictions.\n"
            "Delay counts 0 for false onsets and no-onset years; declared dates are never late.",
            transform=fig.transFigure, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "tradeoff.png")


RUN3_CURVE = C.ROOT / "outputs" / "archive" / "run3_romp_cod2021_345" / "tradeoff_curve.csv"


def reask_figure(curve: pd.DataFrame, metrics):
    """Value of re-asking: full model re-asked at every checkpoint vs asked once vs run 3."""
    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    r = curve[(curve["kind"] == "model") & (curve["group"] == FULL)]
    ax.plot(r["false_onset_rate"], r["mean_delay_days"], color=SERIES[FULL],
            label="Re-asked daily, else confirmed by observation (this run)")
    r0 = curve[curve["kind"] == "model_once"]
    ax.plot(r0["false_onset_rate"], r0["mean_delay_days"], color=SERIES[FULL], ls=(0, (6, 3)),
            label="Asked once per wet spell, else confirmed by observation")
    if RUN3_CURVE.exists():
        o = pd.read_csv(RUN3_CURVE)
        o = o[o["group"] == FULL]
        ax.plot(o["false_onset_rate"], o["mean_days_late"], color=INK2, lw=1.5, ls=(0, (1.5, 2.5)),
                label="Run 3: asked once, no confirmation (dates can be late)")
    for name, mk, off, ha in [(f"{FULL}@{HEAD}", "o", (-6, -14), "right"),
                              (f"{FULL}@{HEAD}|{E.ONCE}", "s", (8, 5), "left")]:
        s = metrics["stopping_rule"][name]
        ax.plot(s["false_onset_rate"], s["mean_delay_days"], mk, color=SERIES[FULL], zorder=6, **DOT)
        ax.annotate(f"p ≥ {HEAD}", (s["false_onset_rate"], s["mean_delay_days"]), xytext=off, ha=ha,
                    textcoords="offset points", fontsize=8.5, color=INK2)
    b = metrics["stopping_rule"][E.BASELINE]
    ax.plot(b["false_onset_rate"], b["mean_delay_days"], "o", color=INK2, zorder=6, **DOT)
    ax.annotate("Wet-spell baseline", (b["false_onset_rate"], b["mean_delay_days"]), xytext=(0, 10),
                textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    pct_axis(ax)
    ax.set_xlabel("False-onset rate (share of woreda-years)")
    ax.set_ylabel("Mean decision delay (days after T*+3)")
    ax.set_title("What re-asking buys (full model)")
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.01, 0.01, "Delay counts 0 for false onsets and no-onset years. Run 3's delay is its mean days late, "
            "counted the same way\n(a never-declared season counted as declared on Aug 31).",
            transform=fig.transFigure, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "reask_value.png")


def delay_figure(so, name=f"{FULL}@{HEAD}"):
    """Distribution of the declaration checkpoint for onset seasons."""
    d = so[(so["policy"] == name) & (so["true_onset"] >= 0)]
    n = len(d)
    rng = range(C.CHECK_DAYS + 1)
    call = d.loc[d["outcome"] == "correct_call", "declared_c"].value_counts().reindex(rng, fill_value=0) / n
    back = d.loc[d["outcome"] == "backstop", "declared_c"].value_counts().reindex(rng, fill_value=0) / n
    false = (d["outcome"] == "false").mean()
    pd.DataFrame({"declared_by_rule": call, "confirmed_by_observation": back}).rename_axis(
        "declared_c").to_csv(_out("delay_hist.csv"))
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    x = np.arange(C.CHECK_DAYS + 1)
    cols = [OUTCOME_COLORS["Declared at c = 0"] if k == 0 else OUTCOME_COLORS["c = 1–7"] if k <= 7
            else OUTCOME_COLORS["c = 8–20"] for k in x]
    ax.bar(x, call.to_numpy(), width=0.7, color=cols, lw=0)
    # Confirmations sit on top of any calls at the same checkpoint, with a 2px surface edge
    # rather than a subtracted gap: they are tiny (about 1% of onset years in all) and a
    # gap would erase them.
    b = back.to_numpy()
    ax.bar(x[b > 0], b[b > 0], bottom=call.to_numpy()[b > 0], width=0.7, color=OUTCOME_COLORS[CONFIRMED],
           edgecolor=SURFACE, lw=1)
    if b.sum() > 0:
        k_lo, k_hi = int(x[b > 0].min()), int(x[b > 0].max())
        top = float((call + back).iloc[k_lo:].max())
        ax.annotate(f"{CONFIRMED}: {b.sum():.1%} of onset years (c = {k_lo}–{k_hi})",
                    xy=((k_lo + k_hi) / 2, top), xytext=(k_hi + 0.4, 0.09), textcoords=("data", "axes fraction"),
                    ha="right", fontsize=9, color=INK2, arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 1})
    ax.set_xticks([0, 3, 7, 10, 14, 15, 20, 21])
    keys = ["Declared at c = 0", "c = 1–7", "c = 8–20", CONFIRMED]
    handles = [matplotlib.patches.Patch(color=OUTCOME_COLORS[k], label=k) for k in keys]
    ax.legend(handles=handles, loc="center right", fontsize=9)
    pct_axis(ax, "y")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Checkpoint of the declaration (days after the earliest possible call, T*+3)")
    ax.set_ylabel("Share of onset woreda-years")
    ax.set_title(f"When the true onset is declared ({E.policy_label(name)})", fontsize=11)
    ax.text(0.99, 0.95, f"Not shown: false onset in {false:.1%} of onset years", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=INK2)
    fig.tight_layout()
    _save(fig, "delay_hist.png")


def by_year_figure(so, name=f"{FULL}@{HEAD}"):
    """False-onset rate and mean decision delay by year (headline rule vs baseline)."""
    def stats(pol):
        d = so[so["policy"] == pol]
        ok = d["outcome"].isin(["correct_call", "backstop"]) & (d["true_onset"] >= 0)
        return pd.DataFrame({
            "false_onset_rate": d.groupby("year")["outcome"].apply(lambda s: (s == "false").mean()),
            "mean_delay_correct": d[ok].groupby("year")["declared_c"].mean(),
            "backstop_rate": d[d["true_onset"] >= 0].groupby("year")["outcome"].apply(
                lambda s: (s == "backstop").mean()),
            "median_true_onset": d[d["true_onset"] >= 0].groupby("year")["true_onset"].median(),
        })
    full, base = stats(name), stats(E.BASELINE)
    tab = full.join(base[["false_onset_rate"]].rename(columns=lambda c: c + "_baseline"))
    tab.to_csv(_out("by_year.csv"))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.4, 6.4), sharex=True)
    yrs = tab.index.to_numpy()
    a1.plot(yrs, tab["false_onset_rate_baseline"], color=INK2, lw=1.5, marker="o", **(DOT | {"ms": 6}),
            label="Wet-spell baseline")
    a1.plot(yrs, tab["false_onset_rate"], color=SERIES[FULL], marker="o", **DOT,
            label=E.policy_label(name))
    pct_axis(a1, "y")
    a1.set_ylim(bottom=0)
    a1.set_ylabel("False-onset rate")
    a1.set_title("By year: false onsets (top) and decision delay of correct declarations (bottom)",
                 fontsize=11)
    a1.legend(loc="upper left", fontsize=9)
    a2.bar(yrs, tab["mean_delay_correct"], width=0.6, color=SERIES[FULL], lw=0)
    mean_delay = float(tab["mean_delay_correct"].mean())
    a2.axhline(mean_delay, **REF)
    a2.annotate(f"mean of years {mean_delay:.1f} d", (yrs.min() - 0.5, mean_delay), xytext=(0, 4),
                textcoords="offset points", ha="left", fontsize=8.5, color=INK2)
    a2.set_ylabel("Mean delay (days)")
    a2.set_ylim(bottom=0)
    a2.grid(axis="x", visible=False)
    a2.set_xticks(yrs[::2])
    fig.tight_layout()
    _save(fig, "by_year.png")


def maps_figure(oof, so, pcodes, name=f"{FULL}@{HEAD}"):
    from . import chirps as Ch

    full = E.per_woreda_bss(oof, FULL, pcodes)
    noaifs = E.per_woreda_bss(oof, "climo+obs", pcodes)
    tab = full.merge(noaifs[["pcode", "BSS_vs_EE"]], on="pcode", suffixes=("", "_no_aifs"))
    tab["AIFS_gain"] = tab["BSS_vs_EE"] - tab["BSS_vs_EE_no_aifs"]
    a = so[so["policy"] == name]
    d = a[a["true_onset"] >= 0]
    ok = d["outcome"].isin(["correct_call", "backstop"])
    # false-onset rate over all woreda-years, as in metrics.json and by_year.csv
    per = pd.DataFrame({"mean_delay_correct": d[ok].groupby("pcode")["declared_c"].mean(),
                        "false_onset_rate": a.groupby("pcode")["outcome"].apply(lambda s: (s == "false").mean())})
    tab = tab.merge(per, left_on="pcode", right_index=True, how="outer")
    tab.to_csv(_out("by_woreda.csv"), index=False)
    w = Ch.load_woredas().merge(tab, on="pcode", how="left")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
    panels = [
        ("BSS_vs_EE", "BSS at c = 0 vs EE climatology (full model)", DIVERGING, TwoSlopeNorm(0, -0.5, 0.5)),
        ("AIFS_gain", "BSS gain vs EE at c = 0 from adding AIFS", DIVERGING, TwoSlopeNorm(0, -0.3, 0.3)),
        ("mean_delay_correct", f"Mean decision delay, p ≥ {HEAD} (days)", BLUES,
         matplotlib.colors.Normalize(0, max(5.0, float(np.nanpercentile(tab["mean_delay_correct"], 98))))),
    ]
    for ax, (col, title, cmap, norm) in zip(axes, panels):
        v = w[col]
        if v.isna().any():  # undefined values: hatched, so they cannot be read as a colour-scale value
            w[v.isna()].plot(ax=ax, color=SURFACE, edgecolor=INK2, hatch="////", linewidth=0.3)
        w[v.notna()].plot(ax=ax, column=col, cmap=cmap, norm=norm, edgecolor=SURFACE, linewidth=0.3)
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02, extend="both" if cmap is DIVERGING else "max")
        cb.outline.set_visible(False)
        cb.ax.tick_params(color=AXIS, labelcolor=INK2)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    n_undef = int(tab["BSS_vs_EE"].isna().sum())
    fig.text(0.01, 0.02, f"Hatched: {n_undef} woredas where every c = 0 row was the onset, so there is nothing to forecast "
             "and BSS is not shown.\nLeave-one-year-out predictions; BSS against the evolving-expectations climatology "
             "on the c = 0 rows (about 30 per woreda, so values near 0 are noisy); delay over correctly declared onset years.",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, "maps.png")


def coefficient_figure(group=FULL, checkpoints=(0, 10)):
    path = C.OUTPUT_DIR / f"coefficients_{group.replace('+', '_')}.csv"
    if not path.exists():
        return
    cf = pd.read_csv(path, index_col=[0, 1])
    cf = cf[[k for k in cf.columns if k in F.GROUPS[group]]]  # drop the pooled tail's checkpoint indicators
    fig, axes = plt.subplots(1, len(checkpoints), figsize=(11.5, 0.32 * cf.shape[1] + 1.6), sharey=True)
    order = cf.xs(checkpoints[0], level="c").mean().sort_values().index
    for ax, k in zip(axes, checkpoints):
        s = cf.xs(k, level="c")[order].agg(["mean", "min", "max"]).T
        y = np.arange(len(s))
        ax.hlines(y, s["min"], s["max"], color="#84b9f3", lw=2)
        ax.plot(s["mean"], y, "o", color=SERIES["climo"], **DOT)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(y, s.index)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"c = {k}", fontsize=11)
        ax.set_xlabel("Standardized log-odds coefficient")
    fig.suptitle("Standardized coefficients of the full model (dot: mean; bar: range over CV folds)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.01, 0.005, "Each coefficient holds all other features fixed. The AIFS features are strongly "
             "collinear (|r| up to 0.97 at c = 0), so their individual signs are not separate effects.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "coefficients.png")


BASE_COLORS = {"static": "#8a8a8a", "EE_c": "#f2a600"}  # categorical slot 4 (yellow) for EE
BASE_LABEL = {"static": "Static climatology", "EE_c": "Evolving-expectations climatology (EE)"}


def _grouped_bars(ax, tab, value, order, subsets, labels=None, ci=None, fmt="{:.2f}"):
    w = 0.8 / len(order)
    x = np.arange(len(subsets))
    for i, k in enumerate(order):
        r = tab[tab["forecast"] == k].set_index("subset").loc[subsets]
        v = r[value].to_numpy()
        xs = x + (i - (len(order) - 1) / 2) * w
        ax.bar(xs, v, w * 0.9, color=BASE_COLORS.get(k, SERIES.get(k)), edgecolor=SURFACE, lw=1,
               label=BASE_LABEL.get(k, LABEL.get(k, k)))
        if ci and np.isfinite(r[f"{ci}_lo"].to_numpy(dtype=float)).all():
            ax.errorbar(xs, v, yerr=[v - r[f"{ci}_lo"].to_numpy(), r[f"{ci}_hi"].to_numpy() - v], fmt="none",
                        ecolor=INK2, elinewidth=1, capsize=2)
        if labels is None or k in labels:
            for xx, vv in zip(xs, v):
                ax.annotate(fmt.format(vv), (xx, max(vv, 0)), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [s.replace("c=", "c = ").replace("all", "all rows") for s in subsets])
    ax.axhline(0, color=AXIS, lw=1)
    ax.grid(axis="x", visible=False)


def baseline_figure(metrics, groups):
    """BS, BSS vs static climatology and BSS vs the EE climatology (Aitken et al. 2026)."""
    tab = pd.DataFrame(metrics["baseline_skill"])
    tab.to_csv(_out("baseline_skill.csv"), index=False)
    subsets = [f"c={k}" for k in C.REPORT_CHECKPOINTS] + ["all"]
    groups = list(groups)
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 11))
    _grouped_bars(axes[0], tab, "BS", ["static", "EE_c"] + groups, subsets, labels={"static", "EE_c", FULL},
                  fmt="{:.3f}")
    axes[0].set_ylim(0, tab["BS"].max() * 1.3)
    axes[0].set_ylabel("Brier score")
    axes[0].set_title("A  Brier score (lower is better)", loc="left")
    axes[0].legend(ncol=2, fontsize=8.5, loc="upper left")
    _grouped_bars(axes[1], tab, "BSS_vs_static", ["EE_c"] + groups, subsets)
    axes[1].set_ylabel("BSS vs static climatology")
    axes[1].set_title("B  Skill against static climatology", loc="left")
    has_ci = tab[tab["forecast"].isin(groups)]["BSS_vs_EE_c_lo"].notna().all()
    _grouped_bars(axes[2], tab, "BSS_vs_EE_c", groups, subsets, ci="BSS_vs_EE_c")
    axes[2].set_ylabel("BSS vs EE")
    axes[2].set_title("C  Skill against the EE climatology" + (" (year-block bootstrap 95% CI)" if has_ci else ""),
                      loc="left")
    axes[2].set_xlabel("Rows scored (checkpoint c = clean watch days banked before the ask)")
    fig.tight_layout()
    _save(fig, "baseline_skill.png")


def baseline_by_year_figure(oof, groups):
    tab = E.baseline_skill_by_year(oof, groups)
    tab.to_csv(_out("baseline_by_year.csv"), index=False)
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True)
    for k in ["EE_c"] + list(groups):
        d = tab[tab["forecast"] == k]
        col = BASE_COLORS.get(k, SERIES.get(k))
        axes[0].plot(d["year"], d["BSS_vs_static"], "-o", color=col, ms=4, label=BASE_LABEL.get(k, LABEL.get(k)))
        if k != "EE_c":
            axes[1].plot(d["year"], d["BSS_vs_EE_c"], "-o", color=col, ms=4, label=LABEL.get(k))
    axes[0].axhline(0, color=BASE_COLORS["static"], lw=1.5)
    axes[1].axhline(0, color=BASE_COLORS["EE_c"], lw=1.5)
    axes[0].set_ylabel("BSS vs static")
    axes[1].set_ylabel("BSS vs EE")
    axes[0].set_title("A  Skill against static climatology by year, c = 0", loc="left")
    axes[1].set_title("B  Skill against the EE climatology by year, c = 0", loc="left")
    axes[0].legend(ncol=2, fontsize=8.5)
    fig.tight_layout()
    _save(fig, "baseline_by_year.png")


def make_all(oof: pd.DataFrame, groups=tuple(F.GROUPS)):
    import json

    with open(C.OUTPUT_DIR / "metrics.json") as f:
        metrics = json.load(f)
    curve = pd.read_csv(C.OUTPUT_DIR / "tradeoff_curve.csv")
    so = pd.read_parquet(C.OUTPUT_DIR / "season_outcomes.parquet")
    pcodes = F.load_base()["pcodes"]
    reliability_figure(oof, groups)
    reliability_figure(oof, groups, TAIL_CHECKPOINTS, name="reliability_tail", bins=5, min_n=20, ncols=3,
                       title=f"Reliability at the last checkpoints, c = {TAIL_CHECKPOINTS[0]}–{TAIL_CHECKPOINTS[-1]} "
                             "(5 bins, those with at least 20 rows)")
    roc_figure(oof, groups, metrics)
    baseline_figure(metrics, groups)
    baseline_by_year_figure(oof, groups)
    p_by_checkpoint_figure(oof)
    stopping_figure(so)
    tradeoff_figure(curve, metrics)
    reask_figure(curve, metrics)
    delay_figure(so)
    by_year_figure(so)
    maps_figure(oof, so, pcodes)
    coefficient_figure()
    print(f"figures -> {C.OUTPUT_DIR / 'figures'}")
