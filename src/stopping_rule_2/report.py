"""Self-contained HTML report on the model and its verification.

Every number is read from the pipeline outputs (metrics.json, CV fold info,
out-of-fold predictions, figure CSVs), so the report regenerates with the run.
"""

from __future__ import annotations

import base64
import html
import json
import pickle
from datetime import date

import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from . import plots

OUT = C.OUTPUT_DIR
FIG = OUT / "figures"
G_FULL, G_OBS, G_CLIMO = "climo+obs+aifs", "climo+obs", "climo"
GROUP_LABEL = {G_CLIMO: "Climatology", G_OBS: "+ realtime obs", G_FULL: "+ AIFS (full model)",
               "wet_spell": "Wet-spell baseline"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def img(name: str, alt: str) -> str:
    b64 = base64.b64encode((FIG / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'


def figure(name, alt, caption):
    return f"<figure>{img(name, alt)}<figcaption>{caption}</figcaption></figure>"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def num(x, d=3):
    return f"{x:,.{d}f}"


def table(df: pd.DataFrame, fmt: dict | None = None, best: dict | None = None,
          index=True, caption=None) -> str:
    """HTML table; fmt maps column/row label -> formatter; best marks cells bold."""
    fmt = fmt or {}
    best = best or {}
    h = ['<table>']
    if caption:
        h.append(f"<caption>{caption}</caption>")
    h.append("<thead><tr>")
    if index:
        h.append(f'<th class="l">{html.escape(str(df.index.name or ""))}</th>')
    for c in df.columns:
        h.append(f"<th>{html.escape(str(c))}</th>")
    h.append("</tr></thead><tbody>")
    for i, row in df.iterrows():
        h.append("<tr>")
        if index:
            h.append(f'<th class="l">{html.escape(str(i))}</th>')
        for c, v in row.items():
            f = fmt.get(i, fmt.get(c, lambda x: html.escape(x) if isinstance(x, str) else num(x)))
            s = f(v) if not (isinstance(v, float) and np.isnan(v)) else "–"
            cls = ' class="best"' if best.get(i) == c or best.get(c) == i else ""
            h.append(f"<td{cls}>{s}</td>")
        h.append("</tr>")
    h.append("</tbody></table>")
    return "".join(h)


def lead_check() -> pd.DataFrame:
    path = OUT / "lead_check.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0)
    from . import aifs, chirps

    corr = aifs.check_lead_alignment(chirps.load_woreda_series())
    corr.to_csv(path)
    return pd.read_csv(path, index_col=0)


# --------------------------------------------------------------------------
# content
# --------------------------------------------------------------------------
def gather():
    m = json.loads((OUT / "metrics.json").read_text())
    info = pd.read_csv(OUT / "cv_fold_info.csv")
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    with open(OUT / "final_model.pkl", "rb") as f:
        final = pickle.load(f)
    base = F.load_base()
    ac, rows = base["ac"], base["rows"]
    n_p = len(base["pcodes"])
    drizzle = {"aifs": ac["dry_count"].sum() / (ac["dry_total"].sum() * n_p),
               "chirps": base["obs_cnt"].sum() / (base["obs_tot"].sum() * n_p)}
    bss_w = pd.read_csv(FIG / "bss_by_woreda.csv")
    after = pd.read_csv(FIG / "forecast_vs_days_from_onset.csv", index_col=0)
    outcomes = pd.read_csv(FIG / "stopping_rule_outcomes.csv", index_col=0)
    coefs = pd.read_csv(OUT / "coefficients_climo_obs_aifs.csv", index_col=0)
    cfg_path = OUT / "run_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    # Run 2 reference (pre-onset training, PSS threshold), re-scored with the
    # current season-level definitions.
    ref = None
    if plots.REFERENCE_OOF.exists():
        r_oof = pd.read_parquet(plots.REFERENCE_OOF)
        ref = {"sr": plots.E.stopping_scores(plots.E.simulate_stopping_rule(r_oof, G_FULL)),
               "after": plots.after_onset_table(r_oof, G_FULL),
               "thr": float(r_oof[f"thr_{G_FULL}"].median())}
    tradeoff = pd.read_csv(FIG / "tradeoff_curve.csv")
    exp_path = C.ROOT / "outputs" / "experiments" / "compare_full.csv"
    experiments = pd.read_csv(exp_path) if exp_path.exists() else None
    return dict(m=m, info=info, oof=oof, final=final, base=base, rows=rows,
                bss_w=bss_w, after=after, outcomes=outcomes, cfg=cfg, ref=ref,
                tradeoff=tradeoff, experiments=experiments,
                coefs=coefs, lead=lead_check(), drizzle=drizzle)


def build(d) -> str:
    m, info, rows, oof = d["m"], d["info"], d["rows"], d["oof"]
    pre = m["probabilistic_pre_onset"]
    allw = m["probabilistic_all_wet_days"]
    sr = m["stopping_rule"]
    ci = m.get("bootstrap_95ci", {})
    n_pc = len(d["base"]["pcodes"])
    n_wy = sr[G_FULL]["n_woreda_years"]
    after = d["after"]
    near = after.loc[(after.index >= 0) & (after.index < 15)]
    near_obs = (near["observed"] * near["n"]).sum() / near["n"].sum()
    near_below = (near["share_below_threshold"] * near["n"]).sum() / near["n"].sum()
    near_fc = (near["forecast"] * near["n"]).sum() / near["n"].sum()
    at0 = after.loc[0]
    sr_full = plots.E.simulate_stopping_rule(oof, G_FULL)
    late = sr_full.loc[sr_full["error"] > 0, "error"]
    late_q = late.quantile([0.25, 0.5, 0.75])
    sr_base = plots.E.simulate_stopping_rule(oof, None)
    early_b = sr_base.loc[sr_base["error"] < 0, "error"]
    var = m.get("stopping_rule_variants", {})
    cfg, ref = d["cfg"], d["ref"]
    primary = cfg.get("primary_rule", C.PRIMARY_RULE)
    lam = cfg.get("false_onset_cost_days", C.FALSE_ONSET_COST_DAYS)
    cost_key = f"cost_lambda{lam}"
    post = cfg.get("post_onset_train_days", C.POST_ONSET_TRAIN_DAYS)
    all_days = post >= C.SEASON_LEN
    prim = info[info["primary"]] if "primary" in info else info
    thr_by = prim.groupby("group")["threshold"].agg(["median", "min", "max"])
    meth = prim.groupby(["group", "method"]).size().unstack(fill_value=0)
    # Implied cost of a false onset at the run 2 PSS threshold: local slope of
    # run 2's trade-off curve (days late per false onset avoided).
    implied_lam = None
    tc = d["tradeoff"]
    r2 = tc[tc["group"] == "run2_full"].set_index("threshold")
    if ref is not None and len(r2):
        t0 = ref["thr"]
        lo, hi = r2.loc[round(t0 - 0.05, 2)], r2.loc[round(t0 + 0.05, 2)]
        implied_lam = (hi["mean_days_late"] - lo["mean_days_late"]) / (lo["false_onset_rate"] - hi["false_onset_rate"])
    full_rule = f"{G_FULL} | {primary}"
    pre_mean = float(oof.loc[oof["pre_onset"], f"p_{G_FULL}"].mean())
    dec_key = f"{G_FULL} | {primary}_decay" if not primary.endswith("_decay") else None
    bw = d["bss_w"]
    lead = d["lead"]
    lead_best = (lead.idxmax(axis=1) == "0").all()
    final = d["final"]

    def ci_txt(key):
        c = ci.get(key)
        return f"{num(c['lo'], 2)}–{num(c['hi'], 2)}" if c else "–"

    def ci_pct(key):
        c = ci.get(key)
        return f"{pct(c['lo'], 1)}–{pct(c['hi'], 1)}" if c else "–"

    def ci_diff(key, d=1, scale=1.0, unit=""):
        c = ci.get(key)
        if not c:
            return "–"
        return f"{scale * c['lo']:+.{d}f}{unit} to {scale * c['hi']:+.{d}f}{unit}"

    # ---------------- headline tiles
    s_full, s_base = sr[G_FULL], sr["wet_spell"]
    ref_late = f"; run 2 rule: {num(ref['sr']['mean_days_late'], 1)} d" if ref else ""
    tiles = f"""
<div class="tiles">
  <div class="tile"><div class="label">False-onset rate</div>
    <div class="value">{pct(s_full['false_onset_rate'], 1)}</div>
    <div class="sub">vs {pct(s_base['false_onset_rate'], 1)} for the wet-spell baseline</div></div>
  <div class="tile"><div class="label">Onset-date error (mean absolute)</div>
    <div class="value">{num(s_full['MAE_days'], 1)} d</div>
    <div class="sub">vs {num(s_base['MAE_days'], 1)} d for the baseline (difference 95% CI {ci_diff(f'MAE_days_minus_baseline[{G_FULL}]', unit=' d')})</div></div>
  <div class="tile"><div class="label">Mean days late</div>
    <div class="value">{num(s_full['mean_days_late'], 1)} d</div>
    <div class="sub">over all woreda-years{ref_late}</div></div>
  <div class="tile"><div class="label">AUC on the hard cases</div>
    <div class="value">{num(pre[G_FULL]['AUC'], 2)}</div>
    <div class="sub">{num(pre[G_OBS]['AUC'], 2)} without AIFS; wet-spell days up to the true onset</div></div>
</div>"""

    # ---------------- tables
    def prob_table(src, caption):
        rows_ = {
            "Cases": ("n", lambda x: f"{int(x):,}"),
            "Share meeting criteria": ("base_rate", lambda x: pct(x, 1)),
            "Brier score": ("BS", lambda x: num(x, 3)),
            "BSS vs wet-spell baseline": ("BSS_vs_wet_spell", lambda x: num(x, 3)),
            "BSS vs climatology": ("BSS_vs_climatology", lambda x: num(x, 3)),
            "AUC": ("AUC", lambda x: num(x, 3)),
            "POD (hit rate)": ("POD", lambda x: num(x, 3)),
            "POFD (false-alarm rate)": ("POFD", lambda x: num(x, 3)),
            "FAR (false-alarm ratio)": ("FAR", lambda x: num(x, 3)),
            "PSS": ("PSS", lambda x: num(x, 3)),
        }
        df = pd.DataFrame({GROUP_LABEL[g]: {k: src[g][v[0]] for k, v in rows_.items()}
                           for g in (G_CLIMO, G_OBS, G_FULL)})
        df.index.name = "Score"
        fmt = {k: v[1] for k, v in rows_.items()}
        hi = ["BSS vs wet-spell baseline", "BSS vs climatology", "AUC", "POD (hit rate)", "PSS"]
        lo = ["Brier score", "POFD (false-alarm rate)", "FAR (false-alarm ratio)"]
        best = {r: df.loc[r].idxmax() for r in hi} | {r: df.loc[r].idxmin() for r in lo}
        return table(df, fmt, best, caption=caption)

    t_pre = prob_table(pre, "Wet-spell days on or before the true onset: the false starts and the true onset (the hard cases).")
    t_all = prob_table(allw, "All wet-spell days, May 1–Aug 31" + (" (the training sample)." if all_days else "."))

    sr_rows = {
        "False-onset rate": ("false_onset_rate", lambda x: pct(x, 1)),
        "Exact day": ("exact_rate", lambda x: pct(x, 1)),
        "Within ±7 days": ("within_7d", lambda x: pct(x, 1)),
        "Late": ("late_rate", lambda x: pct(x, 1)),
        "Never declared": ("declared_rate", lambda x: pct(1 - x, 1)),
        "Mean days late": ("mean_days_late", lambda x: num(x, 1)),
        "Mean absolute error (days)": ("MAE_days", lambda x: num(x, 1)),
        "Mean error / bias (days)": ("bias_days", lambda x: f"{x:+.1f}"),
        f"Season cost, λ = {lam} d": (cost_key, lambda x: num(x, 2)),
    }
    order = ["wet_spell", G_CLIMO, G_OBS, G_FULL]
    cols_sr = {GROUP_LABEL[g]: sr[g] for g in order}
    for r in ("pss", "cost60"):
        if r != primary and f"{G_FULL} | {r}" in var:
            cols_sr[f"Full model, {plots.rule_label(r)}"] = var[f"{G_FULL} | {r}"]
    df_sr = pd.DataFrame({c: {k: v[key] for k, (key, _) in sr_rows.items()} for c, v in cols_sr.items()})
    df_sr.index.name = "Outcome"
    best_sr = {"False-onset rate": df_sr.loc["False-onset rate"].idxmin(),
               "Exact day": df_sr.loc["Exact day"].idxmax(),
               "Within ±7 days": df_sr.loc["Within ±7 days"].idxmax(),
               "Mean absolute error (days)": df_sr.loc["Mean absolute error (days)"].idxmin(),
               f"Season cost, λ = {lam} d": df_sr.loc[f"Season cost, λ = {lam} d"].idxmin()}
    t_sr = table(df_sr, {k: v[1] for k, v in sr_rows.items()}, best_sr,
                 caption=f"{n_wy:,} woreda-years, 2000–2024 (leave-one-year-out predictions). The four main columns use the primary rule "
                         f"({plots.rule_label(primary)}); the last columns show the full model under other rules. "
                         "Rates are shares of all woreda-years. A woreda-year with no declaration counts as declared on Aug 31 "
                         "(in the late share, days late, errors and cost). Season cost = λ × false onset + days late, averaged over woreda-years.")

    ci_rows = []
    for g in order:
        base_row = g == "wet_spell"
        ci_rows.append({"Rule": GROUP_LABEL[g],
                        "False-onset rate (95% CI)": ci_pct(f"false_onset_rate[{g}]"),
                        "MAE days (95% CI)": ci_txt(f"MAE_days[{g}]"),
                        "MAE minus baseline": "reference" if base_row else ci_diff(f"MAE_days_minus_baseline[{g}]", unit=" d"),
                        f"Cost minus baseline (λ = {lam})": "reference" if base_row else ci_diff(f"{cost_key}_minus_baseline[{g}]", 2),
                        "BSS vs wet-spell, hard cases": ci_txt(f"BSS_vs_wet_spell[{g}]") if not base_row else "0 (reference)"})
    t_ci = table(pd.DataFrame(ci_rows).set_index("Rule"),
                 caption=f"Year-block bootstrap ({C.N_BOOTSTRAP} resamples of the 25 years). Differences are paired: model and baseline "
                         "are scored on the same resampled years. A negative difference means the model is better.")

    feats = pd.DataFrame([
        ("Climatology", "clim_logit_success", "P(criteria met | wet spell) for this woreda and date (±15 d), logit"),
        ("Climatology", "clim_logit_dry7", "P(7-day dry spell in the 21-day window), logit"),
        ("Climatology", "clim_log_rain21", "Mean 21-day rainfall after the wet spell, log"),
        ("Climatology", "d_idx", "Candidate day as days since May 1 (a calendar term, kept in this group)"),
        ("Realtime obs", "rain14_z, rain30_z", "Rainfall anomaly over t−14..t−1 and t−30..t−1 (before the wet spell)"),
        ("Realtime obs", "std_z", "Season-to-date rainfall anomaly (Apr 1 to t−1)"),
        ("Realtime obs", "dry14", "Dry days (< 1 mm) in t−14..t−1"),
        ("AIFS", "ens_logit_dry7", "Share of the 25 members with a 7-day dry spell in D..D+20, logit"),
        ("AIFS", "ens_mean_maxdry, ens_mean_drydays", "Ensemble-mean longest dry run and number of dry days"),
        ("AIFS", "ens_log_rain21, ens_log_wk1..3", "Ensemble-mean 21-day and week-1/2/3 rainfall, log"),
        ("AIFS", "fcst_age", "Days between the AIFS init and decision day D (0–9)"),
    ], columns=["Group", "Feature", "Definition"]).set_index("Group")

    t_feats = table(feats, caption="All three groups enter one pooled model; ablations add them in turn.")

    lead_tab = lead.copy()
    lead_tab.columns = [f"day init+L{int(c):+d}" for c in lead_tab.columns]
    lead_tab.index.name = "Lead L"
    t_lead = table(lead_tab, {c: (lambda x: num(x, 3)) for c in lead_tab.columns},
                   {i: lead_tab.loc[i].idxmax() for i in lead_tab.index},
                   caption="Correlation of AIFS ensemble-mean rainfall at lead L with CHIRPS on "
                           "different calendar days (all woredas, inits, years).")

    after_show = after.loc[[0, 1, 3, 6, 9, 12, 15, 21, 30, 45]].copy()
    after_show.index = ["0 (true onset)", "1–2", "3–5", "6–8", "9–11", "12–14", "15–17",
                        "21–23", "30–32", "45–47"]
    after_show.index.name = "Days after true onset"
    after_show = after_show.rename(columns={"n": "Cases", "observed": "Observed share meeting criteria",
                                            "forecast": "Mean forecast", "share_below_threshold": "Share rejected"})
    t_after = table(after_show, {"Cases": lambda x: f"{int(x):,}",
                                 "Observed share meeting criteria": lambda x: pct(x, 1),
                                 "Mean forecast": lambda x: num(x, 2),
                                 "Share rejected": lambda x: pct(x, 1)})

    # training-window experiments (outputs/experiments, scripts/run_experiments.sbatch)
    t_exp = ""
    ex = d["experiments"]
    if ex is not None:
        e = ex[ex["rule"].str.startswith(f"{G_FULL} | ")].copy()
        e["r"] = e["rule"].str.split(" | ", regex=False).str[1]
        recs = []
        for n_post, g in e.groupby("post_days"):
            name = ("Up to onset only (runs 1–2)" if n_post == 0 else
                    "All wet-spell days" if n_post >= C.SEASON_LEN else f"Up to onset + {n_post} days after")
            for r in ("pss", f"cost{lam}", "cost60"):
                x = g[g["r"] == r]
                if len(x):
                    x = x.iloc[0]
                    recs.append({"Training sample": name, "Rule": plots.rule_label(r),
                                 "False-onset rate": x["false_onset_rate"], "Mean days late": x["mean_days_late"],
                                 "MAE (days)": x["MAE_days"], f"Cost, λ = {lam}": x[f"cost_lambda{lam}"]})
        ex_df = pd.DataFrame(recs).set_index("Training sample")
        t_exp = table(ex_df, {"Rule": html.escape, "False-onset rate": lambda x: pct(x, 1),
                              "Mean days late": lambda x: num(x, 1), "MAE (days)": lambda x: num(x, 1),
                              f"Cost, λ = {lam}": lambda x: num(x, 2)},
                      caption="Full model under each training sample and rule (leave-one-year-out; separate runs in "
                              "<code>outputs/experiments/</code>). Baseline: false-onset rate "
                              f"{pct(sr['wet_spell']['false_onset_rate'], 1)}, 0 days late, MAE {num(sr['wet_spell']['MAE_days'], 1)} d, "
                              f"cost {num(sr['wet_spell'][cost_key], 2)}.")
    exp_txt = ""
    if ex is not None and len(ex_df):
        def _c(sample, rule):
            x = ex_df[(ex_df.index == sample) & (ex_df["Rule"] == plots.rule_label(rule))]
            return float(x[f"Cost, λ = {lam}"].iloc[0]) if len(x) else np.nan
        s0 = "Up to onset only (runs 1–2)"
        c_pss0, c_cost0, c_all = _c(s0, "pss"), _c(s0, f"cost{lam}"), _c("All wet-spell days", f"cost{lam}")
        exp_txt = (f"Tuning the threshold on the season cost removes most of the lateness (cost {num(c_pss0, 2)} → {num(c_cost0, 2)} with the runs 1–2 "
                   f"training sample), but on its own it only matches the baseline ({num(sr['wet_spell'][cost_key], 2)}). Adding post-onset days to the "
                   f"training sample is what takes the rule below the baseline: a 7-day window already gives most of the gain, and using all wet-spell "
                   f"days was best ({num(c_all, 2)}).")
    decay_txt = ""
    if dec_key and dec_key in var and full_rule in var:
        c0, c1 = var[full_rule][cost_key], var[dec_key][cost_key]
        decay_txt = (f"Letting the threshold fall after each rejected wet spell (threshold × decay<sup>k</sup>, decay tuned on training years) "
                     f"gave a season cost of {num(c1, 2)} against {num(c0, 2)} for a constant threshold, so the simpler constant threshold is kept.")
    rej0_ref = ref["after"].loc[0, "share_below_threshold"] if ref else None

    coefs = d["coefs"].agg(["mean", "min", "max"]).T
    flips = coefs[(coefs["min"] < 0) & (coefs["max"] > 0)].index.tolist()
    # features whose expected sign is known: more forecast/climatological dry spell -> lower P(onset)
    expect_neg = [f for f in ("ens_logit_dry7", "ens_mean_maxdry", "ens_mean_drydays", "clim_logit_dry7") if f in coefs.index]
    odd = [f for f in expect_neg if coefs.loc[f, "mean"] > 0]
    odd_txt = ("Some coefficients have counter-intuitive signs, for example " + ", ".join(f"<code>{f}</code> &gt; 0" for f in odd)
               if odd else "The dry-spell features all have the expected negative sign")

    meth_txt = "; ".join(
        f"{GROUP_LABEL[g]}: isotonic in {int(meth.loc[g].get('isotonic', 0))}, "
        f"sigmoid in {int(meth.loc[g].get('sigmoid', 0))}" for g in (G_CLIMO, G_OBS, G_FULL))

    n_pos_bss = (bw["BSS_vs_wet_spell"] > 0).mean()
    n_pos_gain = (bw["AIFS_gain"] > 0).mean()
    neg = bw["BSS_vs_wet_spell"] < 0
    chb = d["base"]["ch"]
    yi = np.searchsorted(chb["years"], C.MODEL_YEARS)
    april = (chb["label"][yi][:, : F.H] == 1).any(axis=1)  # criteria met Apr 16-30
    on_may1 = chb["onset"][yi] == 0
    april_given_may1 = april[on_may1].mean()
    br_neg, br_pos = bw.loc[neg, "base_rate"].median(), bw.loc[~neg, "base_rate"].median()

    # ---------------- assemble
    body = f"""
<header>
  <p class="eyebrow">Rainy-season onset · Amhara &amp; Oromia woredas</p>
  <h1>A dry-spell detector for declaring onset after a wet spell</h1>
  <p class="lede">A calibrated logistic regression that uses CHIRPS climatology, realtime CHIRPS and AIFS ENS forecasts.
  Compared with declaring onset at the first wet spell, it cuts false onsets from {pct(s_base['false_onset_rate'])} to {pct(s_full['false_onset_rate'])}
  of woreda-years and {"reduces" if s_full['MAE_days'] < s_base['MAE_days'] else "does not reduce"} the mean onset-date error
  ({num(s_base['MAE_days'], 1)} → {num(s_full['MAE_days'], 1)} days), at a cost of {num(s_full['mean_days_late'], 1)} days late on average.</p>
  <p class="meta">Run 3 · leave-one-year-out cross-validation, 2000–2024 · {n_pc} woredas · generated {date.today().isoformat()}</p>
</header>

{tiles}

<section>
<h2>1. Summary</h2>
<ul>
  <li><b>The stopping rule now beats the baseline on both counts.</b> False onsets fall to {pct(s_full['false_onset_rate'], 1)} of woreda-years
  (95% CI {ci_pct(f'false_onset_rate[{G_FULL}]')}), against {pct(s_base['false_onset_rate'], 1)} for the wet-spell baseline. The mean absolute onset-date error is
  {num(s_full['MAE_days'], 1)} days against {num(s_base['MAE_days'], 1)} (paired difference, 95% CI {ci_diff(f'MAE_days_minus_baseline[{G_FULL}]', unit=' d')}),
  and {pct(s_full['within_7d'])} of onsets are declared within a week, against {pct(s_base['within_7d'])}.</li>
  <li><b>Runs 1–2 were late for two reasons, both now fixed</b> (Section 6). The threshold maximized a per-case score (PSS), which
  {f"implicitly valued one avoided false onset at about {implied_lam:.0f} days of lateness" if implied_lam else "valued false onsets far above lateness"}.
  And the model was trained only on days up to the true onset, so it under-forecast the wet days just after it.
  The threshold is now tuned on training years to minimize a season cost (λ = {lam} days per false onset, plus days late),
  and the model is trained on {"all wet-spell days" if all_days else f"wet-spell days up to {post} days after the true onset"}.
  {f"The run 2 rule was {num(ref['sr']['mean_days_late'], 1)} days late on average, with MAE {num(ref['sr']['MAE_days'], 1)} days." if ref else ""}</li>
  <li><b>λ is a judgement.</b> It says how many days of delay one false onset is worth. With λ = 60 the rule accepts more delay for fewer false onsets
  ({pct(var.get(f"{G_FULL} | cost60", s_full)['false_onset_rate'], 1)} false, {num(var.get(f"{G_FULL} | cost60", s_full)['mean_days_late'], 1)} days late).
  At λ = 14 days or less, the tuned rule is essentially the baseline: declaring at the first wet spell is then close to optimal.</li>
  <li><b>AIFS is what makes the rule pay off.</b> At the same λ, the models without AIFS barely improve on the baseline's season cost
  ({num(sr[G_CLIMO][cost_key], 2)} and {num(sr[G_OBS][cost_key], 2)}, against {num(s_base[cost_key], 2)}); the full model reaches {num(s_full[cost_key], 2)}.
  On the hard cases (wet-spell days up to the true onset) AUC rises from {num(pre[G_OBS]['AUC'], 2)} without AIFS to {num(pre[G_FULL]['AUC'], 2)}.</li>
</ul>
</section>

<section>
<h2>2. Problem and onset definition</h2>
<p><b>Onset</b> on day <i>t</i> means two things hold:</p>
<ul>
  <li><b>Wet spell:</b> rainfall on days <i>t</i>..<i>t</i>+2 totals at least {C.WET_SPELL_MM:.0f} mm.</li>
  <li><b>No dry spell after it:</b> the next {C.CHECK_DAYS} days (<i>t</i>+3..<i>t</i>+23) contain no run of
  {C.DRY_SPELL_DAYS} consecutive dry days, where a dry day has less than {C.DRY_DAY_MM:.0f} mm.</li>
</ul>
<p>The <b>true onset</b> of a woreda-year is the first day between May 1 and Aug 31 that meets both conditions.</p>
<p>In operation the model is used only <i>after</i> a wet spell has been observed, so it is a <b>dry-spell detector</b>:</p>
<ul>
  <li>On decision day <i>D</i> = <i>t</i>+3, it gives the probability that the window <i>D</i>..<i>D</i>+20 has no 7-day dry spell.</li>
  <li>The <b>stopping rule</b> declares onset at the first wet spell whose probability reaches a threshold, and then stops.</li>
  <li>The <b>baseline</b> declares onset at every wet spell (probability 1), so in practice at the first wet spell of the season.</li>
</ul>
</section>

<section>
<h2>3. Data</h2>
<table>
<thead><tr><th class="l">Source</th><th class="l">Use</th><th class="l">Details</th></tr></thead>
<tbody>
<tr><th class="l">CHIRPS v3.0 daily</th><td class="l">Labels, climatology, realtime observations</td>
<td class="l">0.25° grid (CDO remapcon), 1998–2025 (2025 to Oct 31). Aggregated to woredas using the area of each
grid cell inside the woreda. On a check of large woredas, this agrees with a cell-centre mask at r ≈ 0.997–0.998. A woreda averages about 4 cells.</td></tr>
<tr><th class="l">AIFS ENS reforecasts</th><td class="l">Forecast features</td>
<td class="l">Already aggregated to woredas. 30 inits per year (May 1–Aug 25; at most 6 days apart), 25 members, leads 0–30 days, 2000–2024.</td></tr>
<tr><th class="l">Woreda shapefile</th><td class="l">Spatial units</td>
<td class="l">346 Amhara and Oromia woredas (<code>adm3_pcode</code>). The AIFS file uses a different boundary version
(mostly West Gojam and the zones around Addis Ababa). <b>{n_pc} woredas</b> appear in both, and only those are modelled.</td></tr>
</tbody></table>
<p><b>AIFS lead alignment.</b> {"Lead <i>L</i> correlates best with CHIRPS on calendar day init+<i>L</i> at every lead, so lead 0 is the init day itself." if lead_best else "The best-matching offset varies by lead; see the table."}</p>
{t_lead}
<p><b>AIFS drizzle.</b> Pooled over all woredas, years and leads 0–20, {pct(d['drizzle']['aifs'])} of AIFS member-days fall below 1 mm,
against {pct(d['drizzle']['chirps'])} of CHIRPS days.
Forecast dry days use the same 1 mm threshold as the onset definition, with no bias correction.</p>
</section>

<section>
<h2>4. Method</h2>
<h3>Candidate cases</h3>
<ul>
  <li>There are {len(rows):,} wet-spell days between May 1 and Aug 31 (2000–2024). {pct(rows['y'].mean(), 1)} of them meet the onset criteria, mostly easy mid-season days.</li>
  <li><b>Training sample:</b> {"<b>all wet-spell days</b>. Whether a day falls before or after the true onset cannot be known when the decision is made, so the model estimates P(no dry spell | wet spell, features) on the same population it is applied to." if all_days else
  (f"wet-spell days on or before the true onset plus those up to <b>{post} days after it</b>." if post > 0 else "the wet-spell days on or before each woreda-year's true onset.")}
  Runs 1–2 used only the {int(rows['pre_onset'].sum()):,} days on or before the true onset ({pct(rows.loc[rows.pre_onset, 'y'].mean(), 1)} meet the criteria).</li>
  <li><b>Hard cases:</b> those same days up to the true onset (the false starts and the true onset) are still reported separately, because they are where the rule can go wrong.</li>
  <li>Predictions are made for every wet-spell day, and the stopping rule is simulated over the whole season.</li>
</ul>
<h3>Timing and AIFS pairing</h3>
<p>For each candidate <i>t</i>:</p>
<ul>
  <li>The decision day is <i>D</i> = <i>t</i>+3, the day after the wet spell, which is fully observed in CHIRPS. Realtime CHIRPS is assumed to have no delay.</li>
  <li>The model uses the latest AIFS init on or before <i>D</i>. The window <i>D</i>..<i>D</i>+20 then corresponds to leads <i>k</i>..<i>k</i>+20, where the forecast age <i>k</i> is 0–9 days and is also a feature.</li>
</ul>
<h3>Features</h3>
{t_feats}
<h3>Model, calibration and validation</h3>
<ul>
  <li><b>Model:</b> standardized features, then an L2 logistic regression pooled across woredas. Climatology features carry the local information.</li>
  <li><b>Calibration:</b> <code>CalibratedClassifierCV</code>, sigmoid or isotonic, whichever gives the lower Brier score in year-grouped inner CV
  ({meth_txt} of the 25 folds).</li>
  <li><b>Validation:</b> leave-one-year-out cross-validation over 2000–2024.</li>
  <li><b>No leakage:</b> climatology for a row from year <i>y</i> leaves out both <i>y</i> and the test year. </li>
  <li><b>Declaration rule:</b> declare at the first wet-spell day with probability ≥ threshold. The threshold is tuned on the training years only:
  the inner-CV predictions for every wet-spell day of those years are run through the stopping rule, and the threshold with the lowest mean season cost
  (λ = {lam} days per false onset, plus days late; a season with no declaration counts as declared on Aug 31) is kept.
  For the full model it had median {thr_by.loc[G_FULL, 'median']:.2f} across folds (range {thr_by.loc[G_FULL, 'min']:.2f}–{thr_by.loc[G_FULL, 'max']:.2f}).
  The same folds also tune rules for λ = {", ".join(str(x) for x in cfg.get("cost_grid", C.FALSE_ONSET_COST_DAYS_GRID))} days, a decaying threshold, and the runs 1–2 PSS rule, for comparison.</li>
  <li><b>Operational model:</b> fitted on all years, with {final['calibration']} calibration and threshold {final['threshold']:.2f} ({plots.rule_label(final.get('rule', 'pss'))}).</li>
</ul>
</section>

<section>
<h2>5. Results</h2>
<h3>5.1 Probabilistic skill</h3>
{t_all}
{t_pre}
<p>The baseline always says yes, so its Brier score equals the share of cases that fail
({num(allw[G_FULL]['BS_wet_spell_baseline'], 3)} on all wet-spell days, {num(pre[G_FULL]['BS_wet_spell_baseline'], 3)} on the hard cases).
The climatology reference forecasts the training-years share of hard cases meeting the criteria. Bold marks the best value in each row.</p>
<p>{"The model is calibrated on all wet-spell days, so on the hard cases alone its mean probability (" + num(pre_mean, 2) + ") is above the share that succeed (" + pct(pre[G_FULL]['base_rate']) + "), and its Brier skill there is lower than in runs 1–2, which were calibrated on those cases. What the stopping rule needs is the ranking of days within a season, and the threshold is tuned on the simulated season, not on calibration." if all_days else "Bold marks the best value in each row."}</p>
<div class="grid2">
{figure("reliability_all.png", "Reliability diagram, all wet-spell days", "Reliability on all wet-spell days" + (" (the training sample)." if all_days else ".") + " Most cases sit in the top bin.")}
{figure("reliability.png", "Reliability diagram, hard cases", "Reliability on the hard cases (wet-spell days up to the true onset).")}
</div>
{figure("roc.png", "ROC curves", "ROC curves on the hard cases. The wet-spell baseline is the single point (1, 1): it detects every onset and also accepts every false start.")}

<h3>5.2 Stopping rule</h3>
{t_sr}
{figure("tradeoff.png", "Trade-off between false onsets and lateness",
        "Each curve sweeps a constant threshold over the pooled leave-one-year-out predictions. Lower and further left is better. "
        "Grey lines join the points with the same season cost as the baseline for λ = 30 and 60 days; points below a line beat the baseline at that λ. "
        "Markers show the rules tuned on training years (thresholds vary by fold). The dashed curve is the run 2 model, trained only on days up to the true onset.")}
{figure("stopping_rule_outcomes.png", "Stopping-rule outcomes", "Outcome of each rule against the true onset. Because the true onset is the first day that meets the criteria, any earlier declaration is a false onset.")}
{t_ci}
{figure("onset_error_hist.png", "Onset-date error histogram",
        f"Error of the non-exact declarations (exact day: baseline {pct(sr['wet_spell']['exact_rate'], 1)}, full model {pct(sr[G_FULL]['exact_rate'], 1)}). "
        f"The baseline's misses are all early (median {early_b.median():.0f} d). The full model is early in {pct(s_full['early_rate'])} of woreda-years and late in {pct(s_full['late_rate'])}"
        + (f" (median +{late_q[0.5]:.0f} d, interquartile range {late_q[0.25]:.0f}–{late_q[0.75]:.0f} d)." if len(late) else "."))}

<h3>5.3 Spatial skill</h3>
{figure("bss_maps.png", "Maps of per-woreda BSS",
        f"Per-woreda BSS of the full model against the wet-spell baseline (left; positive in {pct(n_pos_bss)} of woredas) and the change from adding AIFS (right; positive in {pct(n_pos_gain)}). "
        f"Colour scales are clipped (arrows). In the {int(neg.sum())} woredas with negative BSS, a median {pct(br_neg)} of cases meet the criteria (against {pct(br_pos)} elsewhere). "
        "Where almost every case meets them, the baseline's Brier score is tiny and BSS becomes unstable.")}

<h3>5.4 Feature effects</h3>
{figure("coefficients.png", "Coefficient plot", "Standardized coefficients of the full model across CV folds.")}
<p class="note"><b>Read the coefficients with care.</b> Several features are nearly collinear: 21-day rainfall versus the week-1/2/3 totals,
the three AIFS dry-spell measures, and the two climatology probabilities. {odd_txt}, and {"none" if not flips else ("one" if len(flips) == 1 else len(flips))} {"changes" if len(flips) == 1 else "change"} sign between folds{(" (" + ", ".join(f"<code>{f}</code>" for f in flips) + ")") if flips else ""}.
The calibrated probabilities are unaffected, but a coefficient should not be read as the effect of one predictor on its own.</p>
</section>

<section>
<h2>6. Why runs 1–2 were late, and what fixed it</h2>
<p>In runs 1–2 the rule cut false onsets but was often weeks late, so its onset-date error was no better than the baseline's
{f"(run 2, scored as here: {num(ref['sr']['mean_days_late'], 1)} days late on average, MAE {num(ref['sr']['MAE_days'], 1)} days)" if ref else ""}. There were two causes.</p>
<ol>
  <li><b>The threshold optimized the wrong thing.</b> It maximized PSS over individual wet-spell days. But the rule stops at the first acceptance,
  so a rejected true onset is usually followed by more rejections. On run 2's trade-off curve (dashed in the trade-off figure), its threshold
  {f"traded about {implied_lam:.0f} days of extra lateness for each false onset avoided" if implied_lam else "sat far up the steep part of the curve"}.
  <b>Fix:</b> tune the threshold on training years by simulating the season and minimizing λ × false onset + days late.</li>
  <li><b>The model never saw the days just after a true onset.</b> Trained only on days up to the true onset, it learned that a wet
  antecedent period without onset signals another false start. Just after a true onset, though, the antecedent period is wet by construction, so the model rejected those days.
  <b>Fix:</b> train on {"all wet-spell days" if all_days else "a wider sample"}, so the training population matches the days the rule is applied to.</li>
</ol>
{f"<p>Together, the two fixes cut the share of true-onset days rejected from {pct(rej0_ref)} (run 2) to {pct(at0['share_below_threshold'])}.</p>" if rej0_ref is not None else ""}
{t_exp}
<p>{exp_txt} {decay_txt}</p>
{figure("forecast_vs_days_from_onset.png", "Forecast vs days from onset",
        "Mean forecast probability and observed share meeting the criteria, by days relative to the true onset. Days before the true onset fail by definition.")}
<p>From the true onset to two weeks after it, {pct(near_obs, 1)} of wet-spell days meet the criteria. The model's mean forecast is {num(near_fc, 2)}, and
{pct(near_below)} of those days score below the declaration threshold (on the true-onset day itself, {pct(at0['share_below_threshold'])}).</p>
{t_after}
<p><b>Still open:</b></p>
<ol>
  <li><b>Choose λ with users.</b> The rule is only as good as the cost it minimizes; λ = 30 and 60 days are both reasonable and give different operating points.</li>
  <li><b>Drop overlapping features.</b> Use either 21-day or weekly AIFS rainfall, and one AIFS dry-spell measure. This makes the coefficients easier to interpret.</li>
  <li><b>Add history features.</b> For example, days since the last observed 7-day dry spell, which separates days continuing a real onset from new false starts.</li>
</ol>
</section>

<section>
<h2>7. Limitations</h2>
<ul>
  <li><b>Woreda coverage:</b> only {n_pc} of 346 woredas have AIFS data, and the AIFS woreda averages were not produced with this shapefile.</li>
  <li><b>Coarse rainfall:</b> CHIRPS at 0.25° gives about 4 cells per woreda, which smooths out local dry spells.</li>
  <li><b>Data delay:</b> realtime CHIRPS is assumed to be available without delay; in practice preliminary CHIRPS is released with a lag of a few days.</li>
  <li><b>Reforecasts vs operations:</b> reforecasts exist only on 30 fixed dates per year, so forecast ages of 0–9 days appear in validation. Operational AIFS runs daily, so forecasts would be fresher.</li>
  <li><b>Season window:</b> searching only from May 1 means {pct(sr_full['true_onset'].eq(0).mean())} of woreda-years have their true onset on May 1. In {pct(april_given_may1)} of these, the criteria were already met on some day between Apr 16 and 30, so the season had begun before the search window.</li>
  <li><b>Simple cost:</b> the season cost charges every day of delay equally and every false onset the same λ, whatever the date. Real losses depend on the crop calendar.</li>
  <li><b>Correlated woredas:</b> woredas within a year are spatially correlated, so the year-block bootstrap is the honest measure of uncertainty (25 independent seasons).</li>
</ul>
</section>

<section>
<h2>8. Reproduce</h2>
<pre>uv run stopping-rule-2 aggregate      # CHIRPS → woreda series
uv run stopping-rule-2 features       # base arrays (~2 min)
sbatch scripts/run_cv.sbatch          # CV + final model + metrics + figures + this report (~3 min on 25 CPUs)
sbatch scripts/run_experiments.sbatch # training-window experiments → outputs/experiments/post*/
uv run stopping-rule-2 compare outputs/experiments/post{{0,7,14,21,30,200}} --out outputs/experiments/compare_full.csv
uv run pytest                         # onset definition, leakage control and stopping-rule tests</pre>
<p>The CSV files behind every figure are in <code>outputs/figures/</code>, and all scores are in <code>outputs/metrics.json</code>.</p>
</section>
"""
    return TEMPLATE.replace("{{BODY}}", body)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Onset stopping rule: model and verification report</title>
<style>
.viz-root, :root { color-scheme: light;
  --surface-1:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --accent:#2a78d6; --border:rgba(11,11,11,0.10); }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 40px 28px 80px; background:var(--surface-1); }
header { border-bottom:1px solid var(--grid); padding-bottom: 20px; margin-bottom: 24px; }
.eyebrow { color:var(--muted); text-transform:uppercase; letter-spacing:.06em; font-size:12px; margin:0 0 6px; }
h1 { font-size: 28px; line-height:1.2; margin: 0 0 12px; font-weight: 650; }
.lede { font-size: 17px; color: var(--ink2); margin: 0 0 10px; max-width: 72ch; }
.meta { color: var(--muted); font-size: 13px; margin:0; }
h2 { font-size: 20px; margin: 40px 0 12px; padding-top: 12px; border-top:1px solid var(--grid); font-weight:650; }
h3 { font-size: 16px; margin: 26px 0 8px; font-weight:650; }
p, li { max-width: 78ch; }
ul, ol { padding-left: 22px; }
li { margin: 4px 0; }
code { font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; background:#f0efec; padding:1px 4px; border-radius:4px; }
pre { font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background:#f0efec; padding:14px 16px; border-radius:8px; overflow-x:auto; }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 8px 0 8px; }
.tile { border:1px solid var(--border); border-radius:10px; padding:14px 16px; background:var(--surface-1); }
.tile .label { color:var(--ink2); font-size:13px; }
.tile .value { font-size: 32px; font-weight: 600; margin: 2px 0; }
.tile .sub { color:var(--muted); font-size: 12.5px; }
table { border-collapse: collapse; margin: 12px 0 16px; font-size: 13.5px; width:100%; }
caption { caption-side: top; text-align:left; color:var(--ink2); font-size:13px; padding-bottom:6px; }
th, td { padding: 6px 10px; border-bottom:1px solid var(--grid); text-align:right; font-variant-numeric: tabular-nums; vertical-align: top; }
thead th { color:var(--ink2); font-weight:600; border-bottom:1px solid var(--axis); }
th.l, td.l { text-align:left; }
tbody th { font-weight: 500; color: var(--ink); }
td.best { font-weight: 700; }
figure { margin: 18px 0; }
figure img { width:100%; height:auto; border:1px solid var(--border); border-radius:8px; background:var(--surface-1); }
figcaption { color:var(--ink2); font-size:13px; margin-top:6px; max-width: 90ch; }
.grid2 { display:grid; grid-template-columns: 1fr 1fr; gap: 18px; }
@media (max-width: 820px) { .grid2 { grid-template-columns: 1fr; } }
details { margin: 10px 0 18px; border:1px solid var(--border); border-radius:8px; padding: 8px 14px; }
summary { cursor:pointer; color:var(--ink2); font-weight:600; }
.note { background:#f0efec; border-radius:8px; padding:10px 14px; }
@media print { body { background:#fff; } main { padding: 0; } details { display:block; } }
</style></head>
<body><main class="viz-root">{{BODY}}</main></body></html>
"""


def make_report(path=OUT / "report.html") -> str:
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    plots.make_all(oof)
    path.write_text(build(gather()), encoding="utf-8")
    return str(path)
