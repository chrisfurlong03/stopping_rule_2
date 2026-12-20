"""Self-contained HTML report on the model and its verification.

Every number is read from the pipeline outputs (metrics.json, out-of-fold
predictions, season outcomes, figure CSVs), so the report regenerates with
the run.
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
from . import evaluate as E
from . import features as F
from . import patterns as P
from . import plots

OUT = C.OUTPUT_DIR
FIG = OUT / "figures"
G_FULL, G_OBS, G_CLIMO = "climo+obs+aifs", "climo+obs", "climo"
GROUPS = (G_CLIMO, G_OBS, G_FULL)
GROUP_LABEL = {G_CLIMO: "Climatology", G_OBS: "+ realtime obs", G_FULL: "+ AIFS (full model)"}
THR = C.HEADLINE_THRESHOLD
HEAD, HEAD_ONCE = f"{G_FULL}@{THR}", f"{G_FULL}@{THR}|{E.ONCE}"
# AIFS ENS was trained on ERA5 1979-2017 and IFS operational analyses 2016-2023
# (ECMWF Newsletter 185, 2025), so only the last reforecast year is independent of it.
AIFS_PERIODS = {"2000–2017 (ERA5 training years)": (2000, 2017),
                "2018–2023 (IFS-analysis training years)": (2018, 2023),
                "2024 (outside AIFS training)": (2024, 2024)}
RUN3 = C.ROOT / "outputs" / "archive" / "run3_romp_cod2021_345" / "metrics.json"
# Same design with EE climatology inputs (tried 2026-12-20, slightly worse; not adopted).
RUN_EE = C.ROOT / "outputs" / "archive" / "run4_romp_ee_clim" / "metrics.json"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def img(name: str, alt: str) -> str:
    b64 = base64.b64encode((FIG / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'


def figure(name, alt, caption):
    return f"<figure>{img(name, alt)}<figcaption>{caption}</figcaption></figure>"


def _missing(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def pct(x, d=0):
    return "–" if _missing(x) else f"{100 * x:.{d}f}%"


def num(x, d=3):
    return "–" if _missing(x) else f"{x:,.{d}f}"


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
    if not path.exists():
        from . import aifs, chirps

        aifs.check_lead_alignment(chirps.load_woreda_series()).to_csv(path)
    return pd.read_csv(path, index_col=0)


def aifs_by_period(oof: pd.DataFrame, so: pd.DataFrame) -> pd.DataFrame:
    """AIFS gain at c = 0 and in false onsets, split by AIFS ENS training period."""
    c0 = oof[oof["c"] == 0]
    recs = []
    for name, (a, b) in AIFS_PERIODS.items():
        d = c0[c0["year"].between(a, b)]
        if d.empty:
            continue
        y = d["y"].to_numpy()
        bs_yes = E.brier(y, np.ones(len(y)))
        bss = {g: 1 - E.brier(y, d[f"p_{g}"].to_numpy()) / bs_yes for g in (G_OBS, G_FULL)}
        sv = so[so["year"].between(a, b)]
        fo = {g: float((sv.loc[sv["policy"] == f"{g}@{THR}", "outcome"] == "false").mean()) for g in (G_OBS, G_FULL)}
        recs.append({"Years": name, "BSS c = 0, without AIFS": bss[G_OBS], "BSS c = 0, with AIFS": bss[G_FULL],
                     "BSS gain from AIFS": bss[G_FULL] - bss[G_OBS],
                     f"False onset p ≥ {THR}, without AIFS": fo[G_OBS], f"False onset p ≥ {THR}, with AIFS": fo[G_FULL]})
    return pd.DataFrame(recs).set_index("Years")


def reask_comparison(curve: pd.DataFrame, caps=(0.05, 0.10)) -> dict:
    """Least mean delay (correct declarations) reachable at a false-onset rate <= cap."""
    out = {}
    for cap in caps:
        for kind in ("model", "model_once"):
            r = curve[(curve["kind"] == kind) & (curve["group"] == G_FULL) & (curve["false_onset_rate"] <= cap)]
            out[(kind, cap)] = float(r["mean_delay_correct"].min()) if len(r) else np.nan
    return out


def woreda_names(pcodes) -> pd.DataFrame:
    from . import chirps

    w = chirps.load_woredas().set_index("pcode").loc[list(pcodes), ["adm3_name", "adm2_name", "adm1_name"]]
    w = w.rename(columns={"adm3_name": "woreda", "adm2_name": "zone", "adm1_name": "region"}).reset_index()
    w["ip"] = np.arange(len(w))
    return w


# --------------------------------------------------------------------------
# content
# --------------------------------------------------------------------------
def gather():
    m = json.loads((OUT / "metrics.json").read_text())
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    so = pd.read_parquet(OUT / "season_outcomes.parquet")
    with open(OUT / "final_model.pkl", "rb") as f:
        final = pickle.load(f)
    base = F.load_base()
    ac = base["ac"]
    n_p = len(base["pcodes"])
    drizzle = {"aifs": ac["dry_count"].sum() / (ac["dry_total"].sum() * n_p),
               "chirps": base["obs_cnt"].sum() / (base["obs_tot"].sum() * n_p)}
    w = woreda_names(base["pcodes"])
    seasons = P.season_table(oof, so, w)
    run3 = json.loads(RUN3.read_text()) if RUN3.exists() else None
    run_ee = json.loads(RUN_EE.read_text()) if RUN_EE.exists() else None
    # May 1 onsets: was the onset criterion already met on some day Apr 16..30?
    ch = base["ch"]
    yi = np.searchsorted(ch["years"], C.MODEL_YEARS)
    may1 = ch["onset"][yi] == 0
    april = (ch["label"][yi][:, : F.H] == 1).any(axis=1)
    # First ask of each true onset: forecast probability by onset month
    first = oof[oof["y"] == 1].sort_values("D").groupby(["year", "ip"]).first()
    first = first.join(seasons.set_index(["year", "ip"])["onset_month"])
    first_ask = first.groupby("onset_month")[f"p_{G_FULL}"].agg(
        median="median", below=lambda x: float((x < THR).mean()))
    curve = pd.read_csv(OUT / "tradeoff_curve.csv")
    return dict(m=m, oof=oof, so=so, final=final, base=base, seasons=seasons, run3=run3, run_ee=run_ee,
                aifs_period=aifs_by_period(oof, so), reask=reask_comparison(curve),
                april_given_may1=float(april[may1].mean()) if may1.any() else np.nan, first_ask=first_ask,
                coefs=pd.read_csv(OUT / "coefficients_climo_obs_aifs.csv", index_col=[0, 1]),
                by_year=pd.read_csv(FIG / "by_year.csv", index_col=0),
                by_woreda=pd.read_csv(FIG / "by_woreda.csv"),
                lead=lead_check(), drizzle=drizzle, run3_year=P.run3_by_year())


def build(d) -> str:
    m, oof, seasons = d["m"], d["oof"], d["seasons"]
    prob, sr, ci = m["probabilistic"], m["stopping_rule"], m.get("bootstrap_95ci", {})
    rows_info = m["rows"]
    n_pc = len(d["base"]["pcodes"])
    from . import chirps
    n_shp = len(chirps.load_woredas())
    s_head, s_once, s_base, s_conf = sr[HEAD], sr[HEAD_ONCE], sr[E.BASELINE], sr[E.CONFIRM]
    c0 = prob["c=0"]
    lead = d["lead"]
    lead_best = (lead.idxmax(axis=1) == "0").all()
    run3 = d["run3"]
    r3 = r3p = None
    if run3:
        r3 = run3["stopping_rule"].get(G_FULL)
        r3p = run3.get("stopping_rule_variants", {}).get(f"{G_FULL} | pss")

    def ci_txt(key, f=lambda x: num(x, 2), sep="–"):
        c = ci.get(key)
        return f"{f(c['lo'])}{sep}{f(c['hi'])}" if c else "–"

    def ci_diff(key, scale=1.0, d_=1, unit=""):
        c = ci.get(key)
        if not c:
            return "–"
        return f"{scale * c['lo']:+.{d_}f}{unit} to {scale * c['hi']:+.{d_}f}{unit}"

    # ---------------- headline tiles
    tiles = f"""
<div class="tiles">
  <div class="tile"><div class="label">False-onset rate (p ≥ {THR})</div>
    <div class="value">{pct(s_head['false_onset_rate'], 1)}</div>
    <div class="sub">vs {pct(s_base['false_onset_rate'], 1)} for the wet-spell baseline{f" (difference 95% CI {ci_diff(f'false_onset_rate_minus_baseline[{HEAD}]', 100, 1, ' pp')})" if ci else ""}</div></div>
  <div class="tile"><div class="label">Decision delay of correct declarations</div>
    <div class="value">{num(s_head['mean_delay_correct'], 1)} d</div>
    <div class="sub">mean (median {num(s_head['median_delay_correct'], 0)} d) after the earliest possible call; declared dates are never late</div></div>
  <div class="tile"><div class="label">Onset declared within a week</div>
    <div class="value">{pct(s_head['declared_by_c7'])}</div>
    <div class="sub">of onset woreda-years declared correctly by checkpoint c = 7 ({pct(s_head['declared_by_c0'])} at c = 0)</div></div>
  <div class="tile"><div class="label">Brier skill at the first ask (c = 0)</div>
    <div class="value">{num(c0[G_FULL]['BSS_vs_always_yes'], 2)}</div>
    <div class="sub">vs always-yes; {num(c0[G_CLIMO]['BSS_vs_always_yes'], 2)} from climatology alone; AUC {num(c0[G_FULL]['AUC'], 2)}</div></div>
</div>"""

    # ---------------- probabilistic tables
    def prob_table(src, caption, thr=THR):
        rows_ = {
            "Rows": ("n", lambda x: f"{int(x):,}"),
            "Share that are the onset": ("base_rate", lambda x: pct(x, 1)),
            "Mean forecast": ("mean_p", lambda x: num(x, 3)),
            "Brier score": ("BS", lambda x: num(x, 3)),
            "BSS vs always-yes (wet-spell baseline)": ("BSS_vs_always_yes", lambda x: num(x, 3)),
            "BSS vs climatology (training share at this c)": ("BSS_vs_climatology", lambda x: num(x, 3)),
            "AUC": ("AUC", lambda x: num(x, 3)),
        }
        df = pd.DataFrame({GROUP_LABEL[g]: {k: src[g][v[0]] for k, v in rows_.items()} for g in GROUPS})
        for g in GROUPS:
            ct = src[g][f"at_{thr}"]
            df.loc[f"POD at p ≥ {thr}", GROUP_LABEL[g]] = ct["POD"]
            df.loc[f"Precision (1 − FAR) at p ≥ {thr}", GROUP_LABEL[g]] = 1 - ct["FAR"]
            df.loc[f"POFD at p ≥ {thr}", GROUP_LABEL[g]] = ct["POFD"]
        df.index.name = "Score"
        fmt = {k: v[1] for k, v in rows_.items()}
        hi = ["BSS vs always-yes (wet-spell baseline)", "BSS vs climatology (training share at this c)", "AUC"]
        best = {r: df.loc[r].astype(float).idxmax() for r in hi} | {"Brier score": df.loc["Brier score"].astype(float).idxmin()}
        return table(df, fmt, best, caption=caption)

    t_c0 = prob_table(c0, "Rows at checkpoint c = 0: wet spells asked on the day after they end, with no watch days banked "
                      "(the first ask of almost every wet spell). This is the main verification.")

    by_c = []
    for k in C.REPORT_CHECKPOINTS:
        src = prob[f"c={k}"]
        rec = {"c": k, "Rows": src[G_FULL]["n"], "Share that are the onset": src[G_FULL]["base_rate"]}
        for g in GROUPS:
            rec[f"BSS · {GROUP_LABEL[g]}"] = src[g]["BSS_vs_always_yes"]
        rec["AUC · full"] = src[G_FULL]["AUC"]
        rec[f"POD · full, p ≥ {THR}"] = src[G_FULL][f"at_{THR}"]["POD"]
        rec[f"Precision · full, p ≥ {THR}"] = 1 - src[G_FULL][f"at_{THR}"]["FAR"]
        by_c.append(rec)
    by_c = pd.DataFrame(by_c).set_index("c")
    fmt_c = {"Rows": lambda x: f"{int(x):,}", "Share that are the onset": lambda x: pct(x, 1)}
    t_by_c = table(by_c, fmt_c | {c: (lambda x: num(x, 3)) for c in by_c.columns if c not in fmt_c},
                   caption="Skill by checkpoint (BSS against always-yes on the rows at that checkpoint). "
                           "c = 3, 7 and 10 are re-asks with 3, 7 and 10 clean watch days banked.")

    # ---------------- calibration at every checkpoint (full model)
    cal = pd.DataFrame(m["calibration_by_c"][G_FULL]).set_index("c")
    cal_dev = (cal["mean_p"] - cal["base_rate"]).abs()
    dev_own = float(cal_dev.loc[: C.POOLED_TAIL_FROM - 1].max())
    dev_tail = float(cal_dev.loc[C.POOLED_TAIL_FROM:].max())
    so_ = d["so"]
    late = so_[so_["policy"].str.contains("@", regex=False) & (so_["outcome"] != "backstop")
               & (so_["declared_c"] >= C.POOLED_TAIL_FROM)]
    if late.empty:
        tail_txt = "no model rule declares there"
    else:
        tail_txt = ("model rules declare there only " + ", ".join(
            f"{n} time{'s' if n > 1 else ''} at θ = {pol.split('@')[1]}" for pol, n in late.groupby("policy").size().items())
            + f" in {int(rows_info.get('n_woreda_years_scored', 0)):,} woreda-years")
    calt = cal[["n", "base_rate", "mean_p", "BSS_vs_climatology", "n_at_thr", "precision_at_thr"]].rename(columns={
        "n": "Rows", "base_rate": "Share that are the onset", "mean_p": "Mean forecast",
        "BSS_vs_climatology": "BSS vs climatology", "n_at_thr": f"Rows with p ≥ {THR}",
        "precision_at_thr": f"Share of those that are the onset"})
    t_cal = table(calt, {"Rows": lambda x: f"{int(x):,}", "Share that are the onset": lambda x: pct(x, 1),
                         "Mean forecast": lambda x: pct(x, 1), "BSS vs climatology": lambda x: num(x, 3),
                         f"Rows with p ≥ {THR}": lambda x: f"{int(x):,}",
                         "Share of those that are the onset": lambda x: pct(x, 0)},
                  caption=f"Calibration of the full model at every checkpoint. Climatology here is the training years' share of onsets at the same c. "
                          f"c = {C.POOLED_TAIL_FROM}–{C.MAX_CHECKPOINT} share one model; {tail_txt} (Section 5.4), "
                          "so these rows matter mainly for reading p operationally.")

    # ---------------- rows by checkpoint
    rc = pd.DataFrame({"Rows": rows_info["rows_by_c"], "Share that are the onset": rows_info["base_rate_by_c"]})
    rc.index = rc.index.astype(int)
    rc = rc.loc[[0, 3, 6, 7, 10, 14, 15, 18, 20]]
    rc.index.name = "c"
    rct = rc.T
    rct.columns = [f"c = {c}" for c in rct.columns]
    rct.index.name = ""
    t_rows = table(rct, {"Rows": lambda x: f"{int(x):,}", "Share that are the onset": lambda x: pct(x, 1)},
                   caption="Decision rows at selected checkpoints (all checkpoints in metrics.json).")

    # ---------------- stopping rule table
    pols = [E.BASELINE, "wait7", "wait14", E.CONFIRM, f"{G_CLIMO}@{THR}", f"{G_OBS}@{THR}"] + \
           [f"{G_FULL}@{t}" for t in C.FIXED_THRESHOLDS] + [HEAD_ONCE]
    cols = {
        "False onset": ("false_onset_rate", lambda x: pct(x, 1)),
        "Exact date": ("exact_date_rate", lambda x: pct(x, 1)),
        "Declared at c = 0": ("declared_by_c0", lambda x: pct(x, 1)),
        "Declared by c = 7": ("declared_by_c7", lambda x: pct(x, 1)),
        "Mean delay (d)": ("mean_delay_correct", lambda x: num(x, 1)),
        "Confirmed by observation": ("backstop_rate", lambda x: pct(x, 1)),
        "Precision of calls": ("precision", lambda x: pct(x, 1)),
        "MAE (d)": ("MAE_days", lambda x: num(x, 1)),
    }
    st = pd.DataFrame([{k: sr[p][v[0]] for k, v in cols.items()} for p in pols],
                      index=[E.policy_label(p) for p in pols])
    st.index.name = "Rule"
    t_sr = table(st, {k: v[1] for k, v in cols.items()},
                 caption=f"Stopping-rule outcomes over all {s_head['n_woreda_years']:,} woreda-years (2000–2024). Exact date, declared at c = 0 / by c = 7 "
                         "and confirmed by observation are shares of onset woreda-years; mean delay is over correctly declared ones "
                         "(confirmations count at the checkpoint where observation settled the onset); "
                         "precision is the share of the rule's own calls (excluding confirmations) that were the true onset.")

    # ---------------- bootstrap table
    ci_rows = [
        ("False-onset rate", f"false_onset_rate[{HEAD}]", lambda x: pct(x, 1)),
        ("False-onset rate, wet-spell baseline", f"false_onset_rate[{E.BASELINE}]", lambda x: pct(x, 1)),
        ("Difference vs baseline", f"false_onset_rate_minus_baseline[{HEAD}]", lambda x: f"{100 * x:+.1f} pp"),
        ("Mean delay of correct declarations (d)", f"mean_delay_correct[{HEAD}]", lambda x: num(x, 2)),
        ("MAE (d)", f"MAE_days[{HEAD}]", lambda x: num(x, 2)),
        ("MAE difference vs baseline (d)", f"MAE_days_minus_baseline[{HEAD}]", lambda x: f"{x:+.2f}"),
        ("Re-asking minus asking once: false-onset rate", f"false_onset_rate_reask_minus_once[{HEAD}]",
         lambda x: f"{100 * x:+.1f} pp"),
        ("Re-asking minus asking once: mean delay (d)", f"mean_delay_correct_reask_minus_once[{HEAD}]",
         lambda x: f"{x:+.2f}"),
        ("With minus without AIFS: false-onset rate", f"false_onset_rate_full_minus_obs[{THR}]",
         lambda x: f"{100 * x:+.1f} pp"),
        ("With minus without AIFS: mean delay (d)", f"mean_delay_correct_full_minus_obs[{THR}]", lambda x: f"{x:+.2f}"),
        ("BSS at c = 0, full model", f"BSS_c0[{G_FULL}]", lambda x: num(x, 3)),
        ("BSS at c = 0, climatology only", f"BSS_c0[{G_CLIMO}]", lambda x: num(x, 3)),
    ]
    t_ci = ""
    if ci:
        cit = pd.DataFrame([{"Score": name, "Median": f(ci[k]["median"]),
                             "95% interval": f"{f(ci[k]['lo'])} to {f(ci[k]['hi'])}"}
                            for name, k, f in ci_rows if k in ci]).set_index("Score")
        t_ci = table(cit, {c: (lambda x: x) for c in ["Median", "95% interval"]},
                     caption=f"Year-block bootstrap ({C.N_BOOTSTRAP} resamples of the 25 seasons), full model at p ≥ {THR} "
                             "unless stated. Differences are paired on the same resampled years.")

    # ---------------- precision by checkpoint band
    pb = pd.DataFrame(m["precision_by_c_band"][HEAD]).set_index("band")
    pb.index = [f"c = {b}" for b in pb.index]
    pb.index.name = "Checkpoint of the call"
    pb.columns = ["Calls", "Share correct"]
    t_pb = table(pb, {"Calls": lambda x: f"{int(x):,}", "Share correct": lambda x: pct(x, 1)},
                 caption=f"Precision of the full model's calls at p ≥ {THR}, by the checkpoint at which they were made.")
    low_band = pb["Share correct"].astype(float).idxmin()

    # ---------------- static vs evolving-expectations (EE) climatology baselines
    bsk = pd.DataFrame(m.get("baseline_skill", []))

    def bk(sub, fc, col):
        r = bsk[(bsk["subset"] == sub) & (bsk["forecast"] == fc)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    def bk_ci(sub, fc, ref="EE_c"):
        v, lo = num(bk(sub, fc, f'BSS_vs_{ref}'), 2), bk(sub, fc, f'BSS_vs_{ref}_lo')
        if not np.isfinite(lo):  # bootstrap off
            return v
        return f"{v} ({num(lo, 2)}–{num(bk(sub, fc, f'BSS_vs_{ref}_hi'), 2)})"

    subs = [f"c={k}" for k in C.REPORT_CHECKPOINTS] + ["all"]
    t_base = ""
    if len(bsk):
        has_bci = bool(bsk.get("BSS_vs_EE_c_lo", pd.Series(dtype=float)).notna().any())
        tb = pd.DataFrame({
            "Rows": [f"{int(bk(x, 'static', 'n')):,}" for x in subs],
            "Onset share": [pct(bk(x, "static", "base_rate"), 1) for x in subs],
            "BS static": [num(bk(x, "static", "BS"), 3) for x in subs],
            "BS EE": [num(bk(x, "EE_c", "BS"), 3) for x in subs],
            "BS full model": [num(bk(x, G_FULL, "BS"), 3) for x in subs],
            "BSS vs static: EE": [num(bk(x, "EE_c", "BSS_vs_static"), 2) for x in subs],
            "BSS vs static: full": [num(bk(x, G_FULL, "BSS_vs_static"), 2) for x in subs],
            "BSS vs EE: climatology model": [bk_ci(x, G_CLIMO) for x in subs],
            "BSS vs EE: full" + (" (95% CI)" if has_bci else ""): [bk_ci(x, G_FULL) for x in subs],
        }, index=[x.replace("c=", "c = ").replace("all", "All rows") for x in subs])
        tb.index.name = "Rows scored"
        t_base = table(tb, caption="Brier scores of the static and EE climatologies and of the models, and skill against each. "
                       "EE is taken at the row's checkpoint (it equals the c = 0 EE up to c = 6, since no spell can fail before c = 7). "
                       + ("CIs: year-block bootstrap." if has_bci else ""))
    re_ = d.get("run_ee")
    ee_txt = ""
    if re_ and HEAD in re_["stopping_rule"]:
        ro, rp = re_["stopping_rule"][HEAD], re_["probabilistic"]["c=0"]
        ee_txt = (f"<p><b>EE as a model input was tried and not adopted.</b> With EE climatologies in place of <code>clim_logit_success_c</code> and "
                  f"<code>clim_logit_dry7</code> (same design, archived in <code>outputs/archive/run4_romp_ee_clim</code>) the c = 0 Brier score was "
                  f"{num(rp[G_FULL]['BS'], 4)} for the full model and {num(rp[G_CLIMO]['BS'], 4)} for climatology alone (here {num(c0[G_FULL]['BS'], 4)} and "
                  f"{num(c0[G_CLIMO]['BS'], 4)}), and the headline rule had {pct(ro['false_onset_rate'], 1)} false onsets (here {pct(s_head['false_onset_rate'], 1)}). "
                  "Two reasons: EE rests on far fewer cases (about one first ask per woreda-year, against every wet-spell day for the static input, most of them "
                  "after onset, which measure how reliable the rains are near that date), and the model already learns the EE condition, because it is trained "
                  "and calibrated only on rows asked before onset. EE is therefore used as a baseline, as in the paper, and not as an input.</p>")

    # ---------------- features table
    feats = pd.DataFrame([
        ("Climatology", "clim_logit_success_c", "Chance that a wet spell starting near day t (±15 d) meets the criteria, given it is still alive at checkpoint c; "
         "all wet spells of the other CHIRPS years, logit"),
        ("Climatology", "clim_logit_dry7", "Climatological chance of a 7-day dry spell in t+3..t+23, logit"),
        ("Climatology", "clim_log_rain21", "Climatological rainfall in t+3..t+23, log"),
        ("Climatology", "d_idx", "Candidate day t (days since May 1)"),
        ("Realtime obs", "rain14_z, rain30_z", "Rainfall in the 14 / 30 days before t, standardized by date and woreda"),
        ("Realtime obs", "std_z", "Season-to-date rainfall anomaly (Apr 1 to t−1)"),
        ("Realtime obs", "dry14", "Dry days (< 1 mm) in t−14..t−1"),
        ("Realtime obs", "watch_log_rain", "Observed rainfall over the banked watch days t+3..D−1, log (0 at c = 0)"),
        ("Realtime obs", "watch_trailing_dry", "Dry days at the end of the banked days (a run of 7 would end the spell)"),
        ("Realtime obs", "watch_max_dry", "Longest dry run within the banked days (at most 6 on any row)"),
        ("AIFS", "ens_logit_dry7", "Share of the 25 members whose spliced window (banked observed days + forecast for D..t+23) "
         "contains a 7-day dry spell, logit"),
        ("AIFS", "ens_mean_maxdry", "Ensemble-mean longest dry run of the spliced window"),
        ("AIFS", "ens_dryfrac", "Ensemble-mean share of dry days in the forecast part D..t+23"),
        ("AIFS", "ens_log_rain_rem, ens_log_rain_wk1", "Ensemble-mean daily rainfall over D..t+23 and over its first week, log"),
        ("AIFS", "fcst_age", "Days between the latest AIFS init and decision day D"),
    ], columns=["Group", "Feature", "Definition"]).set_index("Group")
    t_feats = table(feats, caption=f"The groups are added in turn (ablations); every model is fitted separately for each checkpoint "
                                   f"(c = {C.POOLED_TAIL_FROM}–{C.MAX_CHECKPOINT} share one, on {', '.join(F.TAIL_FEATURES)} and checkpoint indicators).")

    lead_tab = lead.copy()
    lead_tab.columns = [f"day init+L{int(c):+d}" for c in lead_tab.columns]
    lead_tab.index.name = "Lead L"
    t_lead = table(lead_tab, {c: (lambda x: num(x, 3)) for c in lead_tab.columns},
                   {i: lead_tab.loc[i].idxmax() for i in lead_tab.index},
                   caption="Correlation of AIFS ensemble-mean rainfall at lead L with CHIRPS on "
                           "different calendar days (all woredas, inits, years).")

    # ---------------- patterns
    by_year = d["by_year"]
    worst_false = by_year["false_onset_rate"].sort_values(ascending=False).head(4)
    worst_delay = by_year["mean_delay_correct"].sort_values(ascending=False).head(4)
    yr = by_year[["false_onset_rate", "false_onset_rate_baseline", "mean_delay_correct", "median_true_onset"]].copy()
    if d["run3_year"] is not None:
        yr = yr.join(d["run3_year"][["run3_false_onset_rate", "run3_mean_days_late"]])
    yr = yr.rename(columns={
        "false_onset_rate": "False onset", "false_onset_rate_baseline": "False onset, baseline",
        "mean_delay_correct": "Mean delay (d)", "median_true_onset": "Median onset (days after May 1)",
        "run3_false_onset_rate": "Run 3 false onset", "run3_mean_days_late": "Run 3 mean days late"})
    yr.index.name = "Year"
    show_years = sorted(set(worst_false.index) | set(worst_delay.index))
    t_year = table(yr.loc[show_years],
                   {"False onset": lambda x: pct(x, 1), "False onset, baseline": lambda x: pct(x, 1),
                    "Run 3 false onset": lambda x: pct(x, 1), "Mean delay (d)": lambda x: num(x, 1),
                    "Run 3 mean days late": lambda x: num(x, 1), "Median onset (days after May 1)": lambda x: num(x, 0)},
                   caption=f"The years with the most false onsets or the longest delays (full model, p ≥ {THR}); "
                           "all years are in figures/by_year.csv. Run 3 is the previous design (asked once, threshold tuned on the season cost, λ = 30 d).")

    seasons["fs_class"] = np.select([seasons["n_rows"] == 0, seasons["n_false_starts"] >= 2], ["no wet spell", "2 or more"],
                                    seasons["n_false_starts"].astype(str))

    def pattern_table(by, caption, order=None, rename=None, index_name=None):
        t = P.summarize(seasons, by)
        if order is not None:
            t = t.reindex([o for o in order if o in t.index])
        t = t.rename(index=rename or {})
        t.index.name = index_name or by
        t.columns = ["Woreda-years", "False onset", "Mean delay (d)", "Onsets declared after c = 7", "Confirmed only"]
        return table(t, {"Woreda-years": lambda x: f"{int(x):,}", "False onset": lambda x: pct(x, 1),
                         "Mean delay (d)": lambda x: num(x, 1), "Onsets declared after c = 7": lambda x: pct(x, 1),
                         "Confirmed only": lambda x: pct(x, 1)}, caption=caption)

    t_fs = pattern_table("fs_class", "By the number of distinct wet spells the rule is asked about before the true onset (false starts).",
                         order=["0", "1", "2 or more", "no wet spell"],
                         rename={"0": "none (first wet spell is the onset)", "no wet spell": "no wet spell all season"},
                         index_name="False starts before the onset")
    t_month = pattern_table("onset_month", "By the date of the true onset.", order=P.MONTHS + ["no onset"],
                            index_name="True onset")
    zt = P.summarize(seasons, "zone").sort_values("mean_delay_correct", ascending=False)
    slow_zones = zt.head(5)
    t_zone = pattern_table("zone", "By zone (sorted by mean delay).", order=list(zt.index), index_name="Zone")
    fs = P.summarize(seasons, "fs_class")
    mo = P.summarize(seasons, "onset_month")
    share_fs = float((seasons["n_false_starts"] > 0).mean())
    share_first = float((seasons["fs_class"] == "0").mean())  # first wet spell is the onset
    with_fs = seasons["n_false_starts"] > 0
    false_given_fs = float(seasons.loc[with_fs, "outcome_head"].eq("false").mean())
    reg = P.summarize(seasons, "region")

    # ---------------- feature effects
    cf0 = d["coefs"].xs(0, level="c")[F.GROUPS[G_FULL]]
    signs = np.sign(cf0)
    flips = [c for c in cf0.columns if (signs[c] > 0).any() and (signs[c] < 0).any()]
    top0 = cf0.mean().abs().sort_values(ascending=False).head(3).index.tolist()
    cf10 = d["coefs"].xs(10, level="c")[F.GROUPS[G_FULL]].mean().abs().sort_values(ascending=False).head(3).index.tolist()

    final = d["final"]
    bw = d["by_woreda"]
    defined = bw["BSS_vs_EE"].notna()
    n_undef = int((~defined).sum())
    n_pos_bss = (bw.loc[defined, "BSS_vs_EE"] > 0).mean()
    n_pos_gain = (bw.loc[defined, "AIFS_gain"] > 0).mean()
    med_bss = float(bw.loc[defined, "BSS_vs_EE"].median())
    ap = d["aifs_period"]
    t_ap = table(ap, {c: (lambda x: pct(x, 1)) if c.startswith("False") else (lambda x: num(x, 3)) for c in ap.columns},
                 caption="AIFS gain split by the years AIFS ENS was trained on (ERA5 1979–2017, IFS analyses 2016–2023). "
                         "2024 is a single season, so its numbers are noisy.")
    rq = d["reask"]
    no_wet = rows_info.get("n_woreda_years_no_wet_spell", 0)
    by_c = rows_info["rows_by_c"]
    # A spell can enter after c = 0 only if wet-spell days may be dry (not under the ROMP rule).
    rows_entry = (f"At c = 0..5 the rows are the same {by_c['0']:,} first asks. At c = 6 blocked wet spells appear "
                  "when an earlier spell dies, and from c = 7" if by_c["6"] > by_c["5"] else
                  f"At c = 0..6 the rows are the same {by_c['0']:,} first asks: every wet spell is first asked at c = 0, "
                  "because the dry spell that ends an earlier spell also lies in the watch window of any later one. From c = 7")
    on = seasons["true_onset"] >= 0
    may1 = float((seasons.loc[on, "true_onset"] == 0).mean())

    run3_txt = ""
    if r3:
        run3_txt = (f"Run 3 (retrained under the same onset rule), which asked each wet spell once with a threshold tuned on a season cost, had {pct(r3['false_onset_rate'], 1)} false onsets "
                    f"and was {num(r3['mean_days_late'], 1)} days late on average (MAE {num(r3['MAE_days'], 1)} d)"
                    + (f"; its PSS-tuned rule had {pct(r3p['false_onset_rate'], 1)} false onsets but was {num(r3p['mean_days_late'], 1)} days late" if r3p else "")
                    + ".")

    thr_list = "; ".join(f"p ≥ {t}: {pct(sr[f'{G_FULL}@{t}']['false_onset_rate'], 1)} false onsets, "
                         f"{num(sr[f'{G_FULL}@{t}']['mean_delay_correct'], 1)} d delay" for t in C.FIXED_THRESHOLDS)
    fa = d["first_ask"]
    summaries = [(f"outputs/analysis/{k}/SUMMARY.md", lab) for k, lab in
                 (("delay_new", "this run"), ("lateness_old", "run 3, the previous design"))
                 if (C.ROOT / "outputs" / "analysis" / k / "SUMMARY.md").exists()]
    analysis_txt = ("<p>A deeper look at these patterns (rainfall anomalies, ENSO, forecast errors, and how run 3's late seasons fare "
                    "under the new rule) is in " + " and ".join(f"<code>{f}</code> ({lab})" for f, lab in summaries) + ".</p>") if summaries else ""
    n_flip = {0: "none", 1: "one", 2: "two", 3: "three"}

    body = f"""
<header>
  <p class="eyebrow">Rainy-season onset · Amhara &amp; Oromia woredas</p>
  <h1>Onset stopping rule with checkpoints: model and verification report</h1>
  <p class="lede">A woreda-level system that declares the start of the main rains, decided on the day after each wet spell.
  It now re-asks each wet spell as clean days accumulate (checkpoints c = 0..{C.MAX_CHECKPOINT}), declares onset as soon as a calibrated
  probability reaches a fixed threshold, and otherwise declares it once the observations alone rule out a 7-day dry spell
  (after {num(s_conf['mean_delay_correct'], 1)} clean days on average). Declared dates are therefore never late.
  At p ≥ {THR} it cuts false onsets from {pct(s_base['false_onset_rate'])} to {pct(s_head['false_onset_rate'])} of woreda-years,
  and declares the true onset a mean {num(s_head['mean_delay_correct'], 1)} days after the earliest possible call.</p>
  <p class="meta">Run 4 · leave-one-year-out cross-validation, 2000–2024 · {n_pc} woredas · generated {date.today().isoformat()}</p>
</header>

{tiles}

<section>
<h2>1. Summary</h2>
<ul>
  <li><b>Lateness is removed by design.</b> A wet spell is asked again on every day its watch window stays clean, the question always goes to the
  earliest wet spell that could still be the onset, and an onset is confirmed by observation as soon as no 7-day dry spell can still fit in its
  watch window (15 to {C.CHECK_DAYS} clean days; {num(s_conf['mean_delay_correct'], 1)} on average).
  So a declaration is either the true onset or an earlier false start: never a later wet spell. What remains of lateness is <b>decision delay</b>,
  the number of clean days the rule waits before declaring the true onset.</li>
  <li><b>Headline rule (full model, p ≥ {THR}):</b> false onsets in {pct(s_head['false_onset_rate'], 1)} of woreda-years{f" (95% CI {ci_txt(f'false_onset_rate[{HEAD}]', lambda x: pct(x, 1))})" if ci else ""},
  against {pct(s_base['false_onset_rate'], 1)} for the wet-spell baseline. The true onset is declared at c = 0 in {pct(s_head['declared_by_c0'])} of onset years,
  within a week in {pct(s_head['declared_by_c7'])}, and after a mean delay of {num(s_head['mean_delay_correct'], 1)} days (median {num(s_head['median_delay_correct'], 0)}).
  The mean onset-date error falls from {num(s_base['MAE_days'], 1)} to {num(s_head['MAE_days'], 1)} days, and all of it comes from false onsets. {run3_txt}</li>
  <li><b>Thresholds are fixed probabilities, not tuned.</b> Each checkpoint c = 0..{C.POOLED_TAIL_FROM - 1} has its own isotonic-calibrated model, and
  c = {C.POOLED_TAIL_FROM}–{C.MAX_CHECKPOINT} share one. At every checkpoint the mean forecast is within {num(100 * max(dev_own, dev_tail), 1)} percentage points of the share of rows
  that are the onset ({num(100 * dev_own, 1)} for c = 0..{C.POOLED_TAIL_FROM - 1}), so a fixed θ means about the same whenever it is applied.
  Raising the threshold trades false onsets for delay: {thr_list}.</li>
  <li><b>Re-asking cuts delay but adds false onsets.</b> At p ≥ {THR}, asking each wet spell only once (then waiting for confirmation by observation) gives
  {pct(s_once['false_onset_rate'], 1)} false onsets, but {pct(s_once['backstop_rate'])} of onsets then wait for confirmation and the mean delay is {num(s_once['mean_delay_correct'], 1)} days.
  Re-asking gives a false start many chances to cross the threshold. Compared at equal false-onset rates the two are close: at most 5% false onsets the least mean delay is
  {num(rq[('model', 0.05)], 1)} days re-asking vs {num(rq[('model_once', 0.05)], 1)} asking once, and at most 10% it is {num(rq[('model', 0.10)], 1)} vs {num(rq[('model_once', 0.10)], 1)} (Section 5.5).</li>
  <li><b>AIFS adds skill, most of it after the first ask.</b> At c = 0 the full model's BSS is {num(c0[G_FULL]['BSS_vs_always_yes'], 2)} against {num(c0[G_CLIMO]['BSS_vs_always_yes'], 2)} for climatology alone
  (AUC {num(c0[G_FULL]['AUC'], 2)} vs {num(c0[G_CLIMO]['AUC'], 2)}). Realtime antecedent observations add nothing at c = 0, but the banked watch days help from c = 3 on.
  At c = 7 the full model reaches BSS {num(prob['c=7'][G_FULL]['BSS_vs_always_yes'], 2)} (AUC {num(prob['c=7'][G_FULL]['AUC'], 2)}).</li>
  <li><b>It beats an evolving-expectations baseline (Section 5.3).</b> Following Aitken et al. (2026), skill is also measured against static climatology,
  which ignores that onset has not yet happened, and against an evolving-expectations (EE) climatology, which knows it. EE alone has BSS {num(bk('c=0', 'EE_c', 'BSS_vs_static'), 2)}
  against static climatology at c = 0, so most of the gain over a static reference is the EE update. The full model beats EE at every checkpoint:
  BSS {bk_ci('c=0', G_FULL)} at c = 0 and {bk_ci('c=10', G_FULL)} at c = 10. EE as a model input instead of the static climatology was tried and did slightly worse.</li>
  <li><b>Where it still goes wrong (Section 6).</b> False onsets come only from the {pct(share_fs)} of woreda-years with a false start before the onset; in those
  the rule accepts a false start {pct(false_given_fs)} of the time. They cluster in a few years ({", ".join(str(y) for y in worst_false.index[:3])}).
  Delay concentrates on onsets on May 1 itself ({num(mo.loc['May 1', 'mean_delay_correct'], 1)} d), in a few years ({", ".join(str(y) for y in worst_delay.index[:3])}),
  and in the eastern zones ({", ".join(slow_zones.index[:3])}).</li>
</ul>
</section>

<section>
<h2>2. Problem, onset definition and the rule</h2>
<p><b>Onset</b> on day <i>t</i> means two things hold:</p>
<ul>
  <li><b>Wet spell:</b> each of days <i>t</i>..<i>t</i>+2 has at least {C.WET_DAY_MM:.0f} mm and together they total
  more than {C.WET_SPELL_MM:.0f} mm (the ROMP observed-onset rule).</li>
  <li><b>No dry spell after it:</b> the {C.CHECK_DAYS}-day watch window <i>t</i>+3..<i>t</i>+23 contains no run of
  {C.DRY_SPELL_DAYS} consecutive dry days (less than {C.DRY_DAY_MM:.0f} mm each).</li>
</ul>
<p>The <b>true onset</b> T* of a woreda-year is the first day between May 1 and Aug 31 that meets both conditions.</p>
<p><b>How the rule decides.</b> Decisions are made on decision days <i>D</i>, using CHIRPS observed up to <i>D</i>−1 and the latest AIFS forecast.</p>
<ul>
  <li><b>Checkpoints.</b> A wet spell is first asked on <i>D</i> = <i>t</i>+3 (checkpoint c = 0), the day after it ends. If the next days stay free of a
  7-day dry spell it is <i>alive</i> and is asked again on <i>D</i> = <i>t</i>+3+c: c watch days are then banked (observed) and only the remaining {C.CHECK_DAYS}−c are forecast.
  A spell dies as soon as a 7-day dry spell has been observed in its window, which can happen from c = 7.</li>
  <li><b>Earliest spell first.</b> On each day only the earliest alive wet spell is asked. A later spell cannot be declared while an earlier one
  might still turn out to be the onset.</li>
  <li><b>Declaration.</b> The rule declares onset at the first ask whose calibrated probability reaches the threshold θ, and stops.</li>
  <li><b>Confirmation by observation.</b> If the rule has not declared, the onset is confirmed as soon as the observed days alone settle it:
  with c clean days observed, of which the last <i>k</i> are dry, a 7-day dry spell can still fit only if <i>k</i> + ({C.CHECK_DAYS} − c) ≥ {C.DRY_SPELL_DAYS}.
  Once that fails (c ≥ 15 + <i>k</i>; at the latest c = {C.CHECK_DAYS}, when the whole window is observed) the spell is certain to be the onset,
  because every earlier spell has already failed. This takes {num(s_conf['mean_delay_correct'], 1)} clean days on average.</li>
</ul>
<p>Because the question always concerns a spell on or before T*, a declared date is either T* (exact) or earlier (a <b>false onset</b>).
The cost of waiting is the <b>decision delay</b>: the checkpoint c at which T* is declared, i.e. days after T*+3, the earliest possible call.
The <b>wet-spell baseline</b> declares the first wet spell at c = 0; <b>observation-only</b> rules wait for k clean days (or for confirmation, if sooner);
waiting for <b>confirmation by observation</b> alone has no false onsets and a mean delay of {num(s_conf['mean_delay_correct'], 1)} days.</p>
</section>

<section>
<h2>3. Data</h2>
<table>
<thead><tr><th class="l">Source</th><th class="l">Use</th><th class="l">Details</th></tr></thead>
<tbody>
<tr><th class="l">CHIRPS v3.0 daily</th><td class="l">Labels, climatology, realtime observations</td>
<td class="l">0.25° grid (CDO remapcon), 1998–2026 (2026 to Nov 30; Mar 1–Oct 31 of each year is used). Aggregated to woredas using the area of each
grid cell inside the woreda. On a check of large woredas, this agrees with a cell-centre mask at r ≈ 0.997–0.998. A woreda averages about 4 cells.</td></tr>
<tr><th class="l">AIFS ENS reforecasts</th><td class="l">Forecast features</td>
<td class="l">Already aggregated to woredas. 30 inits per year (May 1–Aug 25; at most 6 days apart), 25 members, leads 0–30 days, 2000–2024.</td></tr>
<tr><th class="l">Woreda shapefile</th><td class="l">Spatial units</td>
<td class="l">{n_shp} woredas in 19 complete Amhara and Oromia zones (<code>adm3_pcode</code>): the operational target region,
on the OCHA COD-AB Ethiopia 2021 edition. The AIFS file was aggregated with the same boundaries. <b>{n_pc} woredas</b> appear in both, and only those are modelled.</td></tr>
</tbody></table>
<p><b>AIFS lead alignment.</b> {"Lead <i>L</i> correlates best with CHIRPS on calendar day init+<i>L</i> at every lead, so lead 0 is the init day itself." if lead_best else "The best-matching offset varies by lead; see the table."}</p>
{t_lead}
<p><b>AIFS drizzle.</b> Pooled over all woredas, years and leads 0–20, {pct(d['drizzle']['aifs'])} of AIFS member-days fall below 1 mm,
against {pct(d['drizzle']['chirps'])} of CHIRPS days.
Forecast dry days use the same 1 mm threshold as the onset definition, with no bias correction.</p>
</section>

<section>
<h2>4. Method</h2>
<h3>Decision rows</h3>
<ul>
  <li>Each woreda-year contributes one row for every decision day on which some wet spell is still alive, so it has many rows. A row is the earliest
  alive wet spell on that day and its checkpoint. A false start gives <i>y</i> = 0 rows on every day it is alive; once observation kills it, the next
  alive spell takes over. Rows stop on the day observation
  settles the true onset, so every row's spell is on or before T*, its outcome is still uncertain, and the target is simply <i>y</i> = 1 if the spell is T*.</li>
  <li>That gives {rows_info['n_rows']:,} rows in {rows_info['n_woreda_years']:,} woreda-years (2000–2024); {pct(rows_info['base_rate_all'], 1)} of them ask about the true onset.
  {f"The other {no_wet} woreda-years had no wet spell at all; the stopping-rule scores count them as correct silences. " if no_wet else ""}Rows are built only from what is observable on <i>D</i>, so they are the cases an operational system would meet.</li>
  <li>{rows_entry}
  spells drop out as dry spells are observed; the survivors are increasingly likely to be the onset. From c = 15 most true onsets are settled by observation,
  so the last checkpoints hold mainly spells with a dry run in progress, and the share that are the onset falls again.</li>
</ul>
{t_rows}
<h3>Timing and AIFS pairing</h3>
<ul>
  <li>CHIRPS up to <i>D</i>−1 is assumed available on decision day <i>D</i> (no data delay).</li>
  <li>The forecast part of the watch window, <i>D</i>..<i>t</i>+23 ({C.CHECK_DAYS}−c days), comes from the latest AIFS init on or before <i>D</i>
  (leads age..age+20−c; never beyond lead 30). Each member's forecast is spliced onto the observed banked days, so a dry run that starts in the observations and continues in the forecast counts in full.</li>
</ul>
<h3>Features</h3>
{t_feats}
<h3>Model, calibration and validation</h3>
<ul>
  <li><b>One model per checkpoint:</b> standardized features, then an L2 logistic regression pooled across woredas, fitted separately for each c = 0..{C.POOLED_TAIL_FROM - 1}
  on the rows at that checkpoint. Checkpoints {C.POOLED_TAIL_FROM}–{C.MAX_CHECKPOINT} have few rows ({sum(int(rows_info['rows_by_c'].get(str(k), 0)) for k in range(C.POOLED_TAIL_FROM, C.MAX_CHECKPOINT + 1)):,} in all) and share one model.
  There an unsettled spell fails only if its trailing dry run continues for the next 7 − <i>k</i> days, so that model uses only the inputs whose meaning does not change
  with the forecast horizon ({", ".join(f"<code>{k}</code>" for k in F.TAIL_FEATURES)}, as far as each feature set has them) plus one indicator per checkpoint.
  With all inputs and a linear checkpoint term it over-forecast at c = {C.MAX_CHECKPOINT} (mean p 0.45 against an onset share of 0.24).
  A single model pooled over all checkpoints was tried first: dominated by the many late-checkpoint rows, it ranked the c = 0 cases worse than climatology alone.</li>
  <li><b>Calibration:</b> isotonic, with <code>CalibratedClassifierCV</code> over {C.CAL_FOLDS} year-grouped folds, so probabilities can be read against fixed thresholds.
  No threshold is tuned: θ ∈ {{{", ".join(str(t) for t in C.FIXED_THRESHOLDS)}}} are fixed in advance, with θ = {THR} as the headline.</li>
  <li><b>Validation:</b> leave-one-year-out cross-validation over 2000–2024. Climatology for a row from year <i>y</i> leaves out both <i>y</i> and the test year. The EE baseline uses the decision rows of every CHIRPS year 1998–2026 (no AIFS needed).</li>
  <li><b>Operational model:</b> the same per-checkpoint models fitted on all years ({final['calibration']} calibration, {len(final['features'])} features;
  the c = {C.POOLED_TAIL_FROM}–{C.MAX_CHECKPOINT} model uses {len(final['model'].tail_cols)} of them plus checkpoint indicators).</li>
</ul>
</section>

<section>
<h2>5. Results</h2>
<h3>5.1 Skill at the first ask (c = 0)</h3>
{t_c0}
<p>The always-yes reference is the wet-spell baseline, whose Brier score is the share of first asks that are not the onset. The climatology reference
forecasts the training years' share of onsets among the rows at the same checkpoint. Bold marks the best value in each row.</p>
{figure("roc_c0.png", "ROC curves at c = 0", "ROC curves at c = 0. The wet-spell baseline is the single point (1, 1): it accepts every first ask.")}
<h3>5.2 Skill at re-asks (c = 3, 7, 10)</h3>
{t_by_c}
{figure("reliability_by_c.png", "Reliability diagrams by checkpoint", "Reliability on the rows at each checkpoint. Each checkpoint has its own calibration, so the curves should follow the diagonal.")}
<details><summary>Calibration at every checkpoint, and reliability at c = 15–20</summary>
{t_cal}
{figure("reliability_tail.png", "Reliability at the last checkpoints", f"Reliability at c = 15–20, where most onsets are already settled by observation and the remaining rows mostly have a dry run in progress. "
        f"c = 15–17 have their own models; c = {C.POOLED_TAIL_FROM}–{C.MAX_CHECKPOINT} share one. Few rows, so 5 bins.")}
</details>
{figure("p_by_checkpoint.png", "Forecast probability by checkpoint", f"Full model forecasts for the asked spell, by checkpoint: true onsets (y = 1) and false starts (y = 0). Median and interquartile band; the dashed line is p = {THR}.")}

<h3>5.3 Against static and evolving-expectations climatology</h3>
<p>Aitken et al. (2026, arXiv:2603.07893) argue that a forecast should be judged against what users already know without it. For onset, that means an
<b>evolving-expectations (EE)</b> climatology that conditions on onset not having happened yet, rather than a <b>static</b> climatology that does not.
Both are adapted here to the question each row asks (is this spell the onset?), from CHIRPS 1998–2026 leaving out the row's year, with ±15-day smoothing:</p>
<ul>
  <li><b>Static:</b> onsets as a share of all new wet spells near day t (first day of a run of wet-spell days), including those after that year's onset.
  Late in the season it assumes onset has probably happened already, so its mean forecast is {pct(bk('c=0', 'static', 'mean_p'))} at c = 0 against an onset share of {pct(bk('c=0', 'static', 'base_rate'))}.</li>
  <li><b>EE:</b> the onset share of the other years' decision rows at the same checkpoint near day t. A row is asked only once every earlier spell has visibly failed,
  so EE knows that onset has not happened before t and, at c &gt; 0, that the spell is still alive. It is uncalibrated, as in the paper.</li>
</ul>
<p>The paper's criterion for dissemination is beating EE, not beating zero.</p>
{t_base}
{ee_txt}
{figure("baseline_skill.png", "Skill against static and EE climatology", "Brier score (A), skill against static climatology (B) and against the EE climatology (C), by checkpoint.")}
{figure("baseline_by_year.png", "Skill against static and EE climatology by year", "Skill against static climatology (A) and against EE (B) by year, at c = 0.")}

<h3>5.4 Stopping rule at fixed thresholds</h3>
{t_sr}
{figure("stopping_rule_outcomes.png", "Stopping-rule outcomes",
        "Outcome of each rule per woreda-year: a false onset, or the true onset declared by the rule at c = 0 or after 1–7 or 8–20 banked clean days, "
        "or confirmed by observation (c = 15–21).")}
{figure("tradeoff.png", "Trade-off between false onsets and delay",
        "Each curve sweeps a fixed threshold over the pooled leave-one-year-out predictions; markers show θ = 0.5..0.9 for the full model. "
        "Lower and further left is better. The grey curve is the observation-only rule (wait k clean days, then declare the earliest alive spell). "
        "Delay is averaged over all woreda-years here, counting 0 for false onsets and years without onset.")}
{figure("delay_hist.png", "Distribution of decision delay", "Checkpoint at which the true onset is declared, as a share of onset woreda-years: by the rule, or (light) confirmed by observation.")}
{t_ci}

<h3>5.5 What re-asking buys</h3>
{figure("reask_value.png", "Value of re-asking",
        "Full model re-asked at every checkpoint (solid) vs each wet spell asked once and then left to confirmation by observation (dashed), and the run 3 design "
        "(asked once, no confirmation; dates can be late). Lower and further left is better.")}
<p>At the same threshold, re-asking produces more false onsets, because a false start that stays clean is asked again every day and needs to cross θ only once.
But it rarely leaves an onset waiting for confirmation. Compared at equal false-onset rates the gain is modest: holding false onsets to at most 5%, the least mean delay
of correct declarations is {num(rq[('model', 0.05)], 1)} days when re-asking and {num(rq[('model_once', 0.05)], 1)} days when asking once; at most 10%, {num(rq[('model', 0.10)], 1)} vs {num(rq[('model_once', 0.10)], 1)} days.
Either way the speed comes from the model's calls, not from confirmation by observation: at p ≥ {THR} the re-asking rule declares the true onset a mean
{num(s_head['mean_lead_vs_confirmation'], 1)} days before observation alone would settle it, and leaves {pct(s_head['backstop_rate'], 1)} of onsets to confirmation
(asking once: {num(s_once['mean_lead_vs_confirmation'], 1)} days, {pct(s_once['backstop_rate'], 1)}).</p>
{t_pb}
<p class="note"><b>A fixed threshold is not a guaranteed precision.</b> Calibration holds on average over all rows at a checkpoint, but a call made just after
earlier rejections is a selected case: the spell had to fall short before crossing the line. Calls made at {low_band} are correct only {pct(float(pb.loc[low_band, 'Share correct']), 0)}
of the time at p ≥ {THR}. The season-level precision of the rule ({pct(s_head['precision'], 0)}) is what a user experiences.</p>

<h3>5.6 Spatial skill and delay</h3>
{figure("maps.png", "Maps", f"Left: per-woreda BSS of the full model at c = 0 against the EE climatology of §5.3 (median {num(med_bss, 2)}; positive in {pct(n_pos_bss)} of woredas). "
        f"Middle: change in that BSS from adding AIFS (positive in {pct(n_pos_gain)}). Right: mean decision delay of correctly declared onsets at p ≥ {THR}. "
        + (f"Hatched: {n_undef} woredas where every c = 0 row was the onset. EE learns a near-certain yes there, so its Brier score is close to zero "
           "and BSS is not shown. " if n_undef else "")
        + "Each woreda has about 30 first asks, so values near zero are within noise.")}

<h3>5.7 Model coefficients</h3>
{figure("coefficients.png", "Coefficient plot", "Standardized coefficients of the full model at c = 0 and c = 10, across CV folds.")}
<p class="note">The largest coefficients are {", ".join(f"<code>{c}</code>" for c in top0)} at c = 0 and {", ".join(f"<code>{c}</code>" for c in cf10)} at c = 10.
The AIFS features are strongly collinear (correlations up to 0.97 at c = 0), so the L2 penalty shares weight between them and some take the opposite sign
to their own relationship with onset; for c ≥ 14 the week-1 and whole-window rain features are the same number. {n_flip.get(len(flips), len(flips)).capitalize()} {"feature changes" if len(flips) == 1 else "features change"} sign between folds at c = 0{(" (" + ", ".join(f"<code>{f}</code>" for f in flips) + ")") if flips else ""}.
The calibrated probabilities are unaffected, but no single coefficient should be read as the effect of one predictor on its own.</p>
</section>

<section>
<h2>6. Where delay and false onsets remain</h2>
<p>With dates never late, two failure modes are left: a false onset (declaring a false start) and a long decision delay. Both are uneven across years, onset types and zones.</p>
{figure("by_year.png", "By year", f"False-onset rate (top) and mean decision delay of correctly declared onsets (bottom) by year, full model at p ≥ {THR}.")}
{t_year}
<ul>
  <li><b>False onsets need a false start.</b> In the {pct(share_first)} of woreda-years whose first wet spell is the onset there is nothing to get wrong except delay
  ({num(fs.loc['0', 'mean_delay_correct'], 1)} d mean; {pct(float(fs.loc['0', 'share_onsets_declared_after_c7']), 1)} declared after c = 7). With one or more false starts
  the rule accepts one in {pct(false_given_fs)} of cases, typically about {num(s_head['mean_days_early_false'], 0)} days before the true onset.</li>
  <li><b>Early onsets wait, late onsets fail.</b> Onsets in May wait longest ({num(mo.loc['May 1', 'mean_delay_correct'], 1)} d for May 1, {num(mo.loc['May 2–31', 'mean_delay_correct'], 1)} d for later May).
  Early-season wet spells often fail, so the model is less sure of them: at its first ask, a true onset on May 1 gets a median probability of {num(fa.loc['May 1', 'median'], 2)}
  ({pct(fa.loc['May 1', 'below'])} below {THR}), against {num(fa.loc['June', 'median'], 2)} for a June onset ({pct(fa.loc['June', 'below'])} below).
  Onsets in June–August are declared almost at once, but by then an earlier false start has often been accepted
  ({pct(float(mo.loc['June', 'false_onset_rate']))} of June-onset and {pct(float(mo.loc['July', 'false_onset_rate']))} of July-onset woreda-years).</li>
  <li><b>May 1 onsets are partly a window artefact.</b> {pct(may1)} of onset woreda-years have T* on May 1, the first day searched, and in {pct(d['april_given_may1'])} of these
  the onset criteria were already met on some day between Apr 16 and 30: the rains had begun before the window opened.</li>
  <li><b>Regions.</b> Amhara has more delay ({num(reg.loc['Amhara', 'mean_delay_correct'], 1)} d vs {num(reg.loc['Oromia', 'mean_delay_correct'], 1)} d in Oromia) and Oromia more false onsets
  ({pct(float(reg.loc['Oromia', 'false_onset_rate']), 1)} vs {pct(float(reg.loc['Amhara', 'false_onset_rate']), 1)}). The slowest zones are {", ".join(f"{z} ({num(v, 1)} d)" for z, v in slow_zones['mean_delay_correct'].items())}.</li>
</ul>
{t_fs}
{t_month}
<details><summary>All zones</summary>{t_zone}</details>
{analysis_txt}
</section>

<section>
<h2>7. Limitations</h2>
<ul>
  <li><b>Boundary vintage:</b> woredas follow the 2021 COD edition used operationally ({n_pc} of {n_shp} modelled). The current 2025 edition splits or redraws some of them (Shager City around Addis Ababa, expanded town woredas, the West Gojam split), so results do not map one-to-one onto 2025 boundaries.</li>
  <li><b>Coarse rainfall:</b> CHIRPS at 0.25° gives about 4 cells per woreda, which smooths out local dry spells.</li>
  <li><b>Data delay:</b> CHIRPS up to the day before the decision is assumed available; in practice preliminary CHIRPS arrives with a lag of a few days,
  which would add that lag to every decision.</li>
  <li><b>AIFS was trained on most of the test years.</b> AIFS ENS was trained on ERA5 for 1979–2017 and on IFS operational analyses for 2016–2023
  (ECMWF Newsletter 185, 2025). If these reforecasts come from that model, 24 of the 25 evaluation years lie inside its training data, which leave-one-year-out
  cross-validation cannot remove, so the AIFS gain is probably optimistic for operational use. Which AIFS ENS version produced the reforecasts is not recorded here.
  The split below shows the c = 0 gain shrinking after 2017, while the cut in false onsets holds up; 2024 alone is too short a test.</li>
  <li><b>Reforecasts vs operations:</b> reforecasts exist only on 30 fixed dates per year, so forecasts up to several days old are used; operational AIFS runs daily.</li>
  <li><b>AIFS lead 0 is too dry:</b> the init-day field is about 18% drier than lead 1 for the same calendar day (an upstream artefact, perhaps a partial first-day total).
  It enters the first forecast day of the {pct(float((d['base']['rows']['fcst_age'] == 0).mean()))} of rows whose decision day is an init day; <code>fcst_age</code> enters the model only linearly, so it cannot absorb this.</li>
  <li><b>Season window:</b> searching only from May 1 means {pct(may1)} of onset woreda-years have T* on May 1; in {pct(d['april_given_may1'])} of these the criteria were already met in the second half of April.</li>
  <li><b>Fixed thresholds across checkpoints:</b> the same θ applies at every checkpoint. Because re-asks are repeated chances, the season-level false-onset rate is
  higher than a per-row reading of θ suggests (Section 5.5).</li>
  <li><b>Correlated woredas:</b> woredas within a year are spatially correlated, so the year-block bootstrap (25 independent seasons) is the honest measure of uncertainty.{"" if ci else " The bootstrap is switched off in this run (<code>config.BOOTSTRAP</code>), so no confidence intervals are shown."}</li>
</ul>
{t_ap}
</section>

<section>
<h2>8. Reproduce</h2>
<pre>uv run stopping-rule-2 aggregate      # CHIRPS → woreda series
uv run stopping-rule-2 features       # decision rows + base arrays (~1 min)
sbatch scripts/run_cv.sbatch          # CV + final model + metrics + figures + this report (~2 min on 25 CPUs)
uv run pytest                         # onset definition, decision rows and settlement, splicing, leakage control and stopping-rule tests</pre>
<p>The CSV files behind every figure are in <code>outputs/figures/</code>, per-season outcomes of every rule in
<code>outputs/season_outcomes.parquet</code>, and all scores in <code>outputs/metrics.json</code>.</p>
</section>
"""
    return TEMPLATE.replace("{{BODY}}", body)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Onset stopping rule: model and verification report</title>
<style>
.viz-root, :root { color-scheme: light;
  --surface-1:#ffffff; --page:#f9f9f9; --ink:#191919; --ink2:#666666;
  --grid:#e7e7e7; --axis:#c2c2c2; --accent:#257de0; --border:rgba(11,11,11,0.10); --wash:#f2f2f2; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 40px 28px 80px; background:var(--surface-1); }
header { border-bottom:1px solid var(--grid); padding-bottom: 20px; margin-bottom: 24px; }
.eyebrow { color:var(--ink2); text-transform:uppercase; letter-spacing:.06em; font-size:12px; margin:0 0 6px; }
h1 { font-size: 28px; line-height:1.2; margin: 0 0 12px; font-weight: 650; }
.lede { font-size: 17px; color: var(--ink2); margin: 0 0 10px; max-width: 72ch; }
.meta { color: var(--ink2); font-size: 13px; margin:0; }
h2 { font-size: 20px; margin: 40px 0 12px; padding-top: 12px; border-top:1px solid var(--grid); font-weight:650; }
h3 { font-size: 16px; margin: 26px 0 8px; font-weight:650; }
p, li { max-width: 78ch; }
ul, ol { padding-left: 22px; }
li { margin: 4px 0; }
code { font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; background:var(--wash); padding:1px 4px; border-radius:4px; }
pre { font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background:var(--wash); padding:14px 16px; border-radius:8px; overflow-x:auto; }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 8px 0 8px; }
.tile { border:1px solid var(--border); border-radius:10px; padding:14px 16px; background:var(--surface-1); }
.tile .label { color:var(--ink2); font-size:13px; }
.tile .value { font-size: 32px; font-weight: 600; margin: 2px 0; }
.tile .sub { color:var(--ink2); font-size: 12.5px; }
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
.note { background:var(--wash); border-radius:8px; padding:10px 14px; }
@media print { body { background:#fff; } main { padding: 0; } details { display:block; } }
</style></head>
<body><main class="viz-root">{{BODY}}</main></body></html>
"""


def make_report(path=OUT / "report.html") -> str:
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    plots.make_all(oof)
    path.write_text(build(gather()), encoding="utf-8")
    return str(path)
