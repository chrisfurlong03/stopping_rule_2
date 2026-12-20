"""Rainy-season onset stopping rule (woreda-level dry-spell detector)."""

from __future__ import annotations

import argparse
import json
import os
import pickle


def _n_jobs(default=-1):
    return int(os.environ.get("SLURM_CPUS_PER_TASK", default))


def cmd_aggregate(args):
    from . import chirps

    df = chirps.aggregate()
    print(f"CHIRPS woreda series: {df.shape} -> saved")


def cmd_check_leads(args):
    from . import aifs, chirps

    print(aifs.check_lead_alignment(chirps.load_woreda_series()).round(3))


def cmd_features(args):
    from . import features

    base = features.build_base()
    r = base["rows"]
    wy = r.groupby(["year", "ip"]).ngroups
    print(f"{len(r)} decision rows in {wy} woreda-years; base rate {r.y.mean():.3f}")
    print(r.groupby("c")["y"].agg(["size", "mean"]).round(3).T.to_string())


def cmd_train(args):
    from . import config as C
    from . import features, model

    base = features.load_base()
    years = C.MODEL_YEARS if not args.years else [int(y) for y in args.years.split(",")]
    oof, info, coefs = model.cross_validate(base, years=years, n_jobs=_n_jobs())
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(C.OUTPUT_DIR / "oof_predictions.parquet")
    info.to_csv(C.OUTPUT_DIR / "cv_fold_info.csv", index=False)
    for g, df in coefs.items():
        df.to_csv(C.OUTPUT_DIR / f"coefficients_{g.replace('+', '_')}.csv")
    with open(C.OUTPUT_DIR / "run_config.json", "w") as f:
        json.dump({"design": "checkpoints", "max_checkpoint": C.MAX_CHECKPOINT,
                   "calibration": model.CAL_METHOD, "cal_folds": C.CAL_FOLDS,
                   "fixed_thresholds": list(C.FIXED_THRESHOLDS),
                   "headline_threshold": C.HEADLINE_THRESHOLD, "years": years}, f, indent=2)
    print(info.to_string(index=False))
    if not args.years:
        m = model.fit_final(base)
        cols = m.cols
        with open(C.OUTPUT_DIR / "final_model.pkl", "wb") as f:
            pickle.dump({"model": m, "calibration": model.CAL_METHOD, "features": cols,
                         "fixed_thresholds": list(C.FIXED_THRESHOLDS),
                         "headline_threshold": C.HEADLINE_THRESHOLD,
                         "max_checkpoint": C.MAX_CHECKPOINT,
                         "pcodes": list(base["pcodes"])}, f)
        print(f"final model: one {model.CAL_METHOD}-calibrated LR per checkpoint, {len(cols)} features")


def cmd_evaluate(args):
    import pandas as pd

    from . import config as C
    from . import evaluate as E
    from . import features as F

    oof = pd.read_parquet(C.OUTPUT_DIR / "oof_predictions.parquet")
    base = F.load_base()
    seasons = E.season_grid(base["ch"], oof["year"].unique())  # incl. woreda-years without a wet spell
    boot = C.BOOTSTRAP if args.bootstrap is None else args.bootstrap
    metrics, tables = E.evaluate_all(oof, seasons=seasons, ci=boot)
    if boot:
        metrics["bootstrap_95ci"] = E.bootstrap(oof, list(F.GROUPS), seasons=seasons).to_dict(
            orient="index")
    with open(C.OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    tables["tradeoff_curve"].to_csv(C.OUTPUT_DIR / "tradeoff_curve.csv", index=False)
    so = tables["season_outcomes"]
    so["pcode"] = base["pcodes"][so["ip"]]
    so.to_parquet(C.OUTPUT_DIR / "season_outcomes.parquet")
    pd.set_option("display.width", 200)
    for k, v in metrics["probabilistic"].items():
        print(f"\n== probabilistic, {k}")
        print(pd.DataFrame(v).drop([r for r in v[next(iter(v))] if r.startswith("at_")])
              .round(3).to_string())
    sr = pd.DataFrame(metrics["stopping_rule"]).T
    cols = ["false_onset_rate", "exact_date_rate", "mean_delay_correct", "mean_delay_days",
            "backstop_rate", "precision", "MAE_days"]
    print("\n== stopping rule")
    print(sr[cols].round(3).to_string())
    if "bootstrap_95ci" in metrics:
        print("\n== bootstrap 95% CI")
        print(pd.DataFrame(metrics["bootstrap_95ci"]).T.round(3).to_string())
    if not args.no_plots:
        from . import plots

        plots.make_all(oof)


def cmd_report(args):
    from . import report

    print(f"report -> {report.make_report()}")


def main() -> None:
    p = argparse.ArgumentParser(prog="stopping-rule-2", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("aggregate", help="aggregate CHIRPS to woredas")
    sub.add_parser("check-leads", help="verify AIFS lead/day alignment vs CHIRPS")
    sub.add_parser("features", help="build decision rows and base feature arrays")
    t = sub.add_parser("train", help="leave-one-year-out CV + final model")
    t.add_argument("--years", help="comma-separated subset of test years (smoke test)")
    e = sub.add_parser("evaluate", help="metrics + figures")
    e.add_argument("--bootstrap", action=argparse.BooleanOptionalAction, default=None,
                   help="year-block bootstrap CIs (default: config.BOOTSTRAP, currently off)")
    e.add_argument("--no-plots", action="store_true")
    sub.add_parser("report", help="HTML report from the evaluation outputs")
    a = sub.add_parser("all", help="aggregate, features, train, evaluate, report")
    a.set_defaults(years=None, bootstrap=None, no_plots=False)
    args = p.parse_args()
    if args.cmd == "all":
        for f in (cmd_aggregate, cmd_features, cmd_train, cmd_evaluate, cmd_report):
            f(args)
    else:
        {"aggregate": cmd_aggregate, "check-leads": cmd_check_leads, "features": cmd_features,
         "train": cmd_train, "evaluate": cmd_evaluate, "report": cmd_report}[args.cmd](args)
