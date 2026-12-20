# stopping-rule-2

Woreda-level rainy-season **onset stopping rule** for Amhara and Oromia, built from CHIRPS v3.0 and AIFS ENS reforecasts.

**Onset** on day *t* means two things hold:

- each of days t..t+2 has at least 1 mm and together they total more than 20 mm (the wet spell), and
- the following 21 days (t+3..t+23, the watch window) contain no 7-day dry spell, where a dry day has less than 1 mm.

The **true onset** T* of a woreda-year is the first day between May 1 and Aug 31 that meets both.

This is the observed-onset rule in [ROMP](https://github.com/bosup/ROMP) (`momp.stats.detect.detect_observed_onset`) with `wet_init = 1`, `wet_spell = 3`, `wet_threshold = 20`, `dry_spell = 7` and `dry_extent = 23`. Because the wet days cannot be dry, ROMP's `dry_extent = 23` checks exactly t+3..t+23. `tests/test_onset.py::test_matches_romp_reference` checks this. Runs 1–4 used "3-day total ≥ 20 mm" with no per-day test (run 4 is archived in `outputs/archive/run4_ask_reask/`). The season bounds are this project's own: ROMP sets its season in the config (its default `end_date` of Jul 31 plus `extend_end_day = 47`).

**How the rule works (run 4, checkpoints).** A wet spell is first asked on D = t+3 (checkpoint c = 0). While no 7-day dry spell has been observed in its watch window it stays alive and is asked again on D = t+3+c (c = 0..20), with c clean days banked and only the remaining 21−c days forecast. On each day only the earliest alive wet spell is asked. The rule declares onset at the first ask whose calibrated probability reaches a **fixed threshold** (0.5–0.9, headline 0.7; nothing is tuned).

**Confirmation by observation.** Observation settles a spell as soon as no 7-day dry spell can still fit in its watch window: trailing observed dry days + (21 − c) < 7, i.e. at c ≥ 15 + trailing dry days, and at the latest at c = 21, when the window is fully observed. Every earlier spell has failed by then, so the settled spell is T*. If the rule has not declared by that day, the onset is confirmed there (the backstop, at the season's `confirm_c`: 15–21, mean 15.5). A declared date is therefore either T* or an earlier false start, never late; the cost of waiting is the **decision delay** (the checkpoint c of the declaration, or `confirm_c` for a backstop).

The **baseline** rule declares the first wet spell at c = 0. Observation-only rules declare the earliest alive spell once it has banked k clean days, or at confirmation if that comes first; `confirm` waits only for confirmation. The **ask-once** comparator (`|once`) asks each wet spell only on its first row and leaves it to the backstop otherwise, which isolates the value of re-asking.

## Pipeline

```bash
uv run stopping-rule-2 aggregate     # CHIRPS grid -> woreda (area-weighted), data/processed/chirps_woreda.parquet
uv run stopping-rule-2 check-leads   # verify AIFS lead L == calendar day init+L
uv run stopping-rule-2 features      # decision rows + base arrays, data/processed/{decision_rows.parquet,base.npz} (~1 min)
sbatch scripts/run_cv.sbatch         # train (LOYO CV + final model), evaluate and report on slurm (~2 min)
uv run pytest
```

`train` and `evaluate` can also be run directly. They use `SLURM_CPUS_PER_TASK` workers, or all cores if that is not set. Use `train --years 2005,2015` for a quick smoke test, and `SR2_OUTPUT_DIR` to redirect all outputs.

## Data

| Source | Location | Notes |
|---|---|---|
| CHIRPS v3.0 daily, 0.25° | `data/CHIRPS/{1998..2026}.nc` (2026 to Nov 30) | Aggregated to the woredas in `data/woreda_shapefile/`, weighted by the area of each cell that falls inside the woreda |
| AIFS ENS reforecasts | `data/aifs_ens_direct/ens_woreda_{2000..2024}.npz` (`config.AIFS_DIR`; copied from `/net/monsoon/cfurlong/stopping_rule2_variants/v1_aifs_ens_direct`, which compute nodes no longer mount) | Already woreda-aggregated: 30 inits/yr (May 1–Aug 25), 25 members, leads 0–30, 2000–2024 |

The shapefile is the operational target region: **345 woredas** in 19 complete Amhara and Oromia zones, on the OCHA COD-AB Ethiopia **2021 edition** (`version v03`). The AIFS file was aggregated with the same boundaries, so all 345 woredas are modelled. The previous shapefile (2025 edition, 346 woredas, 326 shared with AIFS) is archived; see [`misc/ethiopia_woreda_boundaries.md`](misc/ethiopia_woreda_boundaries.md) for the comparison.

## Design

- **Decision rows** (`features.decision_rows`): each woreda-year contributes one row for each decision day D on which some wet spell is still alive, so it has many rows (about 18 on average). A row is the earliest alive wet spell t on D and its checkpoint c = D − t − 3. A false start therefore gives y = 0 rows on every day it is alive; once observation kills it, the next alive spell takes over. Rows stop on the day observation settles T* (each row carries the season's `confirm_c`), so every row has t ≤ T*, the target is y = 1 iff t = T*, and no row is already settled. Rows use only what is observable on D. 159,001 rows in 8,603 woreda-years. The 10,636 asks at c = 0 are 81% onsets. From c = 15 on most onsets are settled, so the few remaining rows are spells with a dry run at the end of their banked days: 2,743 rows at c = 15 (79% onsets) and 156 at c = 20 (25%).
- **AIFS pairing:** each decision day uses the latest init on or before D. The unobserved rest of the watch window, D..t+23 (21 − c days), maps to leads age..age+20−c (never beyond lead 30). Each member is spliced onto the observed banked days, so a dry run that starts in the observations and continues in the forecast counts in full.
- **Features:**

  | Group | Features | Source |
  |---|---|---|
  | Climatology | `clim_logit_success_c`: P(criteria met \| wet spell near t, still alive at checkpoint c) | all wet spells of the other CHIRPS years, ±15 days |
  | | `clim_logit_dry7`: P(7-day dry spell in t+3..t+23) | |
  | | `clim_log_rain21`: mean rainfall in t+3..t+23 | |
  | | `d_idx`: candidate day as days since May 1 (a calendar term, kept in this group) | |
  | Realtime observations | `rain14_z`, `rain30_z`: rainfall anomalies over t−14..t−1 and t−30..t−1 | CHIRPS before the wet spell |
  | | `std_z`: season-to-date (from Apr 1) anomaly; `dry14`: dry days in t−14..t−1 | |
  | | `watch_log_rain`, `watch_trailing_dry`, `watch_max_dry`: rain, trailing dry run and longest dry run over the banked days t+3..D−1 | CHIRPS in the watch window |
  | AIFS forecast | `ens_logit_dry7`: share of members whose spliced window has a 7-day dry spell; `ens_mean_maxdry`: its ensemble-mean longest dry run | banked days + forecast D..t+23 |
  | | `ens_dryfrac`, `ens_log_rain_rem`, `ens_log_rain_wk1`: dry-day share and mean daily rain of the forecast part, and of its first week | |
  | | `fcst_age` | |

  Forecast dry days use the same 1 mm threshold as the onset definition, with no bias correction.
- **Evolving-expectations (EE) climatology: a baseline, not an input** (Aitken et al. 2026, arXiv:2603.07893). EE is the onset share of the other CHIRPS years' decision rows at the same checkpoint near t (`Climatology.p_ee_c`, from `features.climatology_rows`, the rows of every CHIRPS year 1998–2026; no AIFS needed). A row is asked only once every earlier spell has visibly failed, so EE knows that onset has not happened before t. It was tried as the model input for `clim_logit_success_c`, together with an EE `clim_logit_dry7` (P(dry spell | T* ≥ t)), and did slightly worse (run archived as `outputs/archive/run4_romp_ee_clim/`, job 2421756, compared with `outputs/archive/run4_romp_static_clim/`; both runs used CHIRPS through 2025 and had the bootstrap on, so the CIs below come from those archived runs, not the current outputs). At c = 0 the BS rose by 0.0015 for the climo model (paired year-block CI 0.0002–0.0029) and by 0.0008 for the full model (CI −0.0002 to 0.0020), and false onsets at θ = 0.7 went from 11.5% to 11.9% (CI of the change +0.2 to +0.8 points). EE rests on about one first ask per woreda-year, against every wet-spell day for the static input (median 16 vs 127 cases per estimate). Also, the model already learns the EE condition, because it is trained and calibrated only on rows asked before onset.
- **No leakage:** climatology for a row from year y excludes both y and the held-out test year.
- **Model:** StandardScaler → L2 logistic regression, pooled across woredas, wrapped in `CalibratedClassifierCV` (isotonic, 5 year-grouped folds) so fixed thresholds are meaningful at every checkpoint. One model per checkpoint for c = 0..17; c = 18..20 have only about 1,100 rows between them and share one model (`config.POOLED_TAIL_FROM`). There an unsettled spell fails only if its trailing dry run continues for the next 7 − k days, so the shared model uses only the inputs whose meaning does not change with the forecast horizon (`features.TAIL_FEATURES`: `clim_logit_dry7`, `d_idx`, `watch_trailing_dry`, `ens_logit_dry7`, as far as each feature set has them) plus checkpoint indicators. With all inputs and a linear c term it over-forecast at c = 20 (mean p 0.45 vs an onset share of 0.24, run 4); now the mean forecast is within 3.7 points of the onset share at every checkpoint (0.5 for c = 0..17). No rule declares at c ≥ 18, so this changes no stopping-rule result (`outputs/experiments/tail_fix/`). Evaluated with **leave-one-year-out** CV over 2000–2024, with three feature-set ablations (climo / climo+obs / climo+obs+AIFS). A single model pooled over all checkpoints ranked the c = 0 cases worse than climatology alone.
- **Stopping rule:** declare at the first row (in D order) with p ≥ θ for θ in `config.FIXED_THRESHOLDS` (headline `config.HEADLINE_THRESHOLD` = 0.7); otherwise T* is confirmed by observation at `confirm_c`. Comparators: the wet-spell baseline, observation-only "wait k clean days" (`config.WAIT_DAYS`), `confirm`, and ask-once (`{group}@{θ}|once`). Ask-once replaces the earlier "c = 0 only" comparator because under the run 4 definition 63 true onsets were first asked at c = 6, after an earlier alive spell blocked them. Under the ROMP-aligned definition every true onset is first asked at c = 0, so the two comparators now coincide for true onsets.
- **Verification:** probabilistic scores on the rows at c = 0 (main) and separately at c = 3, 7 and 10 (`config.REPORT_CHECKPOINTS`), including skill against static climatology and against the EE climatology (the paper's criterion for dissemination: beat EE, not zero; `evaluate.baseline_skill`). Static climatology is onsets as a share of all new wet spells near t, including those after that year's onset, so it ignores that onset has not happened yet; stopping-rule scores over all 8,625 woreda-years, including 22 with no wet spell at all, which count as no-onset seasons in which nothing is declared (false-onset rate, decision delay, share declared by c = 0/3/7/10/20, backstop rate, precision of calls, onset-date MAE, lead over confirmation). Year-block bootstrap CIs are **switched off for now** (`config.BOOTSTRAP = False`); `stopping-rule-2 evaluate --bootstrap` turns them back on for one run.
- **Caveats:** AIFS ENS was trained on ERA5 1979–2017 and IFS operational analyses 2016–2023 (ECMWF Newsletter 185), so 24 of the 25 evaluation years lie inside its training period and the AIFS gain is probably optimistic. AIFS lead 0 is about 18% drier than lead 1 for the same day. Both are discussed in the report's limitations.

## Outputs (`outputs/`)

- `metrics.json`:
  - `probabilistic`: for `c=0`, `c=3`, `c=7`, `c=10` and `all` rows, per feature group: Brier score, BSS against always-yes (the wet-spell baseline) and against the training base rate at that checkpoint, AUC, and POD/POFD/FAR/PSS at each fixed threshold.
  - `stopping_rule`: scores for every rule (`wet_spell`, `wait3`..`wait14`, `confirm`, `{group}@{θ}` and `{group}@{θ}|once`).
  - `baseline_skill`: for c = 0/3/7/10 and all rows, BS of the static and EE baselines and of each feature group, with BSS against static climatology and against EE at the row's checkpoint (year-block bootstrap CIs when the bootstrap is on; the `_lo`/`_hi` columns are NaN otherwise).
  - `calibration_by_c`: for every checkpoint c = 0..20 and feature group, rows, onset share, mean forecast, BSS against the training base rate, and precision at the headline threshold.
  - `precision_by_c_band`, `rows` (rows and base rate per checkpoint, woreda-years scored), and, only when the bootstrap is on, `bootstrap_95ci` (year-block bootstrap, including paired differences from the baseline, from asking once, and from the model without AIFS).
- `oof_predictions.parquet`: out-of-fold probability for every decision row, the static climatology input `clim_p_success_c`, and the climatological baselines `clim_p_static`, `clim_p_ee` (EE at c = 0) and `clim_p_ee_c` (EE at the row's checkpoint).
- `season_outcomes.parquet`: one row per (rule, woreda-year), all 8,625 woreda-years: true onset, `confirm_c`, declared date and checkpoint, and the outcome (`correct_call`, `false`, `backstop`, `silent`).
- `tradeoff_curve.csv`: false-onset rate vs decision delay as the threshold is swept (and for the observation-only and ask-once rules).
- `cv_fold_info.csv`, `run_config.json`, `coefficients_*.csv` (per fold and checkpoint; the shared c = 18–20 model has NaN for inputs it does not use and `is_c19`/`is_c20` checkpoint indicators).
- `final_model.pkl`: operational per-checkpoint models trained on all years, with the fixed thresholds.
- `report.html`: self-contained model and verification report.
- `figures/`: reliability by checkpoint (c = 0/3/7/10, and c = 15–20 in `reliability_tail`), ROC at c = 0, skill against static and EE climatology (`baseline_skill`, `baseline_by_year`), forecasts by checkpoint, stopping-rule outcomes, trade-off, value of re-asking, delay histogram, results by year, maps (BSS against EE, AIFS gain, delay) and coefficients, each with a CSV twin where it has data.
- `analysis/`: pattern analyses of lateness (run 3, `lateness_old/`) and of delay and false onsets (this run, `delay_new/`), and the standalone EE-baseline analysis that preceded the move of the baselines into the pipeline (`ee_climatology/`).
- `archive/`: earlier runs (`run1_doy_matched`, `run2_fixed1mm`, `run3_cod2025_346`, `run3_cod2021_345`, `run4_ask_reask`: the old onset rule; `run3_romp_cod2021_345`: run 3 under the ROMP rule, used for the run 3 comparisons; `run4_romp_static_clim`: this design before the EE baselines were added (job 2419422; same model and results); `run4_romp_ee_clim`: EE climatology as model inputs (job 2421756), used for the EE-input comparison; `run4_romp_chirps2025`: this design with CHIRPS 1998–2025 before 2026 was added (job 2422509; processed inputs in `data/processed/archive_chirps2025/`)); `experiments/`: run 3 training-window experiments and the comparison of c = 18–20 tail models (`tail_fix/`).
