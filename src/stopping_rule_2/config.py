"""Paths and constants for the onset stopping rule."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CHIRPS_DIR = DATA_DIR / "CHIRPS"
SHAPEFILE = DATA_DIR / "woreda_shapefile" / "manual_zones_woredas.shp"
PROCESSED_DIR = DATA_DIR / "processed"
CHIRPS_WOREDA = PROCESSED_DIR / "chirps_woreda.parquet"
FEATURES_FILE = PROCESSED_DIR / "features.parquet"
# Override with SR2_OUTPUT_DIR to keep experiment runs apart (e.g. outputs/experiments/x).
OUTPUT_DIR = Path(os.environ.get("SR2_OUTPUT_DIR", ROOT / "outputs")).resolve()

AIFS_DIR = Path("/net/monsoon/cfurlong/stopping_rule2_variants/v1_aifs_ens_direct")
AIFS_PATTERN = "ens_woreda_{year}.npz"

PCODE_FIELD = "adm3_pcode"

# --- Onset definition -------------------------------------------------------
WET_SPELL_DAYS = 3
WET_SPELL_MM = 20.0
DRY_DAY_MM = 1.0
DRY_SPELL_DAYS = 7
CHECK_DAYS = 21  # days after the wet spell that must contain no dry spell

# --- Season / years ---------------------------------------------------------
# Candidate onset days t run May 1 .. Aug 31. Per-year arrays are indexed by
# offset from May 1; ARRAY_START_OFFSET is the offset of the first stored day.
SEASON_START = (5, 1)
SEASON_LEN = 123  # May 1 .. Aug 31 inclusive
ARRAY_START = (3, 1)  # Mar 1, fixed 61 days before May 1 (leap-safe)
ARRAY_START_OFFSET = -61
ARRAY_END = (10, 31)

CHIRPS_YEARS = list(range(1998, 2026))  # climatology years (2025 ends Oct 31)
MODEL_YEARS = list(range(2000, 2025))  # years with AIFS reforecasts

# Decision is made on D = t + DECISION_LAG (the day after the wet spell ends)
DECISION_LAG = WET_SPELL_DAYS

# AIFS lead L is the forecast for calendar day init + L + AIFS_LEAD_OFFSET.
# Verified against CHIRPS by `stopping-rule-2 check-leads`.
AIFS_LEAD_OFFSET = 0

# --- Climatology ------------------------------------------------------------
CLIM_HALF_WINDOW = 15  # +/- days for smoothing climatology along the season

# --- Model ------------------------------------------------------------------
INNER_FOLDS = 5
# Training sample: wet-spell days on/before the true onset, plus wet-spell days
# 1..POST_ONSET_TRAIN_DAYS after it. 0 = pre-onset only (runs 1-2);
# SEASON_LEN = every wet-spell day of the season (run 3: whether a day is
# "pre-onset" cannot be known at decision time, and training only on those days
# made the model reject the wet days that follow a true onset).
POST_ONSET_TRAIN_DAYS = SEASON_LEN

# --- Stopping rule ----------------------------------------------------------
# Season cost of a rule = lambda * false onset + days late, averaged over
# woreda-years (never declared = declared on the last season day). lambda is
# "how many days late one false onset is worth"; it is a user judgement, so
# rules are tuned and reported for several values.
FALSE_ONSET_COST_DAYS_GRID = (7, 14, 30, 60)
FALSE_ONSET_COST_DAYS = 30  # lambda used for the primary rule and the bootstrap
# Threshold multiplier per earlier rejected wet spell (threshold * decay**k).
RULE_DECAYS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
# Rule written to thr_{group} / the final model: "pss" (max PSS on pre-onset
# inner-CV predictions, runs 1-2), "cost{lam}" (constant threshold minimizing the
# season cost) or "cost{lam}_decay" (threshold and decay minimizing it).
PRIMARY_RULE = "cost30"
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
