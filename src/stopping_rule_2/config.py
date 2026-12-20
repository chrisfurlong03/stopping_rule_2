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

# Local copy of /net/monsoon/cfurlong/stopping_rule2_variants/v1_aifs_ens_direct (md5-verified 2026-12-16).
# /net/monsoon is read-only legacy storage that compute nodes no longer mount.
AIFS_DIR = DATA_DIR / "aifs_ens_direct"
AIFS_PATTERN = "ens_woreda_{year}.npz"

PCODE_FIELD = "adm3_pcode"

# --- Onset definition -------------------------------------------------------
# Aligned with ROMP's observed onset (momp.stats.detect.detect_observed_onset, with
# wet_init = 1, wet_spell = 3, wet_threshold = 20, dry_spell = 7, dry_extent = 23):
# every wet-spell day has at least WET_DAY_MM and the 3-day total is strictly greater
# than WET_SPELL_MM. Because the wet days cannot be dry, ROMP's dry_extent = 23 checks
# exactly the watch window t+3..t+23 used here.
WET_SPELL_DAYS = 3
WET_SPELL_MM = 20.0
WET_DAY_MM = 1.0  # each wet-spell day needs at least this (ROMP wet_init)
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

CHIRPS_YEARS = list(range(1998, 2027))  # climatology years (2026 ends Nov 30; only to Oct 31 is used)
MODEL_YEARS = list(range(2000, 2025))  # years with AIFS reforecasts

# Decision is made on D = t + DECISION_LAG (the day after the wet spell ends)
DECISION_LAG = WET_SPELL_DAYS

# AIFS lead L is the forecast for calendar day init + L + AIFS_LEAD_OFFSET.
# Verified against CHIRPS by `stopping-rule-2 check-leads`.
AIFS_LEAD_OFFSET = 0

# --- Climatology ------------------------------------------------------------
CLIM_HALF_WINDOW = 15  # +/- days for smoothing climatology along the season

# --- Model ------------------------------------------------------------------
CAL_FOLDS = 5  # year-grouped folds for isotonic calibration (CalibratedClassifierCV)

# --- Checkpoints (re-asking a wet spell) ------------------------------------
# A wet spell starting on t is first asked on D = t + DECISION_LAG (checkpoint
# c = 0). While its watch window t+3..t+23 has no observed 7-day dry spell it
# stays "alive" and is asked again on D = t+3+c, with c clean watch days
# banked (observed) and the remaining 21-c days forecast. Observation alone
# settles the onset once no 7-day dry spell can still fit in the window
# (c >= 15 + trailing dry days, at the latest c = CHECK_DAYS when the window is
# fully observed); the onset is then confirmed without a forecast (the
# observational backstop).
MAX_CHECKPOINT = CHECK_DAYS - 1  # last forecast-based ask: c = 20
# Checkpoints from here on share one model (horizon-free inputs plus checkpoint
# indicators; see features.TAIL_FEATURES): most onsets are settled by observation
# from c = 15 on, leaving few rows (c = 18-20: ~1,200 in all).
POOLED_TAIL_FROM = 18
REPORT_CHECKPOINTS = (0, 3, 7, 10)  # c = 0 is the main verification; 3/7/10 separately

# --- Stopping rule ----------------------------------------------------------
# Declare onset at the first decision row with calibrated P(onset) >= theta.
# Thresholds are fixed probability levels, not tuned on data.
FIXED_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
HEADLINE_THRESHOLD = 0.7
# Observation-only comparator: declare the earliest alive wet spell once it
# has banked k clean watch days, or when observation settles it if sooner
# (k = 0 is the wet-spell baseline; k = 21 means only on observational settlement).
WAIT_DAYS = (0, 3, 7, 10, 14, 21)
# Year-block bootstrap CIs: off for now. `stopping-rule-2 evaluate --bootstrap` turns them on.
BOOTSTRAP = False
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
