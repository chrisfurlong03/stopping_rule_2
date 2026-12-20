"""Onset definition: wet spells, dry spells and onset labels.

All functions operate on daily rainfall arrays whose *first* axis is time; any
trailing axes (woredas, ensemble members, ...) are broadcast. Days whose
look-ahead window runs past the end of the array are NaN-safe: they are
reported as False for wet/onset and as NaN-aware for counts.
"""

from __future__ import annotations

import numpy as np

from . import config as C


def _window_sum(r: np.ndarray, n: int) -> np.ndarray:
    """s[t] = sum(r[t:t+n]); NaN where the window runs past the end."""
    r = np.asarray(r, dtype=float)
    cs = np.concatenate([np.zeros((1,) + r.shape[1:]), np.cumsum(r, axis=0)], axis=0)
    out = np.full(r.shape, np.nan)
    if r.shape[0] >= n:
        out[: r.shape[0] - n + 1] = cs[n:] - cs[:-n]
    return out


def wet_spell(
    r: np.ndarray,
    n: int = C.WET_SPELL_DAYS,
    mm: float = C.WET_SPELL_MM,
    day_mm: float = C.WET_DAY_MM,
) -> np.ndarray:
    """True on day t if every day of r[t:t+n] has at least `day_mm` and the total exceeds `mm`.

    Matches ROMP's wet-spell test: all days >= wet_init and the sum strictly > threshold.
    """
    r = np.asarray(r, dtype=float)
    with np.errstate(invalid="ignore"):
        all_wet = _window_sum((r >= day_mm).astype(float), n) >= n
        return all_wet & (_window_sum(r, n) > mm)


def max_dry_run(dry: np.ndarray) -> np.ndarray:
    """Longest run of consecutive True along axis 0."""
    dry = np.asarray(dry, dtype=bool)
    run = np.zeros(dry.shape[1:], dtype=int)
    best = np.zeros(dry.shape[1:], dtype=int)
    for d in dry:
        run = np.where(d, run + 1, 0)
        best = np.maximum(best, run)
    return best


def dry_run_ending(dry: np.ndarray) -> np.ndarray:
    """e[t] = length of the run of dry days ending at (and including) t."""
    dry = np.asarray(dry, dtype=bool)
    out = np.zeros(dry.shape, dtype=int)
    run = np.zeros(dry.shape[1:], dtype=int)
    for i, d in enumerate(dry):
        run = np.where(d, run + 1, 0)
        out[i] = run
    return out


def has_dry_spell(
    r: np.ndarray,
    thr: float = C.DRY_DAY_MM,
    run: int = C.DRY_SPELL_DAYS,
) -> np.ndarray:
    """True if `r` (time on axis 0) contains `run` consecutive days < thr."""
    return max_dry_run(np.asarray(r) < thr) >= run


def dry_spell_ahead(
    r: np.ndarray,
    start_lag: int = C.WET_SPELL_DAYS,
    n: int = C.CHECK_DAYS,
    thr: float = C.DRY_DAY_MM,
    run: int = C.DRY_SPELL_DAYS,
) -> np.ndarray:
    """For each t: does r[t+start_lag : t+start_lag+n] contain a dry spell?

    Returned as float (1/0) with NaN where the window is incomplete.
    """
    r = np.asarray(r, dtype=float)
    dry = (r < thr).astype(float)
    # A dry spell exists in a window iff some length-`run` sub-window is all dry.
    all_dry = _window_sum(dry, run) >= run  # all_dry[s]: r[s:s+run] all dry
    # Window [a, a+n) contains spell starting at s in [a, a+n-run].
    span = n - run + 1
    any_spell = _window_sum(all_dry.astype(float), span) > 0
    out = np.full(r.shape, np.nan)
    T = r.shape[0]
    last = T - (start_lag + n)  # last t with a complete window
    if last >= 0:
        out[: last + 1] = any_spell[start_lag : start_lag + last + 1]
    return out


def onset_label(r: np.ndarray) -> np.ndarray:
    """Onset criteria met on day t: wet spell t..t+2 and no dry spell in t+3..t+23.

    Float array: 1/0, NaN where the look-ahead is incomplete.
    """
    wet_sum = _window_sum(r, C.WET_SPELL_DAYS)
    dry = dry_spell_ahead(r)
    out = np.where(wet_spell(r), 1.0 - dry, 0.0)
    return np.where(np.isnan(dry) | np.isnan(wet_sum), np.nan, out)


# Sentinel checkpoint for a watch window that never contains a dry spell.
NO_FAIL = 99


def fail_checkpoint(
    r: np.ndarray,
    start_lag: int = C.WET_SPELL_DAYS,
    n: int = C.CHECK_DAYS,
    thr: float = C.DRY_DAY_MM,
    run: int = C.DRY_SPELL_DAYS,
) -> np.ndarray:
    """First checkpoint at which the watch window of day t is known to fail.

    The watch window is r[t+start_lag : t+start_lag+n]. At checkpoint c
    (decision day t+start_lag+c) its first c days are observed. If a dry spell
    of `run` days first completes on day e of the window, the window is known
    to fail from c = e - t - start_lag + 1 (between `run` and `n`). Returns
    that c, NO_FAIL if the window has no dry spell, and NaN where the window
    runs past the end of the array.
    """
    r = np.asarray(r, dtype=float)
    T = r.shape[0]
    done = dry_run_ending(r < thr) >= run  # done[e]: a dry spell completes on day e
    out = np.full(r.shape, float(NO_FAIL))
    for c in range(n, run - 1, -1):  # descending, so the smallest c wins
        e = start_lag + c - 1  # day of completion relative to t
        hit = np.zeros(r.shape, dtype=bool)
        if T > e:
            hit[: T - e] = done[e:]
        out = np.where(hit, float(c), out)
    out[max(T - (start_lag + n) + 1, 0) :] = np.nan
    return out


def first_true(mask: np.ndarray, axis: int = 0) -> np.ndarray:
    """Index of the first True along axis 0, or -1 if none."""
    mask = np.asarray(mask, dtype=bool)
    idx = np.argmax(mask, axis=axis)
    return np.where(mask.any(axis=axis), idx, -1)
