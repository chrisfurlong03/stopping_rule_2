import numpy as np

from stopping_rule_2 import onset as O


def series(n=40, base=5.0):
    return np.full(n, base)


def test_wet_spell_threshold_is_strict():
    r = np.zeros(10)
    r[2:5] = [10, 5, 5.1]  # 20.1
    assert O.wet_spell(r)[2]
    r[4] = 5  # exactly 20 is not enough (ROMP: sum > threshold)
    assert not O.wet_spell(r)[2]


def test_wet_spell_needs_every_day_wet():
    r = np.zeros(10)
    r[2:5] = [30, 1.0, 1.0]  # each day >= 1 mm
    assert O.wet_spell(r)[2]
    r[3] = 0.99  # one day below 1 mm
    assert not O.wet_spell(r)[2]
    r[2:5] = [0, 15, 15]  # 30 mm but a dry first day
    assert not O.wet_spell(r)[2]
    assert O.onset_label(np.concatenate([r, np.full(30, 5.0)]))[2] == 0


def test_matches_romp_reference():
    """Brute-force copy of momp.stats.detect.detect_observed_onset's per-day test
    (wet_init=1, wet_spell=3, thresh=20, dry_spell=7, dry_extent=23)."""
    rng = np.random.default_rng(11)
    r = np.where(rng.random((150, 6)) < 0.45, 0.0, rng.gamma(0.7, 9, (150, 6)))
    lab = O.onset_label(r)
    for j in range(r.shape[1]):
        x = r[:, j]
        dry_end = [k >= 6 and all(x[k - 6 : k + 1] < 1) for k in range(len(x))]
        for t in range(len(x) - 24 + 1):
            wet = all(x[t : t + 3] >= 1) and x[t : t + 3].sum() > 20
            dry_after = any(dry_end[t : t + 23 + 1])  # ROMP: spells ending in t..t+dry_extent
            assert lab[t, j] == float(wet and not dry_after)


def test_wet_spell_incomplete_window_false():
    r = np.full(4, 30.0)
    w = O.wet_spell(r)
    assert w[0] and w[1] and not w[2] and not w[3]


def test_six_day_dry_run_passes_seven_fails():
    r = series()
    r[0:3] = 10  # wet spell t=0, window days 3..23
    r[5:11] = 0  # 6 dry days
    assert O.onset_label(r)[0] == 1
    r[11] = 0.99  # 7th dry day (<1 mm)
    assert O.onset_label(r)[0] == 0


def test_dry_day_threshold_is_strict():
    r = series()
    r[0:3] = 10
    r[5:12] = 1.0  # exactly 1 mm is not dry
    assert O.onset_label(r)[0] == 1


def test_dry_spell_at_window_edges():
    r = series()
    r[0:3] = 10
    r[3:10] = 0  # starts at first day of window
    assert O.onset_label(r)[0] == 0
    r = series()
    r[0:3] = 10
    r[17:24] = 0  # ends at last day of window (t+23)
    assert O.onset_label(r)[0] == 0
    r = series()
    r[0:3] = 10
    r[18:25] = 0  # last day falls outside window -> only 6 dry inside
    assert O.onset_label(r)[0] == 1


def test_incomplete_lookahead_is_nan():
    r = series(30)
    lab = O.onset_label(r)
    assert not np.isnan(lab[30 - 24])
    assert np.isnan(lab[30 - 23])


def test_label_zero_when_not_wet():
    r = series(40, base=2.0)  # 3-day total 6 mm
    assert np.all(O.onset_label(r)[:17] == 0)


def test_broadcast_over_columns():
    r = np.stack([series(), series()], axis=1)
    r[0:3] = 10
    r[5:12, 1] = 0
    lab = O.onset_label(r)
    assert lab[0, 0] == 1 and lab[0, 1] == 0


def test_first_true():
    m = np.array([[0, 0], [1, 0], [1, 0]], dtype=bool)
    assert list(O.first_true(m)) == [1, -1]


def test_max_dry_run():
    d = np.array([1, 1, 0, 1, 1, 1, 0], dtype=bool)
    assert O.max_dry_run(d) == 3
    assert list(O.dry_run_ending(d)) == [1, 2, 0, 1, 2, 3, 0]


def test_fail_checkpoint_matches_brute_force():
    rng = np.random.default_rng(5)
    r = np.where(rng.random((200, 8)) < 0.5, 0.0, rng.gamma(0.6, 8, (200, 8)))
    fc = O.fail_checkpoint(r)
    lab, wet = O.onset_label(r), O.wet_spell(r)
    for t in range(200 - 24 + 1):
        for j in range(r.shape[1]):
            want, run = O.NO_FAIL, 0
            for i, d in enumerate(r[t + 3 : t + 24, j] < 1):
                run = run + 1 if d else 0
                if run >= 7:
                    want = i + 1  # known once the 7th dry day is observed
                    break
            assert fc[t, j] == want
            if wet[t, j]:
                assert (lab[t, j] == 1) == (want == O.NO_FAIL)
    assert np.isnan(fc[200 - 23 :]).all()
