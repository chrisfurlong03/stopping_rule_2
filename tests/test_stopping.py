import numpy as np
import pandas as pd

from stopping_rule_2 import config as C
from stopping_rule_2 import evaluate as E
from stopping_rule_2 import model as M


def _oof():
    # woreda-year A (true onset t=10): false start at t=2,3; true onset 10; later 11, 20
    # woreda-year B (true onset t=5): onset at 5 only, never above threshold
    # woreda-year C (no onset): one failed wet spell
    rows = [
        # year, ip, t, y, true_onset, p
        (2001, 0, 2, 0, 10, 0.3), (2001, 0, 3, 0, 10, 0.2),
        (2001, 0, 10, 1, 10, 0.4), (2001, 0, 11, 1, 10, 0.9), (2001, 0, 20, 1, 10, 0.95),
        (2001, 1, 5, 1, 5, 0.1),
        (2002, 0, 7, 0, -1, 0.6),
    ]
    df = pd.DataFrame(rows, columns=["year", "ip", "t", "y", "true_onset", "p_m"])
    df["pre_onset"] = (df.t <= df.true_onset) | (df.true_onset < 0)
    return df.sample(frac=1, random_state=0).reset_index(drop=True)  # order must not matter


def test_spell_index_and_order():
    S = E.Seasons(_oof())
    assert S.n == 3
    a = S.gid == 0
    assert S.t[a].tolist() == [2, 3, 10, 11, 20]
    assert S.k[a].tolist() == [0, 0, 1, 1, 2]


def test_constant_threshold_outcomes_and_never_declared():
    df = _oof()
    df["thr_m"] = 0.5
    sr = E.simulate_stopping_rule(df, "m").set_index(["year", "ip"])
    assert sr.loc[(2001, 0), "declared"] == 11 and sr.loc[(2001, 0), "error_eff"] == 1
    assert np.isnan(sr.loc[(2001, 1), "declared"])
    assert sr.loc[(2001, 1), "error_eff"] == C.SEASON_LEN - 5  # never declared -> season end
    assert sr.loc[(2002, 0), "declared_ok"] == 0  # declared in a no-onset year -> false
    s = E.stopping_scores(sr.reset_index(), lams=[10])
    assert np.isclose(s["false_onset_rate"], 1 / 3)
    assert np.isclose(s["mean_days_late"], (1 + C.SEASON_LEN - 5 + 0) / 3)
    assert np.isclose(s["cost_lambda10"], (1 + (C.SEASON_LEN - 5) + 10) / 3)


def test_baseline_and_decay():
    df = _oof()
    sr = E.simulate_stopping_rule(df, None).set_index(["year", "ip"])
    assert sr.loc[(2001, 0), "declared"] == 2 and sr.loc[(2001, 0), "declared_ok"] == 0
    # threshold 0.5 halved per earlier wet spell: spell k=1 needs 0.25 -> declares t=10 (p=0.4)
    df["thr_m"], df["decay_m"] = 0.5, 0.5
    sr = E.simulate_stopping_rule(df, "m").set_index(["year", "ip"])
    assert sr.loc[(2001, 0), "declared"] == 10 and sr.loc[(2001, 0), "error_eff"] == 0


def test_train_sample_adds_post_onset_window():
    df = _oof()
    m = pd.Series(M.train_sample(df, 1), index=df.index)
    keep = set(df.loc[m, "t"].astype(int).astype(str) + "_" + df.loc[m, "ip"].astype(str))
    assert "11_0" in keep and "20_0" not in keep and "10_0" in keep and "7_0" in keep


def test_choose_rules_cost_prefers_lower_threshold_when_false_onsets_cheap():
    df = _oof()
    y, p, pre = df["y"].to_numpy(), df["p_m"].to_numpy(), df["pre_onset"].to_numpy()
    rules = M.choose_rules(y, p, pre, E.Seasons(df), lams=[0, 1000], decays=[1.0, 0.5])
    assert set(rules) >= {"pss", "cost0", "cost1000", "cost0_decay", "cost1000_decay"}
    assert rules["cost0"][0] <= rules["cost1000"][0]
    assert rules["cost0"][1] == 1.0
