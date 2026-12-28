"""
The declared order's group (3), `high_lags` (84), added whole to the sufficiency tool's P
as its third step, on top of steps (1) and (2). Mechanics only, on stand-in data.

No simulator state, no learner on simulator rows and no outcome is read: the day loop is replaced by a stub that
returns a hand-made view, as in tests/test_sufficiency_test.py.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.training_load import HIGH_INTENSITY_MIN_GOAL_RPE

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("sufficiency_test_high_lags",
                                               os.path.join(_ROOT, "tools", "sufficiency_test.py"))
st = importlib.util.module_from_spec(_spec)
sys.modules["sufficiency_test_high_lags"] = st
_spec.loader.exec_module(st)

STEPS_1_2 = ("adherence_lags_d84_d29", "load_lags")
STEPS_1_3 = STEPS_1_2 + ("high_lags",)


def _e(week, day, rpe, act="easy_run", score=0.8, dist=4.0, dur=40.0, pres=50.0):
    return st.Entry(week, day, act, rpe, dist, dur, rpe, "full", score, pres)


def _view_140():
    """140 days, two days missing; goal RPE cycles 3 to 9 so some days are high intensity and some are not."""
    return [_e(w, d, rpe=3 + ((7 * (w - 1) + d) % 7), score=0.4 + 0.004 * (7 * (w - 1) + d))
            for w in range(1, 21) for d in range(1, 8) if (w, d) not in ((2, 3), (11, 5))]


def test_high_lags_is_the_third_step_whole_at_84_days():
    # steps (4) to (7) follow it, the declared addition.
    assert [name for name, _ in st.P_STEPS][:3] == list(STEPS_1_3)
    assert st.FEATURE_GROUP_ORDER[:3] == ("adherence_lags", "load_lags", "high_lags")       # the filed order
    assert dict(st.L_BLOCKS)["high_lags"] == 84
    assert list(dict(st.P_STEPS)["high_lags"]) == [f"high_lag_{k}d" for k in range(84, 0, -1)]
    with pytest.raises(ValueError):
        st.p_steps(len(st.P_STEPS) + 1)


def test_p_steps_3_is_cumulative_and_refuses_a_landed_high_lag(monkeypatch):
    cols = {c for _, cs in st.P_STEPS for c in cs}
    unlanded = [n for n in pf.FEATURE_NAMES if n not in cols]
    monkeypatch.setattr(pf, "FEATURE_NAMES", unlanded)
    assert st.p_steps(3) == STEPS_1_3
    assert st.p_steps(2) == STEPS_1_2
    monkeypatch.setattr(pf, "FEATURE_NAMES", unlanded + ["high_lag_1d"])
    with pytest.raises(ValueError, match="already in parity_features"):
        st.p_steps(3)
    assert st.p_steps(2) == STEPS_1_2                                                       # steps (1), (2) unaffected


def test_high_lags_columns_are_l_blocks_high_lags():
    view = _view_140()
    assert any(e.prescribed_rpe_target >= HIGH_INTENSITY_MIN_GOAL_RPE for e in view)
    assert any(e.prescribed_rpe_target < HIGH_INTENSITY_MIN_GOAL_RPE for e in view)
    series, x = pf.daily_series(view, 140), st.extra_series(view, 140)
    n = pf.N_PARITY_FEATURES
    sl = {k: slice(v.start - n, v.stop - n) for k, v in st.l_block_slices().items()}
    for d in (1, 5, 20, 60, 90, 100, 139):
        col = st.p_step_columns("high_lags", series, x, d)
        assert col.size == 84
        np.testing.assert_array_equal(col, st.log_features(series, x, d)[sl["high_lags"]])
    col = st.p_step_columns("high_lags", series, x, 139)
    assert col[-1] == series.high_load[138] and col[0] == series.high_load[139 - 84]       # d-1 last, d-84 first
    assert (col > 0).any() and (col == 0).any()


def test_high_lags_read_only_days_before_the_read_day():
    view = _view_140()
    d = 100
    base = st.p_step_columns("high_lags", pf.daily_series(view, 140), st.extra_series(view, 140), d)
    late = [_e(e.week_number, e.day_number, rpe=9, dist=20.0, dur=200.0)
            if pf.day_index(e.week_number, e.day_number) >= d else e for e in view]
    np.testing.assert_array_equal(
        st.p_step_columns("high_lags", pf.daily_series(late, 140), st.extra_series(late, 140), d), base)


def test_build_rows_appends_high_lags_after_steps_1_and_2(monkeypatch):
    def fake_sim(p, cohort, constraint):
        truth = {pf.day_index(w, d): dict(fatigue_term=0.0, fitness=0.0, fatigue_metabolic=0.0, performance=0.0,
                                          economy_factor=1.0) for w in range(1, st.WEEKS + 1) for d in range(1, 8)}
        return _view_140(), truth

    monkeypatch.setattr(st, "PhysiologyCohort", lambda world, central_optimum_au_per_day: None)
    monkeypatch.setattr(st, "simulate_runner", fake_sim)
    r0 = st.build_rows(1, "turnover", 300.0)
    r2 = st.build_rows(1, "turnover", 300.0, STEPS_1_2)
    r3 = st.build_rows(1, "turnover", 300.0, STEPS_1_3)
    n = pf.N_PARITY_FEATURES
    w2, w3 = n + 56 + 84, n + 56 + 84 + 84
    assert r3["P"].shape[1] == w3
    if n == 37:
        assert w3 == 261                                                                    # the P width
    np.testing.assert_array_equal(r3["P"][:, :w2], r2["P"])                                  # steps (1), (2) unchanged
    np.testing.assert_array_equal(r3["P"][:, w2:], r0["L"][:, st.l_block_slices()["high_lags"]])
    np.testing.assert_array_equal(r3["L"][:, :w3], r3["P"])                                  # L is P ...
    np.testing.assert_array_equal(r3["L"][:, w3:], r0["L"][:, n:])                           # ... then its blocks
    assert r3["L"].shape[1] == w3 + sum(w for _, w in st.L_BLOCKS)
