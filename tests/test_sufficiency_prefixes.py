"""
The declared order's groups (4) `miles_lags` (28), (5) `missed_lags` (84), (6) `ewma`
(22) and (7) `busso` (9), each added whole to the sufficiency tool's P as its steps (4) to (7), on top of steps (1) to
(3), so the cumulative prefixes A to D are `--p-steps 4` to `7`. Mechanics only, on stand-in data.

No simulator state, no learner on simulator rows and no outcome is read: the day loop is replaced by a stub that
returns a hand-made view, as in tests/test_sufficiency_high_lags.py.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

from src.data_gen import parity_features as pf

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("sufficiency_test_prefixes",
                                               os.path.join(_ROOT, "tools", "sufficiency_test.py"))
st = importlib.util.module_from_spec(_spec)
sys.modules["sufficiency_test_prefixes"] = st
_spec.loader.exec_module(st)

STEPS_1_3 = ("adherence_lags_d84_d29", "load_lags", "high_lags")
NEW = ("miles_lags", "missed_lags", "ewma", "busso")
WIDTH = {"miles_lags": 28, "missed_lags": 84, "ewma": 22, "busso": 9}
PREFIX = {4: "A", 5: "B", 6: "C", 7: "D"}


def _e(week, day, rpe, act="easy_run", score=0.8, dist=4.0, dur=40.0, pres=50.0):
    return st.Entry(week, day, act, rpe, dist, dur, rpe, "full", score, pres)


def _view_140():
    """140 days, three days missing (no entry), rest every seventh day; goal RPE cycles so some load is high."""
    out = []
    for w in range(1, 21):
        for d in range(1, 8):
            if (w, d) in ((2, 3), (11, 5), (17, 2)):
                continue
            i = 7 * (w - 1) + d
            act = "rest" if d == 7 else ("long_run" if d == 6 else "easy_run")
            out.append(_e(w, d, rpe=3 + i % 7, act=act, score=0.4 + 0.004 * i, dist=0.0 if act == "rest" else
                          3.0 + (i % 5), dur=0.0 if act == "rest" else 30.0 + (i % 11)))
    return out


def _unlanded():
    cols = {c for _, cs in st.P_STEPS for c in cs}
    return [n for n in pf.FEATURE_NAMES if n not in cols]


def _l_slices():
    n = pf.N_PARITY_FEATURES
    return {k: slice(v.start - n, v.stop - n) for k, v in st.l_block_slices().items()}


def test_steps_4_to_7_are_the_filed_groups_whole_in_order():
    assert [name for name, _ in st.P_STEPS] == list(STEPS_1_3 + NEW)
    assert st.FEATURE_GROUP_ORDER[3:7] == NEW                                                # the declared order
    assert st.FEATURE_GROUP_ORDER[7] == "share_lags"                                         # (8): P = L, not a step
    for name in NEW:
        cols = dict(st.P_STEPS)[name]
        assert len(cols) == WIDTH[name] == dict(st.L_BLOCKS)[name] == len(set(cols)), name
    assert list(dict(st.P_STEPS)["miles_lags"]) == [f"miles_lag_{k}d" for k in range(28, 0, -1)]
    assert list(dict(st.P_STEPS)["missed_lags"]) == [f"missed_lag_{k}d" for k in range(84, 0, -1)]
    every = [c for _, cs in st.P_STEPS for c in cs]
    assert len(every) == len(set(every))
    with pytest.raises(ValueError):
        st.p_steps(len(st.P_STEPS) + 1)


def test_prefixes_a_to_d_are_cumulative_and_refuse_a_landed_column(monkeypatch):
    monkeypatch.setattr(pf, "FEATURE_NAMES", _unlanded())
    for k in PREFIX:
        assert st.p_steps(k) == STEPS_1_3 + NEW[:k - 3], PREFIX[k]
    for name in NEW:
        k = 4 + NEW.index(name)
        monkeypatch.setattr(pf, "FEATURE_NAMES", _unlanded() + [dict(st.P_STEPS)[name][0]])
        with pytest.raises(ValueError, match="already in parity_features"):
            st.p_steps(k)
        assert st.p_steps(k - 1) == STEPS_1_3 + NEW[:k - 4]                                  # earlier steps unaffected


@pytest.mark.parametrize("name", NEW)
def test_each_new_steps_columns_are_l_blocks_own(name):
    view = _view_140()
    series, x = pf.daily_series(view, 140), st.extra_series(view, 140)
    assert (series.missed > 0).any() and (series.high_load > 0).any() and (series.running_mi > 0).any()
    sl = _l_slices()[name]
    for d in (1, 2, 5, 20, 29, 60, 85, 100, 139):
        col = st.p_step_columns(name, series, x, d)
        assert col.size == WIDTH[name]
        assert col.tobytes() == st.log_features(series, x, d)[sl].tobytes(), (name, d)       # byte for byte
    assert (st.p_step_columns(name, series, x, 139) != 0).any()


def test_lag_steps_hold_days_d_minus_n_to_d_minus_1_oldest_first():
    view = _view_140()
    series, x = pf.daily_series(view, 140), st.extra_series(view, 140)
    m = st.p_step_columns("miles_lags", series, x, 139)
    assert m[-1] == series.running_mi[138] and m[0] == series.running_mi[139 - 28]
    s = st.p_step_columns("missed_lags", series, x, 139)
    assert s[-1] == series.missed[138] and s[0] == series.missed[139 - 84]
    assert set(np.unique(s)) == {0.0, 1.0}


@pytest.mark.parametrize("name", NEW)
def test_each_new_step_reads_only_days_before_the_read_day(name):
    view = _view_140()
    for d in (30, 100):
        base = st.p_step_columns(name, pf.daily_series(view, 140), st.extra_series(view, 140), d)
        late = [_e(e.week_number, e.day_number, rpe=9, dist=20.0, dur=200.0)
                if pf.day_index(e.week_number, e.day_number) >= d else e for e in view]
        late = [e for e in late if pf.day_index(e.week_number, e.day_number) != d + 1]       # and a gap after d
        got = st.p_step_columns(name, pf.daily_series(late, 140), st.extra_series(late, 140), d)
        assert got.tobytes() == base.tobytes(), (name, d)


def test_build_rows_appends_each_prefix_after_steps_1_to_3(monkeypatch):
    def fake_sim(p, cohort, constraint):
        truth = {pf.day_index(w, d): dict(fatigue_term=0.0, fitness=0.0, fatigue_metabolic=0.0, performance=0.0,
                                          economy_factor=1.0) for w in range(1, st.WEEKS + 1) for d in range(1, 8)}
        return _view_140(), truth

    monkeypatch.setattr(st, "PhysiologyCohort", lambda world, central_optimum_au_per_day: None)
    monkeypatch.setattr(st, "simulate_runner", fake_sim)
    r0 = st.build_rows(1, "turnover", 300.0)
    r3 = st.build_rows(1, "turnover", 300.0, STEPS_1_3)
    n = pf.N_PARITY_FEATURES
    w3 = n + 56 + 84 + 84
    lw = sum(w for _, w in st.L_BLOCKS)
    widths = {}
    for k in PREFIX:
        steps = STEPS_1_3 + NEW[:k - 3]
        r = st.build_rows(1, "turnover", 300.0, steps)
        wk = w3 + sum(WIDTH[s] for s in NEW[:k - 3])
        widths[PREFIX[k]] = wk
        assert r["P"].shape[1] == wk
        np.testing.assert_array_equal(r["P"][:, :w3], r3["P"])                               # steps (1) to (3) unchanged
        off = w3
        for s in NEW[:k - 3]:
            np.testing.assert_array_equal(r["P"][:, off:off + WIDTH[s]], r0["L"][:, st.l_block_slices()[s]])
            off += WIDTH[s]
        np.testing.assert_array_equal(r["L"][:, :wk], r["P"])                                # L is P ...
        np.testing.assert_array_equal(r["L"][:, wk:], r0["L"][:, n:])                        # ... then its blocks
        assert r["L"].shape[1] == wk + lw
    if n == 37:
        assert widths == {"A": 289, "B": 373, "C": 395, "D": 404}                            # the prefixes' P widths
