"""
Mechanics of tools/sufficiency_test.py, on stand-in data.

No simulator state, no learner on simulator rows and no outcome is read: the day loop is driven with a stub cohort and
a stub run_day, the L blocks and the rule with hand-made entries and numbers.
"""

from __future__ import annotations

import importlib.util
import os
import types

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.simulation.harness_action_space import stamp_day
from src.data_gen.training_load import is_running

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("sufficiency_test",
                                               os.path.join(_ROOT, "tools", "sufficiency_test.py"))
st = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402

sys.modules["sufficiency_test"] = st
_spec.loader.exec_module(st)


def _e(week, day, act="easy_run", status="full", dur=40.0, pres=50.0, score=0.8, dist=4.0, rpe=4):
    return st.Entry(week, day, act, rpe, dist, dur, rpe, status, score, pres)


# --- L's blocks -------------------------------------------------------------------------------------------------

def test_extra_series_reads_nonrest_entries_only():
    view = [_e(1, 1, score=0.7, dur=30.0, pres=60.0), _e(1, 2, act="rest", score=1.0, dur=0.0, pres=0.0),
            _e(1, 4, score=0.9, dur=45.0, pres=0.0)]
    x = st.extra_series(view, 10)
    assert x.adherence[0] == pytest.approx(0.7) and x.share[0] == pytest.approx(0.5)
    assert x.adherence[1] == 0.0 and x.share[1] == 0.0                 # rest: not a session the gate reads
    assert x.adherence[3] == pytest.approx(0.9) and x.share[3] == 0.0  # no positive prescribed duration
    assert list(x.nonrest_day) == [0, 3]


def test_log_features_widths_and_block_order():
    view = [_e(w, d, score=0.5 + 0.01 * (7 * (w - 1) + d)) for w in range(1, 4) for d in range(1, 8)
            if (w, d) != (2, 3)]
    series = pf.daily_series(view, 21)
    x = st.extra_series(view, 21)
    feats = st.log_features(series, x, 21)
    assert feats.size == sum(w for _, w in st.L_BLOCKS)
    sl = {k: slice(v.start - pf.N_PARITY_FEATURES, v.stop - pf.N_PARITY_FEATURES)
          for k, v in st.l_block_slices().items()}
    np.testing.assert_array_equal(feats[sl["adherence_lags"]][-21:], x.adherence[:21])
    np.testing.assert_array_equal(feats[sl["share_lags"]][-21:], x.share[:21])
    missed = feats[sl["missed_lags"]]
    assert missed.size == 84 and missed[-21:][pf.day_index(2, 3)] == 1.0 and missed[-21:].sum() == 1.0
    assert feats[sl["miles_lags"]].size == 28 and feats[sl["load_lags"]].size == 84


def test_l_block_slices_tile_l_after_the_nine():
    sl = st.l_block_slices()
    starts = sorted((s.start, s.stop) for s in sl.values())
    assert starts[0][0] == pf.N_PARITY_FEATURES
    assert all(a[1] == b[0] for a, b in zip(starts, starts[1:]))
    assert starts[-1][1] == pf.N_PARITY_FEATURES + sum(w for _, w in st.L_BLOCKS)


def test_gate_window_outside_84():
    x = st.ExtraSeries(np.zeros(200), np.zeros(200), np.array([0, 1, 2, 100]))
    assert not st.gate_window_outside(x, 3)        # window 0, 1, 2: within 84 days of 3
    assert st.gate_window_outside(x, 101)          # window 1, 2, 100: day 1 < 101 - 84
    assert not st.gate_window_outside(x, 1)        # fewer than three sessions, all inside


def test_feature_group_order_d9_first_then_l_order():
    names = [n for n, _ in st.L_BLOCKS]
    assert st.FEATURE_GROUP_ORDER[0] == "adherence_lags"
    assert list(st.FEATURE_GROUP_ORDER[1:]) == [n for n in names if n != "adherence_lags"]
    assert sorted(st.FEATURE_GROUP_ORDER) == sorted(names)


# --- the rule ---------------------------------------------------------------------------------------------------

def _res(p, l):
    return {t: {"res": {"P": {"r2": p[i]}, "L": {"r2": l[i]}}} for i, t in enumerate(st.PRIMARY)}


def test_member_verdict_margin_and_weak():
    assert st.member_verdict(_res([0.85, 0.9, 0.9], [0.9, 0.9, 0.9]))["passes"]       # exactly at the margin
    v = st.member_verdict(_res([0.84, 0.9, 0.9], [0.9, 0.9, 0.9]))
    assert not v["passes"] and v["failing_targets"] == ["fatigue_term"]
    v = st.member_verdict(_res([0.3, 0.9, 0.9], [0.32, 0.9, 0.9]))
    assert v["passes"] and v["weakly_observable"] == ["fatigue_term"]


def test_family_verdict_every_member_must_pass():
    ok = {"passes": True}
    allm = {f"{w}_C{int(c)}": dict(ok) for w, c in st.MEMBERS}
    assert len(allm) == 6 and st.family_verdict(allm)["sufficient"]
    allm["monotone_C350"] = {"passes": False}
    v = st.family_verdict(allm)
    assert not v["sufficient"] and v["failing_members"] == ["monotone_C350"]
    assert v["first_group_to_add"] == "adherence_lags"
    del allm["turnover_C300"]
    with pytest.raises(ValueError):
        st.family_verdict(allm)


def test_advance_boot_rng_matches_primary_draws():
    rng_a, rng_b = np.random.default_rng(st.POLICY_SEED), np.random.default_rng(st.POLICY_SEED)
    groups = np.repeat(np.arange(500, 505), 3)
    y = np.linspace(0.0, 1.0, groups.size)
    for _ in range(2):
        st.cluster_boot_diff(y, y * 0.9, y * 0.8, groups, rng_a)
    ids = np.arange(5)
    for _ in range(2 * st.N_BOOT):
        rng_b.choice(ids, ids.size)
    assert rng_a.bit_generator.state == rng_b.bit_generator.state
    rng_c = np.random.default_rng(st.POLICY_SEED)
    st.advance_boot_rng(rng_c, 5, 2)
    assert rng_c.bit_generator.state == rng_a.bit_generator.state


def test_evaluate_stacks_masked_rows_like_the_filed_harness():
    from sklearn.linear_model import LinearRegression
    rng = np.random.default_rng(0)
    n_r, per = 1000, 2
    runner = np.repeat(np.arange(n_r), per)
    rows = {"runner": runner, "P": rng.standard_normal((runner.size, 2)), "L": rng.standard_normal((runner.size, 3)),
            "V": rng.standard_normal(runner.size)}
    for t in st.PRIMARY + st.SECONDARY:
        rows["y_" + t] = rows["L"] @ np.array([1.0, 0.5, 0.0]) + 0.1 * rng.standard_normal(runner.size)
    mask = np.tile([True, False], n_r)
    seen = []

    class Rec(LinearRegression):
        def fit(self, X, y):
            seen.append(X.shape[1])
            return super().fit(X, y)

    out = st.evaluate(rows, mask, "stand-in", np.random.default_rng(1), learners={"lin": lambda: Rec()})
    assert set(out) == set(st.PRIMARY + st.SECONDARY)
    assert sorted(set(seen)) == [2, 3, 4]          # P, L and P+V; L+V has width 4 as well
    filed = np.column_stack([rows["L"], rows["V"]])[mask & (runner < st.N_TRAIN)]
    ours = np.column_stack([rows["L"][mask & (runner < st.N_TRAIN)], rows["V"][mask & (runner < st.N_TRAIN)]])
    np.testing.assert_array_equal(filed, ours)


# --- the day loop: a1, a2, a4 -----------------------------------------------------------------------------------

def test_day_loop_passes_duration_and_stamps_by_class(monkeypatch):
    calls = []

    def fake_run_day(**kw):
        calls.append(kw)
        return 1.0, 10.0, 3, "full", 1.0

    state = types.SimpleNamespace(fatigue_term=0.0, fitness=0.0, fatigue_metabolic=0.0, performance=0.0,
                                  economy_factor=1.0)
    phys = types.SimpleNamespace(state=lambda *a, **k: state)
    cohort = types.SimpleNamespace(of=lambda p: phys)
    monkeypatch.setattr(st, "run_day", fake_run_day)
    picks = {}
    real_pick = st.behavior_pick

    def spy_pick(pool, rid, week):
        picks[week] = real_pick(pool, rid, week)
        return picks[week]

    monkeypatch.setattr(st, "behavior_pick", spy_pick)
    p = st._profile(st.INDEX_OFFSET)
    log, truth = st.simulate_runner(p, cohort, st.ConstraintLayer())
    assert len(log) == 7 * st.WEEKS and len(truth) == 7 * st.WEEKS
    assert all("prescribed_duration_min" in kw and kw["prescribed_duration_min"] is not None for kw in calls)
    assert set(picks) == set(range(1, st.WEEKS + 1))   # one behavior pick per week; its stamping is the next test


def test_stamp_day_is_what_the_loop_applies(monkeypatch):
    seen = []
    real = st.stamp_day

    def spy(c, sel):
        out = real(c, sel)
        seen.append((c, sel, out))
        return out

    monkeypatch.setattr(st, "stamp_day", spy)
    monkeypatch.setattr(st, "run_day", lambda **kw: (1.0, 10.0, 3, "full", 1.0))
    state = types.SimpleNamespace(fatigue_term=0.0, fitness=0.0, fatigue_metabolic=0.0, performance=0.0,
                                  economy_factor=1.0)
    cohort = types.SimpleNamespace(of=lambda p: types.SimpleNamespace(state=lambda *a, **k: state))
    st.simulate_runner(st._profile(st.INDEX_OFFSET), cohort, st.ConstraintLayer())
    assert len(seen) == 7 * st.WEEKS
    for c, sel, out in seen:
        assert out == stamp_day(c, sel)
        if c["prescribed_activity_type"] != "rest" and \
                is_running(c["prescribed_activity_type"]) != is_running(sel["prescribed_activity_type"]):
            assert out["prescribed_activity_type"] == c["prescribed_activity_type"]


def test_build_rows_reads_the_view_and_the_member(monkeypatch):
    made = {}

    class FakeCohort:
        def __init__(self, world, central_optimum_au_per_day):
            made["args"] = (world, central_optimum_au_per_day)

    def fake_sim(p, cohort, constraint):
        log = [_e(w, d, status=("skipped" if (w, d) == (1, 3) else "full")) for w in range(1, st.WEEKS + 1)
               for d in range(1, 8)]
        truth = {pf.day_index(w, d): dict(fatigue_term=0.0, fitness=0.0, fatigue_metabolic=0.0, performance=0.0,
                                          economy_factor=1.0) for w in range(1, st.WEEKS + 1) for d in range(1, 8)}
        return log, truth

    monkeypatch.setattr(st, "PhysiologyCohort", FakeCohort)
    monkeypatch.setattr(st, "simulate_runner", fake_sim)
    rows = st.build_rows(1, "monotone", 350.0)
    assert made["args"] == ("monotone", 350.0)
    i_missed = pf.FEATURE_NAMES.index("missed_14d")
    d = 7
    assert rows["P"][rows["d"] == d][0, i_missed] == 1.0                                         # a gap
    assert rows["P"].shape[1] == pf.N_PARITY_FEATURES
    assert rows["L"].shape[1] == pf.N_PARITY_FEATURES + sum(w for _, w in st.L_BLOCKS)
    np.testing.assert_array_equal(rows["L"][:, :pf.N_PARITY_FEATURES], rows["P"])                # L contains P


# --- the next steps in order, evaluated in P before they land -----------------------

def _step_cols():
    return {name: set(cols) for name, cols in st.P_STEPS}


def _view_140():
    return [_e(w, d, score=0.4 + 0.004 * (7 * (w - 1) + d), rpe=3 + (d % 4)) for w in range(1, 21) for d in range(1, 8)
            if (w, d) not in ((2, 3), (11, 5))]


def test_p_steps_are_the_filed_orders_next_steps_in_order():
    assert [name for name, _ in st.P_STEPS] == ["adherence_lags_d84_d29", "load_lags", "high_lags",
                                                 "miles_lags", "missed_lags", "ewma", "busso"]
    assert st.FEATURE_GROUP_ORDER[:2] == ("adherence_lags", "load_lags")
    assert list(dict(st.P_STEPS)["adherence_lags_d84_d29"]) == [f"adherence_lag_{k}d" for k in range(84, 28, -1)]
    assert list(dict(st.P_STEPS)["load_lags"]) == [f"load_lag_{k}d" for k in range(84, 0, -1)]
    assert st.p_steps(0) == ()
    for bad in (-1, len(st.P_STEPS) + 1):
        with pytest.raises(ValueError):
            st.p_steps(bad)


def test_p_steps_are_cumulative_and_refuse_a_landed_step(monkeypatch):
    unlanded = [n for n in pf.FEATURE_NAMES if not any(n in c for c in _step_cols().values())]
    monkeypatch.setattr(pf, "FEATURE_NAMES", unlanded)
    assert st.p_steps(1) == ("adherence_lags_d84_d29",)
    assert st.p_steps(2) == ("adherence_lags_d84_d29", "load_lags")
    monkeypatch.setattr(pf, "FEATURE_NAMES", unlanded + ["adherence_lag_84d"])
    with pytest.raises(ValueError, match="already in parity_features"):
        st.p_steps(1)


def test_p_step_columns_are_l_blocks_columns():
    view = _view_140()
    series, x = pf.daily_series(view, 140), st.extra_series(view, 140)
    n = pf.N_PARITY_FEATURES
    sl = {k: slice(v.start - n, v.stop - n) for k, v in st.l_block_slices().items()}
    for d in (1, 20, 40, 90, 139):
        feats = st.log_features(series, x, d)
        a = st.p_step_columns("adherence_lags_d84_d29", series, x, d)
        assert a.size == 56
        np.testing.assert_array_equal(a, feats[sl["adherence_lags"]][:56])                     # days d-84 .. d-29
        np.testing.assert_array_equal(st.p_step_columns("load_lags", series, x, d), feats[sl["load_lags"]])
    assert st.p_step_columns("adherence_lags_d84_d29", series, x, 139)[-1] == x.adherence[139 - 29]
    # busso is step (7); share_lags, group (8), is never a step.
    with pytest.raises(ValueError):
        st.p_step_columns("share_lags", series, x, 5)


def test_build_rows_appends_the_steps_to_p_and_l_is_p_then_its_blocks(monkeypatch):
    def fake_sim(p, cohort, constraint):
        truth = {pf.day_index(w, d): dict(fatigue_term=0.0, fitness=0.0, fatigue_metabolic=0.0, performance=0.0,
                                          economy_factor=1.0) for w in range(1, st.WEEKS + 1) for d in range(1, 8)}
        return _view_140(), truth

    monkeypatch.setattr(st, "PhysiologyCohort", lambda world, central_optimum_au_per_day: None)
    monkeypatch.setattr(st, "simulate_runner", fake_sim)
    steps = ("adherence_lags_d84_d29", "load_lags")
    r0, r2 = st.build_rows(1, "turnover", 300.0), st.build_rows(1, "turnover", 300.0, steps)
    n, w = pf.N_PARITY_FEATURES, pf.N_PARITY_FEATURES + 56 + 84
    assert r2["P"].shape[1] == w
    np.testing.assert_array_equal(r2["P"][:, :n], r0["P"])                                       # nothing removed
    np.testing.assert_array_equal(r2["L"][:, :w], r2["P"])                                       # L contains P
    np.testing.assert_array_equal(r2["L"][:, w:], r0["L"][:, n:])                                # L's blocks unchanged
    sl = st.l_block_slices()
    L0 = r0["L"]
    np.testing.assert_array_equal(r2["P"][:, n:n + 56], L0[:, sl["adherence_lags"]][:, :56])
    np.testing.assert_array_equal(r2["P"][:, n + 56:], L0[:, sl["load_lags"]])
