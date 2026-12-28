"""
P = L: every group of tools/sufficiency_test.py's L, appended after the nine and the 28-day adherence group in the
declared order (the tool's P_STEPS (1) to (7), then L's share_lags block, group (8)), so every bound arm receives
L's whole information through parity_features.parity_vector. Two further tests:
P = L (every L block is a slice of the parity vector, byte for byte, and the width is L's) and EVERY ARM READS THE
SAME SET (logreg, xgb, two_tower and TFN, with the other bound arms, receive identical parity values).

- APPENDED. The 37 columns before them come first, unchanged, named and valued as before; nothing is removed.
- THE DEFINITION. Each group's columns equal a reference computed here from the view (exactly for the lags; to
  rounding for the decayed sums, whose order of summation differs), and equal the sufficiency tool's P_STEPS columns
  of the same name byte for byte (so what lands is what was evaluated, L's block).
- TIMING. Only days before the read day are read: every entry on or after it changed moves nothing; the read day's
  own entry moves nothing; one earlier entry, older than every window of the 37, moves only its own day's lag columns
  and the decayed sums, never one of the 37.
- EVERY BOUND ARM. That one earlier entry's change moves a group column, and none of the 37, in every bound arm's
  training row and scoring input (the arms and helpers of tests/test_parity_wiring.py).

Models are stubbed or never fitted. Nothing here trains an arm, scores an outcome or reads a limb.
"""
from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.parity_features import MISSED_STATUSES
from src.data_gen.training_load import executed_load, is_high_intensity, is_running
from tests import leak_harness as LH
from tests import test_parity_wiring as PW

BEFORE = (["load_7d", "load_28d", "days_since_rest", "days_since_high", "volume_trend", "missed_14d",
           "high_share_28d", "pace_change_14d", "no_pace_info_14d"]
          + [f"adherence_lag_{k}d" for k in range(28, 0, -1)])          # the first 37
B = len(BEFORE)
STEPS = ("adherence_lags_d84_d29", "load_lags", "high_lags", "miles_lags", "missed_lags", "ewma", "busso",
         "share_lags")                                                  # P_STEPS names, in order, then group (8)
EWMA_TAUS = (1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 60)
BUSSO_TAU3, BUSSO_TAUS = (1.3, 2.3, 3.3), (7, 14, 28)
NAMES = {"adherence_lags_d84_d29": [f"adherence_lag_{k}d" for k in range(84, 28, -1)],
         "load_lags": [f"load_lag_{k}d" for k in range(84, 0, -1)],
         "high_lags": [f"high_lag_{k}d" for k in range(84, 0, -1)],
         "miles_lags": [f"miles_lag_{k}d" for k in range(28, 0, -1)],
         "missed_lags": [f"missed_lag_{k}d" for k in range(84, 0, -1)],
         "ewma": [f"ewma_{s}_tau{t}d" for t in EWMA_TAUS for s in ("load", "high")],
         "busso": [f"busso_tau3_{t3}d_tau{t}d" for t3 in BUSSO_TAU3 for t in BUSSO_TAUS],
         "share_lags": [f"share_lag_{k}d" for k in range(84, 0, -1)]}
FIRST_DAY = {"adherence_lags_d84_d29": 84, "load_lags": 84, "high_lags": 84, "miles_lags": 28, "missed_lags": 84,
             "share_lags": 84}
SUMS = ("ewma", "busso")                                                # every earlier day reaches every column
WIDTH = {s: len(NAMES[s]) for s in STEPS}
OFFSET = {s: B + sum(WIDTH[t] for t in STEPS[:STEPS.index(s)]) for s in STEPS}
TOTAL = B + sum(WIDTH.values())
WEEK = LH.READ_WEEK


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = list(test_cohort[:3])
    H = LH.gen_logs(P, str(tmp_path_factory.mktemp("parity_groups_H")))
    return types.SimpleNamespace(P=P, H=H, tmp=tmp_path_factory)


def _sorted(entries):
    return sorted(entries, key=lambda e: (e.week_number, e.day_number))


def _load(e):
    return float(executed_load(e.prescribed_activity_type, e.actual_distance_mi, e.actual_rpe_reported,
                               e.actual_duration_min))


def _per_day(view, d):
    """Per day before d, computed here: load, high load, running miles, present, adherence (non-rest), share of plan
    done (non-rest, prescribed duration positive)."""
    load, high, miles, present, adh, share = (np.zeros(max(d, 1)) for _ in range(6))
    for e in view:
        j = pf.day_index(e.week_number, e.day_number)
        if not 0 <= j < d:
            continue
        x = _load(e)
        load[j] += x
        if x > 0.0 and is_high_intensity(e.prescribed_rpe_target):
            high[j] += x
        if is_running(e.prescribed_activity_type):
            miles[j] += e.actual_distance_mi
        present[j] = 1.0
        if e.prescribed_activity_type != "rest":
            adh[j] = float(e.adherence_score)
            if e.prescribed_duration_min > 0.0:
                share[j] = float(e.actual_duration_min) / float(e.prescribed_duration_min)
    return load[:d], high[:d], miles[:d], present[:d], adh[:d], share[:d]


def _reference(step, view, d):
    """A group's columns by their definition, computed here without the module or the tool."""
    load, high, miles, present, adh, share = _per_day(view, d)
    if step in FIRST_DAY:
        n = FIRST_DAY[step]
        series = {"adherence_lags_d84_d29": adh, "load_lags": load, "high_lags": high, "miles_lags": miles,
                  "missed_lags": 1.0 - present, "share_lags": share}[step]
        out = np.zeros(n)
        for j in range(max(0, d - n), d):
            out[j - (d - n)] = series[j]
        return out[:56] if step == "adherence_lags_d84_d29" else out
    age = d - np.arange(d)
    if step == "ewma":
        return np.array([sum(v[j] * np.exp(-age[j] / t) for j in range(d)) for t in EWMA_TAUS for v in (load, high)])
    out = []
    for t3 in BUSSO_TAU3:
        r = np.array([sum(load[k] * np.exp(-(j - k) / t3) for k in range(j + 1)) for j in range(d)])
        out += [sum(load[j] * r[j] * np.exp(-age[j] / t) for j in range(d)) for t in BUSSO_TAUS]
    return np.array(out)


def _cols(v, step):
    return v[OFFSET[step]:OFFSET[step] + WIDTH[step]]


def _old_entry(entries, d):
    """Index of an executed (view) non-rest entry with load, older than every window of the 37 (more than 28 days
    before d) and inside every 84-day group's window, not in the pace's first 14 days."""
    idx = [i for i, e in enumerate(entries) if 14 <= PW._day(e) < d - 28 and d - PW._day(e) <= 84
           and e.prescribed_activity_type != "rest" and e.adherence_status not in MISSED_STATUSES and _load(e) > 0.0]
    assert idx, "no executed non-rest entry with load in the groups' own window"
    return idx[-1]


def _changed(entries, i):
    """That entry with its adherence_score and its reported RPE (so its load) changed; nothing else."""
    e = entries[i]
    out = list(entries)
    out[i] = dataclasses.replace(e, adherence_score=0.5 * e.adherence_score + 0.01,
                                 actual_rpe_reported=e.actual_rpe_reported + 1 if e.actual_rpe_reported < 10
                                 else e.actual_rpe_reported - 1)
    return out


# ------------------------------------------------------------------ the module
def test_the_groups_are_appended_after_the_37_and_nothing_is_removed(world):
    assert pf.FEATURE_NAMES[:B] == BEFORE, "an earlier column was removed, renamed or moved"
    assert pf.FEATURE_NAMES[B:] == [n for s in STEPS for n in NAMES[s]]
    assert pf.N_PARITY_FEATURES == TOTAL == len(pf.FEATURE_NAMES)
    view = pf.observed(_sorted(world.H[world.P[0].runner_id]))
    for w in (1, 2, 5, WEEK, 20):
        v = pf.parity_vector(view, w, 1)
        assert v.shape == (TOTAL,)
        f = pf.parity_features(view, w, 1)
        assert np.array_equal(v[:9], np.array([getattr(f, n) for n in BEFORE[:9]], dtype=float))
        assert np.array_equal(v[9:B], np.array(f.adherence_lags, dtype=float))


@pytest.mark.parametrize("step", STEPS)
def test_each_groups_columns_are_their_definition(world, step):
    for p in world.P:
        view = pf.observed(_sorted(world.H[p.runner_id]))
        for w in range(1, 21):
            d = pf.day_index(w, 1)
            got, ref = _cols(pf.parity_vector(view, w, 1), step), _reference(step, view, d)
            if step in SUMS:
                np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9, err_msg=f"{p.runner_id} week {w}")
            else:
                assert np.array_equal(got, ref), (p.runner_id, w)
        if step != "missed_lags":
            assert (_cols(pf.parity_vector(view, 20, 1), step) > 0).any(), "nothing reached the group"


@pytest.mark.parametrize("step", STEPS)
def test_each_group_is_what_the_sufficiency_tool_evaluated(world, step):
    from tools import sufficiency_test as st
    for p in world.P:
        view = pf.observed(_sorted(world.H[p.runner_id]))
        extra = st.extra_series(view, 7 * 20)
        series = pf.daily_series(view, 7 * 20)
        for d in range(1, 7 * 20):
            got = _cols(pf.features_at(series, d).as_array(), step)
            ref = (st._lags(extra.share, d, st.SHARE_LAGS) if step == "share_lags"      # L's own block, not a step
                   else st.p_step_columns(step, series, extra, d))
            assert got.tobytes() == ref.tobytes(), (p.runner_id, d)


def test_the_tool_refuses_a_landed_step():
    from tools import sufficiency_test as st
    assert st.p_steps(0) == ()
    with pytest.raises(ValueError, match="already in parity_features"):
        st.p_steps(len(st.P_STEPS))


def test_only_days_before_the_read_day_are_read(world):
    entries = _sorted(world.H[world.P[0].runner_id])
    d = pf.day_index(WEEK, 1)
    base = pf.parity_vector(pf.observed(entries), WEEK, 1)
    assert any(PW._day(e) >= d and e.prescribed_activity_type != "rest" for e in entries)
    late = [PW._perturb(e) if PW._day(e) >= d else e for e in entries]
    assert np.array_equal(pf.parity_vector(pf.observed(late), WEEK, 1), base)
    i = _old_entry(entries, d)
    moved = pf.parity_vector(pf.observed(_changed(entries, i)), WEEK, 1)
    diff = set(np.flatnonzero(moved != base))
    j = PW._day(entries[i])
    allowed = set()
    for s in STEPS:
        if s in SUMS:
            allowed |= set(range(OFFSET[s], OFFSET[s] + WIDTH[s]))
        elif d - FIRST_DAY[s] <= j and j - (d - FIRST_DAY[s]) < WIDTH[s]:
            allowed.add(OFFSET[s] + (j - (d - FIRST_DAY[s])))
    assert diff and diff <= allowed, sorted(diff)
    assert not diff & set(range(B)), "the change moved one of the 37"


def test_the_read_days_own_entry_moves_no_group_column(world):
    entries = _sorted(world.H[world.P[0].runner_id])
    own = [i for i, e in enumerate(entries) if e.prescribed_activity_type != "rest"
           and e.adherence_status not in MISSED_STATUSES and e.day_number == 1 and 2 <= e.week_number <= 20]
    assert own
    for i in own:
        e = entries[i]
        a = pf.parity_vector(pf.observed(entries), e.week_number, 1)
        b = pf.parity_vector(pf.observed(_changed(entries, i)), e.week_number, 1)
        assert np.array_equal(a, b), (e.week_number, e.day_number)
        far = list(entries)
        far[i] = dataclasses.replace(e, actual_distance_mi=e.actual_distance_mi + 3.0)   # the day's miles too
        assert np.array_equal(pf.parity_vector(pf.observed(far), e.week_number, 1), a), (e.week_number, "miles")


# ------------------------------------------------------------------ every bound arm
@pytest.mark.parametrize("arm", PW.ARMS)
def test_every_bound_arms_training_row_carries_the_groups(world, arm, monkeypatch):
    k = PW._row_key(world)
    rid = k[0]
    i = _old_entry(world.H[rid], pf.day_index(k[1], 1))
    base = PW._train(arm, world.P, PW._write(world, world.H), monkeypatch)
    want = pf.parity_vector(pf.observed(world.H[rid]), k[1], 1)[B:].astype(np.float32)
    assert PW._equal(arm, base[k][1][B:], want), f"{arm}: the row's groups are not the parity set's"
    H2 = {**world.H, rid: _changed(world.H[rid], i)}
    moved = PW._train(arm, world.P, PW._write(world, H2), monkeypatch)
    assert not PW._equal(arm, moved[k][1][B:], base[k][1][B:]), f"{arm}: the groups do not reach the row"
    assert PW._equal(arm, moved[k][1][:B], base[k][1][:B]), f"{arm}: the change moved one of the 37"


@pytest.mark.parametrize("arm", PW.ARMS)
def test_every_bound_arms_scoring_input_carries_the_groups(world, arm, monkeypatch):
    p, hist, pool = PW._scoring_case(world)
    i = _old_entry(hist, pf.day_index(WEEK, 1))
    x0, b0 = PW._score(arm, p, hist, pool, monkeypatch)
    assert (b0[:, B:] == pf.parity_vector(hist, WEEK, 1)[B:].astype(np.float32)).all(), arm
    x1, b1 = PW._score(arm, p, _changed(hist, i), pool, monkeypatch)
    assert not np.array_equal(b1[:, B:], b0[:, B:]), f"{arm}: the groups do not reach the selection"
    assert np.array_equal(b1[:, :B], b0[:, :B]), f"{arm}: the change moved one of the 37"


# ------------------------------------------------------------------ P = L, and one set for every arm
def test_p_equals_l_every_l_block_is_in_the_parity_vector(world):
    """P = L. The parity set's width is the nine plus every L block, and at every day start each L block of
    the tool's log_features is a slice of the parity vector byte for byte (the adherence block is the early 56 days
    then the 28), so the rule R2(P) >= R2(L) - 0.05 holds by construction."""
    from tools import sufficiency_test as st
    assert TOTAL == pf.N_PARITY_FEATURES == 9 + sum(w for _, w in st.L_BLOCKS)
    sl = st.l_block_slices()
    for p in world.P:
        view = pf.observed(_sorted(world.H[p.runner_id]))
        series, extra = pf.daily_series(view, 7 * 20), st.extra_series(view, 7 * 20)
        for d in range(1, 7 * 20):
            v = pf.features_at(series, d).as_array()
            row = np.concatenate([v, st.log_features(series, extra, d)])
            for name, _ in st.L_BLOCKS:
                mine = (np.concatenate([_cols(v, "adherence_lags_d84_d29"), v[9:B]]) if name == "adherence_lags"
                        else _cols(v, name))
                assert row[sl[name]].tobytes() == mine.tobytes(), (p.runner_id, d, name)


def test_every_arm_reads_the_same_parity_set(world, monkeypatch):
    """logreg, xgb, two_tower and TFN (and every other bound arm) receive identical observables from
    parity_features, the whole set, at a training row and at a selection."""
    assert {"logreg", "xgb", "two_tower", "TFN"} <= set(PW.ARMS)
    k = PW._row_key(world)
    want_row = pf.parity_vector(pf.observed(world.H[k[0]]), k[1], 1).astype(np.float32)
    d = PW._write(world, world.H)
    rows = {arm: PW._train(arm, world.P, d, monkeypatch)[k][1] for arm in PW.ARMS}
    for arm, got in rows.items():
        assert got.shape[-1] == TOTAL, arm
        assert PW._equal(arm, got, want_row), f"{arm}: its training row's parity set is not parity_vector's"
    p, hist, pool = PW._scoring_case(world)
    want_sel = pf.parity_vector(hist, WEEK, 1).astype(np.float32)
    blocks = {arm: PW._score(arm, p, hist, pool, monkeypatch)[1] for arm in PW.ARMS}
    for arm, b in blocks.items():
        assert b.shape[-1] == TOTAL and (b == want_sel).all(), f"{arm}: its selection's parity set differs"
    first = blocks[PW.ARMS[0]][0]
    assert all(np.array_equal(b[0], first) for b in blocks.values()), "the arms' selection parity sets differ"
