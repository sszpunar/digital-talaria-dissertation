"""
The first lag group: the daily lags of the logged adherence_score, appended to the parity set after the nine, so
every bound arm receives it through parity_features.parity_vector, the one entry point. Each lag is the adherence_lags
block of tools/sufficiency_test.py, on a non-rest entry's day, else 0.0, at the nine's own depth of 28 days.

- APPENDED. The nine come first, unchanged, named and valued as before; the group follows; nothing is removed.
- THE DEFINITION. Each lag is the adherence_score of the view's non-rest entry on that day, else 0.0, oldest first,
  and equals the last 28 columns of the sufficiency test's adherence_lags block (so P's group is L's).
- TIMING. Only days before the read day are read: an entry on the read day or later moves nothing; an earlier
  non-rest entry's score moves its own lag and nothing else.
- EVERY BOUND ARM. Changing only one earlier entry's adherence_score moves the group's columns, and none of the nine,
  in every bound arm's training row and scoring input (the arms and helpers of tests/test_parity_wiring.py).
- THE FIXED MEMBERS. xgb-fixed and logreg-interaction never call parity_vector, at training or selection.

Models are stubbed or never fitted. Nothing here trains an arm, scores an outcome or reads a limb.
"""
from __future__ import annotations

import copy
import dataclasses
import types

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.parity_features import MISSED_STATUSES
from tests import leak_harness as LH
from tests import test_parity_wiring as PW

NINE = ["load_7d", "load_28d", "days_since_rest", "days_since_high", "volume_trend", "missed_14d",
        "high_share_28d", "pace_change_14d", "no_pace_info_14d"]
K = 28
WEEK = LH.READ_WEEK


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = list(test_cohort[:3])
    H = LH.gen_logs(P, str(tmp_path_factory.mktemp("adherence_group_H")))
    return types.SimpleNamespace(P=P, H=H, tmp=tmp_path_factory)


def _sorted(entries):
    return sorted(entries, key=lambda e: (e.week_number, e.day_number))


def _reference_group(view, d):
    """The group by its definition, computed here without the module: day d - K first, day d - 1 last."""
    out = np.zeros(K)
    for e in view:
        j = pf.day_index(e.week_number, e.day_number)
        if d - K <= j < d and e.prescribed_activity_type != "rest":
            out[j - (d - K)] = float(e.adherence_score)
    return out


def _with_score(entries, idx, score):
    out = list(entries)
    out[idx] = dataclasses.replace(out[idx], adherence_score=score)
    return out


def _last_scored_before(entries, d):
    """Index of the last executed (view) non-rest entry dated before day d, within K days."""
    idx = [i for i, e in enumerate(entries) if PW._day(e) < d and e.prescribed_activity_type != "rest"
           and e.adherence_status not in MISSED_STATUSES]
    assert idx and d - PW._day(entries[idx[-1]]) <= K, "no executed non-rest entry in the group's window"
    return idx[-1]


# ------------------------------------------------------------------ the module
def test_the_group_is_appended_after_the_nine_and_nothing_is_removed(world):
    assert pf.FEATURE_NAMES[:9] == NINE, "an earlier column was removed, renamed or moved"
    assert pf.FEATURE_NAMES[9:9 + K] == [f"adherence_lag_{k}d" for k in range(K, 0, -1)]
    assert pf.N_PARITY_FEATURES == 488 == len(pf.FEATURE_NAMES)
    view = pf.observed(_sorted(world.H[world.P[0].runner_id]))
    for w in (1, 2, 5, WEEK, 20):
        f = pf.parity_features(view, w, 1)
        v = pf.parity_vector(view, w, 1)
        assert v.shape == (488,)
        assert np.array_equal(v[:9], np.array([getattr(f, n) for n in NINE], dtype=float))


def test_each_lag_is_the_days_adherence_score_on_a_non_rest_entry_else_zero(world):
    for p in world.P:
        view = pf.observed(_sorted(world.H[p.runner_id]))
        assert any(e.prescribed_activity_type == "rest" for e in view), "no rest entry: the rest rule is unseen"
        for w in range(1, 21):
            got = pf.parity_vector(view, w, 1)[9:9 + K]
            assert np.array_equal(got, _reference_group(view, pf.day_index(w, 1))), (p.runner_id, w)
        assert (pf.parity_vector(view, 20, 1)[9:9 + K] > 0).any(), "no score reached the group"


def test_the_group_is_the_sufficiency_tests_adherence_block_at_its_last_28_days(world):
    from tools import sufficiency_test as st
    for p in world.P:
        view = pf.observed(_sorted(world.H[p.runner_id]))
        extra = st.extra_series(view, 7 * 20)
        series = pf.daily_series(view, 7 * 20)
        for d in range(1, 7 * 20):
            block = st._lags(extra.adherence, d, st.ADHERENCE_LAGS)
            assert np.array_equal(pf.features_at(series, d).as_array()[9:9 + K], block[-K:]), (p.runner_id, d)


def test_only_days_before_the_read_day_are_read(world):
    entries = _sorted(world.H[world.P[0].runner_id])
    d = pf.day_index(WEEK, 1)
    base = pf.parity_vector(pf.observed(entries), WEEK, 1)
    # the read day itself and every later day, every score changed: nothing moves
    assert any(PW._day(e) >= d and e.prescribed_activity_type != "rest" for e in entries)
    late = [dataclasses.replace(e, adherence_score=0.123) if PW._day(e) >= d else e for e in entries]
    assert np.array_equal(pf.parity_vector(pf.observed(late), WEEK, 1), base)
    # the last executed non-rest day before it: its own lag moves, and no other column
    i = _last_scored_before(entries, d)
    moved = pf.parity_vector(pf.observed(_with_score(entries, i, 0.123)), WEEK, 1)
    diff = np.flatnonzero(moved != base)
    assert list(diff) == [9 + K - (d - PW._day(entries[i]))], diff


def test_the_read_days_own_entry_moves_no_lag(world):
    """A lag that read the row's own day would move here."""
    entries = _sorted(world.H[world.P[0].runner_id])
    own = [i for i, e in enumerate(entries) if e.prescribed_activity_type != "rest"
           and e.adherence_status not in MISSED_STATUSES and e.day_number == 1 and 2 <= e.week_number <= 20]
    assert own, "no executed non-rest entry on a week's first day"
    for i in own:
        e = entries[i]
        a = pf.parity_vector(pf.observed(entries), e.week_number, 1)
        b = pf.parity_vector(pf.observed(_with_score(entries, i, e.adherence_score * 0.5 + 0.01)), e.week_number, 1)
        assert np.array_equal(a, b), (e.week_number, e.day_number)


# ------------------------------------------------------------------ every bound arm
@pytest.mark.parametrize("arm", PW.ARMS)
def test_every_bound_arms_training_row_carries_the_group(world, arm, monkeypatch):
    k = PW._row_key(world)
    rid = k[0]
    i = _last_scored_before(world.H[rid], pf.day_index(k[1], 1))
    base = PW._train(arm, world.P, PW._write(world, world.H), monkeypatch)
    want = pf.parity_vector(pf.observed(world.H[rid]), k[1], 1)[9:].astype(np.float32)
    assert PW._equal(arm, base[k][1][9:], want), f"{arm}: the row's group is not the parity set's"
    e = world.H[rid][i]
    H2 = {**world.H, rid: _with_score(world.H[rid], i, 0.5 * e.adherence_score + 0.01)}
    moved = PW._train(arm, world.P, PW._write(world, H2), monkeypatch)
    assert not PW._equal(arm, moved[k][1][9:], base[k][1][9:]), f"{arm}: the group does not reach the row"
    assert PW._equal(arm, moved[k][1][:9], base[k][1][:9]), f"{arm}: a score moved one of the nine"


@pytest.mark.parametrize("arm", PW.ARMS)
def test_every_bound_arms_scoring_input_carries_the_group(world, arm, monkeypatch):
    p, hist, pool = PW._scoring_case(world)
    i = _last_scored_before(hist, pf.day_index(WEEK, 1))
    x0, b0 = PW._score(arm, p, hist, pool, monkeypatch)
    assert (b0[:, 9:] == pf.parity_vector(hist, WEEK, 1)[9:].astype(np.float32)).all(), arm
    x1, b1 = PW._score(arm, p, _with_score(hist, i, 0.5 * hist[i].adherence_score + 0.01), pool, monkeypatch)
    assert not np.array_equal(b1[:, 9:], b0[:, 9:]), f"{arm}: the group does not reach the selection"
    assert np.array_equal(b1[:, :9], b0[:, :9]), f"{arm}: a score moved one of the nine"


# ------------------------------------------------------------------ the fixed members
def test_the_fixed_members_never_call_the_parity_set(test_cohort, tmp_path_factory, monkeypatch):
    """xgb-fixed and logreg-interaction, training rows and selection with a long history: no parity call."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    from src.models.logreg import logreg_interaction_recommender as li
    from src.models.xgb import xgb_fixed_recommender as xf
    from src.simulation.training_split import build_training_split
    training, evaluation = build_training_split(test_cohort)
    P = copy.deepcopy(list(training[:4]))
    d = str(tmp_path_factory.mktemp("adherence_group_fixed"))
    H = LH.gen_logs(P, d)
    hist = H[P[0].runner_id]
    assert len(hist) >= 100, "the history is not long enough to test"

    def refuse(*a, **k):
        raise AssertionError("a fixed member called parity_features.parity_vector")
    monkeypatch.setattr(pf, "parity_vector", refuse)
    X, _, _ = xf.training_rows(P, d)
    Xi, _, _ = li.build_training_data(P, d)
    assert len(X) and len(Xi)
    p = copy.deepcopy(evaluation[0])
    pool = [c for c in build_plan_catalog(12, MARATHON_PHASE_SCHEDULE[12], p)
            if c["prescribed_activity_type"] != "rest"]
    unbounded = {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}
    r = xf.XGBFixedRecommender(random_state=0)
    r.model = types.SimpleNamespace(predict=lambda X, *a, **k: np.arange(len(X), dtype=float))
    r._trained, r.input_range = True, unbounded
    assert r.select_plan(p, pool, hist) is r.select_plan(p, pool, [])
    q = li.LogRegInteractionRecommender()
    q.pipeline = types.SimpleNamespace(named_steps={}, decision_function=lambda X: np.arange(len(X), dtype=float))
    q._trained, q.input_range = True, unbounded
    assert q.select_plan(p, pool, hist) is q.select_plan(p, pool, [])
