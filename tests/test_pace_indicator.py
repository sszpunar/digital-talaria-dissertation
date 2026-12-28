"""
The empty rule for the ninth parity column, ``no_pace_info_14d``: 1.0 when either set of runs is empty, or when the two
sets are the same runs (weeks 2 and 3); else 0.0. The eighth column is unaffected.

  (a) the indicator is 1.0 exactly on the empty and same-set reads, by enumeration: on hand-built logs that reach each
      case, and on every week-start read of the production generator's logs for constructed profiles outside every
      cohort, against an independent re-implementation of the two sets from the raw entries.
  (b) pace_change_14d is unchanged: on every read it equals, bit for bit, the three lines quoted below (the masks they
      index by are the same expressions, named). The identity is a theorem, so the test is a guard against an edit,
      not a count.
  (c) the indicator is invariant to scaling every logged pace (duration x k_time, distance x k_dist), and reads no
      pace value: with every E-zone run's log pace replaced by NaN, or by another value, the indicator is unchanged on
      every read.
  (d) its per-arm reach equals the eighth column's: changing only the ninth column at the arms' one entry point,
      pf.parity_vector, moves the ninth column of every bound arm's model input for every runner and nothing else in
      it, and moves the model input of no fixed member, the heuristic or TFN-B; changing only the eighth column the
      same way reaches the same set of arms (test_pace_in_log's BOUND and FIXED_UNBOUND).
      Two further tests cover the arms BOUND and FIXED_UNBOUND omit. TFN-no-physio, a reader the harness has no
      configuration for, through its own context builder: its context is RUNNER_CONTEXT_DIM wide, and a change to
      either column lands at that column's index in the parity block and nowhere else, in every context. The oracle,
      a non-reader, through the harness: neither column's change moves its model input (its played-week outcomes) or
      its selection. The non-reader case for the heuristic, xgb-fixed, logreg-interaction and TFN-B compares each
      arm's selections as well as L2 (LH.selections()), as the oracle's case does.
"""
from __future__ import annotations

import copy
import dataclasses
import types

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.training_load import ZONE_OF_ACTIVITY, is_running
from tests import conftest
from tests import leak_harness as LH
from tests.test_pace_in_log import BOUND, FIXED_UNBOUND
from tests.test_pace_in_log import NO_PHYSIO_READ_WEEKS, no_physio_index, no_physio_recommender

IDX = range(1_610_000, 1_610_024)
RESERVED = list(conftest._RESERVED) + [(conftest.TEST_COHORT_START, conftest.TEST_COHORT_START + conftest.TEST_COHORT_SIZE),
                                       LH.CONFIRMATORY]
WEEKS = 20
PACE = pf.FEATURE_NAMES.index("pace_change_14d")
FLAG = pf.FEATURE_NAMES.index("no_pace_info_14d")


@dataclasses.dataclass(frozen=True)
class E:
    week_number: int
    day_number: int
    prescribed_activity_type: str = "easy_run"
    prescribed_rpe_target: int = 4
    actual_distance_mi: float = 5.0
    actual_duration_min: float = 50.0
    actual_rpe_reported: int = 4
    adherence_status: str = "full"
    adherence_score: float = 1.0   # the protocol names adherence_score (the log's default, 1.0)
    prescribed_duration_min: float = 50.0   # share_lags reads it (share = actual / prescribed duration, on a non-rest entry with a positive prescribed duration); 50.0 is actual_duration_min's default, so a default entry is done as planned


def _e_runs(es):
    """(day index, position) of each executed E-zone run, re-implemented from pf's docstring."""
    return [(pf.day_index(e.week_number, e.day_number), i) for i, e in enumerate(es)
            if is_running(e.prescribed_activity_type) and ZONE_OF_ACTIVITY[e.prescribed_activity_type] == "E"
            and e.adherence_status in ("full", "partial") and e.actual_distance_mi > 0.0 and e.actual_duration_min > 0.0]


def _expected(es, d):
    """(empty, same-set) for the read at day index d, from the raw entries."""
    runs = _e_runs(es)
    recent = {i for day, i in runs if d - pf.PACE_WINDOW_D <= day < d}
    first = {i for day, i in runs if day < min(pf.PACE_WINDOW_D, d)}
    empty = not recent or not first
    return empty, (not empty) and recent == first


def _old_pace(series, d):
    """pace_change_14d, computed in the three lines below."""
    recent = series.e_run_log_pace[(series.e_run_day >= d - pf.PACE_WINDOW_D) & (series.e_run_day < d)]
    first = series.e_run_log_pace[series.e_run_day < min(pf.PACE_WINDOW_D, d)]
    return float(np.median(recent) - np.median(first)) if recent.size and first.size else 0.0


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    assert all(not (lo <= i < hi) for i in IDX for lo, hi in RESERVED), "a constructed index is in a reserved range"
    P = LH.build_profiles(IDX)
    return P, LH.gen_logs(P, str(tmp_path_factory.mktemp("pace_indicator")))


def _reads(H):
    for rid, es in H.items():
        for w in range(1, WEEKS + 1):
            yield rid, es, w, 7 * (w - 1)


# ---------------------------------------------------------------- (a) 1.0 exactly on the empty and same-set reads
WEEK = [E(1, d) for d in range(1, 8)]


@pytest.mark.parametrize("entries,week,want,case", [
    ([], 1, 1.0, "no log: both sets empty"),
    ([], 9, 1.0, "no log at week 9"),
    ([E(w, d) for w in (1, 2, 3, 4) for d in range(1, 8)], 2, 1.0, "week 2: both windows are days 0-6, the same runs"),
    ([E(w, d) for w in (1, 2, 3, 4) for d in range(1, 8)], 3, 1.0, "week 3: both windows are days 0-13, the same runs"),
    ([E(w, d) for w in (1, 2, 3, 4) for d in range(1, 8)], 4, 0.0, "week 4: the windows differ, both non-empty"),
    ([E(2, d) for d in range(1, 8)], 4, 1.0, "runs in week 2 only: at week 4 both windows hold exactly those runs"),
    ([E(w, d) for w in (1, 2) for d in range(1, 8)], 5, 1.0, "no run in days 14-27: the recent set is empty"),
    ([E(w, d, "tempo_run", 7) for w in (1, 2, 3, 4) for d in range(1, 8)], 5, 1.0, "no E-zone run at all"),
    ([E(w, d, adherence_status="skipped") for w in (1, 2) for d in range(1, 8)]
     + [E(w, d) for w in (3, 4) for d in range(1, 8)], 5, 1.0, "the first window's runs all missed: it is empty"),
    ([E(w, d, adherence_status="partial") for w in (1, 2, 3, 4) for d in range(1, 8)], 5, 0.0, "partial runs count"),
])
def test_a_hand_built_cases(entries, week, want, case):
    got = pf.parity_vector(entries, week, 1)[FLAG]
    assert got == want, case
    empty, same = _expected(entries, 7 * (week - 1))
    assert got == float(empty or same), case


def test_a_every_generated_read_is_flagged_exactly_when_empty_or_same_set(logs):
    _, H = logs
    tally = {"empty": 0, "same-set": 0, "informative": 0}
    for rid, es, w, d in _reads(H):
        empty, same = _expected(es, d)
        got = pf.parity_vector(es, w, 1)[FLAG]
        assert got == float(empty or same), (rid, w, empty, same, got)
        tally["empty" if empty else "same-set" if same else "informative"] += 1
    assert all(tally.values()), f"a case is never reached, so the enumeration does not test it: {tally}"


# ---------------------------------------------------------------- (b) the eighth column is unchanged
def test_b_the_pace_column_is_the_earlier_computation_bit_for_bit(logs):
    _, H = logs
    cases = [(f"generated {rid}", es, w) for rid, es, w, _ in _reads(H)] + \
            [("hand-built", [E(ww, dd, actual_duration_min=40.0 + ww + dd) for ww in (1, 2, 3, 4, 5) for dd in (1, 3, 5)], w)
             for w in range(1, 8)]
    nonzero = 0
    for label, es, w in cases:
        d = pf.day_index(w, 1)
        want = _old_pace(pf.daily_series(es, d), d)
        got = pf.parity_vector(es, w, 1)[PACE]
        assert np.float64(got).tobytes() == np.float64(want).tobytes(), (label, w, got, want)
        nonzero += want != 0.0
    assert nonzero > 0, "the pace column is 0.0 on every read, so the identity tests nothing"


# ---------------------------------------------------------------- (c) invariant to a pace scale; reads no pace
def _scaled(es, k_time=1.0, k_dist=1.0):
    return [dataclasses.replace(e, actual_duration_min=e.actual_duration_min * k_time,
                                actual_distance_mi=e.actual_distance_mi * k_dist) for e in es]


@pytest.mark.parametrize("k_time,k_dist", [(0.5, 1.0), (1.7, 1.0), (3.0, 1.0), (1.0, 0.6), (1.0, 2.5), (2.0, 0.5)])
def test_c_the_indicator_is_invariant_to_scaling_every_logged_pace(logs, k_time, k_dist):
    _, H = logs
    for rid, es, w, _ in _reads(H):
        assert pf.parity_vector(es, w, 1)[FLAG] == pf.parity_vector(_scaled(es, k_time, k_dist), w, 1)[FLAG], (rid, w)


def test_c_the_indicator_reads_no_pace_value(logs):
    _, H = logs
    flagged = unflagged = 0
    for rid, es, w, d in _reads(H):
        s = pf.daily_series(es, d)
        want = pf.features_at(s, d).no_pace_info_14d
        for pace in (np.full_like(s.e_run_log_pace, np.nan), s.e_run_log_pace[::-1].copy(), s.e_run_log_pace + 7.0,
                     -s.e_run_log_pace):
            assert pf.features_at(dataclasses.replace(s, e_run_log_pace=pace), d).no_pace_info_14d == want, (rid, w)
        flagged += want == 1.0
        unflagged += want == 0.0
    assert flagged and unflagged, (flagged, unflagged)


# ---------------------------------------------------------------- (d) its per-arm reach is the eighth column's
@pytest.fixture(scope="module")
def reach(test_cohort, tmp_path_factory):
    """
    The harness on 12 runners of the test cohort (the graph pool needs more than K_NEIGHBORS = 5), as
    test_pace_in_log's reach check builds it, run three times on the same logs: as built, and with one column of
    pf.parity_vector's output changed (x -> 1 - x for the ninth; x -> x + 0.25 for the eighth) and every other column
    as returned. The oracle is run on each of the three as well, with its selections (LH.selections()).
    FIXED_UNBOUND's arms are run with their selections captured too (``picks``), in the same runs and the same order.
    """
    P = copy.deepcopy(list(test_cohort[:12]))
    d = str(tmp_path_factory.mktemp("pace_indicator_reach"))
    H = LH.gen_logs(P, d)
    A = LH.Harness(P, P, d)
    real = pf.parity_vector

    def changed(col, fn):
        def parity_vector(*a, **k):
            v = np.array(real(*a, **k), dtype=float)
            v[col] = fn(v[col])
            return v
        return parity_vector

    mp = pytest.MonkeyPatch()
    runs = {}
    oracle = {}
    picks = {}   # FIXED_UNBOUND's selections, {label: {config: {runner: digest}}}
    try:
        for label, f in (("base", real), ("ninth", changed(FLAG, lambda x: 1.0 - x)),
                         ("eighth", changed(PACE, lambda x: x + 0.25))):
            mp.setattr(pf, "parity_vector", f)
            # BOUND, then FIXED_UNBOUND with each arm's selections captured.
            runs[label], picks[label] = {c: A.run(c, P, H) for c in BOUND}, {}
            for c in FIXED_UNBOUND:
                with LH.selections() as sel:
                    runs[label][c] = A.run(c, P, H)
                picks[label][c] = dict(sel)
            with LH.selections() as sel:   # the oracle, a non-reader, and its selection
                oracle[label] = (A.run("oracle", P, H), dict(sel))
    finally:
        mp.undo()
    return types.SimpleNamespace(P=P, H=H, runs=runs, oracle=oracle, picks=picks)


def _moved(reach, which, config, col):
    a, b = reach.runs["base"][config], reach.runs[which][config]
    out = set()
    for r in a:
        assert len(a[r]["P"]) == len(b[r]["P"]) and len(a[r]["P"]), (config, r, "no parity capture")
        for x, y in zip(a[r]["P"], b[r]["P"]):
            others = [c for c in range(x.shape[-1]) if c != col]
            assert np.array_equal(x[..., others], y[..., others]), (config, which, r, "another column moved")
            if not np.array_equal(x[..., col], y[..., col]):
                out.add(r)
    return out


@pytest.mark.parametrize("config", BOUND)
def test_d_the_ninth_column_reaches_every_bound_arm_as_the_eighth_does(reach, config):
    everyone = {p.runner_id for p in reach.P}
    assert _moved(reach, "ninth", config, FLAG) == everyone, config
    assert _moved(reach, "eighth", config, PACE) == everyone, config


@pytest.mark.parametrize("config", FIXED_UNBOUND)
def test_d_neither_column_reaches_a_fixed_member_the_heuristic_or_tfn_b(reach, config):
    """Neither column's change moves the arm's model input (L2) or its selection. Each of the four arms selects from
    its candidates by what it computes from them (the heuristic's pool sizes; xgb-fixed's and logreg-interaction's
    scores; TFN-B's Banister readiness), and none of that reads the parity set, so no selection may move."""
    sel = reach.picks["base"][config]
    assert len(sel) == len(reach.P), f"{config}: a selection is not captured"
    for which in ("ninth", "eighth"):
        d = LH.diff_runs(reach.runs["base"][config], reach.runs[which][config])
        assert d["L2"][0] == 0, f"{config}: the {which} column reaches its model input: {d}"
        assert reach.picks[which][config] == sel, f"{config}: the {which} column moves its selection"


# TFN-no-physio and the oracle.
def _one_column_changed(real, col, fn):
    """pf.parity_vector with column ``col`` replaced by fn of it and every other column as returned (the fixture's
    ``changed``, at module level)."""
    def parity_vector(*a, **k):
        v = np.array(real(*a, **k), dtype=float)
        v[col] = fn(v[col])
        return v
    return parity_vector


def test_d_the_ninth_column_reaches_tfn_no_physio_at_its_own_index_as_the_eighth_does(reach, monkeypatch):
    """TFN-no-physio's context, as its own builder makes it from the plan-makers' view, for every runner at four read
    weeks: RUNNER_CONTEXT_DIM wide, and a change to the ninth (x -> 1 - x) or the eighth (x -> x + 0.25) column lands
    at that column's index in the parity block and nowhere else. NOT COVERED: its select_plan's hand-off of the
    context to the scorer."""
    from src.models.tfn.cross_attention_scorer import RUNNER_CONTEXT_DIM
    rec = no_physio_recommender(reach.P)
    real = pf.parity_vector
    n = 0
    for p in reach.P:
        for w in NO_PHYSIO_READ_WEEKS:
            hist = pf.observed(LH.history(reach.H, p.runner_id, w))
            base = rec._build_runner_context(p, hist, (w, 1))
            assert base.shape == (RUNNER_CONTEXT_DIM,), (p.runner_id, w, base.shape)
            for col, fn in ((FLAG, lambda x: 1.0 - x), (PACE, lambda x: x + 0.25)):
                monkeypatch.setattr(pf, "parity_vector", _one_column_changed(real, col, fn))
                got = rec._build_runner_context(p, hist, (w, 1))
                monkeypatch.setattr(pf, "parity_vector", real)
                assert got.shape == (RUNNER_CONTEXT_DIM,), (p.runner_id, w, col, got.shape)
                lands = np.flatnonzero(got != base).tolist()
                assert lands == [no_physio_index(col)], (p.runner_id, w, pf.FEATURE_NAMES[col], lands)
            n += 1
    assert n == len(reach.P) * len(NO_PHYSIO_READ_WEEKS)


def test_d_neither_column_reaches_the_oracles_input_or_its_selection(reach):
    a, sel_a = reach.oracle["base"]
    assert len(a) == len(reach.P) and all(len(v["L2"]) for v in a.values()), "oracle: no played-week capture"
    assert len(sel_a) == len(reach.P), "oracle: a selection is not captured"
    for which in ("ninth", "eighth"):
        b, sel_b = reach.oracle[which]
        d = LH.diff_runs(a, b)
        assert d["L2"][0] == 0, f"oracle: the {which} column reaches what it plays: {d}"
        assert sel_b == sel_a, f"oracle: the {which} column moves its selection"
