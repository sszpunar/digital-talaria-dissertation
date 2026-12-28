"""
The drift redesign. Reported RPE drifts against the session type's typical length, in both
directions: RPE_DRIFT_PER_HOUR x (executed duration - RPE_DRIFT_REFERENCE_MIN[type]) / 60 on the base step, rounded
and bounded to [1, 10].

- T1 the drift is zero at the reference. T2 it bites on long and short sessions. T3 a longer session of one type
  reports harder. T4 (b), (c) no double count (T4 (a) is tests/test_response_function.py::
  test_drift_never_reaches_the_dose). T5 the drift's shape is world-free. T7 the reference table is the catalog's
  median. T8 unreachable types are dormant and unknown types refused. T9 the scale bound. T10 the old readings bite.
  (T6, the leak control, is tests/test_value_property_leak.py.)
- Also: the rate assertion, with its sweep.

Nothing here selects, trains an arm or reads a limb.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import statistics
from collections import defaultdict

import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.profile_generator import build_profiles
from src.data_gen.training_load import runner_vdot, session_duration_min
from src.simulation import adherence_model as am
from src.simulation.runner_physiology import EXECUTED_STATUSES, PhysiologyCohort, PhysiologyReading
from tests import leak_harness as LH

NEUTRAL = PhysiologyReading.neutral()


@pytest.fixture(scope="module")
def profiles():
    return build_profiles(12)


def _call(p, reading, activity, distance, day, m=1.0, duration=None, rpe=4, week=3):
    return am.simulate_adherence(p, activity, distance, rpe, week, day, executed_load_multiplier=m,
                                 physiology=reading, prescribed_duration_min=duration)


def _base(rpe, p, week, day, reading):
    """The base step: one point harder only when the under-reach fired."""
    under = am.execution_share(p.runner_id, week, day, am.fatigue_execution_factor(reading))[1]
    return min(10, rpe + 1) if under else rpe


def _formula(base, activity, duration):
    return max(1, min(10, int(math.floor(base + am.rpe_drift(activity, duration) + 0.5))))


def _miles_for(p, activity, minutes):
    return minutes / session_duration_min(runner_vdot(p), activity, 1.0)


def test_the_rate_is_unchanged_and_its_range_widened():
    # The rate is 0.5 and its sweep range is [0.25, 2.6].
    assert am.RPE_DRIFT_PER_HOUR == 0.5
    assert am.RPE_DRIFT_PER_HOUR_SWEEP == (0.25, 0.5, 1.0, 2.0, 2.6)
    assert (min(am.RPE_DRIFT_PER_HOUR_SWEEP), max(am.RPE_DRIFT_PER_HOUR_SWEEP)) == (0.25, 2.6)


def test_the_drift_is_zero_at_the_reference(profiles, monkeypatch):
    for a, ref in am.RPE_DRIFT_REFERENCE_MIN.items():
        assert am.rpe_drift(a, ref) == 0.0
    p = profiles[0]
    out = _call(p, NEUTRAL, "long_run", 14.0, 4)
    assert out[3] in EXECUTED_STATUSES
    monkeypatch.setitem(am.RPE_DRIFT_REFERENCE_MIN, "long_run", out[1])
    assert _call(p, NEUTRAL, "long_run", 14.0, 4)[2] == _base(4, p, 3, 4, NEUTRAL)


def test_the_drift_bites_on_long_and_short_sessions(profiles):
    above = below = n = 0
    for p in profiles:
        for a in ("long_run", "easy_run"):
            ref = am.RPE_DRIFT_REFERENCE_MIN[a]
            for minutes in (ref - 75.0, ref - 40.0, ref, ref + 40.0, ref + 75.0):
                miles = _miles_for(p, a, max(5.0, minutes))
                for day in range(1, 8):
                    out = _call(p, NEUTRAL, a, miles, day)
                    if out[3] not in EXECUTED_STATUSES:
                        continue
                    base = _base(4, p, 3, day, NEUTRAL)
                    assert out[2] == _formula(base, a, out[1]), (p.runner_id, a, minutes, day)
                    above += out[2] > base
                    below += out[2] < base
                    n += 1
    assert n > 100 and above > 0 and below > 0, (n, above, below)


def test_a_longer_session_of_one_type_reports_harder(profiles):
    p = next(q for q in profiles if am.execution_traits(q.runner_id)[1] is None)   # a runner who does not round
    for a in ("easy_run", "long_run", "tempo_run"):
        for day in range(1, 8):
            outs = [_call(p, NEUTRAL, a, _miles_for(p, a, minutes), day) for minutes in range(10, 241, 5)]
            outs = [o for o in outs if o[3] in EXECUTED_STATUSES]
            if len(outs) < 10:
                continue
            assert all(x[1] <= y[1] and x[2] <= y[2] for x, y in zip(outs, outs[1:])), (a, day)
            # two sessions 120 or more minutes apart, neither at the scale bound, differ by >= 1
            for x in outs:
                for y in outs:
                    if y[1] - x[1] >= 120.0 and 1 < x[2] < 10 and 1 < y[2] < 10:
                        assert y[2] - x[2] >= 1, (a, day, x, y)


def test_drift_reads_only_the_activity_and_the_executed_duration(profiles):
    seen = {}
    for p in profiles[:6]:
        for econ in (0.9, 1.0, 1.4):
            for ft in (0.0, 0.5):
                for sens in (0.5, 1.0, 2.0):
                    r = PhysiologyReading(ft, econ, 1.0, sens)
                    for m in (0.5, 1.0):
                        for day in range(1, 8):
                            out = _call(p, r, "cross_train", 0.0, day, m=m, duration=70.0)
                            if out[3] not in EXECUTED_STATUSES:
                                continue
                            base = _base(4, p, 3, day, r)
                            assert out[2] == _formula(base, "cross_train", out[1])
                            key = (out[1], base)
                            assert seen.setdefault(key, out[2]) == out[2], key
    assert len(seen) > 10
    # The grid is non-running only; the running path's signature is shown by T5's identity.


def test_drift_moves_only_reported_rpe(profiles, monkeypatch):
    rows = {}
    for rate in (0.0, 0.5, 2.6):
        monkeypatch.setattr(am, "RPE_DRIFT_PER_HOUR", rate)
        rows[rate] = [_call(p, r, a, 8.0, day, duration=None if a != "cross_train" else 60.0)
                      for p in profiles[:6] for r in (NEUTRAL, dataclasses.replace(NEUTRAL, economy_factor=1.3))
                      for a in ("easy_run", "long_run", "cross_train") for day in range(1, 8)]
    strip = lambda rs: [(o[0], o[1], o[3], o[4]) for o in rs]
    assert strip(rows[0.0]) == strip(rows[0.5]) == strip(rows[2.6])
    assert [o[2] for o in rows[0.0]] != [o[2] for o in rows[2.6]]


def _dose_min(p, e, reading):
    """An entry's dose minutes: an executed run's executed_duration_min, else its logged time."""
    if e.prescribed_activity_type in am.RUN_ACTIVITIES and e.actual_distance_mi > 0.0 \
            and e.adherence_status in EXECUTED_STATUSES:
        return am.executed_duration_min(p, e.prescribed_activity_type, e.actual_distance_mi, reading)
    return e.actual_duration_min


@pytest.mark.parametrize("world", ["turnover", "monotone"])
def test_the_drift_is_world_free(test_cohort, tmp_path, monkeypatch, world):
    P = copy.deepcopy(list(test_cohort[:12]))
    d = str(tmp_path / "a")
    os.makedirs(d)
    H = LH.gen_logs(P, d, world=world)
    n = 0
    cohort = PhysiologyCohort(world=world)
    for p in P:
        ph = cohort.of(p)
        for e in sorted(H[p.runner_id], key=lambda e: (e.week_number, e.day_number)):
            reading = ph.reading(e.week_number, e.day_number, e.prescribed_activity_type)
            if e.adherence_status in EXECUTED_STATUSES and e.prescribed_activity_type != "rest":
                base = _base(e.prescribed_rpe_target, p, e.week_number, e.day_number, reading)
                # The drift reads an executed run's dose
                # minutes, not its logged (watch) time, and the replay records the dose minutes, as run_day does.
                assert e.actual_rpe_reported == _formula(base, e.prescribed_activity_type, _dose_min(p, e, reading)), \
                    (p.runner_id, e.week_number, e.day_number)
                n += 1
            ph.record(e.week_number, e.day_number, e.prescribed_activity_type, e.prescribed_rpe_target,
                      e.actual_distance_mi, _dose_min(p, e, reading), e.adherence_status)
    assert n > 500
    monkeypatch.setattr(am, "RPE_DRIFT_PER_HOUR", 0.0)
    d0 = str(tmp_path / "b")
    os.makedirs(d0)
    H0 = LH.gen_logs(P, d0, world=world)
    diff_fields = set()
    for rid in H:
        for e, e0 in zip(H[rid], H0[rid]):
            diff_fields |= {k for k in vars(e) if k != "log_id" and getattr(e, k) != getattr(e0, k)}
    assert diff_fields == {"actual_rpe_reported"}, diff_fields


def _reference_table(cohort):
    """The reference table's rule, recomputed."""
    by = defaultdict(list)
    for p in cohort:
        for w in range(1, 21):
            for day in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p):
                if day["prescribed_activity_type"] != "rest":
                    by[day["prescribed_activity_type"]].append(float(day["prescribed_duration_min"]))
    return {a: round(statistics.median(v), 1) for a, v in by.items()}


def test_the_reference_table_is_the_catalogs_median(test_cohort):
    table = _reference_table(test_cohort)
    assert table == am.RPE_DRIFT_REFERENCE_MIN
    assert set(table) == set(am.RPE_DRIFT_REFERENCE_MIN)
    assert not (am.RPE_DRIFT_NO_REFERENCE & set(table))


def test_unreachable_types_are_dormant_and_unknown_types_refused():
    # progression_run is admitted (prescribed in base and taper, with a reference); the two
    # types no template prescribes stay dormant.
    for a in ("incline_repeat", "speed_workout"):
        assert a in am.RPE_DRIFT_NO_REFERENCE and am.rpe_drift(a, 300.0) == 0.0
    assert "progression_run" not in am.RPE_DRIFT_NO_REFERENCE
    assert am.rpe_drift("progression_run", am.RPE_DRIFT_REFERENCE_MIN["progression_run"] + 60.0) > 0.0
    with pytest.raises(ValueError, match="no drift reference"):
        am.rpe_drift("walk", 60.0)


def test_the_scale_bound(profiles, monkeypatch):
    monkeypatch.setattr(am, "RPE_DRIFT_PER_HOUR", 2.6)
    lo = hi = 0
    for p in profiles:
        for day in range(1, 8):
            short = _call(p, NEUTRAL, "recovery_run", 0.5, day, rpe=3)
            long_ = _call(p, NEUTRAL, "tempo_run", 25.0, day, rpe=9)
            if short[3] in EXECUTED_STATUSES:
                assert short[2] >= 1
                lo += short[2] == 1
            if long_[3] in EXECUTED_STATUSES:
                assert long_[2] <= 10
                hi += long_[2] == 10
    assert lo > 0 and hi > 0, (lo, hi)


# The readings assume a run executed near its plan (within 10 min
# here), which an overrun run is not by design; the overrun habit is off.
def test_the_old_readings_bite(profiles, monkeypatch):
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    n = 0
    for p in profiles:
        miles = _miles_for(p, "easy_run", am.RPE_DRIFT_REFERENCE_MIN["easy_run"] - 70.0)
        for day in range(1, 8):
            out = _call(p, NEUTRAL, "easy_run", miles, day)
            if out[3] not in EXECUTED_STATUSES:
                continue
            base = _base(4, p, 3, day, NEUTRAL)
            assert am.RPE_DRIFT_REFERENCE_MIN["easy_run"] - out[1] >= 60.0
            assert out[2] < base                                      # this reading: below base
            planned = round(session_duration_min(runner_vdot(p), "easy_run", miles), 1)
            beyond_plan = max(0.0, out[1] - planned)
            assert min(10, int(math.floor(base + 0.5 * beyond_plan / 60.0 + 0.5))) == base   # the beyond-plan reading: base
            assert min(10, int(math.floor(base + 0.5 * out[1] / 60.0 + 0.5))) >= base        # minute zero: >= base
            n += 1
    assert n > 20
