"""The skip habit and the device record's reach.

S1 (adherence_model.simulate_adherence): a session reaching S1 is skipped when
_execution_uniform("skip", runner, week, day) < p_i, with p_i = 2 x SKIP_RATE x _execution_uniform("skip_propensity",
runner) (skip_propensity). The four tests:

(i)   run_day with two wearable records differing in every value, or None, gives identical outputs.
(ii)  Two profiles identical but for profile_type give identical skip sets.
(iii) The skipped set is identical under two different plans (as test_execution_draws's test 4 does for disrupted):
      the per-arm property check. Every arm executes a day through run_day, so the property is read at the
      function every arm shares, across plans and readings, and end to end through run_day, where the plan reaches
      the runner's state.
(iv)  Each runner's p_i lies in [0, 2 x SKIP_RATE], keyed by runner id (execution_traits' style).

Each test carries a control that it can bite (a non-empty skip set; records that differ; states that differ).
No arm is trained or run and no outcome is read.
"""
from __future__ import annotations

import dataclasses
import inspect

import pytest

from src.data_gen.profile_generator import PROFILE_TYPES
from src.data_gen.wearable_data import WearableSimulator
from src.simulation import adherence_model as am
from src.simulation import week_context as wc
from src.simulation.runner_physiology import EXECUTED_STATUSES, RUN_ACTIVITIES, PhysiologyReading, SimulatedPhysiology
from tests import leak_harness as LH

NEUTRAL = PhysiologyReading.neutral()
TIRED = dataclasses.replace(NEUTRAL, fatigue_term=0.9, fatigue_sensitivity=1.5)
DAYS = [(w, d) for w in range(1, 21) for d in range(1, 8)]
PLANS = [("easy_run", 5.0, 4, None), ("interval", 6.0, 9, None), ("cross_train", 0.0, 3, 45.0),
         ("long_run", 16.0, 6, None), ("strength_train", 0.0, 5, 30.0)]
# A week of a plan for the end-to-end checks: (activity, distance, RPE, duration) by day; None is rest.
WEEK_A = [("easy_run", 5.0, 4, None)] * 2 + [None] + [("easy_run", 5.0, 4, None)] * 3 + [None]
WEEK_B = [("interval", 6.0, 9, None), ("long_run", 16.0, 6, None), ("cross_train", 0.0, 3, 45.0),
          ("tempo_run", 7.0, 7, None), ("long_run", 18.0, 6, None), ("strength_train", 0.0, 5, 30.0), None]


@pytest.fixture(scope="module")
def runners(test_cohort):
    return test_cohort[:48]


def _sa(p, act, dist, rpe, dur, w, d, reading=NEUTRAL):
    m = wc.week_context(p.runner_id, w).executed_load_multiplier
    return am.simulate_adherence(p, act, dist if act in RUN_ACTIVITIES else 0.0, rpe, w, d,
                                 executed_load_multiplier=m, physiology=reading, prescribed_duration_min=dur)


def _played(p, week_plan, wearable=lambda p, w, d: None):
    """Twenty weeks of week_plan through run_day on a fresh SimulatedPhysiology: every output, and the state after."""
    phys = SimulatedPhysiology.for_profile(p)
    out = {}
    for w, d in DAYS:
        day = week_plan[d - 1]
        if day is None:
            continue
        act, dist, rpe, dur = day
        out[(w, d)] = am.run_day(phys, p, act, dist, rpe, w, d, wearable(p, w, d), prescribed_duration_min=dur)
    return out, LH.digest(phys.state(21, 1))


# (i) ---------------------------------------------------------------------------------------------------------------
def test_i_two_wearable_records_or_none_give_identical_run_day_outputs(runners):
    def real(p, w, d):
        return WearableSimulator.generate(p, week_number=w, day_number=d)

    def other(p, w, d):   # every float of every block halved, the device ACWR included
        return LH.scale_device_values(real(p, w, d), 0.5, acwr=True)

    n_hrv = n_rdy = n = 0
    for p in runners[:12]:
        for w, d in DAYS[::9]:
            a, b = real(p, w, d), other(p, w, d)
            n += 1
            n_hrv += a.primary_hrv() != b.primary_hrv()
            n_rdy += a.primary_readiness() != b.primary_readiness()
            assert LH.digest(a) != LH.digest(b)
    assert n_hrv == n and n_rdy == n, ("control: the records do not differ in HRV and readiness", n_hrv, n_rdy, n)
    for p in runners[:12]:
        base = _played(p, WEEK_B, real)
        assert _played(p, WEEK_B, other) == base, p.runner_id
        assert _played(p, WEEK_B) == base, p.runner_id


# (ii) --------------------------------------------------------------------------------------------------------------
def test_ii_two_profiles_identical_but_for_profile_type_give_identical_skip_sets(runners):
    assert set(PROFILE_TYPES) >= {p.profile_type for p in runners}
    first = None
    for t in PROFILE_TYPES:
        out = {(p.runner_id, w, d): _sa(dataclasses.replace(p, profile_type=t), "interval", 6.0, 9, None, w, d)
               for p in runners for w, d in DAYS}
        skipped = {k for k, v in out.items() if v[3] == "skipped"}
        if first is None:
            first = (skipped, out)
            assert skipped, "control: no skip in the sample, so the check would not bite"
        assert skipped == first[0], t
        assert out == first[1], t


# (iii) -------------------------------------------------------------------------------------------------------------
def test_iii_the_skipped_set_does_not_depend_on_the_plan_or_the_reading(runners):
    sets = []
    for act, dist, rpe, dur in PLANS:
        for reading in (NEUTRAL, TIRED):
            sets.append({(p.runner_id, w, d) for p in runners for w, d in DAYS
                         if _sa(p, act, dist, rpe, dur, w, d, reading)[3] == "skipped"})
    assert sets[0], "control: no skip in the sample, so the check would not bite"
    assert all(s == sets[0] for s in sets), [len(s) for s in sets]


def test_iii_end_to_end_two_plans_through_run_day_skip_the_same_sessions(runners):
    n_state = n_skip = 0
    for p in runners:
        (a, sa), (b, sb) = _played(p, WEEK_A), _played(p, WEEK_B)
        n_state += sa != sb
        both = a.keys() & b.keys()
        ka = {k for k in both if a[k][3] == "skipped"}
        kb = {k for k in both if b[k][3] == "skipped"}
        assert ka == kb, (p.runner_id, sorted(ka ^ kb))
        n_skip += len(ka)
        # and on a day one plan rests, the other's skip is the rule's, not the plan's
        for k in b.keys() - a.keys():
            assert (b[k][3] == "skipped") == (am._execution_uniform("skip", p.runner_id, *k)
                                              < am.skip_propensity(p.runner_id)
                                              and b[k][3] in EXECUTED_STATUSES | {"skipped"}), (p.runner_id, k)
    assert n_state == len(runners), ("control: the two plans leave the same state", n_state)
    assert n_skip > 0, "control: no skip on a day both plans run, so the check would not bite"


# (iv) --------------------------------------------------------------------------------------------------------------
def test_iv_each_runners_propensity_is_in_range_and_keyed_by_runner_id(monkeypatch):
    assert list(inspect.signature(am.skip_propensity).parameters) == ["runner_id"]
    ids = [f"r{i}" for i in range(20_000)]
    p = [am.skip_propensity(r) for r in ids]
    assert all(0.0 <= x <= 2.0 * am.SKIP_RATE for x in p)
    assert p == [am.skip_propensity(r) for r in ids]
    assert abs(sum(p) / len(p) - am.SKIP_RATE) < 1e-4   # Uniform(0, 0.01): mean's se is about 2e-5
    assert max(p) > 1.9 * am.SKIP_RATE and min(p) < 0.1 * am.SKIP_RATE   # the range is used, not a point
    monkeypatch.setattr(am, "SKIP_RATE", 4.0 * am.SKIP_RATE)   # read at call time: a mutated rate is live
    assert [am.skip_propensity(r) for r in ids[:200]] == [4.0 * x for x in p[:200]]


def test_iv_the_rate_is_declared_and_swept():
    assert am.SKIP_RATE == 0.005
    assert am.SKIP_RATE_SWEEP == (0.0, 0.005, 0.02) and am.SKIP_RATE in am.SKIP_RATE_SWEEP
