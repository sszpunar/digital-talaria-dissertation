"""
The response function reading true state.

simulate_adherence reads the fatigue term (scaled by fatigue_sensitivity),
the economy factor and the hazard multiplier (dormant); reported RPE drifts
with duration as an observable only; run_day records the executed session
into the runner's true state on goal RPE.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from src.data_gen.plan_catalog import NON_RUNNING_SESSION_MIN
from src.data_gen.profile_generator import build_profiles
from src.data_gen.training_load import runner_vdot, session_pace_min_per_mile
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation.runner_physiology import (
    KM_PER_MILE, PhysiologyCohort, PhysiologyReading, SimulatedPhysiology, day_index)

NEUTRAL = PhysiologyReading.neutral()


@pytest.fixture(scope="module")
def profiles():
    return build_profiles(12)


def _call(p, reading, activity="easy_run", distance=6.0, rpe=4, week=3, day=2, duration=None):
    return am.simulate_adherence(p, activity, distance, rpe, week, day,
                                 executed_load_multiplier=1.0, physiology=reading,
                                 prescribed_duration_min=duration)


def _executed_days(profiles, reading):
    """(profile, day) pairs that execute (not skipped) under ``reading``."""
    out = []
    for p in profiles:
        for day in range(1, 8):
            if _call(p, reading, day=day)[3] in ("full", "partial"):
                out.append((p, day))
    return out


def test_physiology_reading_is_required(profiles):
    with pytest.raises(TypeError):
        am.simulate_adherence(profiles[0], "easy_run", 5.0, 4, 1, 1, executed_load_multiplier=1.0)


def test_execution_degrades_as_fatigue_rises(profiles):
    tired = dataclasses.replace(NEUTRAL, fatigue_term=0.5)
    exhausted = dataclasses.replace(NEUTRAL, fatigue_term=2.0)
    for p, day in _executed_days(profiles, NEUTRAL)[:20]:
        fresh_d, _, _, _, fresh_s = _call(p, NEUTRAL, day=day)
        tired_d, _, _, _, tired_s = _call(p, tired, day=day)
        ex_s = _call(p, exhausted, day=day)[4]
        assert ex_s < tired_s < fresh_s
        assert tired_d < fresh_d


def test_degradation_is_scaled_by_fatigue_sensitivity(profiles):
    p, day = _executed_days(profiles, NEUTRAL)[0]
    lo = PhysiologyReading(0.5, 1.0, 1.0, fatigue_sensitivity=0.5)
    hi = PhysiologyReading(0.5, 1.0, 1.0, fatigue_sensitivity=2.0)
    assert _call(p, hi, day=day)[4] < _call(p, lo, day=day)[4]
    # Without fatigue, sensitivity has nothing to scale.
    assert _call(p, dataclasses.replace(lo, fatigue_term=0.0), day=day) == \
           _call(p, dataclasses.replace(hi, fatigue_term=0.0), day=day)


def test_economy_factor_slows_a_run_and_nothing_else(profiles):
    # A minute-rounder rounds a run's duration to the 5-minute grid, so for that runner the economy factor also
    # moves the distance it rounds to. The property is pinned on a runner who does not round by minutes.
    p, day = next((p, d) for p, d in _executed_days(profiles, NEUTRAL)
                  if am.execution_traits(p.runner_id)[1] != "min")
    worse = dataclasses.replace(NEUTRAL, economy_factor=1.05)
    base_run, slow_run = _call(p, NEUTRAL, day=day), _call(p, worse, day=day)
    assert slow_run[0] == base_run[0]                              # same distance
    # Both durations are rounded to 0.1, so the bound is 0.05 x 1.05 + 0.05.
    # A worse economy slows the DOSE minutes; the logged
    # (watch) time reads the observed performance, not the economy factor, so it does not move.
    assert slow_run[1] == base_run[1]
    dose = lambda r: am.executed_duration_min(p, "easy_run", base_run[0], r)   # noqa: E731
    assert dose(worse) == pytest.approx(dose(NEUTRAL) * 1.05, abs=0.1025 + 1e-9)
    base_xt = _call(p, NEUTRAL, "cross_train", rpe=3, day=day, duration=NON_RUNNING_SESSION_MIN)
    slow_xt = _call(p, worse, "cross_train", rpe=3, day=day, duration=NON_RUNNING_SESSION_MIN)
    assert slow_xt == base_xt


def test_hazard_multiplier_is_dormant(profiles):
    assert am.READS_HAZARD_MULTIPLIER is False
    for p, day in _executed_days(profiles, NEUTRAL)[:10]:
        assert _call(p, dataclasses.replace(NEUTRAL, hazard_multiplier=0.315), day=day) == \
               _call(p, NEUTRAL, day=day)


def test_reported_rpe_drifts_with_duration(profiles):
    # Drift reads only executed time beyond the planned session,
    # so at intake economy (NEUTRAL) and multiplier 1.0 no session drifts, however long.
    n = 0
    for p, day in _executed_days(profiles, NEUTRAL)[:10]:
        short = _call(p, NEUTRAL, "easy_run", distance=3.0, day=day)
        long_ = _call(p, NEUTRAL, "long_run", distance=22.0, day=day)
        for (dist, dur, rpe, status, _), a in ((short, "easy_run"), (long_, "long_run")):
            if status in ("full", "partial"):
                assert rpe == max(1, min(10, int(math.floor(4 + am.rpe_drift(a, dur) + 0.5))))
        if short[3] in ("full", "partial") and long_[3] in ("full", "partial"):
            assert short[2] < 4 < long_[2], (short, long_)   # below its reference: easier; above: harder
            n += 1
    assert n > 0


def test_drift_never_reaches_the_dose(profiles, monkeypatch):
    # The same executed long run, with and without drift: reported RPE moves,
    # the runner's true state does not.
    # Drift reads only executed time beyond the planned
    # session, and this run has none. The reference is set to 0.0 here, so the whole executed duration drifts:
    # the property tested, that drift never reaches the dose, does not depend on the
    # reference.
    p = profiles[0]
    states, reported = [], []
    monkeypatch.setattr(am, "RPE_DRIFT_REFERENCE_MIN", {a: 0.0 for a in am.RPE_DRIFT_REFERENCE_MIN})
    for drift in (0.5, 2.6):
        monkeypatch.setattr(am, "RPE_DRIFT_PER_HOUR", drift)
        phys = SimulatedPhysiology.for_profile(p)
        res = am.run_day(phys, p, "long_run", 18.0, 4, 2, 3, executed_load_multiplier=1.0)
        reported.append(res[2])
        states.append(phys.state(2, 4))
    assert reported[1] > reported[0]
    assert states[0] == states[1]


def test_run_day_records_goal_rpe_times_executed_duration(profiles):
    p = profiles[1]
    phys = SimulatedPhysiology.for_profile(p)
    res = am.run_day(phys, p, "tempo_run", 6.0, 7, 1, 2, executed_load_multiplier=1.0)
    if res[3] not in ("full", "partial"):
        pytest.skip("drawn day skipped")
    # The run carries its zone speed, as the live record path gives it.
    zone_mps = 60.0 * KM_PER_MILE / session_pace_min_per_mile(runner_vdot(p), "tempo_run") / 3.6
    # The reference carries the same K_baseline
    # for_profile supplies (VOLUME_ECONOMY_SLOPE), so both sides have the
    # volume channel live. The property tested here --
    # dose = goal RPE x executed duration -- is unchanged by it.
    tracker = gt.PhysiologyTracker(phys.params, baseline_weekly_km=p.weekly_mileage_baseline_mi * KM_PER_MILE)
    # The dose is goal RPE x the DOSE minutes
    # (executed_duration_min at the day's reading), not x the logged (watch) time res[1].
    dose_min = am.executed_duration_min(p, "tempo_run", res[0], SimulatedPhysiology.for_profile(p).reading(1, 2, "tempo_run"))
    tracker.add(gt.ExecutedSession.run(day_index(1, 2), 7 * dose_min, 7, res[0], zone_mps))
    ref = tracker.state_at(day_index(1, 3), gt.STRENGTH_SPEED_REFERENCE_KMH)
    assert phys.state(1, 3) == ref
    assert ref.fitness_high > 0.0 and ref.fitness_low == 0.0      # goal RPE 7 is Zone 3


def test_nothing_is_recorded_for_rest_or_a_skipped_day(profiles):
    p = profiles[2]
    phys = SimulatedPhysiology.for_profile(p)
    am.run_day(phys, p, "rest", 0.0, 1, 1, 1)
    am.run_day(phys, p, "easy_run", 5.0, 4, 1, 2, executed_load_multiplier=0.0)    # disrupted
    # The fresh reference carries the same
    # K_baseline for_profile supplies. The property: nothing is
    # recorded for rest or a skipped day.
    fresh = gt.PhysiologyTracker(phys.params, baseline_weekly_km=p.weekly_mileage_baseline_mi * KM_PER_MILE
                                 ).state_at(day_index(1, 3))
    assert phys.state(1, 3) == fresh


def test_reading_is_read_only_and_fork_is_independent(profiles):
    p = profiles[3]
    phys = SimulatedPhysiology.for_profile(p)
    am.run_day(phys, p, "easy_run", 8.0, 4, 1, 1, executed_load_multiplier=1.0)
    r1 = phys.reading(1, 2, "easy_run")
    assert phys.reading(1, 2, "easy_run") == r1
    fork = phys.fork()
    am.run_day(fork, p, "long_run", 20.0, 4, 1, 2, executed_load_multiplier=1.0)
    assert phys.reading(1, 2, "easy_run") == r1
    assert fork.reading(1, 3, "easy_run").fatigue_term > phys.reading(1, 3, "easy_run").fatigue_term


def test_state_closes_the_loop(profiles):
    # A heavy week degrades the next day's execution against the same draws.
    p, day = next((p, d) for p, d in _executed_days(profiles, NEUTRAL) if d == 1)
    fresh = SimulatedPhysiology.for_profile(p)
    loaded = SimulatedPhysiology.for_profile(p)
    for d in range(1, 8):
        am.run_day(loaded, p, "long_run", 16.0, 6, 2, d, executed_load_multiplier=1.0)
    a = am.run_day(fresh, p, "easy_run", 6.0, 4, 3, 1, executed_load_multiplier=1.0)
    b = am.run_day(loaded, p, "easy_run", 6.0, 4, 3, 1, executed_load_multiplier=1.0)
    assert loaded.reading(3, 1, "easy_run").fatigue_term > 0.0
    assert b[4] < a[4]


def test_physiology_is_common_across_arms(profiles):
    a, b = PhysiologyCohort(), PhysiologyCohort()
    for p in profiles:
        assert a.of(p).params == b.of(p).params
    assert len({a.of(p).params for p in profiles}) == len(profiles)
    assert a.of(profiles[0]).params.baseline_vo2max_ml_kg_min == profiles[0].vo2_proxy


def test_a_cohort_reused_across_runs_fails_loudly(profiles):
    cohort, p = PhysiologyCohort(), profiles[4]
    am.run_day(cohort.of(p), p, "easy_run", 5.0, 4, 5, 1, executed_load_multiplier=1.0)
    with pytest.raises(ValueError):
        am.run_day(cohort.of(p), p, "easy_run", 5.0, 4, 1, 1, executed_load_multiplier=1.0)
