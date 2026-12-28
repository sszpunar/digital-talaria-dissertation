"""
test_executed_duration_nonrunning.py
------------------------------------
Every non-running session once executed at 0 minutes and 0 AU:
ConstraintLayer._duration_at_proposed_pace tested "zero for no distance"
before its documented "with no proposed distance the proposed duration
stands", and simulate_adherence derived duration from distance, which is 0.0
for cross_train and strength_train. Now the corrected duration stands, and
simulate_adherence scales THAT duration by final_score x availability for
every activity not in RUN_ACTIVITIES. Running sessions are unchanged.
"""
import dataclasses

import pytest

from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.data_gen.plan_catalog import NON_RUNNING_SESSION_MIN, RPE_BY_ACTIVITY
from src.data_gen.profile_generator import build_profiles
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation.runner_physiology import (
    EXECUTED_STATUSES, RUN_ACTIVITIES, PhysiologyReading, SimulatedPhysiology)

NEUTRAL = PhysiologyReading.neutral()
XT_RPE = RPE_BY_ACTIVITY["cross_train"]


@pytest.fixture(scope="module")
def runners(test_cohort):
    return test_cohort[:20]


def _xt(p, week, day, availability=1.0, duration=NON_RUNNING_SESSION_MIN, activity="cross_train",
        rpe=XT_RPE, reading=NEUTRAL):
    return am.simulate_adherence(p, activity, 0.0, rpe, week, day, executed_load_multiplier=availability,
                                 physiology=reading, prescribed_duration_min=duration)


def _find(runners, pred, activity="cross_train", rpe=XT_RPE):
    for p in runners:
        for w in range(1, 21):
            for d in range(1, 8):
                r = _xt(p, w, d, activity=activity, rpe=rpe)
                if pred(r[4]):
                    return p, w, d, r
    raise AssertionError("no such day in the first 20 runners of the test cohort")


def _plan(activity, distance, duration, rpe, **kw):
    base = dict(runner_id="r0", week_number=5, day_number=2, training_phase="build",
                proposed_activity_type=activity, proposed_distance_mi=distance,
                proposed_duration_min=duration, proposed_rpe_target=rpe,
                proposed_weekly_volume_mi=30.0, previous_week_actual_volume_mi=28.0,
                previous_week_prescribed_volume_mi=28.0, adherence_score_last_week=1.0,
                is_injured=False)
    base.update(kw)
    return ProposedPlan(**base)


def _spy_sessions(monkeypatch):
    """Sessions built by ExecutedSession.cross_train / .strength, as (kind, session)."""
    made = []
    for name in ("cross_train", "strength"):
        orig = getattr(gt.ExecutedSession, name)

        def spy(cls, *a, _f=orig, _n=name, **k):
            s = _f(*a, **k)
            made.append((_n, s))
            return s
        monkeypatch.setattr(gt.ExecutedSession, name, classmethod(spy))
    return made


def test_fully_completed_cross_train_executes_at_exactly_non_running_session_min(runners, monkeypatch):
    p, w, d, r = _find(runners, lambda s: s == 1.0)
    dist, dur, _, status, score = r
    assert (score, status, dist) == (1.0, "full", 0.0)
    assert dur == NON_RUNNING_SESSION_MIN == 45.0
    # through run_day -> record: the dose is RPE x 45 exactly, 225 AU at RPE 5
    phys = SimulatedPhysiology.for_profile(p)   # before the spy: calibration builds its own sessions
    made = _spy_sessions(monkeypatch)
    out = am.run_day(phys, p, "cross_train", 0.0, XT_RPE, w, d, executed_load_multiplier=1.0,
                     prescribed_duration_min=NON_RUNNING_SESSION_MIN)
    assert out[1] == 45.0
    assert [n for n, _ in made] == ["cross_train"]
    session = made[0][1]
    # cross_train is RPE 4, so the dose is 180 AU; the value follows RPE_BY_ACTIVITY.
    assert session.low_load + session.high_load == XT_RPE * NON_RUNNING_SESSION_MIN == XT_RPE * 45.0


def test_half_completed_cross_train_executes_at_about_half_and_is_not_none(runners):
    _, _, _, r = _find(runners, lambda s: 0.45 <= s <= 0.55)
    dist, dur, _, status, score = r
    assert status == "partial" and status in EXECUTED_STATUSES
    assert dur == round(NON_RUNNING_SESSION_MIN * score, 1)
    assert 0.45 * 45.0 - 0.05 <= dur <= 0.55 * 45.0 + 0.05
    assert dur > 0.0
    _, _, _, full = _find(runners, lambda s: s == 1.0)
    assert dur < full[1]     # partial completion is distinguishable from full ...
    assert dur != 0.0        # ... and from none


def test_cross_train_with_zero_availability_is_disrupted_not_a_zero_minute_completion(runners, monkeypatch):
    # A missed session, skipped or disrupted, is labeled 0.0 (adherence_model, S0: "A missed session is labeled 0.0"),
    # so a positive label is a session executed, not a behavioral skip.
    p, w, d, r = _find(runners, lambda s: s > 0.0)   # executed: not a behavioral skip
    dist, dur, _, status, _ = _xt(p, w, d, availability=0.0)
    assert status == "disrupted"
    assert status not in EXECUTED_STATUSES
    assert (dist, dur) == (0.0, 0.0)
    phys = SimulatedPhysiology.for_profile(p)
    made = _spy_sessions(monkeypatch)
    out = am.run_day(phys, p, "cross_train", 0.0, XT_RPE, w, d, executed_load_multiplier=0.0,
                     prescribed_duration_min=NON_RUNNING_SESSION_MIN)
    assert out[3] == "disrupted"
    assert made == []        # nothing enters the true state: not a completed 0-minute session


@pytest.mark.parametrize("activity", ["cross_train", "strength_train"])
@pytest.mark.parametrize("scenario", [
    {},                                                                       # no disruption
    {"adherence_score_last_week": 0.5, "previous_week_actual_volume_mi": 5.0},   # partial
    {"previous_week_actual_volume_mi": 0.0},                                  # abstention
])
def test_corrected_duration_of_a_non_running_day_is_the_prescribed_duration(activity, scenario):
    rep = ConstraintLayer().validate(_plan(activity, 0.0, NON_RUNNING_SESSION_MIN,
                                           RPE_BY_ACTIVITY[activity], **scenario))
    assert rep.corrected_activity_type == activity
    assert rep.corrected_distance_mi == 0.0
    assert rep.corrected_duration_min == NON_RUNNING_SESSION_MIN
    assert rep.corrected_duration_min != 0.0


def test_running_session_corrected_to_zero_distance_still_has_zero_duration():
    plan = _plan("easy_run", 8.0, 80.0, 4)
    assert ConstraintLayer._duration_at_proposed_pace(plan, 0.0) == 0.0


def test_running_session_duration_still_rescales_at_the_proposed_pace():
    plan = _plan("easy_run", 8.0, 80.0, 4)
    assert ConstraintLayer._duration_at_proposed_pace(plan, 4.0) == 40.0
    assert ConstraintLayer._duration_at_proposed_pace(plan, 8.0) == 80.0
    # through validate: a partial week caps the volume at 5.0 x 1.1 = 5.5 mi
    rep = ConstraintLayer().validate(_plan("easy_run", 8.0, 80.0, 4, adherence_score_last_week=0.5,
                                           previous_week_actual_volume_mi=5.0))
    assert rep.disruption_scenario == "partial"
    assert rep.corrected_distance_mi == 5.5
    assert rep.corrected_duration_min == 55.0


def test_strength_session_has_nonzero_executed_duration_and_zero_ground_truth_dose(runners, monkeypatch):
    rpe = RPE_BY_ACTIVITY["strength_train"]
    p, w, d, r = _find(runners, lambda s: s >= 0.85, activity="strength_train", rpe=rpe)
    assert r[3] in EXECUTED_STATUSES and r[1] > 0.0
    phys = SimulatedPhysiology.for_profile(p)
    made = _spy_sessions(monkeypatch)
    out = am.run_day(phys, p, "strength_train", 0.0, rpe, w, d, executed_load_multiplier=1.0,
                     prescribed_duration_min=NON_RUNNING_SESSION_MIN)
    assert out[1] > 0.0
    assert out[1] == round(NON_RUNNING_SESSION_MIN * out[4], 1)
    strength = [s for n, s in made if n == "strength"]
    assert len(strength) == 1 and not [s for n, s in made if n == "cross_train"]
    assert strength[0].low_load == 0.0 and strength[0].high_load == 0.0   # no dose


# The amount is the execution share (no under-reach or obligation fires on these four days), and r00000 is a
# minute-rounder (execution_traits: unit "min"), so each duration sits on the 5-minute grid; the recovery run rounds up
# past 4.0 mi and its label is capped at 1.0. The path the test is named for is the duration from the distance at
# the runner's pace.
# The pin margin: the four reported RPEs below
# do not move. Each is its base plus RPE_DRIFT_PER_HOUR x (executed - RPE_DRIFT_REFERENCE_MIN) / 60, rounded:
#   easy_run     4 + 0.5 x (65.0 - 103.2) / 60  = 3.682 -> 4   (0.182 above the 3.5 boundary)
#   long_run     6 + 0.5 x (150.0 - 111.9) / 60 = 6.318 -> 6   (0.182 below the 6.5 boundary)
#   tempo_run    7 + 0.5 x (50.0 - 96.2) / 60   = 6.615 -> 7   (0.115 above the 6.5 boundary)
#   recovery_run 3 + 0.5 x (45.0 - 68.9) / 60   = 2.801 -> 3   (0.301 above the 2.5 boundary)
# A re-derived reference table that flips a pin moves it by a boundary of this size, and is read so.
PINNED_RUNS = [
    (("easy_run", 6.0, 4, 3, 2), (5.95, 65.0, 4, "full", 0.9917)),
    (("long_run", 14.0, 6, 5, 4), (13.74, 150.0, 6, "full", 0.9814)),
    (("tempo_run", 6.0, 7, 9, 2), (5.59, 50.0, 7, "full", 0.9317)),
    (("recovery_run", 4.0, 3, 2, 6), (4.12, 45.0, 3, "full", 1.0)),
]


@pytest.mark.parametrize("args,expected", PINNED_RUNS)
def test_running_executed_duration_path_is_unchanged(args, expected):
    p = build_profiles(12)[0]
    assert p.runner_id == "r00000"
    a, dist, rpe, w, d = args
    assert a in RUN_ACTIVITIES
    assert am.simulate_adherence(p, a, dist, rpe, w, d, executed_load_multiplier=1.0, physiology=NEUTRAL) == expected
    # the duration argument is not read for a running activity
    assert am.simulate_adherence(p, a, dist, rpe, w, d, executed_load_multiplier=1.0, physiology=NEUTRAL,
                                 prescribed_duration_min=999.0) == expected


def test_non_running_duration_is_not_slowed_by_the_economy_factor(runners):
    p, w, d, _ = _find(runners, lambda s: s >= 0.85)
    worse = dataclasses.replace(NEUTRAL, economy_factor=1.05)
    assert _xt(p, w, d, reading=worse) == _xt(p, w, d)


@pytest.mark.parametrize("activity", ["cross_train", "strength_train"])
def test_missing_duration_for_a_non_running_session_is_refused_not_read_as_zero(runners, activity):
    with pytest.raises(ValueError, match="prescribed_duration_min is required"):
        am.simulate_adherence(runners[0], activity, 0.0, 5, 1, 1, executed_load_multiplier=1.0, physiology=NEUTRAL)
