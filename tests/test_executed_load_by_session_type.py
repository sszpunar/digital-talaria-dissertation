"""
``training_load.executed_load`` gates on activity class,
and strength carries session-RPE load.

  runs            reported RPE x executed duration when distance > 0 (unchanged)
  cross_train     reported RPE x executed duration
  strength_train  reported RPE x executed duration: a DECLARED observable, as a
                  coach would log it. The ground truth gives strength no
                  aerobic dose ("a strength session carries no aerobic dose and
                  no running distance", ground_truth_physiology.py:539); it acts
                  through economy and injury hazard instead.
  rest, and a session the ground truth does not count as executed: zero

The property test drives the production training-log generator (the one
leak_harness.gen_logs drives) on the test cohort's training split. It captures
the ground-truth session ``SimulatedPhysiology.record`` adds for each day, and
compares it with the log-derived load of that day's log entry, by session type.
The only declared difference on runs and cross-training is the RPE factor: the
log carries REPORTED RPE, the ground truth GOAL RPE. Both multiply the same
executed duration.

A second declared
difference, on runs only: the log's duration is the watch time (intake-pace
minutes over the observed performance), the ground truth's is the dose minutes
(intake-pace minutes x the economy factor, adherence_model.executed_duration_min
at the day's reading). So a run's dose is goal RPE x the dose minutes and its log
load reported RPE x the logged minutes. Cross-training and strength are unchanged.

The tests of cross-training and strength carrying load, and
of a strength day not counting as rest, are among them.
"""

from __future__ import annotations

import copy
import tempfile
from collections import Counter

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.performance_log import PerformanceLog
from src.data_gen.training_load import executed_load, is_running
from src.simulation.adherence_model import executed_duration_min
from src.simulation import ground_truth_physiology as gt
from src.simulation.runner_physiology import EXECUTED_STATUSES
from tests import leak_harness as LH

# ------------------------------------------------------------------ units, per session type

# (activity, actual distance, reported RPE, executed duration, load)
UNCHANGED = [
    ("easy_run", 5.0, 5, 45.0, 225.0),
    ("tempo_run", 0.0, 7, 30.0, 0.0),        # a run with no distance: the distance gate stands
    ("easy_run", 0.0, 1, 0.0, 0.0),          # a skipped run
    ("cross_train", 0.0, 1, 0.0, 0.0),       # a skipped cross-training day: no duration
    ("strength_train", 0.0, 1, 0.0, 0.0),    # a skipped strength day: no duration
    ("rest", 0.0, 1, 0.0, 0.0),
    ("rest", 0.0, 5, 30.0, 0.0),             # rest is zero whatever it carries
]
CHANGED = [
    ("cross_train", 0.0, 5, 45.0, 225.0),    # now visible in the log
    ("strength_train", 0.0, 6, 40.0, 240.0), # choice (b)
]


@pytest.mark.parametrize("a,dist,rpe,dur,want", UNCHANGED)
def test_unchanged_session_types_keep_their_load(a, dist, rpe, dur, want):
    assert executed_load(a, dist, rpe, dur) == want


@pytest.mark.parametrize("a,dist,rpe,dur,want", CHANGED)
def test_non_running_sessions_carry_session_rpe_load_on_executed_duration(a, dist, rpe, dur, want):
    assert executed_load(a, dist, rpe, dur) == want


def test_the_array_form_agrees_with_the_scalar_form_for_every_session_type():
    cases = UNCHANGED + CHANGED
    a, dist, rpe, dur, want = (np.array(c) for c in zip(*cases))
    got = executed_load(a, dist.astype(float), rpe.astype(float), dur.astype(float))
    assert got.tolist() == [float(w) for w in want]
    assert got.tolist() == [executed_load(*c[:4]) for c in cases]


# ------------------------------------------------------------------ parity: a strength day is not a rest day

def _entry(day, a, dist, dur, rpe, status="full"):
    return PerformanceLog(runner_id="r00000", week_number=1, day_number=day, training_phase="base",
                          prescribed_activity_type=a, prescribed_rpe_target=rpe, actual_distance_mi=dist,
                          actual_duration_min=dur, actual_rpe_reported=rpe, adherence_status=status)


def test_days_since_rest_does_not_count_an_executed_strength_day_as_rest():
    entries = [_entry(1, "easy_run", 4.0, 40.0, 5), _entry(2, "strength_train", 0.0, 40.0, 6)]
    f = pf.parity_features(entries, 1, 3)          # the start of day 3, d = 2
    assert f.days_since_rest == 3.0                # no rest since the log began (pre-log reads as rest)
    assert f.load_7d == 5 * 40.0 + 6 * 40.0


def test_days_since_rest_still_counts_a_skipped_strength_day_as_rest():
    entries = [_entry(1, "easy_run", 4.0, 40.0, 5), _entry(2, "strength_train", 0.0, 0.0, 1, "skipped")]
    assert pf.parity_features(entries, 1, 3).days_since_rest == 1.0


# ------------------------------------------------------------------ the property, on a generated cohort

def generate_with_ground_truth(profiles):
    """The production training logs for profiles, and the ground-truth sessions each day's run_day recorded."""
    from src.simulation import logreg_simulation as lsim
    sessions, current = {}, []
    add, run_day = gt.PhysiologyTracker.add, lsim.run_day

    def spy_add(self, session):
        current.append(session)
        return add(self, session)

    def spy_run_day(**kw):
        current.clear()
        # The day's reading, taken before the day
        # (read-only), gives the run's dose minutes.
        reading = kw["runner_physiology"].reading(kw["week_number"], kw["day_number"], kw["activity_type"])
        out = run_day(**kw)
        dose_min = executed_duration_min(kw["profile"], kw["activity_type"], out[0], reading)
        sessions[(kw["profile"].runner_id, kw["week_number"], kw["day_number"])] = (list(current), dose_min)
        return out

    with LH.patched(gt.PhysiologyTracker, "add", spy_add), LH.patched(lsim, "run_day", spy_run_day):
        logs = LH.gen_logs(profiles, tempfile.mkdtemp())
    return logs, sessions


CLASSES = ("run", "cross_train", "strength_train", "rest", "non-executed")


def classify(logs, sessions):
    """Per entry: its class, and whether the log-derived load and the ground truth's dose agree as declared."""
    n, ok, log_pos, dose_pos, rpe_differs, bad = Counter(), Counter(), Counter(), Counter(), Counter(), []
    for rid, entries in logs.items():
        for e in entries:
            # Each day carries its run's dose minutes too.
            s, dose_min = sessions[(rid, e.week_number, e.day_number)]
            a, dur = e.prescribed_activity_type, float(e.actual_duration_min)
            log = float(executed_load(a, e.actual_distance_mi, e.actual_rpe_reported, dur))
            dose = sum(x.low_load + x.high_load for x in s)
            if a == "rest":
                k, agree = "rest", not s and log == 0.0
            elif not s:
                k, agree = "non-executed", e.adherence_status not in EXECUTED_STATUSES and log == 0.0
            else:
                k = "run" if is_running(a) else a
                kind = {"run": gt.SessionKind.RUN, "cross_train": gt.SessionKind.CROSS_TRAIN,
                        "strength_train": gt.SessionKind.STRENGTH}[k]
                same = len(s) == 1 and s[0].kind is kind and e.adherence_status in EXECUTED_STATUSES
                # A run's dose is on its dose minutes.
                goal = float(e.prescribed_rpe_target) * (dose_min if k == "run" else dur)   # the ground truth's dose
                reported = float(e.actual_rpe_reported) * dur            # the log's load
                if k == "strength_train":
                    agree = same and dose == 0.0 and log == reported
                elif k == "run" and e.actual_distance_mi <= 0.0:
                    agree = same and dose == goal and log == 0.0
                else:
                    agree = same and dose == goal and log == reported
                rpe_differs[k] += e.actual_rpe_reported != e.prescribed_rpe_target
            n[k] += 1
            ok[k] += agree
            log_pos[k] += log > 0.0
            dose_pos[k] += dose > 0.0
            if not agree:
                bad.append((k, rid, e.week_number, e.day_number, a, e.adherence_status, log, dose))
    return n, ok, log_pos, dose_pos, rpe_differs, bad


@pytest.fixture(scope="module")
def generated(test_cohort):
    from src.simulation.training_split import build_training_split
    training, _ = build_training_split(copy.deepcopy(test_cohort))
    return generate_with_ground_truth(training)


def test_log_load_matches_the_ground_truth_dose_by_session_type(generated):
    n, ok, log_pos, dose_pos, rpe_differs, bad = classify(*generated)
    for k in CLASSES:
        print(f"{k:<15} entries {n[k]:>5}  agree {ok[k]:>5}  log>0 {log_pos[k]:>5}  dose>0 {dose_pos[k]:>5}  "
              f"reported RPE != goal {rpe_differs[k]:>5}")
    assert not bad, bad[:10]
    assert all(n[k] for k in CLASSES), n
    # strength: the log carries load and the ground truth carries none, as declared
    assert dose_pos["strength_train"] == 0 and log_pos["strength_train"] > 0
    # cross-training: both carry it
    assert log_pos["cross_train"] == dose_pos["cross_train"] > 0
    assert log_pos["rest"] == dose_pos["rest"] == log_pos["non-executed"] == dose_pos["non-executed"] == 0
