"""
The executed dose recorded, record-only.

The panels' numerator uses the executed dose, goal RPE x executed duration (the Foster dose the generator records).
`SimulatedPhysiology.record` computes that dose (`dose = float(goal_rpe) * float(duration_min)`) for every executed
non-rest session, before the session enters the tracker, whose `add` prunes its own dated stores. The log's
`actual_duration_min` is a run's watch time (`adherence_model.logged_duration_min`), not the dose minutes.

What is pinned here:
  (1) `record` keeps every dose it computes, as it computes it, per (week, day, activity type), and the doses equal the
      ones that entered the tracker (runs and cross-training; strength's dose is computed and kept, and enters no
      aerobic channel);
  (2) the record is taken before the prune: week 1's doses are still held at week 20, after the tracker has dropped
      them;
  (3) the record is record-only: with a record that keeps nothing, every state and every reading are the same, and
      a fork's record does not reach the run's;
  (4) every driver's panel file carries, per runner-week, the sum of the doses `record` computed for that runner's own
      physiology (not a counterfactual fork's), not one recomputed from the log's watch time;
  (5) the panel's reader refuses a dose record that is not the log's executed sessions.
"""

import math
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import dataclasses

import numpy as np
import pytest

from src.data_gen.performance_log import PerformanceLog, MARATHON_PHASE_SCHEDULE
from src.evaluation import estimand as E
from src.evaluation import panels as P
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp

from tests.test_race_day_file import DRIVERS, MEMBER, build, run, runners

EXECUTED = ("full", "partial")


def _phys(profile):
    return rp.SimulatedPhysiology.for_profile(profile)


# A constructed week: (day, activity, goal RPE, distance, dose minutes, status)
WEEK = (
    (1, "easy_run", 4, 5.0, 50.0, "full"),
    (2, "tempo_run", 7, 4.0, 33.3, "partial"),
    (3, "strength_train", 6, 0.0, 40.0, "full"),
    (4, "cross_train", 5, 0.0, 45.0, "full"),
    (5, "easy_run", 4, 5.0, 0.0, "skipped"),
    (6, "easy_run", 4, 5.0, 0.0, "disrupted"),
    (7, "rest", 1, 0.0, 0.0, "full"),
)


def test_record_keeps_every_dose_it_computes(runners, monkeypatch):
    """(1) Each executed non-rest session's dose, goal RPE x dose minutes, as `record` computes it, in order; none for
    rest, skipped or disrupted days. For a run and a cross-training session it is the load that entered the tracker."""
    entered = []
    real_add = gt.PhysiologyTracker.add

    def add(self, session):
        entered.append((session.day, session.kind, session.low_load + session.high_load))
        return real_add(self, session)

    monkeypatch.setattr(gt.PhysiologyTracker, "add", add)
    phys = _phys(runners[0])
    for day, act, rpe, dist, dur, status in WEEK:
        phys.record(1, day, act, rpe, dist, dur, status)
    assert phys.executed_doses == [(1, 1, "easy_run", 4 * 50.0), (1, 2, "tempo_run", 7 * 33.3),
                                   (1, 3, "strength_train", 6 * 40.0), (1, 4, "cross_train", 5 * 45.0)]
    aerobic = {(int(d) + 1): load for d, kind, load in entered if kind is not gt.SessionKind.STRENGTH}
    for week, day, act, dose in phys.executed_doses:
        if act != "strength_train":
            assert aerobic[day] == dose                     # the very dose that entered the tracker
    assert [k for _, k, _ in entered].count(gt.SessionKind.STRENGTH) == 1   # strength: a session, no aerobic dose


def test_the_record_is_taken_before_the_prune(runners):
    """(2) The tracker prunes its dated stores (`_prune`, RUNNING_WINDOW_D); the record is taken before that, so at
    week 20 it still holds week 1."""
    phys = _phys(runners[0])
    for w in range(1, 21):
        for d in range(1, 8):
            phys.record(w, d, "easy_run", 4, 3.0, 30.0 + w, "full")
    assert len(phys.executed_doses) == 140
    assert phys.executed_doses[0] == (1, 1, "easy_run", 4 * 31.0)
    held = [day for day, _ in phys._tracker._doses]
    assert min(held) > 7.0                                  # the tracker no longer holds week 1
    assert sorted((w, d) for w, d, _, _ in phys.executed_doses) == [(w, d) for w in range(1, 21) for d in range(1, 8)]


def test_the_record_is_record_only(runners):
    """(3) A record that keeps nothing gives the same states and readings, day by day; no draw is consumed by it; a
    fork's record is its own."""

    class Sink(list):
        def append(self, item):
            pass

    a, b = _phys(runners[0]), _phys(runners[0])
    b.executed_doses = Sink()
    rng = np.random.default_rng(7)
    for w in range(1, 6):
        for d in range(1, 8):
            act = ("easy_run", "tempo_run", "strength_train", "cross_train", "rest")[int(rng.integers(0, 5))]
            rpe, dur = int(rng.integers(2, 9)), float(rng.uniform(20, 80))
            status = ("full", "partial", "skipped")[int(rng.integers(0, 3))]
            dist = 0.0 if act in ("strength_train", "cross_train", "rest") else dur / 9.0
            ra, rb = a.reading(w, d, act), b.reading(w, d, act)
            assert ra == rb
            state = np.random.get_state()[1].copy()
            a.record(w, d, act, rpe, dist, dur, status)
            b.record(w, d, act, rpe, dist, dur, status)
            assert np.array_equal(np.random.get_state()[1], state)
            sa, sb = a.state(w, d), b.state(w, d)
            assert all((getattr(sa, f.name) == getattr(sb, f.name)) or (
                isinstance(getattr(sa, f.name), float) and math.isnan(getattr(sa, f.name))
                and math.isnan(getattr(sb, f.name))) for f in dataclasses.fields(sa))
    assert len(a.executed_doses) > 0 and list(b.executed_doses) == []
    held = list(a.executed_doses)
    f = a.fork()
    f.record(6, 1, "easy_run", 4, 3.0, 30.0, "full")
    assert a.executed_doses == held and len(f.executed_doses) == len(held) + 1


def _spy_record(mp, sim):
    """(runner, week, day) -> goal RPE x dose minutes for each session `record` adds for the run's own physiology
    (the cohort's object: the oracle's counterfactual weeks record into forks of it), recomputed here from record's
    own arguments."""
    seen = {}
    real = rp.SimulatedPhysiology.record

    def record(self, week_number, day_number, activity_type, goal_rpe, distance_mi, duration_min, status):
        cohort = getattr(sim, "_physiology", None)
        if (cohort is not None and cohort._by_runner.get(self.runner_id) is self
                and activity_type != "rest" and status in EXECUTED):
            seen[(self.runner_id, week_number, day_number)] = float(goal_rpe) * float(duration_min)
        return real(self, week_number, day_number, activity_type, goal_rpe, distance_mi, duration_min, status)

    mp.setattr(rp.SimulatedPhysiology, "record", record)
    return seen


@pytest.mark.parametrize("name", DRIVERS)
def test_every_driver_carries_the_dose_record_computed(name, runners, tmp_path, monkeypatch):
    """(4) The panel file's `executed_dose` for each runner-week is the sum of the doses `record` computed for that
    runner's own physiology that week, and the log's watch time does not give it."""
    monkeypatch.chdir(tmp_path)
    t, r = (2042, 44) if name in ("logreg", "TFN-no-physio", "heuristic") else (42, 42)
    _, sim = build(name, t, monkeypatch)
    doses = _spy_record(monkeypatch, sim)
    run(name, sim, runners, r)
    path = tmp_path / "data" / "race_day" / P.panel_file_name(name, MEMBER, "study", (t, r))
    pf_ = P.read_panel_file(path, member=MEMBER, cohort="study", arm=name, seed_pair=(t, r))
    store = getattr(sim, "store", None) or sim._store
    differs = 0
    for p, row in zip(runners, pf_.rows):
        logs = sorted(store.load_runner(p.runner_id), key=lambda e: (e.week_number, e.day_number))
        assert {(w, d) for (rid, w, d) in doses if rid == p.runner_id} == {
            (e.week_number, e.day_number) for e in logs
            if e.prescribed_activity_type != "rest" and e.adherence_status in EXECUTED}
        for w, rw in enumerate(row.weeks, start=1):
            want = sum(doses.get((p.runner_id, w, d), 0.0) for d in range(1, 8))
            assert rw.executed_dose == pytest.approx(want, rel=1e-12, abs=1e-9), (p.runner_id, w)
            watch = sum(e.prescribed_rpe_target * e.actual_duration_min for e in logs
                        if e.week_number == w and e.prescribed_activity_type != "rest"
                        and e.adherence_status in EXECUTED)
            differs += not math.isclose(watch, want, rel_tol=1e-9, abs_tol=1e-9)
    assert differs > 0                                      # the log's watch time would not have given it


def _log(rid, week, day, activity, rpe, dur, status="full"):
    return PerformanceLog(
        runner_id=rid, week_number=week, day_number=day, training_phase=MARATHON_PHASE_SCHEDULE[week],
        prescribed_activity_type=activity, prescribed_duration_min=dur, prescribed_rpe_target=rpe,
        proposed_activity_type=activity, proposed_distance_mi=0.0, proposed_duration_min=dur,
        proposed_rpe_target=rpe, proposed_weekly_volume_mi=0.0, actual_duration_min=dur * 0.9,
        actual_rpe_reported=1, adherence_status=status, adherence_score=1.0 if status == "full" else 0.0)


def _block(rid="r00007"):
    """140 days: rest on day 7; day 2 skipped in even weeks; otherwise easy (RPE 4); logged watch time 0.9 x the
    prescribed duration. The dose record: goal RPE x (prescribed duration + 1) for every executed session."""
    logs, doses = [], []
    for w in range(1, 21):
        for d in range(1, 8):
            if d == 7:
                logs.append(_log(rid, w, d, "rest", 1, 0.0))
                continue
            status = "skipped" if (d == 2 and w % 2 == 0) else "full"
            logs.append(_log(rid, w, d, "easy_run", 4, 30.0 + d, status))
            if status == "full":
                doses.append((w, d, "easy_run", 4 * (31.0 + d)))
    return logs, doses


def test_the_panel_week_is_the_sum_of_the_record():
    rid = "r00007"
    logs, doses = _block(rid)
    weeks = P.runner_weeks(logs, runner_id=rid, replicate_seed=42, executed_doses=doses)
    for w, rw in enumerate(weeks, start=1):
        assert rw.executed_dose == sum(x for (ww, _, _, x) in doses if ww == w)
        watch = sum(e.prescribed_rpe_target * e.actual_duration_min for e in logs
                    if e.week_number == w and e.adherence_status == "full" and e.prescribed_activity_type != "rest")
        assert rw.executed_dose != pytest.approx(watch)


def test_a_dose_record_that_is_not_the_logs_is_refused():
    """(5) One dose per executed non-rest log entry, of its activity type, and no other."""
    rid = "r00007"
    logs, doses = _block(rid)
    rest_day = (1, 7, "rest", 0.0)
    skipped_day = (2, 2, "easy_run", 120.0)
    for bad, match in ((doses[1:], "dose"),                                  # an executed session with no dose
                       (doses + [doses[0]], "dose"),                         # a session's dose twice
                       (doses + [rest_day], "dose"),                         # a dose for a rest day
                       (doses + [skipped_day], "dose"),                      # a dose for a skipped session
                       ([(doses[0][0], doses[0][1], "tempo_run", doses[0][3])] + doses[1:], "activity"),
                       ([(doses[0][0], doses[0][1], "easy_run", -1.0)] + doses[1:], "dose"),
                       ([(doses[0][0], doses[0][1], "easy_run", float("nan"))] + doses[1:], "dose")):
        with pytest.raises(E.RecordRefused, match=match):
            P.runner_weeks(logs, runner_id=rid, replicate_seed=42, executed_doses=bad)


def test_the_panel_file_carries_the_executed_dose(tmp_path):
    """The panel file's week holds `executed_dose`, a finite float >= 0, written and read back."""
    assert "executed_dose" in P.WEEK_FIELDS
    rid = "r00007"
    logs, doses = _block(rid)
    weeks = P.runner_weeks(logs, runner_id=rid, replicate_seed=42, executed_doses=doses)
    pf_ = P.PanelFile(arm="xgb", member=MEMBER, cohort="study", seed_pair=E.SEED_PAIRS[0], gate_recorded=False,
                      rows=(P.PanelRow(runner_id=rid, vdot0=45.0, weekly_mileage_baseline_mi=30.0, w_star=40.0,
                                       weeks=weeks),))
    path = P.write_panel_file(tmp_path, pf_)
    back = P.read_panel_file(path, member=MEMBER, cohort="study")
    assert [w.executed_dose for w in back.rows[0].weeks] == [w.executed_dose for w in weeks]
    bad = dataclasses.replace(pf_, rows=(dataclasses.replace(pf_.rows[0], weeks=(
        dataclasses.replace(weeks[0], executed_dose=-1.0),) + weeks[1:]),))
    with pytest.raises(E.RecordRefused, match="executed_dose"):
        P.write_panel_file(tmp_path, bad)
