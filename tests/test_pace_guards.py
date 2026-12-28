"""
Two guard tests for the logged pace:
  (a) On minute-rounders' executed runs where the rounding fired, the logged time is on the 5-minute grid and the
      dose minutes generally are not.
  (b) `pace_rng(r, w, d)` equals the generator built from the literal key text.

(a) guards the minute-rounder rule (a minute-rounder rounds the watch time, and the distance follows it): with the
rounding put back on the dose minutes it fails. (b) guards the key, `PACE_SEED|runner|week|day`: with the runner
dropped from the key it fails.
"""
from __future__ import annotations

import hashlib

import numpy as np

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.wearable_data import WearableSimulator
from src.simulation import adherence_model as am
from src.simulation import runner_physiology as rp

WEEKS = 20
GRID_TOL = 0.15   # minutes: the logged time is rounded to 0.1 and the distance to 0.01 mi (at most ~0.1 min)


def _minute_rounders(cohort, n=4):
    out = [p for p in cohort if am.execution_traits(p.runner_id)[1] == "min"][:n]
    assert len(out) == n, "too few minute-rounders in the test cohort"
    return out


def _on_grid(t: float) -> bool:
    return abs(t - am.ROUND_UNIT_MIN * round(t / am.ROUND_UNIT_MIN)) <= GRID_TOL


def _rounded_runs(p, monkeypatch):
    """Each executed running day of the catalog plan, live through run_day, on which the minute rounding fired:
    (activity, logged distance, logged minutes, dose minutes, the grid point, the day's reading)."""
    phys = rp.SimulatedPhysiology.for_profile(p)
    day = {}
    real_round, real_record, real_reading = am.round_to_grid, rp.SimulatedPhysiology.record, \
        rp.SimulatedPhysiology.reading

    def round_to_grid(x, unit):
        g = real_round(x, unit)
        if unit == am.ROUND_UNIT_MIN and g != x:
            day["grid"] = g
        return g

    def record(self, w, d, a, goal_rpe, distance_mi, duration_min, status):
        day["dose"] = duration_min
        return real_record(self, w, d, a, goal_rpe, distance_mi, duration_min, status)

    def reading(self, w, d, a):
        day["reading"] = real_reading(self, w, d, a)
        return day["reading"]

    monkeypatch.setattr(am, "round_to_grid", round_to_grid)
    monkeypatch.setattr(rp.SimulatedPhysiology, "record", record)
    monkeypatch.setattr(rp.SimulatedPhysiology, "reading", reading)
    runs = []
    for w in range(1, WEEKS + 1):
        wearable = WearableSimulator.generate(p, week_number=w, day_number=1)
        for s in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p):
            a = s["prescribed_activity_type"]
            day.clear()
            dist, dur, _, status, _ = am.run_day(
                runner_physiology=phys, profile=p, activity_type=a,
                prescribed_distance_mi=s["prescribed_distance_mi"],
                prescribed_duration_min=s["prescribed_duration_min"],
                prescribed_rpe_target=s["prescribed_rpe_target"],
                week_number=w, day_number=s["day_number"], wearable=wearable)
            if a in rp.RUN_ACTIVITIES and status in ("full", "partial") and dist > 0 and "grid" in day:
                runs.append((a, dist, dur, day["dose"], day["grid"], day["reading"]))
    monkeypatch.undo()
    return runs


def test_c1a_a_minute_rounders_logged_time_is_on_the_grid_and_its_distance_follows_it(test_cohort, monkeypatch):
    """Where a minute-rounder's rounding fired, the logged (watch) time is on the 5-minute grid, the dose
    minutes generally are not, and the distance is the grid time at the watch pace."""
    n_runs = logged_on = dose_on = 0
    for p in _minute_rounders(test_cohort):
        for a, dist, dur, dose, grid, reading in _rounded_runs(p, monkeypatch):
            n_runs += 1
            logged_on += _on_grid(dur)
            dose_on += _on_grid(dose)
            # the distance follows the watch time: the rounded minutes at the watch pace, to 0.01 mi
            assert abs(dist - grid / am.watch_minutes_per_mile(p, a, reading)) <= 0.005 + 1e-9, \
                (p.runner_id, a, dist, grid)
    assert n_runs >= 40, n_runs
    assert logged_on == n_runs, (logged_on, n_runs)
    assert dose_on <= 0.25 * n_runs, (dose_on, n_runs)


def test_c1b_the_pace_stream_is_the_literal_key():
    """pace_rng hashes PACE_SEED|runner|week|day. Each case below differs from the first in one part of
    the key only, so a key that drops the runner, the week or the day fails at least one of them."""
    cases = [("r1100000", 7, 3), ("r1100001", 7, 3), ("r1100000", 8, 3), ("r1100000", 7, 4), ("r1100000", 3, 7)]
    draws = []
    for r, w, d in cases:
        key = "5559606655155964395" + "|" + r + "|" + str(w) + "|" + str(d)
        literal = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big"))
        x, y = rp.pace_rng(r, w, d).standard_normal(4), literal.standard_normal(4)
        assert np.array_equal(x, y), (r, w, d)
        draws.append(x[0])
    assert len(set(draws)) == len(cases)
    assert rp.PACE_SEED == 5559606655155964395
