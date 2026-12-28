"""
The run-time guard on the economy
factor. ``PhysiologyTracker.state_at`` raises ``EconomyFactorNotPositiveError`` the moment an economy factor <= 0 is
reached, in place of returning it.

  G1  a constructed runner who over-runs enough raises it at each of the kept sweep points, in both worlds;
  G2  the same runner, on the same executed sessions, does not raise it at the main settings;
  G3  the boundary: a factor of exactly 0.0 raises it, and a factor just above 0 is returned;
  G4  the main runs' cohort cannot reach it at the main settings: on the study cohort's 3,000 generated profiles
      (build_profiles(3000)), the largest volume gain reachable
      under the single-run bound (every run executed at OVERRUN_MAX_MULTIPLE x the cap) is below 1;
  G5  (slow) over the declared test cohort's 48 training runners, the catalog-plan training-log generator and the
      five fixed drivers (logreg, xgb, logreg-interaction, xgb-fixed, heuristic; 8 runners x 20 weeks, selection
      hash-stubbed), in both worlds at the main settings, no runner raises it, and every state read has a factor > 0.

The kept points are those the single-run bound, (b), removes from the sweep, less those the published bound, (a),
removes (KEPT below).

The constructed runner: baseline 45 mi/week (cap = max_weekly_volume(45) = 90 mi, the largest cap less baseline),
training age 0.5 years (the training-age floor), six runs a week each executed at the main overrun size's largest
multiple of its share of the cap (1.575 x 90 / 6 mi), for 8 weeks. Its sessions are a
construction for the guard, not a generated runner.
"""
from __future__ import annotations

import math

import pytest

from src.data_gen import plan_catalog as pc
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp

REMOVED_UNDER_A = ((0.0070485, 2.66725), (0.0070485, 3.223), (0.009398, 2.1115), (0.009398, 2.66725),
                   (0.009398, 3.223))
REMOVED_UNDER_B = ((0.0023495, 3.223), (0.004699, 1.55575), (0.004699, 2.1115), (0.004699, 2.66725),
                   (0.004699, 3.223), (0.0070485, 1.0), (0.0070485, 1.55575), (0.0070485, 2.1115),
                   (0.0070485, 2.66725), (0.0070485, 3.223), (0.009398, 1.0), (0.009398, 1.55575),
                   (0.009398, 2.1115), (0.009398, 2.66725), (0.009398, 3.223))
KEPT = tuple(x for x in REMOVED_UNDER_B if x not in REMOVED_UNDER_A)
MAIN = (0.0010, 2.1115)
BASELINE_MI, AGE, WEEKS, RUN_DAYS = 45.0, 0.5, 8, (1, 2, 3, 4, 5, 6)
WORLDS = ("turnover", "monotone")


def test_the_kept_points_are_grid_points_and_none_is_removed():
    assert len(KEPT) == 10 and set(REMOVED_UNDER_A) <= set(REMOVED_UNDER_B)
    for s, rho in KEPT:
        assert s in gt.VOLUME_ECONOMY_SLOPE_SWEEP and rho in gt.VOLUME_ECONOMY_HISTORY_RATIO_SWEEP
    assert MAIN == (gt.VOLUME_ECONOMY_SLOPE, gt.VOLUME_ECONOMY_HISTORY_RATIO)


def _runner(world, rho):
    params = gt.draw_runner_physiology(gt.physiology_rng("guard-runner", rp.PHYSIOLOGY_SEED), 45.0)
    return rp.SimulatedPhysiology(params, 45.0, BASELINE_MI * gt.KM_PER_MILE, world, runner_id="guard-runner",
                                  training_age_years=AGE, volume_economy_history_ratio=rho)


def _over_run(phys):
    """Each morning's state read, then that day's run recorded: the executed share of the cap, x 1.575."""
    per_run = (1.0 + am.OVERRUN_SIZE[1]) * (1.0 + am.ROUND_TOLERANCE) * pc.max_weekly_volume(BASELINE_MI) / len(RUN_DAYS)
    factors = []
    for week in range(1, WEEKS + 1):
        for day in range(1, 8):
            factors.append(phys.state(week, day).economy_factor)
            if day in RUN_DAYS:
                phys.record(week, day, "easy_run", 3.0, per_run, per_run * 9.0, "full")
    return factors


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("point", KEPT, ids=[f"s{s}-rho{r}" for s, r in KEPT])
def test_an_over_running_runner_raises_at_each_kept_point(monkeypatch, point, world):
    slope, rho = point
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_SLOPE", slope)
    with pytest.raises(gt.EconomyFactorNotPositiveError, match="<= 0"):
        _over_run(_runner(world, rho))


@pytest.mark.parametrize("world", WORLDS)
def test_the_same_runner_does_not_raise_at_the_main_settings(monkeypatch, world):
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_SLOPE", MAIN[0])
    factors = _over_run(_runner(world, MAIN[1]))
    assert len(factors) == 7 * WEEKS and min(factors) > 0.0
    # the contrast is the guard's: at a kept point the same sessions raise it
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_SLOPE", KEPT[-1][0])
    with pytest.raises(gt.EconomyFactorNotPositiveError):
        _over_run(_runner(world, KEPT[-1][1]))


@pytest.mark.parametrize("world", WORLDS)
def test_the_boundary_exactly_zero_raises_and_just_above_is_returned(monkeypatch, world):
    """slope 2**-7 x m 1.0 (no training age) x (K_eff - B) 128 km/week is a volume gain of exactly 1.0, so with no
    strength session the factor is 1.0 x 0.0 = 0.0 exactly."""
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_SLOPE", 2.0 ** -7)
    params = gt.draw_runner_physiology(gt.physiology_rng("guard-runner", rp.PHYSIOLOGY_SEED), 45.0)
    base = 50.0
    at_zero = gt.PhysiologyTracker(params, strict_capacity_floor=False, baseline_weekly_km=base, world=world)
    at_zero.economy_k = lambda t: base + 128.0
    assert gt.VOLUME_ECONOMY_SLOPE * at_zero.volume_economy_slope_multiplier * 128.0 == 1.0
    with pytest.raises(gt.EconomyFactorNotPositiveError):
        at_zero.state_at(10.0)
    above = gt.PhysiologyTracker(params, strict_capacity_floor=False, baseline_weekly_km=base, world=world)
    above.economy_k = lambda t: base + 127.0
    s = above.state_at(10.0)
    assert s.economy_factor == 1.0 - 127.0 / 128.0 and s.economy_factor > 0.0


def test_the_study_cohort_cannot_reach_it_at_the_main_settings():
    from src.data_gen import profile_generator as pg
    worst = max(gt.VOLUME_ECONOMY_SLOPE * gt.volume_economy_history_multiplier(p.training_age_years)
                * (am.OVERRUN_MAX_MULTIPLE * pc.max_weekly_volume(p.weekly_mileage_baseline_mi)
                   - p.weekly_mileage_baseline_mi) * gt.KM_PER_MILE
                for p in pg.build_profiles(3000))
    assert 0.0 < worst < 1.0, worst


@pytest.mark.slow
@pytest.mark.parametrize("world", WORLDS)
def test_no_runner_raises_it_over_the_cohort_at_the_main_settings(world, tmp_path, monkeypatch):
    import importlib
    import os
    import zlib

    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen.log_store import LogStore
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.simulation import run_world
    from src.simulation.seeding import replicate_seed
    from src.simulation.training_split import build_training_split
    from tests import leak_harness as LH
    from tests.conftest import build_test_cohort

    seen = []
    real = gt.PhysiologyTracker.state_at

    def spy(self, *a, **k):
        s = real(self, *a, **k)
        seen.append(s.economy_factor)
        return s

    monkeypatch.setattr(gt.PhysiologyTracker, "state_at", spy)
    monkeypatch.chdir(tmp_path)
    training, _ = build_training_split(list(build_test_cohort()))
    LH.gen_logs(training, str(tmp_path / "gen"), world=world)   # the catalog plan, LogRegSimulation's generator
    n_gen = len(seen)

    def stub(*args, **kwargs):
        profile = kwargs.get("profile", args[0] if args else None)
        pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
        return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]

    def made(cls, **attrs):
        obj = object.__new__(cls)
        for k, v in attrs.items():
            setattr(obj, k, v)
        return obj

    runners = training[:8]
    drivers = {"logreg": ("logreg_simulation", "LogRegSimulation"), "xgb": ("xgb_simulation", "XGBSimulation"),
               "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation"),
               "xgb-fixed": ("xgb_fixed_simulation", "XGBFixedSimulation"),
               "heuristic": ("oracle_simulation", "HeuristicSimulation")}
    for name, (mod_name, cls) in drivers.items():
        module = importlib.import_module(f"src.simulation.{mod_name}")
        layer = ConstraintLayer()
        store = LogStore(log_dir=os.path.join("guard_logs", name))
        rec = type("Stub", (), {"select_plan": staticmethod(stub), "config": None})()
        sim = made(getattr(module, cls), constraint=layer, _constraint=layer, store=store, _store=store,
                   recommender=rec, _recommender=rec, label=name, config=None, world=run_world.World(world),
                   _physiology=rp.PhysiologyCohort(world=world),
                   _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                   _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                   _prev_adherence={p.runner_id: 1.0 for p in runners},
                   _last_distance={p.runner_id: 0.0 for p in runners},
                   _rec_adherence={p.runner_id: 1.0 for p in runners},
                   _injury_flags={p.runner_id: False for p in runners},
                   _log_history={p.runner_id: [] for p in runners})
        with replicate_seed(42), store.buffered():
            for week in range(1, 21):
                sim._run_week(runners, week, MARATHON_PHASE_SCHEDULE[week])
        for p in runners:
            sim._physiology.of(p).race_day_state()
    assert n_gen > 0 and len(seen) > n_gen
    assert all(math.isfinite(f) and f > 0.0 for f in seen), min(seen)
