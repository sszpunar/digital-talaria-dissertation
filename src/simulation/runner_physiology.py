"""
The simulator's ownership of each runner's ground-truth physiology.

One ``SimulatedPhysiology`` per runner per run. Before a day is executed the
behavior model is given a ``PhysiologyReading`` (the state quantities it
reacts to plus the runner's ``fatigue_sensitivity``) and after it is executed
the session is recorded into the runner's state. Reading never mutates, so a
counterfactual (the oracle's candidate weeks) plays against a ``fork()``.

Reading also keeps a record of the mornings it read and their least
performance, for the race-day file (src/simulation/race_day_record.py), and
record() keeps every dose it computes, goal RPE x executed duration, before
the session enters the tracker and so before the tracker prunes, for the panel
file (src/evaluation/panels.py). Both records reach no reading, state, draw or
log; a fork carries its own copy.

What enters the dose
--------------------
The executed session's aerobic dose is the session's GOAL (prescribed) RPE
times its executed duration (Foster session-RPE with the planned intensity).
Reported RPE -- which drifts with duration -- is an observable only and never
reaches the dose. Channel routing is by goal RPE.

Architectures never import this module or the ground truth; they read only
the log (``src/data_gen/parity_features.py``).
"""

from __future__ import annotations

import copy
import hashlib
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Dict, Iterator, Optional

import numpy as np

from src.data_gen import profile_generator as pg       # the same module as the line below
from src.data_gen.daniels import race_time_from_vdot
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.training_load import (
    NON_RUNNING_ACTIVITIES, ZONE_OF_ACTIVITY, runner_vdot, session_pace_min_per_mile)
from src.simulation import ground_truth_physiology as gt
from src.simulation import race_day as race_day_field

# Seed of the physiology hash stream. Keyed by runner_id only, so every arm
# meets the same physiological runner (common draws across arms).
PHYSIOLOGY_SEED = 20261104

# Seed of the pace stream: the observation noise on a running session's
# performance (gt.observe_performance), keyed by runner, week and day only,
# so every plan-maker meets the same observed run on the same day. Drawn once
# by `python -c "import secrets; print(secrets.randbits(63))"`.
# It is not one of the seeds the study resets.
PACE_SEED = 5559606655155964395

# Activity types that are runs: every zoned type except the two non-running
# sessions, declared once in training_load.
RUN_ACTIVITIES = frozenset(set(ZONE_OF_ACTIVITY) - NON_RUNNING_ACTIVITIES)

EXECUTED_STATUSES = frozenset({"full", "partial"})

KM_PER_MILE = 1.609344


def day_index(week_number: int, day_number: int) -> float:
    """Elapsed days since the block start for a 1-based (week, day)."""
    return 7.0 * (week_number - 1) + (day_number - 1)


def pace_rng(runner_id: str, week_number: int, day_number: int) -> np.random.Generator:
    """
    The pace stream for one runner-day: PACE_SEED, the
    runner_id, the week and the day hashed with SHA-256, as ADHERENCE_SEED's
    day stream is. Independent of the plan, the plan-maker and the world.
    """
    pg.check_cohort_draw(pg.runner_index(runner_id), PACE_SEED, "pace")
    key = f"{PACE_SEED}|{runner_id}|{week_number}|{day_number}"
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big"))


def _strength_aerobic_fraction(value: Optional[float]) -> float:
    """The strength aerobic fraction f: gt.STRENGTH_AEROBIC_FRACTION when None (read now, at construction); refused unless
    finite and non-negative."""
    f = float(gt.STRENGTH_AEROBIC_FRACTION if value is None else value)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"strength_aerobic_fraction must be finite and non-negative, not {value!r}")
    return f


@contextmanager
def cohort_streams(seed: int) -> Iterator[None]:
    """
    Every cohort-level stream seed the cohort's generation reads is `seed` inside
    the block, and each is restored on exit: profile_generator.GENERATION_SEED (the main, non_vo2_performance,
    latent, demographic, measurement and prior_injury streams), PHYSIOLOGY_SEED and PACE_SEED. The seed pairs
    (seeding.replicate_seed) are not touched, and no global generator is reseeded. The confirmatory cohort's
    arms run inside cohort_streams(profile_generator.CONFIRMATORY_SEED); a draw in its range outside it is
    refused (profile_generator.check_cohort_draw). Outside every block the seeds are the study's, unchanged.
    """
    global PHYSIOLOGY_SEED, PACE_SEED
    saved = (PHYSIOLOGY_SEED, PACE_SEED)
    with pg.generation_seed(seed):
        PHYSIOLOGY_SEED = PACE_SEED = seed
        try:
            yield
        finally:
            PHYSIOLOGY_SEED, PACE_SEED = saved


@dataclass(frozen=True)
class PhysiologyReading:
    """
    What the response function reads: the fatigue term, the economy
    factor and the hazard multiplier, plus the runner's fatigue_sensitivity
    (a physiological trait). Nothing else of the true state reaches
    behavior; ``performance`` goes to the outcome map and, observed with
    noise as ``performance_observed``, to the logged running time; never to
    behavior or dose.
    Except, for a minute-rounder, through the distance run to the
    rounded watch time, within ROUND_TOLERANCE.

    ``performance_observed`` is gt.observe_performance of the start-of-day
    state at the session's speed, on pace_rng (runner, week, day). Its
    default, 1.0, is for readings built by hand in tests only; reading() always
    sets it.
    """

    fatigue_term: float
    economy_factor: float
    hazard_multiplier: float
    fatigue_sensitivity: float
    performance_observed: float = 1.0

    @classmethod
    def neutral(cls) -> "PhysiologyReading":
        """A fresh, untrained-on-this-block runner with unit sensitivity. Tests only."""
        return cls(0.0, 1.0, 1.0, 1.0)


class SimulatedPhysiology:
    """One runner's ground-truth physiology inside one simulation run."""

    def __init__(self, params: gt.RunnerPhysiology, vdot: float,
                 baseline_weekly_km: Optional[float] = None,
                 world: "gt.DoseResponseWorld | str" = gt.DoseResponseWorld.TURNOVER,
                 runner_id: Optional[str] = None,
                 training_age_years: Optional[float] = None,
                 volume_economy_history_ratio: Optional[float] = None,
                 strength_aerobic_fraction: Optional[float] = None) -> None:
        self.params = params
        self._vdot = vdot
        # The strength aerobic fraction f, fixed at construction (gt.STRENGTH_AEROBIC_FRACTION when None, read now).
        self.strength_aerobic_fraction = _strength_aerobic_fraction(strength_aerobic_fraction)
        # The runner's intake marathon race speed, km/h, computed once here from
        # the intake VDOT, and the speed race_day_state reads at. A function of
        # vdot alone: no draw, no log.
        self.race_speed_kmh = 60.0 * 42.195 / race_time_from_vdot(42.195, vdot)
        # The pace stream's key. reading() refuses a runner with none, so no
        # run logs a pace from an unkeyed stream.
        self.runner_id = runner_id
        # Executed runs whose observed performance was not positive, so the
        # logged time fell back to the dose minutes. Counted by
        # adherence_model.run_day; a run is never refused on it.
        self.pace_floor_days = 0
        # Make-up load's carry, (plan-week, prescribed miles) of the last missed
        # running session since the last executed run, or None. Set and cleared
        # by adherence_model.run_day only; fork() copies it, as it does
        # pace_floor_days (copy.deepcopy).
        self.makeup_carry = None
        # The least start-of-day performance of the state each morning's reading
        # is computed from, and the mornings (day_index) read. Set by reading()
        # only; read by race_day_record; no reading, state, draw or log reads
        # them. fork() copies them (copy.deepcopy), so a counterfactual keeps
        # its own.
        self.morning_performance_min: Optional[float] = None
        self.morning_days_read: set = set()
        # Record-only: every dose record() computes, (week_number, day_number,
        # activity_type, dose), appended before the session enters the tracker,
        # whose add() prunes its own dated stores. Read by race_day_record for
        # the panel file; no reading, state, draw or log reads it. fork() copies
        # it (copy.deepcopy), so a counterfactual keeps its own.
        self.executed_doses: list = []
        # The volume-to-economy channel's reference (gt.VOLUME_ECONOMY_SLOPE):
        # None leaves it off for this runner, visibly (has_volume_reference).
        # The runner's stored training age and rho reach the tracker, which fixes
        # m(h) at construction.
        self._tracker = gt.PhysiologyTracker(params, baseline_weekly_km=baseline_weekly_km, world=world,
                                             training_age_years=training_age_years,
                                             volume_economy_history_ratio=volume_economy_history_ratio)
        self.world = self._tracker.world

    @classmethod
    def for_profile(cls, profile: RunnerProfile,
                    seed: Optional[int] = None,
                    world: "gt.DoseResponseWorld | str" = gt.DoseResponseWorld.TURNOVER,
                    central_optimum_au_per_day: float = gt.CENTRAL_OPTIMUM_AU_PER_DAY,
                    heritage_gain_scale: Optional[float] = None,
                    volume_economy_history_ratio: Optional[float] = None,
                    strength_aerobic_fraction: Optional[float] = None,
                    ) -> "SimulatedPhysiology":
        """
        Draw this runner's physiology on its own hash stream. The baseline
        relative VO2max is the profile's ``vo2_proxy`` (mL/kg/min). ``world``
        changes the dose-response only: the draw is the same in both.

        ``central_optimum_au_per_day`` is C, the central optimum the runner's
        k3 is solved for (gt.central_fatigue_gain_k3). It changes k3 only and
        consumes no draw; its default is gt.CENTRAL_OPTIMUM_AU_PER_DAY, the
        draw's own default, so a runner drawn without it is drawn the same way.

        ``heritage_gain_scale`` is k, the fitness gain's scale
        (gt.HERITAGE_GAIN_SCALE when None), and
        ``volume_economy_history_ratio`` is rho, the history term's ratio
        (gt.VOLUME_ECONOMY_HISTORY_RATIO when None). Neither consumes a draw. The
        runner's stored ``training_age_years`` reaches the tracker.
        """
        # The seed in force at the call (cohort_streams), checked against the declared range.
        seed = PHYSIOLOGY_SEED if seed is None else seed
        pg.check_cohort_draw(pg.runner_index(profile.runner_id), seed, "physiology")
        params = gt.draw_runner_physiology(gt.physiology_rng(profile.runner_id, seed),
                                           profile.vo2_proxy,
                                           central_optimum_au_per_day=central_optimum_au_per_day,
                                           heritage_gain_scale=heritage_gain_scale)
        # K_baseline for VOLUME_ECONOMY_SLOPE: the profile's baseline weekly
        # volume, in km/week.
        return cls(params, runner_vdot(profile),
                   profile.weekly_mileage_baseline_mi * gt.KM_PER_MILE, world, runner_id=profile.runner_id,
                   training_age_years=profile.training_age_years,
                   volume_economy_history_ratio=volume_economy_history_ratio,
                   strength_aerobic_fraction=strength_aerobic_fraction)

    def fork(self) -> "SimulatedPhysiology":
        """An independent copy, for counterfactual play."""
        return copy.deepcopy(self)

    def _speed_kmh(self, activity_type: str) -> float:
        if activity_type not in RUN_ACTIVITIES:
            return gt.STRENGTH_SPEED_REFERENCE_KMH
        pace = session_pace_min_per_mile(self._vdot, activity_type)
        return 60.0 * KM_PER_MILE / pace

    def state(self, week_number: int, day_number: int,
              activity_type: Optional[str] = None) -> gt.PhysiologicalState:
        """The full true state at the start of the day. Simulator and harness use only."""
        speed = self._speed_kmh(activity_type) if activity_type else gt.STRENGTH_SPEED_REFERENCE_KMH
        return self._tracker.state_at(day_index(week_number, day_number), speed)

    def race_day_state(self, offset_weeks: int = 0) -> gt.PhysiologicalState:
        """
        The full true state on the morning of the race day (src.simulation.race_day),
        or of a declared +/-1-week alternative. Simulator and harness use only.

        Exposed for the estimand's read; nothing calls it yet.
        It reads at race_day(offset_weeks) with race_speed_kmh, the runner's intake
        marathon race speed fixed at construction.
        It reads without mutating and consumes no draw: state_at is deterministic.
        The tracker refuses a day before its last session, so the -1-week read
        must be taken before the block's last week is recorded.
        """
        return self._tracker.state_at(race_day_field.race_day(offset_weeks), self.race_speed_kmh)

    def reading(self, week_number: int, day_number: int,
                activity_type: str) -> PhysiologyReading:
        """The reading at the start of the day, before the session. Read-only."""
        s = self.state(week_number, day_number, activity_type)
        # Checked after the state, which is read-only, so a check the state
        # raises (the strict capacity floor) still fires first.
        if self.runner_id is None:
            raise ValueError("SimulatedPhysiology has no runner_id, so the pace stream (pace_rng) has no key: "
                             "build it with for_profile, or pass runner_id")
        # The morning's record, from this same state s.
        performance = float(s.performance)
        if self.morning_performance_min is None or performance < self.morning_performance_min:
            self.morning_performance_min = performance
        self.morning_days_read.add(day_index(week_number, day_number))
        return PhysiologyReading(
            fatigue_term=s.fatigue_term,
            economy_factor=s.economy_factor,
            hazard_multiplier=s.hazard_multiplier,
            fatigue_sensitivity=self.params.fatigue_sensitivity,
            # The observed performance on the pace stream; it reaches only the
            # logged running time.
            performance_observed=float(gt.observe_performance(
                s, self.params, pace_rng(self.runner_id, week_number, day_number))),
        )

    def record(self, week_number: int, day_number: int, activity_type: str,
               goal_rpe: float, distance_mi: float, duration_min: float,
               status: str) -> None:
        """Add the executed session, if one was executed, to the true state."""
        if activity_type == "rest" or status not in EXECUTED_STATUSES:
            return
        t = day_index(week_number, day_number)
        dose = float(goal_rpe) * float(duration_min)
        if activity_type == "strength_train":
            session = gt.ExecutedSession.strength(t)
            # f x goal RPE x executed minutes on the low channel; none at f = 0.
            # The holder's own f; an object without one (acceptance._DoseProbe, which hands its days to this
            # method unbound) reads the f in force now, as a holder constructed now would.
            f = getattr(self, "strength_aerobic_fraction", None)
            if f is None:
                f = _strength_aerobic_fraction(None)
            if f:
                session = replace(session, low_load=f * dose)
        elif activity_type == "cross_train":
            session = gt.ExecutedSession.cross_train(t, dose, goal_rpe)
        elif activity_type in RUN_ACTIVITIES:
            # The session's prescribed-zone speed at profile VDOT, exogenous to
            # physiology state. The mechanical load reads it. The frozen
            # normalization N was derived on this same zone speed; a realized
            # speed here would make N circular.
            session = gt.ExecutedSession.run(t, dose, goal_rpe, distance_mi,
                                             self._speed_kmh(activity_type) / 3.6)
        else:
            raise KeyError(f"no physiological reading of activity type {activity_type!r}")
        # The dose as computed above, kept before the tracker's add (and its prune). Record-only.
        self.executed_doses.append((int(week_number), int(day_number), activity_type, dose))
        self._tracker.add(session)


class PhysiologyCohort:
    """
    The per-run map from runner to their physiology, created on first use.
    A new cohort is made at the start of every run, so no state crosses
    runs; the tracker refuses to go back in time, so a cohort reused across
    runs fails loudly rather than silently.

    ``world`` is the run's dose-response world, and
    ``central_optimum_au_per_day`` its C. Every
    driver, training-log generator, the pretraining, the leak harness and the
    replicate matrix pass both.

    ``heritage_gain_scale`` (k) and ``volume_economy_history_ratio`` (rho) are
    fixed here, at the cohort's construction, from the argument or the module
    constant (gt.HERITAGE_GAIN_SCALE, gt.VOLUME_ECONOMY_HISTORY_RATIO), and
    passed to every runner the cohort draws. No pipeline passes them: each
    pipeline's cohort takes the module constants.
    """

    def __init__(self, seed: Optional[int] = None,
                 world: "gt.DoseResponseWorld | str" = gt.DoseResponseWorld.TURNOVER,
                 central_optimum_au_per_day: float = gt.CENTRAL_OPTIMUM_AU_PER_DAY,
                 heritage_gain_scale: Optional[float] = None,
                 volume_economy_history_ratio: Optional[float] = None,
                 strength_aerobic_fraction: Optional[float] = None) -> None:
        # PHYSIOLOGY_SEED in force at construction (cohort_streams).
        self.seed = PHYSIOLOGY_SEED if seed is None else seed
        self.world = gt.DoseResponseWorld(world)
        self.central_optimum_au_per_day = float(central_optimum_au_per_day)
        # Read at construction, so a cohort's runners all meet one k and one rho.
        self.heritage_gain_scale = gt._heritage_gain_scale(heritage_gain_scale)
        self.volume_economy_history_ratio = float(gt.VOLUME_ECONOMY_HISTORY_RATIO
                                                  if volume_economy_history_ratio is None
                                                  else volume_economy_history_ratio)
        # f, read at construction, so a cohort's runners all meet one f.
        self.strength_aerobic_fraction = _strength_aerobic_fraction(strength_aerobic_fraction)
        self._by_runner: Dict[str, SimulatedPhysiology] = {}

    def of(self, profile: RunnerProfile) -> SimulatedPhysiology:
        """This runner's physiology in this run."""
        phys = self._by_runner.get(profile.runner_id)
        if phys is None:
            phys = SimulatedPhysiology.for_profile(profile, self.seed, self.world,
                                                   self.central_optimum_au_per_day,
                                                   heritage_gain_scale=self.heritage_gain_scale,
                                                   volume_economy_history_ratio=self.volume_economy_history_ratio,
                                                   strength_aerobic_fraction=self.strength_aerobic_fraction)
            self._by_runner[profile.runner_id] = phys
        return phys

    def __len__(self) -> int:
        return len(self._by_runner)
