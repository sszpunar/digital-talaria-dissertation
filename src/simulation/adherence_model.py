"""
adherence_model.py
------------------
Digital Talaria – Shared Simulation Infrastructure
Plan-Sensitive Adherence Simulator — Marathon Cohort Edition

Implements the shared adherence simulation model used by all eleven
simulation pipelines (five baselines + eight TFN ablation variants).
Extended for the 200-runner, 20-week marathon cohort with full
preference schema support.

Execution model. A non-rest session passes three steps, in this order:
    S0  the world: a lost week, or a session the week's executed_load_multiplier
        does not make room for, is "disrupted" (week_context).
    S1  the runner's habit: a session reaching S1 is "skipped" when
        _execution_uniform("skip", runner, week, day) < p_i, with
        p_i = 2 x SKIP_RATE x _execution_uniform("skip_propensity", runner)
        (keyed by runner id alone; skip_propensity).
    S2  how much is run: the execution share, then rounding.
        Make-up load: at a running session with a carry c > 0 from a missed
        running session earlier in the same plan-week, the intended distance is
        prescribed + MAKEUP_FRACTION x c when
        _execution_uniform("makeup", runner, week, day) < q_i, with
        q_i = 2 x MAKEUP_RATE x _execution_uniform("makeup_tendency", runner)
        (keyed by runner id alone; makeup_tendency).
        The carry is run_day's (SimulatedPhysiology.makeup_carry).
        Overrun: at a running session that passes S0 and S1 and is neither
        under-reached, obligation-cut nor a make-up fire, the intended distance
        is prescribed x (1 + m) when
        _execution_uniform("overrun", runner, week, day) < o_i x f, with
        o_i = 2 x OVERRUN_RATE x _execution_uniform("overrun_tendency", runner)
        (keyed by runner id alone; overrun_tendency), f the day's
        fatigue_execution_factor, and m uniform on OVERRUN_SIZE from
        _execution_uniform("overrun_size", runner, week, day). The executed
        distance is capped at OVERRUN_MAX_MULTIPLE x the prescription.
At S0 an ordinary week's session is disrupted when the world's per-day uniform
is at or above badweek_threshold(m, runner, week), so its miss probability is
min(1, (1 - m) x s), with s = bad_week_propensity(runner) x
TAPER_BADWEEK_FACTOR in the fixed schedule's taper weeks (1.0 otherwise).
S0 and S1 read the runner id, the week and the day (S0 also the week's
multiplier) and nothing else. No step reads the profile type, the preferences
or the wearable record.

Reproducibility:
    The per-runner × per-week × per-day seed is derived from
    ADHERENCE_SEED, the runner_id, the week and the day with SHA-256, so
    it is stable across processes, unlike the salted built-in hash(), and
    does not depend on PYTHONHASHSEED. Every simulation pipeline runs as
    its own process and draws the same random stream for a given
    runner-week-day, so the stochastic component of adherence is held
    constant across models.
    Every draw is on EXECUTION_STREAM (_execution_uniform), keyed by
    ADHERENCE_SEED, the runner and, for a per-session draw, the week and day.

References:
    Borg (1982)                — RPE scale and perceived exertion
    Esteve-Lanao et al. (2007) — periodization intensity distribution
    Foster et al. (2001)       — session RPE and training load
    Kraemer & Ratamess (2004)  — profile-specific load tolerance
    Noakes (2003)              — marathon training load principles
"""

from __future__ import annotations

import hashlib
import math

from typing import Dict, Optional, Tuple

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE   # the fixed schedule's phase
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.training_load import runner_vdot, session_duration_min
from src.data_gen.wearable_data import WearableData
from src.simulation.runner_physiology import (
    EXECUTED_STATUSES, RUN_ACTIVITIES, PhysiologyReading, SimulatedPhysiology)
from src.simulation.week_context import session_available_uniform, week_context

# ---------------------------------------------------------------------------
# The skip habit
# ---------------------------------------------------------------------------

# S1 (simulate_adherence): a session reaching S1 is skipped when a uniform keyed by
# (runner, week, day) on EXECUTION_STREAM is below the runner's propensity
# p_i = 2 x SKIP_RATE x a uniform keyed by runner id alone (skip_propensity), so
# p_i ~ Uniform(0, 2 x SKIP_RATE), mean SKIP_RATE. It is drawn independently of
# profile_type and reads no plan, wearable or fatigue.
# DECLARED, NO SOURCE. 0.005 is about 1 in 200 sessions,
# spread across every runner.
# The uniform form is the one used for the other unsourced per-runner rate
# (OBLIGATION_RATE). Swept (0, 0.005, 0.02) as SKIP_RATE_SWEEP: nothing reads
# the tuple yet, as for FATIGUE_EXECUTION_GAIN_SWEEP.
SKIP_RATE = 0.005
SKIP_RATE_SWEEP = (0.0, 0.005, 0.02)

# ---------------------------------------------------------------------------
# The bad-week miss rate, per runner and in the taper
# ---------------------------------------------------------------------------

# S0 (simulate_adherence): a session of an ordinary week is disrupted when the world's per-day
# uniform u (week_context.session_available_uniform) is at or above the week's capped multiplier m, so its miss
# probability is 1 - m. That probability is scaled by s = bad_week_propensity(runner) x (TAPER_BADWEEK_FACTOR
# in a taper week of the fixed schedule, else 1.0): q = min(1, (1 - m) x s). A lost week (m <= 0) and the skip (S1)
# are unchanged. Built as u >= badweek_threshold(m, runner, week) = max(0, m + (1 - m) x (1 - s)), which is 1 - q
# in real arithmetic and is m, bit for bit, at s = 1.0.
#
# Taper factor: 0.5 on the day misses in weeks 18-20 (lost weeks and the skip unchanged). The phase is
# MARATHON_PHASE_SCHEDULE[week], the fixed schedule every driver indexes, never an arm's plan, so no arm can
# change its runners' attendance by its choices.
# DECLARED, NO SOURCE: no study measures taper attendance. No injury is modeled. Swept at 0, 0.5 and 1.0
# (1.0 is no taper effect) as TAPER_BADWEEK_FACTOR_SWEEP: nothing reads the tuple yet.
TAPER_BADWEEK_FACTOR = 0.5
TAPER_BADWEEK_FACTOR_SWEEP = (0.0, 0.5, 1.0)

# Per-runner scale: q_i = (1 - m) x 2u_i, u_i uniform per runner, the form of every built habit, mean kept.
# u_i is keyed by runner id alone on EXECUTION_STREAM, with no link to profile type. DECLARED, NO SOURCE: the
# spread, from nearly none to twice the average. 2u_i has mean 1, so the mean miss probability is 1 - m
# before the cap at 1; the cap binds only where (1 - m) x 2u_i > 1, so only in weeks with m < 0.5, and lowers
# the realized mean there.
# The label "bad_week_propensity" is its own, not "skip_propensity", which already labels S1's trait: one label
# is one draw, the same uniform as S1's p_i, which tests/test_trait_labels_distinct.py refuses.

# ---------------------------------------------------------------------------
# Make-up load
# ---------------------------------------------------------------------------

# S2 (simulate_adherence): at a running session that passes S0 and S1, with a
# carry c > 0 in the same plan-week, the intended distance is prescribed +
# MAKEUP_FRACTION x c when a uniform keyed by (runner, week, day) on
# EXECUTION_STREAM is below q_i = 2 x MAKEUP_RATE x a uniform keyed by runner id
# alone (makeup_tendency), so q_i ~ Uniform(0, 2 x MAKEUP_RATE), mean
# MAKEUP_RATE, drawn with no link to profile_type. The share, rounding, RPE step
# and drift then apply as usual; the status and label are taken against the
# logged prescription (label capped at 1.0). The carry (run_day,
# SimulatedPhysiology.makeup_carry) is set by a missed running session
# (disrupted or skipped) to that session's prescribed miles, and clears at the
# next executed run, fired or not, and at a new plan-week. A non-running session
# neither sets nor clears it. A wholly lost week sets a carry no run of that week
# can read: every session of the week is disrupted at S0.
# DECLARED, NO SOURCE: no published rate was found, and coaching advice says not
# to make up missed miles. 0.25 is the midpoint of [0, 0.5]. Swept
# (0, 0.25, 0.5) as MAKEUP_RATE_SWEEP: nothing reads the tuple yet, as for
# SKIP_RATE_SWEEP.
MAKEUP_RATE = 0.25
MAKEUP_FRACTION = 0.5
MAKEUP_RATE_SWEEP = (0.0, 0.25, 0.5)

# ---------------------------------------------------------------------------
# Overrun
# ---------------------------------------------------------------------------

# S2 (simulate_adherence): at a running session that passes S0 and S1 and is
# neither under-reached (the fatigue event), obligation-cut nor a make-up fire
# (make-up first, otherwise overrun may fire), the intended distance is
# prescribed x (1 + m) when a uniform keyed by (runner, week, day) on
# EXECUTION_STREAM ("overrun") is below o_i x f. o_i = 2 x OVERRUN_RATE x a
# uniform keyed by runner id alone (overrun_tendency), so
# o_i ~ Uniform(0, 2 x OVERRUN_RATE), mean OVERRUN_RATE, drawn with no link to
# profile_type. f is fatigue_execution_factor, in (0, 1] and 1 for a runner with
# no fatigue term: a fresh runner overruns more. m is uniform on OVERRUN_SIZE,
# from a uniform keyed by (runner, week, day) ("overrun_size"). The share,
# rounding, RPE step and drift then apply as usual. The executed distance is
# capped at OVERRUN_MAX_MULTIPLE x the prescription (on the run as executed). The
# status and label are taken against the logged prescription (label capped at
# 1.0).
# THE WEEK: a runner-week may exceed 1.05 of its prescribed running miles by
# overrun only. Its direction on any acceptance limb or on the gap is unknown.
# DECLARED, NO SOURCE: 1 run in 10, +10-50%. No measured rate or magnitude was
# found for how often, or by how much, recreational or marathon-training runners
# choose to run longer than prescribed. Existence is supported, weakly and
# outside marathon training: 5 of 56 obese novices (5 of the 41 who uploaded) ran
# much more than prescribed over 4 weeks of a 3-6 km/week program (Bertelsen et
# al. 2018). Frequency and magnitude are modeling choices, declared and swept.
# Swept, declared and not wired: OVERRUN_RATE_SWEEP (0, 0.10), and
# OVERRUN_SIZE_SWEEP adds running 6 when prescribed 3 (m = 1.0). Nothing reads
# either tuple yet, as for MAKEUP_RATE_SWEEP.
OVERRUN_RATE = 0.10
OVERRUN_SIZE = (0.10, 0.50)
OVERRUN_MAX_MULTIPLE = 2.0
OVERRUN_RATE_SWEEP = (0.0, 0.10)
OVERRUN_SIZE_SWEEP = ((0.10, 0.50), (1.0, 1.0))

# A session is labeled "full" when what was EXECUTED reaches this fraction of
# the prescription, and "partial" otherwise. The realized factor is the
# realized share, executed / prescribed (distance for a run, duration
# otherwise), and reported RPE's base step is keyed on the under-reach event.
FULL_COMPLETION_THRESHOLD = 0.85

# Seed for the per-runner × per-week × per-day draw (see Reproducibility)
ADHERENCE_SEED = 42

# ---------------------------------------------------------------------------
# How much of a session that happens is run. Every draw is
# on EXECUTION_STREAM, keyed by runner, week and day (or by runner alone for
# a trait) and by ADHERENCE_SEED, never by profile type, plan or world: the
# draws are identical in every arm and both worlds. The world reaches S2 only
# through the fatigue factor f.
# ---------------------------------------------------------------------------

EXECUTION_STREAM = "talaria:execution"

# The share bands.
TYPICAL_SHARE    = (0.95, 1.00)   # "most runners will run 95-100% of the run"
UNDERREACH_SHARE = (0.70, 0.90)   # "The runner might only run 70-90% of the run"
OBLIGATION_SHARE = (0.53, 0.73)   # "The 53-73% reduction is only where this would make sense"

# The fraction of a typical session an under-reach
# removes, c = (0.975 - 0.80) / 0.975 = 0.1795. Under-reach fires with
# probability min(1, (1 - f) / c), and below f = 1 - c every session is
# under-reached and its share scaled by f / (1 - c), so the expected share at
# fatigue factor f is 0.975 x f: today's proportional law, in expectation.
UNDERREACH_LOSS = ((sum(TYPICAL_SHARE) - sum(UNDERREACH_SHARE)) / 2.0) / (sum(TYPICAL_SHARE) / 2.0)
UNDERREACH_SATURATION = 1.0 - UNDERREACH_LOSS

# CHOSEN, swept. Each runner's obligation rate is drawn Uniform(0, 2 x this),
# mean this (a modeling choice, swept (0.02, 0.05, 0.10)).
OBLIGATION_RATE = 0.05
OBLIGATION_RATE_SWEEP = (0.02, 0.05, 0.10)

# CHOSEN, swept. The probability that a runner rounds, a per-runner habit; the
# unit is 5 minutes or 1 mile, 0.5 each (modeling choices). A
# rounder rounds only if the grid point is within ROUND_TOLERANCE of the
# amount (for example, 63 -> 60 and 58 -> 60). A
# mile-rounder does not round a non-running session.
ROUNDER_SHARE = 0.5
ROUNDER_SHARE_SWEEP = (0.25, 0.5, 0.75)
ROUND_UNIT_MIN = 5.0
ROUND_UNIT_MI = 1.0
ROUND_TOLERANCE = 0.05


# ---------------------------------------------------------------------------
# The response function's reading of physiological state
# ---------------------------------------------------------------------------

# CHOSEN, swept. Execution degrades as the fatigue term rises: the factor is
# exp(-gain x fatigue_sensitivity x fatigue_term).
# NO SOURCE for the magnitude. At the declared value a runner of unit
# sensitivity loses about 10% of execution at the catalog's median fatigue
# term (about 0.22) and about 36% at its 95th percentile (about 0.89),
# measured by tools/probe_fatigue_scale.py on full execution. Nothing reads the
# sweep tuple yet. The factor sets the probability and depth of an under-reach,
# so the expected share at factor f is 0.975 x f and the figures above keep their
# meaning in expectation; it is realized as events. It acts only through S2; the
# skip reads no fatigue.
FATIGUE_EXECUTION_GAIN = 0.5
FATIGUE_EXECUTION_GAIN_SWEEP = (0.25, 0.5, 1.0)

# CHOSEN, swept. Reported RPE drifts upward with session duration, by this
# many RPE points per hour of executed duration, rounded to the reported
# integer and capped at 10. An OBSERVABLE ONLY: it never reaches the dose
# Direction is documented for prolonged exercise (not sourced here); the
# magnitude is a chosen constant either way.
# - THE REFERENCE is the typical length of the activity, in both directions.
#   Reported RPE = the base step (prescribed, one point harder on an
#   under-reach) + RPE_DRIFT_PER_HOUR x (executed duration -
#   RPE_DRIFT_REFERENCE_MIN[activity]) / 60, rounded and bounded to [1, 10].
#   Zero at the reference, negative below it.
# - THE TABLE's rule: the MEDIAN (not the mean or mode) PLANNED (not executed)
#   prescribed_duration_min PER ACTIVITY TYPE (not per zone, runner or overall)
#   of the plan catalog, build_plan_catalog(week, MARATHON_PHASE_SCHEDULE[week],
#   profile), weeks 1-20, every non-rest day, over the DECLARED TEST COHORT
#   (not the training split or any study cohort), rounded to 0.1, FROZEN and
#   re-derived by a test (tests/test_rpe_drift_beyond_plan.py, T7). It reads
#   profile and week only: no log, no arm, no world. The test cohort is thereby
#   the source of a generator constant.
# - THE COUPLING, DECLARED PER DIMENSION: the table is frozen at the catalog's
#   nominal durations. A settings draw of a dimension that moves catalog
#   durations (NON_RUNNING_SESSION_MIN, swept 30/45/60, which the table's two
#   non-running values equal; any pace-band dimension) moves every such session
#   off its reference, so drift then varies with that dimension and not only
#   with the rate. The alternative is to re-derive the table by the same rule at
#   each settings draw.
# - RATE: 0.5 is kept (frozen); the settings range is [0.25, 2.6]. The tuple's
#   intermediate values do not enter the settings draws; under a uniform draw
#   about two-thirds of draws lie above 1.0. Declared.
# - SOURCE: Fusco 2020 supports the DIRECTION only (rated "as if the training
#   bout had ended", abstract paraphrase); no shape and no magnitude. Linearity
#   in elapsed time is declared, chosen, unverified.
# - DIRECTION: no acceptance limb reads reported RPE. Its direction on the gap is
#   unknown.
# - The types the catalog never prescribes are dormant
#   (RPE_DRIFT_NO_REFERENCE); any other type absent from the table raises.
# - Declared not modeled: economy fading within a long session (durability is out
#   of scope); and, in the main instrument, a sub-linear form, between-runner
#   variance in the rate and an intensity-scaled rate.
RPE_DRIFT_PER_HOUR = 0.5
RPE_DRIFT_PER_HOUR_SWEEP = (0.25, 0.5, 1.0, 2.0, 2.6)

# The reference table (T7 re-derives it on every run, by
# settings_override.derive_drift_reference_table on its declared cohort).
RPE_DRIFT_REFERENCE_MIN: Dict[str, float] = {
    "cross_train":      45.0,
    "easy_run":         101.5,
    "fartlek":          90.5,
    "interval":         88.4,
    "long_run":         110.2,
    "progression_run":  87.5,
    "recovery_run":     100.5,
    "strength_train":   45.0,
    "tempo_run":        93.4,
}

# DORMANT by the dormant-component rule: no day template prescribes these types,
# so no runner is ever prescribed one. No datum, so no reference: their drift is
# 0.0, and T7 asserts the catalog prescribes none of them.
RPE_DRIFT_NO_REFERENCE = frozenset({"incline_repeat", "speed_workout"})

# DORMANT, defaults off. The hazard multiplier is part of the physiology reading and
# is carried into this function, but nothing here reads it: what a runner
# perceives is being hurt, and injury events wait on the mechanical-load-to-
# hazard calibration (deferred). The off-state is asserted in
# tests/test_response_function.py.
READS_HAZARD_MULTIPLIER = False


def fatigue_execution_factor(physiology: PhysiologyReading) -> float:
    """Multiplier on the plan-fit score from accumulated fatigue, in (0, 1]."""
    return math.exp(-FATIGUE_EXECUTION_GAIN * physiology.fatigue_sensitivity
                    * max(0.0, physiology.fatigue_term))


def _execution_uniform(*parts) -> float:
    """A uniform on (0, 1) on EXECUTION_STREAM at the current ADHERENCE_SEED."""
    key = "|".join(str(p) for p in (EXECUTION_STREAM, ADHERENCE_SEED) + parts).encode("utf-8")
    return (int.from_bytes(hashlib.sha256(key).digest()[:8], "big") + 0.5) / float(1 << 64)


def execution_traits(runner_id: str) -> Tuple[float, Optional[str]]:
    """
    The runner's execution traits: the
    obligation rate, Uniform(0, 2 x OBLIGATION_RATE), and the rounding unit,
    "min", "mi" or None. Keyed by runner id only; no trait reads the profile.
    """
    rate = 2.0 * OBLIGATION_RATE * _execution_uniform("obligation_rate", runner_id)
    rounder = _execution_uniform("rounder", runner_id) < ROUNDER_SHARE
    unit = ("min" if _execution_uniform("unit", runner_id) < 0.5 else "mi") if rounder else None
    return rate, unit


def skip_propensity(runner_id: str) -> float:
    """
    The runner's skip propensity p_i: 2 x SKIP_RATE x a uniform
    keyed by runner id alone on EXECUTION_STREAM, so Uniform(0, 2 x SKIP_RATE),
    mean SKIP_RATE. Read at call time, so a mutated SKIP_RATE is live. No input
    reads the profile.
    """
    return 2.0 * SKIP_RATE * _execution_uniform("skip_propensity", runner_id)


def bad_week_propensity(runner_id: str) -> float:
    """
    The runner's bad-week scale: 2 x a uniform keyed by runner id alone on
    EXECUTION_STREAM ("bad_week_propensity"), so Uniform(0, 2), mean 1. It
    scales the miss probability 1 - m at S0 (badweek_threshold). No input
    reads the profile.
    """
    return 2.0 * _execution_uniform("bad_week_propensity", runner_id)


def badweek_threshold(m: float, runner_id: str, week_number: int) -> float:
    """
    S0's threshold for an ordinary week: a session is disrupted when the
    world's per-day uniform is at or above it. With s =
    bad_week_propensity(runner_id) x (TAPER_BADWEEK_FACTOR if the fixed
    schedule's phase of week_number is "taper", else 1.0), it is
    max(0, m + (1 - m) x (1 - s)): the miss probability is min(1, (1 - m) x s),
    and at s = 1.0 the threshold is m bit for bit. It reads the runner id, the
    week and m only. Read at call time, so a mutated factor is live.
    """
    s = bad_week_propensity(runner_id) * (
        TAPER_BADWEEK_FACTOR if MARATHON_PHASE_SCHEDULE[week_number] == "taper" else 1.0)
    return max(0.0, m + (1.0 - m) * (1.0 - s))


def makeup_tendency(runner_id: str) -> float:
    """
    The runner's make-up tendency q_i: 2 x
    MAKEUP_RATE x a uniform keyed by runner id alone on EXECUTION_STREAM, so
    Uniform(0, 2 x MAKEUP_RATE), mean MAKEUP_RATE. Read at call time, so a
    mutated MAKEUP_RATE is live. No input reads the profile.
    """
    return 2.0 * MAKEUP_RATE * _execution_uniform("makeup_tendency", runner_id)


def overrun_tendency(runner_id: str) -> float:
    """
    The runner's overrun tendency o_i: 2 x
    OVERRUN_RATE x a uniform keyed by runner id alone on EXECUTION_STREAM, so
    Uniform(0, 2 x OVERRUN_RATE), mean OVERRUN_RATE. Read at call time, so a
    mutated OVERRUN_RATE is live. No input reads the profile.
    """
    return 2.0 * OVERRUN_RATE * _execution_uniform("overrun_tendency", runner_id)


def execution_share(runner_id: str, week_number: int, day_number: int, f: float) -> Tuple[float, bool, bool]:
    """
    The intended share of a session that happens, before rounding:
    (share, under-reach fired, obligation
    fired). f is fatigue_execution_factor at the start of the day. Where both
    fire, the shorter share governs.
    """
    rate, _ = execution_traits(runner_id)
    lo, hi = TYPICAL_SHARE
    share = lo + (hi - lo) * _execution_uniform("typical", runner_id, week_number, day_number)
    p_under = min(1.0, (1.0 - f) / UNDERREACH_LOSS)
    depth = 1.0 if f >= UNDERREACH_SATURATION else f / UNDERREACH_SATURATION
    under = _execution_uniform("under", runner_id, week_number, day_number) < p_under
    oblig = _execution_uniform("obligation", runner_id, week_number, day_number) < rate
    if under:
        lo, hi = UNDERREACH_SHARE
        share = min(share, depth * (lo + (hi - lo) * _execution_uniform("under_share", runner_id, week_number,
                                                                         day_number)))
    if oblig:
        lo, hi = OBLIGATION_SHARE
        share = min(share, lo + (hi - lo) * _execution_uniform("obligation_share", runner_id, week_number,
                                                                day_number))
    return share, under, oblig


def round_to_grid(x: float, unit: float) -> float:
    """x at the nearest multiple of unit if that point is above zero and within ROUND_TOLERANCE of x; else x."""
    g = math.floor(x / unit + 0.5) * unit
    return g if (g > 0.0 and abs(g - x) <= ROUND_TOLERANCE * x) else x


def rpe_drift(activity_type: str, duration_min: float) -> float:
    """
    Drift of reported RPE over a session of this type and executed duration,
    in RPE points: RPE_DRIFT_PER_HOUR x (duration - the type's typical
    length) / 60, negative below the reference.
    0.0 for a dormant type (RPE_DRIFT_NO_REFERENCE); ValueError for a
    type with no reference.
    """
    if activity_type in RPE_DRIFT_NO_REFERENCE:
        return 0.0
    if activity_type not in RPE_DRIFT_REFERENCE_MIN:
        raise ValueError(f"{activity_type!r} has no drift reference (RPE_DRIFT_REFERENCE_MIN) and is not "
                         f"declared dormant (RPE_DRIFT_NO_REFERENCE)")
    return RPE_DRIFT_PER_HOUR * (duration_min - RPE_DRIFT_REFERENCE_MIN[activity_type]) / 60.0


def executed_duration_min(profile: RunnerProfile, activity_type: str, distance_mi: float,
                          physiology: PhysiologyReading) -> float:
    """
    The executed duration of a session of this type and distance, minutes,
    rounded to 0.1. The runner's pace for this session type, not 10
    min/mile; deterministic in profile, type, distance
    and the reading, so no draw is added.

    For RUN_ACTIVITIES only: the pace is slowed by the economy factor (at
    the same effort, a higher oxygen cost per distance is a proportionally
    lower speed). Other activities are not.
    """
    base = session_duration_min(runner_vdot(profile), activity_type, distance_mi)
    if activity_type not in RUN_ACTIVITIES:
        return round(base, 1)
    return round(base * physiology.economy_factor, 1)


# The log shows the run's true time; the dose does
# not. executed_duration_min above stays the dose minutes (intake pace x
# economy factor): run_day hands those to record(), and reported RPE's drift
# reads them. The logged time is the session's intake-pace minutes over the
# runner's observed performance that day (PhysiologyReading.
# performance_observed), so a fitter runner logs a faster pace. Where the
# observed performance is not positive (the capacity clamp), the logged time
# falls back to the dose minutes and run_day counts the run-day
# (SimulatedPhysiology.pace_floor_days); the run is never refused.
def watch_minutes_per_mile(profile: RunnerProfile, activity_type: str, physiology: PhysiologyReading) -> float:
    """
    The minutes per mile a running session's logged (watch) time is made of
    the session's intake pace over the observed performance,
    or the dose minutes' per-mile pace where that is not positive. RUN_ACTIVITIES
    only.
    """
    per_mile = session_duration_min(runner_vdot(profile), activity_type, 1.0)
    if physiology.performance_observed > 0.0:
        return per_mile / physiology.performance_observed
    return per_mile * physiology.economy_factor


def logged_duration_min(profile: RunnerProfile, activity_type: str, distance_mi: float,
                        physiology: PhysiologyReading) -> float:
    """
    The logged (watch) duration of a session, minutes, rounded to 0.1.
    A running session: its distance at
    watch_minutes_per_mile; with no positive observed performance, the dose
    minutes (executed_duration_min). Any other session: executed_duration_min.
    """
    if activity_type not in RUN_ACTIVITIES or physiology.performance_observed <= 0.0:
        return executed_duration_min(profile, activity_type, distance_mi, physiology)
    return round(session_duration_min(runner_vdot(profile), activity_type, distance_mi)
                 / physiology.performance_observed, 1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_adherence(
    profile:                RunnerProfile,
    activity_type:          str,
    prescribed_distance_mi: float,
    prescribed_rpe_target:  int,
    week_number:            int,
    day_number:             int,
    executed_load_multiplier: Optional[float] = None,
    *,
    physiology:             PhysiologyReading,
    prescribed_duration_min: Optional[float] = None,
    makeup_carry_mi:        float = 0.0,   # the carry run_day passes
) -> Tuple[float, float, int, str, float]:
    """
    Simulate a runner's adherence response to a daily prescribed plan.

    The session passes S0 (the world), S1 (the runner's skip habit,
    skip_propensity) and S2 (the execution share), in that order (the module
    docstring). Nothing here reads the profile type, the plan's fit to the
    runner, the preferences or the wearable record.

    Rest days always return full adherence with zero distance.

    Args:
        profile:                RunnerProfile for this runner.
        activity_type:          Constraint-corrected prescribed activity type.
        prescribed_distance_mi: Constraint-corrected prescribed distance.
        prescribed_rpe_target:  Constraint-corrected prescribed RPE (1–10).
        week_number:            Current week (1–20).
        day_number:             Current day (1–7).
        executed_load_multiplier: Exogenous multiplier on executed load for
                                this week. None, the default, derives it
                                from week_context for this runner-week;
                                pass a float to override, which tests and
                                a no-variation arm do. 1.0 is an ordinary
                                week; 0.0 is a week lost to travel,
                                illness or weather.

                                It never scales the adherence score,
                                because the score is a behavioral
                                response to the plan while the multiplier
                                is the world acting on the runner. Keeping
                                them separate is what lets the
                                perfect-adherence arm still carry
                                week-to-week variation.

                                The multiplier m is the probability that a
                                session happens: a session is "disrupted"
                                when the world's per-day uniform
                                (week_context.session_available_uniform)
                                is at or above badweek_threshold(m, runner,
                                week), which is m at s = 1.0, and a lost week
                                (m <= 0) is disrupted, both before the skip.
                                A session that happens is never scaled by m.
        physiology:             Required. The runner's physiology reading at the
                                start of this day (runner_physiology).
                                The fatigue term, scaled by the runner's
                                fatigue_sensitivity, degrades execution;
                                the economy factor scales a run's duration
                                (a worse economy at the same effort is a
                                slower pace); the hazard multiplier is
                                carried and dormant (READS_HAZARD_MULTIPLIER).
        prescribed_duration_min: Constraint-corrected prescribed duration,
                                minutes. REQUIRED for every activity not in
                                RUN_ACTIVITIES (ValueError if None): such a
                                session has no distance and no pace, so its
                                executed duration is this duration x the
                                executed share (execution_share), and a
                                minute-rounder's is rounded (round_to_grid).
                                Not read for running activities, whose duration
                                stays distance-derived (executed_duration_min).
        makeup_carry_mi:        The prescribed miles of the last missed running
                                session since the last executed run, in this
                                plan-week, or 0.0 (run_day passes it from
                                SimulatedPhysiology.makeup_carry). Read only at a
                                running session that passes S0 and S1: with
                                probability makeup_tendency(runner) its intended
                                distance is prescribed + MAKEUP_FRACTION x this.

    Returns:
        Tuple of:
            actual_distance_mi  (float)
            actual_duration_min (float)
            actual_rpe_reported (int)
            adherence_status    (str)   — "full" | "partial" | "skipped"
                                        | "disrupted"
            adherence_score     (float) — 0.0–1.0

        The score is
        how much was done, min(executed / prescribed, 1.0), on an executed
        session (distance for a run, duration otherwise), and 0.0 on a
        skipped or disrupted one. A running session prescribed 0.0 mi raises
        ValueError.
    """
    if READS_HAZARD_MULTIPLIER:
        raise NotImplementedError("the hazard multiplier has no consumer until the "
                                  "mechanical-load-to-hazard calibration lands")
    if executed_load_multiplier is None:
        executed_load_multiplier = week_context(profile.runner_id, week_number).executed_load_multiplier

    # Rest days — always fully adhered
    if activity_type == "rest":
        return 0.0, 0.0, 1, "full", 1.0
    # A missing duration is refused rather than read as zero, so no caller
    # can silently return a non-running session to zero minutes and zero dose.
    if activity_type not in RUN_ACTIVITIES and prescribed_duration_min is None:
        raise ValueError(f"{activity_type!r} is not a running activity: its executed duration "
                         f"scales the prescribed duration, so prescribed_duration_min is required")
    # A running session with nothing
    # prescribed has no executed share, so it is refused, as a
    # missing duration is.
    if activity_type in RUN_ACTIVITIES and not prescribed_distance_mi > 0.0:
        raise ValueError(f"{activity_type!r} prescribed {prescribed_distance_mi} mi: a running session with "
                         f"nothing prescribed has no executed share")
    # The same refusal for a non-running session prescribed no time: its share
    # (executed / prescribed duration) is undefined.
    if activity_type not in RUN_ACTIVITIES and not prescribed_duration_min > 0.0:
        raise ValueError(f"{activity_type!r} prescribed {prescribed_duration_min} min: a non-running session "
                         f"with no time prescribed has no executed share")


    rid = profile.runner_id
    # S0. The world first, before the skip, so the disrupted set cannot depend
    # on the plan. A lost week, then a session the week's capped
    # multiplier does not make room for. A missed session is labeled 0.0:
    # every trainer drops it from its targets (parity_features.
    # MISSED_STATUSES), so a lost week does not blame the plan.
    if executed_load_multiplier <= 0.0:
        return 0.0, 0.0, 1, "disrupted", 0.0
    # The threshold carries the taper factor and the runner's bad-week scale
    # (badweek_threshold); at s = 1.0 it is m.
    if session_available_uniform(rid, week_number, day_number) >= badweek_threshold(
            executed_load_multiplier, rid, week_number):
        return 0.0, 0.0, 1, "disrupted", 0.0

    # S1. Behavior: the runner's skip habit. It reads the runner id,
    # the week and the day only.
    if _execution_uniform("skip", rid, week_number, day_number) < skip_propensity(rid):
        return 0.0, 0.0, 1, "skipped", 0.0

    # S2. How much of the session is run: the share, then rounding.
    f = fatigue_execution_factor(physiology)
    share, under, oblig = execution_share(rid, week_number, day_number, f)
    _, unit = execution_traits(rid)
    if activity_type in RUN_ACTIVITIES:
        # Make-up load: with a carry c > 0 in this plan-week, the intended
        # distance is prescribed + MAKEUP_FRACTION x c when the day's uniform is
        # below q_i. The share, rounding, RPE step and drift below apply as
        # usual; realized (so the status and the label) is taken against the
        # logged prescription.
        intended = prescribed_distance_mi
        makeup = False   # the make-up fire, named for the overrun's exclusion
        if makeup_carry_mi > 0.0 and _execution_uniform("makeup", rid, week_number, day_number) < \
                makeup_tendency(rid):
            intended = prescribed_distance_mi + MAKEUP_FRACTION * makeup_carry_mi
            makeup = True
        # Overrun: not on an under-reached or obligation-cut session, nor on a
        # make-up fire; otherwise it fires when the day's uniform is below
        # o_i x f, and the intended distance is prescribed x (1 + m).
        overrun = (not (under or oblig or makeup)
                   and _execution_uniform("overrun", rid, week_number, day_number) < overrun_tendency(rid) * f)
        if overrun:
            lo, hi = OVERRUN_SIZE
            intended = prescribed_distance_mi * (
                1.0 + lo + (hi - lo) * _execution_uniform("overrun_size", rid, week_number, day_number))
        distance = intended * share
        if unit == "mi":
            distance = round_to_grid(distance, ROUND_UNIT_MI)
        elif unit == "min" and distance > 0.0:
            # A minute-rounder runs to a
            # round watch time, so the rounding acts on the logged time.
            per_mile = watch_minutes_per_mile(profile, activity_type, physiology)
            distance = round_to_grid(distance * per_mile, ROUND_UNIT_MIN) / per_mile
        actual_distance = round(distance, 2)
        if overrun:   # the single-run bound, on the run as executed
            actual_distance = min(actual_distance, OVERRUN_MAX_MULTIPLE * prescribed_distance_mi)
        # Pace and economy factor: see executed_duration_min (the dose minutes)
        # and logged_duration_min (the watch time). No draw is added
        # here; the pace stream is drawn in the reading.
        dose_duration = executed_duration_min(profile, activity_type, actual_distance, physiology)
        actual_duration = logged_duration_min(profile, activity_type, actual_distance, physiology)
        realized = actual_distance / prescribed_distance_mi
    else:
        duration = prescribed_duration_min * share
        if unit == "min":
            duration = round_to_grid(duration, ROUND_UNIT_MIN)
        actual_distance = round(prescribed_distance_mi * share, 2)
        actual_duration = round(duration, 1)
        dose_duration = actual_duration   # a non-running session's logged time is its dose time
        realized = actual_duration / prescribed_duration_min

    # S3. Status and label from the realized share; the label is
    # capped at 1.0 (PerformanceLog's [0, 1] bound). Reported RPE: prescribed,
    # one point harder only when the under-reach fired, then the drift against
    # the type's typical length, below.
    status = "full" if realized >= FULL_COMPLETION_THRESHOLD else "partial"
    actual_rpe = min(10, prescribed_rpe_target + 1) if under else prescribed_rpe_target
    # Drift against the type's typical length, both ways, on top of the base
    # step; bounded to [1, 10] (PerformanceLog's validation). It reads the dose
    # minutes, not the logged time.
    actual_rpe = max(1, min(10, int(math.floor(actual_rpe + rpe_drift(activity_type, dose_duration) + 0.5))))

    return actual_distance, actual_duration, actual_rpe, status, round(min(realized, 1.0), 4)


def run_day(
    runner_physiology:      SimulatedPhysiology,
    profile:                RunnerProfile,
    activity_type:          str,
    prescribed_distance_mi: float,
    prescribed_rpe_target:  int,
    week_number:            int,
    day_number:             int,
    wearable:               Optional[WearableData] = None,
    executed_load_multiplier: Optional[float] = None,
    *,
    prescribed_duration_min: Optional[float] = None,
) -> Tuple[float, float, int, str, float]:
    """
    Execute one day against the runner's true state: read the physiological quantities
    at the start of the day, simulate the response, and record what was
    executed into the state. Same return as simulate_adherence. Every
    pipeline executes days through this; a counterfactual passes a fork().
    prescribed_duration_min is the constraint-corrected duration, required
    for a non-running activity (see simulate_adherence).

    wearable is kept on this signature for its call sites and NOT passed on.
    The device record does not reach the simulated runner; the property, not
    the signature, guards that (tests/test_skip_habit.py, test (i)).

    The make-up carry:
    runner_physiology.makeup_carry is (plan-week, miles) or None. A carry from
    an earlier plan-week is cleared before the day. A running session that is
    disrupted or skipped sets it to its own prescribed miles (the LAST carry);
    an executed run (full or partial) clears it, whether its make-up fired or
    not. A non-running session neither sets nor clears it.
    """
    carry = runner_physiology.makeup_carry
    if carry is not None and carry[0] != week_number:
        runner_physiology.makeup_carry = carry = None
    reading = runner_physiology.reading(week_number, day_number, activity_type)
    result = simulate_adherence(
        profile=profile,
        activity_type=activity_type,
        prescribed_distance_mi=prescribed_distance_mi,
        prescribed_rpe_target=prescribed_rpe_target,
        week_number=week_number,
        day_number=day_number,
        executed_load_multiplier=executed_load_multiplier,
        physiology=reading,
        prescribed_duration_min=prescribed_duration_min,
        makeup_carry_mi=carry[1] if carry is not None else 0.0,
    )
    distance, duration, _, status, _ = result
    if activity_type in RUN_ACTIVITIES:   # the carry, set or cleared
        if status in EXECUTED_STATUSES:
            runner_physiology.makeup_carry = None
        elif status in ("disrupted", "skipped"):
            runner_physiology.makeup_carry = (week_number, prescribed_distance_mi)
    # The dose is today's minutes. A running
    # session's logged duration is its watch time (logged_duration_min); the
    # state records the dose minutes (executed_duration_min). A
    # non-running, skipped or disrupted session logs its dose time already.
    dose = duration
    if activity_type in RUN_ACTIVITIES and distance > 0.0 and status in ("full", "partial"):
        dose = executed_duration_min(profile, activity_type, distance, reading)
        if reading.performance_observed <= 0.0:
            runner_physiology.pace_floor_days += 1
    runner_physiology.record(week_number, day_number, activity_type,
                             prescribed_rpe_target, distance, dose, status)
    return result