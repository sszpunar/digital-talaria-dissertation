"""
training_load.py
----------------
Session pace, the session-intensity table, and session load: one
definition of each, imported by everything that needs it.

PACE

A session's duration is distance x the runner's pace
for that session:

    effective VDOT  = vo2_proxy x vdot_coefficient(experience, training age)
    oxygen cost     = zone fraction x effective VDOT
    pace (min/mile) = meters per mile / velocity_at_oxygen_cost(oxygen cost)

`daniels` is imported, not copied: the oxygen-cost coefficients exist in
that module only. The route does not pass through prior_5k_time_min, and
does not pass through the race anchor, which carries the non-VO2
performance factor; pace is a function of vo2_proxy and training status.

THE INTENSITY TABLE

One fraction of VO2max per training zone (Daniels, Running Formula). Each
zone carries a band, not a value. The band is declared here and swept;
the operating point a simulation runs at is `band_position`, 0 for the
band's lower edge and 1 for its upper, and the arms are run at 0.5, the
midpoint. The sweep varies band_position jointly over every zone.

Which zone each activity type sits in is a reading, declared in
ZONE_OF_ACTIVITY. Three types are not running
(cross_train, strength_train) or have no Daniels zone of their own
(recovery_run): they are read as running-equivalent at E.

LOAD

Foster et al. (2001) session-RPE load: RPE x duration in minutes, in
arbitrary units. Rest days, and runs with no distance, carry zero load.
Cross-training and strength carry load on their executed duration (see
executed_load, which declares strength's divergence from the ground truth).
"""

from __future__ import annotations

from typing import Dict, Tuple, Union

import numpy as np

from src.data_gen import daniels

METERS_PER_MILE = 1609.344

# ---------------------------------------------------------------------------
# The intensity table: one band of VO2max fraction per zone. Swept, not set.
# Daniels, J. Daniels' Running Formula: E 59-74%, M 75-84%, T 83-88%,
# I 95-100%, R 105-120% of VO2max.
# ---------------------------------------------------------------------------

INTENSITY_BANDS: Dict[str, Tuple[float, float]] = {
    "E": (0.59, 0.74),
    "M": (0.75, 0.84),
    "T": (0.83, 0.88),
    "I": (0.95, 1.00),
    "R": (1.05, 1.20),
}

# The declared sweep: band_position over these points, every zone jointly.
BAND_POSITION_SWEEP: Tuple[float, ...] = (0.0, 0.5, 1.0)

# The operating point the arms are simulated at: the band midpoint.
BAND_POSITION_NOMINAL = 0.5

ZONE_OF_ACTIVITY: Dict[str, str] = {
    "easy_run":        "E",
    "long_run":        "E",
    "recovery_run":    "E",
    "cross_train":     "E",
    "strength_train":  "E",
    "progression_run": "M",
    "tempo_run":       "T",
    "fartlek":         "T",
    "interval":        "I",
    "incline_repeat":  "I",
    "speed_workout":   "R",
}

Number = Union[float, np.ndarray]

# ---------------------------------------------------------------------------
# The zone cut. ONE declaration with two consumers: the ground-truth
# physiology's channel routing (src/simulation/ground_truth_physiology.py)
# and the observable parity feature "days since last high-intensity
# session" (src/data_gen/parity_features.py). It lives here, not in the
# ground truth, so that an architecture-facing feature never imports the
# ground truth (leak discipline).
#
# High intensity is Zone 3, operationalized as session RPE >= 7, assigned by
# session goal -- the session's PRESCRIBED RPE, not its reported RPE. Pind et
# al. (2021), citing Seiler & Kjerland for the threshold correspondence:
# easy <= 4, moderate 5-6, hard >= 7. Zone 1 and Zone 2 both
# read as low intensity.
# ---------------------------------------------------------------------------

HIGH_INTENSITY_MIN_GOAL_RPE = 7


def is_high_intensity(goal_rpe: float) -> bool:
    """True when a session's goal (prescribed) RPE places it in Zone 3."""
    return goal_rpe >= HIGH_INTENSITY_MIN_GOAL_RPE


# The two catalog session types that are not running. Declared once: the
# ground truth routes them to their own channels and the parity feature
# "volume trend" counts running miles only.
NON_RUNNING_ACTIVITIES = frozenset({"cross_train", "strength_train"})


def is_running(activity_type: str) -> bool:
    """True for a catalog activity type that is a run (rest is not)."""
    return activity_type in ZONE_OF_ACTIVITY and activity_type not in NON_RUNNING_ACTIVITIES


def zone_fraction(zone: str, band_position: float = BAND_POSITION_NOMINAL) -> float:
    """Fraction of VO2max for a zone, at band_position along its declared band."""
    if not 0.0 <= band_position <= 1.0:
        raise ValueError(f"band_position {band_position} is outside [0, 1]")
    lo, hi = INTENSITY_BANDS[zone]
    return lo + band_position * (hi - lo)


def pace_at_fraction(vdot: float, fraction: float) -> float:
    """Pace, min/mile, at which the oxygen cost is fraction x vdot."""
    return METERS_PER_MILE / daniels.velocity_at_oxygen_cost(fraction * vdot)


def runner_vdot(profile) -> float:
    """A runner's effective VDOT from vo2_proxy and training status."""
    return daniels.effective_vdot(
        profile.vo2_proxy, profile.preferences.experience_level, profile.training_age_years)


def session_pace_min_per_mile(
    vdot: float,
    activity_type: str,
    band_position: float = BAND_POSITION_NOMINAL,
) -> float:
    """
    Pace, min/mile, of one session type for a runner of effective VDOT vdot.
    Raises KeyError for an activity type with no zone, including rest.
    """
    return pace_at_fraction(vdot, zone_fraction(ZONE_OF_ACTIVITY[activity_type], band_position))


def session_duration_min(
    vdot: float,
    activity_type: str,
    distance_mi: float,
    band_position: float = BAND_POSITION_NOMINAL,
) -> float:
    """
    Duration, minutes, of distance_mi run as activity_type: zero for no
    distance, distance x session pace otherwise. Not rounded.
    """
    if distance_mi <= 0.0:
        return 0.0
    return distance_mi * session_pace_min_per_mile(vdot, activity_type, band_position)


def session_load(rpe: Number, duration_min: Number) -> Number:
    """Foster et al. (2001) session-RPE load, AU: RPE x duration in minutes."""
    return rpe * duration_min


def executed_load(
    activity_type: Union[str, np.ndarray],
    distance_mi: Number,
    rpe: Number,
    duration_min: Number,
) -> Number:
    """
    Session load of an executed session, by activity class. Accepts scalars
    or equal-shaped arrays.

    * A running activity: session_load when distance > 0, zero otherwise.
    * cross_train and strength_train (NON_RUNNING_ACTIVITIES): session_load
      on the executed duration, zero with no duration. A non-running session
      has no running distance, so a distance gate would give it zero
      whatever its duration.
    * rest: zero.

    A session the ground truth does not count as executed (skipped,
    disrupted) has no executed duration and no distance, so it is zero on
    every branch.

    DECLARED DIVERGENCE, strength:
    strength carries session-RPE load here, as a coach would log it. The
    ground truth gives a strength session no aerobic dose ("a strength
    session carries no aerobic dose and no running distance",
    ground_truth_physiology.ExecutedSession) and credits it through economy
    and injury hazard instead. So this load is an observable, and on
    strength it is not the ground truth's dose. On runs and cross-training
    the two differ only in the RPE factor: reported RPE here, goal RPE in
    the ground truth.
    """
    if isinstance(activity_type, str):
        if activity_type == "rest":
            return 0.0
        carried = duration_min if activity_type in NON_RUNNING_ACTIVITIES else distance_mi
        if carried <= 0.0:
            return 0.0
        return float(session_load(float(rpe), float(duration_min)))
    activity = np.asarray(activity_type)
    distance = np.asarray(distance_mi, dtype=float)
    duration = np.asarray(duration_min, dtype=float)
    load = session_load(np.asarray(rpe, dtype=float), duration)
    carried = np.where(np.isin(activity, sorted(NON_RUNNING_ACTIVITIES)), duration, distance)
    return np.where((activity == "rest") | (carried <= 0.0), 0.0, load)
