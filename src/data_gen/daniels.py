"""
daniels.py
----------
The Daniels and Gilbert (1979) oxygen-cost curve, its inverses, and the
calibration from vo2_proxy to effective VDOT.

One definition, imported by everything that needs it. The profile
generator uses it to derive every runner's race-time anchor. Session-type
paces need the same curve inverted the other way, from an oxygen cost to a
pace, and `velocity_at_oxygen_cost` is that inverse. Two copies of these
coefficients would drift, so there is one.

`profile_generator.py` re-exports the private names.

Units: distance in km, time in minutes, velocity in meters per minute,
oxygen cost and VDOT in ml/kg/min.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# The oxygen-cost curve
#
# VDOT is the VO2max a runner of reference economy would need to cover a
# distance in a given time (Daniels & Gilbert, 1979): the oxygen cost of the
# race pace divided by the share of VO2max that can be held for the race's
# duration.
# ---------------------------------------------------------------------------

_COST_INTERCEPT = -4.60
_COST_LINEAR = 0.182258
_COST_QUADRATIC = 0.000104


def oxygen_cost(velocity_m_per_min: float) -> float:
    """Oxygen cost, ml/kg/min, of running at velocity_m_per_min."""
    v = velocity_m_per_min
    return _COST_INTERCEPT + _COST_LINEAR * v + _COST_QUADRATIC * v * v


def velocity_at_oxygen_cost(oxygen_cost_ml_kg_min: float) -> float:
    """
    Velocity, m/min, whose oxygen cost is oxygen_cost_ml_kg_min: the inverse
    of `oxygen_cost`, its positive root.

    Written as 2c / (b + sqrt(b^2 + 4ac)) rather than the textbook
    (-b + sqrt(...)) / 2a, which loses precision to cancellation because the
    quadratic coefficient is small.
    """
    c = oxygen_cost_ml_kg_min - _COST_INTERCEPT
    if c <= 0.0:
        raise ValueError(
            f"oxygen cost {oxygen_cost_ml_kg_min} is at or below the curve's "
            f"intercept {_COST_INTERCEPT}; no positive velocity has it"
        )
    b = _COST_LINEAR
    return 2.0 * c / (b + math.sqrt(b * b + 4.0 * _COST_QUADRATIC * c))


def fraction_sustained(time_min: float) -> float:
    """Share of VO2max that can be held for time_min (Daniels & Gilbert, 1979)."""
    return (0.8 + 0.1894393 * math.exp(-0.012778 * time_min)
            + 0.2989558 * math.exp(-0.1932605 * time_min))


def vdot_from_race(distance_km: float, time_min: float) -> float:
    """Race-implied VDOT for distance_km run in time_min (Daniels & Gilbert, 1979)."""
    v        = distance_km * 1000.0 / time_min                  # pace, m/min
    vo2_cost = oxygen_cost(v)                                   # O2 cost of that pace
    fraction = fraction_sustained(time_min)                     # share of VO2max held for time_min
    return vo2_cost / fraction


def race_time_from_vdot(distance_km: float, vdot: float) -> float:
    """
    Race time (min) a runner of the given VDOT is predicted to run over
    distance_km: the inverse of `vdot_from_race`.

    There is no closed form, so it is found by bisection between paces of
    1 and 30 min/km, over which `vdot_from_race` falls strictly as time grows.
    """
    lo, hi = distance_km * 1.0, distance_km * 30.0
    if not vdot_from_race(distance_km, hi) <= vdot <= vdot_from_race(distance_km, lo):
        raise ValueError(f"VDOT {vdot} is outside the bisection bracket for {distance_km} km")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if vdot_from_race(distance_km, mid) > vdot:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# VO2-to-VDOT calibration
#
# vo2_proxy is not VDOT: VDOT is back-calculated from the race times of
# trained, race-fit runners, and a less-trained runner converts less of
# their VO2max into race speed. The calibration coefficient is a fitted
# coefficient mapping vo2_proxy onto effective VDOT, constrained to increase
# with training status. Its structure is physiological, since fractional
# utilization and running economy both improve with training. Its level also
# absorbs whatever gap exists between vo2_proxy and a true laboratory VO2max,
# which has not been validated. It is not a fractional utilization and is
# not comparable with published values of one.
# ---------------------------------------------------------------------------

# Coefficient at full training status: 5 years, the generator's threshold
# for advanced. Fitted so that the NM reference type's mean marathon
# equivalent, pooled over generator seeds 42 and 1-49, is 274 min (4:34),
# the average finish time of US marathon finishers in 2024; the men's (4:24)
# and women's (4:51) averages are a check, not fit targets. Source:
# RunRepeat, The State of US Marathons 2025. 2024 data, 432,562
# participants, average finish 4:34 overall, 4:24 men, 4:51 women
# (reported as averages, taken here as means).
# https://runrepeat.com/the-state-of-us-marathons-2025
# This is an industry dataset, not a peer-reviewed source. It is cited as
# the largest finisher sample available.
VDOT_COEFFICIENT_TRAINED = 0.7290

# Coefficient at zero training age, as a fraction of the trained value. It
# sets only the spacing between untrained and trained runners; the level is
# the fitted value above. Taken from the fraction of VO2max sustained in a
# marathon by the slowest finishers of a mixed field, about 60%, against
# about 75% for the fastest (Maughan & Leiper, 1983).
VDOT_COEFFICIENT_UNTRAINED_RATIO = 0.60 / 0.75

# Training age at which the coefficient reaches its trained value, and the
# training-age band of each experience level (the generator's thresholds:
# intermediate from 2 years, advanced from 5).
FULL_TRAINING_YEARS = 5.0
TRAINING_AGE_BAND: Dict[str, Tuple[float, float]] = {
    "novice":       (0.0, 2.0),
    "intermediate": (2.0, FULL_TRAINING_YEARS),
    "advanced":     (FULL_TRAINING_YEARS, FULL_TRAINING_YEARS),
}


def vdot_coefficient(experience_level: str, training_age_years: float) -> float:
    """
    VO2-to-VDOT calibration coefficient: effective VDOT is vo2_proxy times
    this value.

    It rises linearly with training age from VDOT_COEFFICIENT_UNTRAINED_RATIO
    x VDOT_COEFFICIENT_TRAINED at 0 years to VDOT_COEFFICIENT_TRAINED at
    FULL_TRAINING_YEARS, with training age clamped to the band of the
    runner's experience level, so no level's coefficient exceeds that of a
    higher one.
    """
    lo, hi = TRAINING_AGE_BAND[experience_level]
    years  = min(max(training_age_years, lo), hi)
    ratio  = VDOT_COEFFICIENT_UNTRAINED_RATIO
    return VDOT_COEFFICIENT_TRAINED * (ratio + (1.0 - ratio) * years / FULL_TRAINING_YEARS)


def effective_vdot(vo2_proxy: float, experience_level: str, training_age_years: float) -> float:
    """A runner's effective VDOT: vo2_proxy times the calibration coefficient."""
    return vo2_proxy * vdot_coefficient(experience_level, training_age_years)


def predicted_race_time(
    distance_km: float,
    vo2_proxy: float,
    experience_level: str,
    training_age_years: float,
) -> float:
    """
    Race time (min) over distance_km for a runner of reference economy at
    this runner's effective VDOT: the calibrated Daniels pair inverted.

    Deterministic in its inputs. The profile generator scales it by the
    runner's non-VO2 performance factor to make the race anchor, so the
    anchor is not a function of vo2_proxy alone.
    """
    return race_time_from_vdot(
        distance_km, effective_vdot(vo2_proxy, experience_level, training_age_years))
