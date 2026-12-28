"""
profile_generator.py
--------------------
Digital Talaria – Synthetic Runner Profile Generator
200-Runner Marathon Cohort with Full Preference Schema

Generates 200 synthetic runner profiles for a full marathon training study
spanning 20 weeks (Base 6 / Build 6 / Peak 5 / Taper 3).

Cohort design:
    200 runners total
    5 profile types × 5 age divisions × 2 genders × 4 runners each
    = 5 × 5 × 2 × 4 = 200

    Profile types: PA, UW, OW, HS, SD
    Age divisions: 20-29, 30-39, 40-49, 50-59, 60-69
    Genders: F, M
    Runners per cell: 4 (numbered 01-04)

Runner ID format:
    "{age}-{gender}-{type}-{number:02d}"
    e.g. "24-F-PA-01", "31-M-HS-03"

Performance context schema (marathon-oriented):
    prior_5k_time_min             : Optional[float] — the race anchor; set for every runner
    prior_10k_time_min            : Optional[float] — nullable; not every runner has raced
    prior_half_marathon_time_min  : Optional[float] — nullable; not every runner has raced
    prior_marathon_time_min       : Optional[float] — nullable; not every runner has raced
    goal_marathon_time_min        : float            — always set; physiologically plausible
                                                       finish target based on profile and VO2

    Population probability of having a prior race result varies by profile type:
        PA  — experienced; likely has full race history
        UW  — moderate history; may lack longer-distance results
        OW  — newer to racing; sparse history common
        HS  — moderate history; stress may have interrupted race seasons
        SD  — newer or intermittent; sparse history common

    Riegel power-law consistency is enforced only when both values in a pair
    are non-null. goal_marathon_time_min is not required to be faster than
    prior_marathon_time_min — aging, injury, and first-time marathoners make
    that constraint unrealistic.

Preference schema:
    Rest day preferences:
        preferred_rest_days_per_week  : int 0-3
        preferred_rest_day_slots      : List[int] subset of [1-7]
        flexible_rest_days            : bool

    Activity exclusions:
        excluded_activity_types       : List[str]
        excluded_reason               : str

    Intensity preferences:
        preferred_max_rpe             : int 5-10
        prefers_low_impact            : bool

    Schedule flexibility:
        available_days_per_week       : int 3-7
        preferred_long_run_day        : int 1-7
        preferred_workout_time        : str morning|midday|evening

    Goal context:
        goal_race_distance            : str (full vocabulary)
        target_finish_time            : float (minutes)
        experience_level              : str novice|intermediate|advanced

References:
    Tanaka et al. (2001)       — HRmax = 208 - 0.7 × age
    Riegel (1981)              — race time prediction
    Banister et al. (1975)     — training load
    Noakes (2003)              — Lore of Running (marathon training loads)
    Daniels (2005)             — Daniels' Running Formula
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Race distance vocabulary
# ---------------------------------------------------------------------------
from src.data_gen import daniels, latent_population


RACE_DISTANCE_VOCAB = [
    # Track events
    "100m", "200m", "400m", "800m", "1500m", "mile",
    "3000m", "steeplechase", "5000m", "10000m",
    # Road events
    "5k", "8k", "10k", "15k", "10_mile", "20k",
    "half_marathon", "25k", "30k", "marathon",
    # Ultra
    "50k", "50_mile", "100k", "100_mile", "ultra_open",
    # Multi-sport
    "sprint_triathlon", "olympic_triathlon",
    "half_ironman", "ironman",
]

# ---------------------------------------------------------------------------
# Activity vocabulary (must match plan catalog)
# ---------------------------------------------------------------------------

ACTIVITY_VOCAB = [
    "easy_run", "recovery_run", "long_run", "tempo_run",
    "interval", "fartlek", "speed_workout", "progression_run",
    "incline_repeat", "cross_train", "strength_train", "rest",
]

HIGH_IMPACT_ACTIVITIES = {"interval", "speed_workout", "incline_repeat"}

# ---------------------------------------------------------------------------
# Race history population probabilities by profile type
#
# Probability that a runner of this type has a recorded prior result at each
# distance. Longer distances are conditional on shorter ones being present —
# a runner cannot have a prior half time without a prior 10K time.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Riegel power-law race time prediction
# T2 = T1 × (D2 / D1) ^ 1.06
# ---------------------------------------------------------------------------

def _riegel(t1_min: float, d1_km: float, d2_km: float) -> float:
    """Predict race time at d2 given a known time t1 at d1 (Riegel, 1981)."""
    return round(t1_min * (d2_km / d1_km) ** 1.06, 1)


# ---------------------------------------------------------------------------
# Daniels VDOT and the VO2-to-VDOT calibration
#
# Defined once in `src.data_gen.daniels`, which session-type paces
# import too, and re-exported here under the names this module and the
# tools have always used.
#
# VDOT is the VO2max a runner of reference economy would need to cover a
# distance in a given time (Daniels & Gilbert, 1979). The race anchor is the
# 5K a runner whose VDOT equals their effective VDOT (vo2_proxy times the
# VO2-to-VDOT calibration coefficient, _vdot_coefficient) is predicted to
# run, scaled by the non-VO2 performance factor, so the only thing that
# moves the anchor off that prediction is the factor. The consistency limit
# therefore follows from the factor's truncation bound (_vdot_limit).
# ---------------------------------------------------------------------------

_daniels_vdot = daniels.vdot_from_race
_daniels_time = daniels.race_time_from_vdot
_vdot_coefficient = daniels.vdot_coefficient
VDOT_COEFFICIENT_TRAINED = daniels.VDOT_COEFFICIENT_TRAINED
VDOT_COEFFICIENT_UNTRAINED_RATIO = daniels.VDOT_COEFFICIENT_UNTRAINED_RATIO
_FULL_TRAINING_YEARS = daniels.FULL_TRAINING_YEARS
_TRAINING_AGE_BAND = daniels.TRAINING_AGE_BAND


# ---------------------------------------------------------------------------
# The non-VO2 performance factor: the race anchor's runner-specific noise
# ---------------------------------------------------------------------------

# Log-scale SD of race performance not explained by VO2max. Tuned so the
# cohort-wide VO2-to-5K correlation lands in -0.85 to -0.90 (Scott & Houmard
# report -0.86 for 5 km).
#
# NOT an operating point: the value above was set by tuning to a
# correlation. The magnitude is swept over NON_VO2_PERFORMANCE_SD_SWEEP by
# tools/a4_anchor_noise_sweep.py, which reports the realized correlation at
# each point and chooses none.
NON_VO2_PERFORMANCE_SD = 0.090

# The pre-declared sweep of NON_VO2_PERFORMANCE_SD.
# Zero is the deterministic derivation, the control. The top of the range,
# 0.18, puts the truncated factor in 0.70-1.43, past the roughly 30% spread
# of running economy among runners of similar VO2max cited below, so the
# range brackets that spread rather than stopping at it. Declared before the
# sweep was run. Nothing reads it except the sweep.
NON_VO2_PERFORMANCE_SD_SWEEP: Tuple[float, ...] = (
    0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18,
)

# Truncation of the factor, in log-SDs. At +/-2 and SD 0.090 the factor lies
# in 0.835-1.197: at most 16.5% faster or 19.7% slower than VO2 predicts.
# Running economy alone varies by as much as 30% among trained runners of
# similar VO2max (Daniels, 1985, reviewed by Barnes & Kilding, 2015), so
# each bound stays inside the documented spread of economy between runners
# of equal VO2max.
NON_VO2_PERFORMANCE_TRUNCATION_SD = 2.0


def _vdot_limit(
    vdot_effective: float,
    distance_km: float = 5.0,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> float:
    """
    Highest race-implied VDOT a prior time at distance_km can take for this
    effective VDOT.

    The fastest 5K race anchor is the predicted 5K at the effective VDOT
    times the lower truncation bound of the factor,
    exp(-NON_VO2_PERFORMANCE_TRUNCATION_SD x NON_VO2_PERFORMANCE_SD), less
    the 0.05 min that rounding to 0.1 min can remove. The 10K, half and
    marathon are Riegel times from the anchor, rounded the same way, so the
    fastest time at those distances is the Riegel time from the fastest
    anchor less a further 0.05 min. The limit is the VDOT of the fastest time
    at distance_km. It is set per distance because Riegel's power law and
    Daniels' VDOT are not the same curve: a Riegel time can imply slightly
    more VDOT than the anchor it came from.
    """
    f_min   = math.exp(-NON_VO2_PERFORMANCE_TRUNCATION_SD * non_vo2_sd)
    fastest = _daniels_time(5.0, vdot_effective) * f_min - 0.05
    if distance_km != 5.0:
        fastest = fastest * (distance_km / 5.0) ** 1.06 - 0.05
    return _daniels_vdot(distance_km, fastest)


def _check_vdot_consistency(
    profile: RunnerProfile,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> None:
    """
    Raise ValueError if any prior race time implies a VDOT above
    _vdot_limit of the runner's effective VDOT at that distance, the most
    the factor's truncation bound permits.

    The goal marathon time is a target, not a race, and is not checked.
    """
    vdot_effective = daniels.effective_vdot(
        profile.vo2_proxy, profile.preferences.experience_level, profile.training_age_years
    )
    for field_name, distance_km in (
        ("prior_5k_time_min",            5.0),
        ("prior_10k_time_min",           10.0),
        ("prior_half_marathon_time_min", 21.1),
        ("prior_marathon_time_min",      42.2),
    ):
        time_min = getattr(profile, field_name)
        if time_min is None:
            continue
        limit = _vdot_limit(vdot_effective, distance_km, non_vo2_sd)
        vdot  = _daniels_vdot(distance_km, time_min)
        if vdot > limit:
            raise ValueError(
                f"{profile.runner_id}: {field_name}={time_min} implies VDOT "
                f"{vdot:.1f}, above the limit {limit:.1f} that the factor's "
                f"truncation bound permits for effective VDOT "
                f"{vdot_effective:.1f} (vo2_proxy {profile.vo2_proxy}; "
                f"{limit / vdot_effective - 1.0:.1%} above it)"
            )


# ---------------------------------------------------------------------------
# Marathon capability floor
#
# The cohort are marathon trainees, so every runner must be able to finish a
# marathon inside a course time limit. The limit is the most generous of the
# major marathons: 8 hours at London ("The official cut-off is eight hours
# after the last participant starts", 2026 TCS London Marathon Participant
# Event Guide, p. 12), against 7 hours at Tokyo (Tokyo Marathon event
# outline) and 6 hours 30 minutes at Chicago (Chicago Marathon event rules).
# vo2_proxy is drawn no lower than the value at which a runner finishes
# inside it even at the slowest factor the truncation bound permits
# (_vo2_floor).
# ---------------------------------------------------------------------------

MARATHON_CUTOFF_MIN = 480.0


def _vdot_floor(non_vo2_sd: float = NON_VO2_PERFORMANCE_SD) -> float:
    """
    Lowest effective VDOT whose marathon equivalent finishes inside
    MARATHON_CUTOFF_MIN at every factor the truncation bound permits.

    The slowest 5K race anchor is the predicted 5K times the upper
    truncation bound of the factor, exp(NON_VO2_PERFORMANCE_TRUNCATION_SD x
    NON_VO2_PERFORMANCE_SD), plus the 0.05 min that rounding to 0.1 min can
    add, and the marathon equivalent is its Riegel time. The floor is the
    VDOT whose slowest anchor is the cutoff divided by the Riegel ratio.
    """
    f_max      = math.exp(NON_VO2_PERFORMANCE_TRUNCATION_SD * non_vo2_sd)
    anchor_max = MARATHON_CUTOFF_MIN / (42.2 / 5.0) ** 1.06
    return _daniels_vdot(5.0, (anchor_max - 0.05) / f_max)


def _vo2_floor(
    training_age_years: float,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> float:
    """
    Lowest vo2_proxy a runner of this training age is drawn at: _vdot_floor
    divided by the novice coefficient at that training age, the lowest any
    experience level gives (_vdot_coefficient), rounded up to the 0.1 that
    vo2_proxy is recorded to.
    """
    vo2 = _vdot_floor(non_vo2_sd) / _vdot_coefficient("novice", training_age_years)
    return math.ceil(vo2 * 10.0) / 10.0


def stored_intake(
    obs: Dict[str, float],
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> Dict[str, float]:
    """
    The fourteen numeric observables as a RunnerProfile stores them.

    Keyed as `latent_population.MARGINALS`. This is the one definition of
    the stored representation: `_generate_profile` and
    `_generate_preferences` read it, and so does the gate, which scores what
    the arms receive. Delegating rather than rounding again
    over there is the same approach as `gate_sweep.draw_prior_injury`.

    `non_vo2_sd` reaches it only through the vo2_proxy floor, which is set
    at the slowest factor the truncation bound permits (_vo2_floor).
    """
    training_age = round(obs["training_age_years"], 1)
    return {
        "bmi":                          round(obs["bmi"], 1),
        "resting_hr_bpm":               int(round(obs["resting_hr_bpm"])),
        # The marathon-capability floor is retained as a clamp. vo2_proxy
        # and training_age are correlated through the fitness latent, so the
        # floor binds rarely, but it is a real physiological constraint and
        # dropping it would admit runners whose VO2 cannot complete the
        # distance.
        "vo2_proxy":                    round(max(obs["vo2_proxy"],
                                                  _vo2_floor(training_age, non_vo2_sd)), 1),
        "training_age_years":           training_age,
        "weekly_mileage_baseline_mi":   round(obs["weekly_mileage_baseline_mi"], 1),
        "sleep_hours_avg":              round(obs["sleep_hours_avg"], 1),
        "sleep_quality_1to5":           int(round(obs["sleep_quality_1to5"])),
        "stress_level_1to5":            int(round(obs["stress_level_1to5"])),
        "biomech_strength_1to5":        int(round(obs["biomech_strength_1to5"])),
        "flexibility_1to5":             int(round(obs["flexibility_1to5"])),
        "joint_mobility_1to5":          int(round(obs["joint_mobility_1to5"])),
        "preferred_max_rpe":            int(round(obs["preferred_max_rpe"])),
        "available_days_per_week":      int(round(obs["available_days_per_week"])),
        "preferred_rest_days_per_week": int(round(obs["preferred_rest_days_per_week"])),
    }


# ---------------------------------------------------------------------------
# Supporting dataclasses
# ---------------------------------------------------------------------------

@dataclass
class MacroRatio:
    carb_pct:    int
    protein_pct: int
    fat_pct:     int

    def __post_init__(self) -> None:
        total = self.carb_pct + self.protein_pct + self.fat_pct
        if total != 100:
            raise ValueError(f"MacroRatio must sum to 100, got {total}")

    def to_dict(self) -> dict:
        return {
            "carb_pct":    self.carb_pct,
            "protein_pct": self.protein_pct,
            "fat_pct":     self.fat_pct,
        }


@dataclass
class RunnerPreferences:
    """
    Personal training preferences embedded in the runner profile.

    These preferences constrain which plans TFN and all other models
    can recommend. The plan catalog is filtered against these preferences
    before any model sees the candidates — ensuring fair comparison across
    all thirteen models.
    """
    # Rest day preferences
    preferred_rest_days_per_week: int        # 0–3
    preferred_rest_day_slots:     List[int]  # subset of [1–7] (Mon=1, Sun=7)
    flexible_rest_days:           bool       # can rest day shift ±1?

    # Activity exclusions
    excluded_activity_types:      List[str]  # from ACTIVITY_VOCAB
    excluded_reason:              str        # injury_history|no_equipment|preference|medical

    # Intensity preferences
    preferred_max_rpe:            int        # 5–10 hard ceiling
    prefers_low_impact:           bool       # exclude interval, speed, incline

    # Schedule flexibility
    available_days_per_week:      int        # 3–7
    preferred_long_run_day:       int        # 1–7
    preferred_workout_time:       str        # morning|midday|evening

    # Goal context
    goal_race_distance:           str        # from RACE_DISTANCE_VOCAB
    target_finish_time:           float      # minutes (marathon finish target)
    experience_level:             str        # novice|intermediate|advanced

    def to_dict(self) -> dict:
        return {
            "preferred_rest_days_per_week": self.preferred_rest_days_per_week,
            "preferred_rest_day_slots":     self.preferred_rest_day_slots,
            "flexible_rest_days":           self.flexible_rest_days,
            "excluded_activity_types":      self.excluded_activity_types,
            "excluded_reason":              self.excluded_reason,
            "preferred_max_rpe":            self.preferred_max_rpe,
            "prefers_low_impact":           self.prefers_low_impact,
            "available_days_per_week":      self.available_days_per_week,
            "preferred_long_run_day":       self.preferred_long_run_day,
            "preferred_workout_time":       self.preferred_workout_time,
            "goal_race_distance":           self.goal_race_distance,
            "target_finish_time":           self.target_finish_time,
            "experience_level":             self.experience_level,
        }

    def effective_excluded_activities(self) -> List[str]:
        """
        Return the full set of excluded activities, combining explicit
        exclusions with low-impact preference.
        """
        excluded = set(self.excluded_activity_types)
        if self.prefers_low_impact:
            excluded |= HIGH_IMPACT_ACTIVITIES
        return sorted(excluded)


# ---------------------------------------------------------------------------
# RunnerProfile dataclass
# ---------------------------------------------------------------------------

@dataclass
class RunnerProfile:
    # -- Core identity -------------------------------------------------------
    runner_id:    str
    age:          int
    gender:       str
    profile_type: str

    # -- Anthropometric ------------------------------------------------------
    height_in:  int
    weight_lbs: float
    bmi:        float

    # -- Physiological -------------------------------------------------------
    resting_hr_bpm: int
    vo2_proxy:      float

    # -- Training history ----------------------------------------------------
    training_age_years:         float
    weekly_mileage_baseline_mi: float
    long_run_baseline_mi:       float

    # -- Performance context (marathon-oriented) -----------------------------
    # All four prior-time fields are nullable: not every runner has raced every
    # distance. goal_marathon_time_min is always set.
    prior_5k_time_min:            Optional[float]  # the race anchor, every runner; None only in older stores
    prior_10k_time_min:           Optional[float]  # None if runner has not raced
    prior_half_marathon_time_min: Optional[float]  # None if runner has not raced
    prior_marathon_time_min:      Optional[float]  # None if runner has not raced
    goal_marathon_time_min:       float            # always set

    # -- Lifestyle -----------------------------------------------------------
    sleep_hours_avg:     float
    sleep_quality_1to5:  int
    stress_level_1to5:   int
    hydration_oz_per_day: int
    macro_ratio:          MacroRatio

    # -- Biomechanical -------------------------------------------------------
    biomech_strength_1to5: int
    flexibility_1to5:      int
    joint_mobility_1to5:   int

    # -- Contextual ----------------------------------------------------------
    terrain_preference:     str
    device_use:             str
    # Previous running injury in the last 12 months, as a binary.
    #
    # Drawn from the tolerance latent and calibrated to the published
    # odds ratio (see latent_population.prior_injury), and exposed to every
    # architecture on equal terms.
    prior_injury_12mo:      int

    # -- Preference schema ---------------------------------------------------
    preferences: RunnerPreferences

    # -- Derived (computed in __post_init__) ---------------------------------
    est_hr_max_bpm:    int = field(init=False)
    est_hr_max_method: str = field(init=False, default="Tanaka")
    age_division:      str = field(init=False)
    is_pilot:          bool = False

    # -- Wearable device source ----------------------------------------------
    # None = no device; runner relies on manual log entries.
    # Must be a value from wearable_data.SUPPORTED_SOURCES or None.
    wearable_source: Optional[str] = None

    def __post_init__(self) -> None:
        self.est_hr_max_bpm    = round(208 - 0.7 * self.age)
        self.est_hr_max_method = "Tanaka"
        self.age_division      = self._resolve_age_division()
        self._validate()

    def _resolve_age_division(self) -> str:
        for div in ["20-29", "30-39", "40-49", "50-59", "60-69"]:
            lo, hi = map(int, div.split("-"))
            if lo <= self.age <= hi:
                return div
        raise ValueError(f"Age {self.age} outside supported divisions.")

    def _validate(self) -> None:
        errors: List[str] = []

        # BMI: a single population-wide bound.
        #
        # One bound for everyone: the population marginal from
        # `latent_population.MARGINALS["bmi"]`. The profile type asserts no
        # BMI interval of its own.
        lo, hi = 16.5, 33.5
        if not (lo <= self.bmi <= hi):
            errors.append(f"BMI {self.bmi} out of population range [{lo}, {hi}]")

        # Long run should be 20–35% of weekly volume
        ratio = self.long_run_baseline_mi / max(self.weekly_mileage_baseline_mi, 1.0)
        if not (0.18 <= ratio <= 0.38):
            errors.append(
                f"Long run {self.long_run_baseline_mi}mi is {ratio:.0%} "
                f"of weekly {self.weekly_mileage_baseline_mi}mi "
                f"(expected 20–35%)"
            )

        # Riegel consistency — only validated when both values in a pair are non-null.
        # goal_marathon_time_min is explicitly NOT validated against prior_marathon_time_min:
        # aging, injury, and first-time marathoners make improvement unrealistic to require.
        _riegel_pairs: List[Tuple[Optional[float], Optional[float], float, float, str]] = [
            (self.prior_5k_time_min,  self.prior_10k_time_min,           5.0,  10.0, "5K→10K"),
            (self.prior_10k_time_min, self.prior_half_marathon_time_min, 10.0, 21.1, "10K→half"),
            (self.prior_half_marathon_time_min, self.prior_marathon_time_min, 21.1, 42.2, "half→marathon"),
        ]
        for t1, t2, d1, d2, label in _riegel_pairs:
            if t1 is not None and t2 is not None:
                predicted = _riegel(t1, d1, d2)
                tolerance = predicted * 0.15  # ±15% for real-world variation
                if not (predicted - tolerance <= t2 <= predicted + tolerance):
                    errors.append(
                        f"Riegel {label}: recorded {t2:.1f} min inconsistent with "
                        f"predicted {predicted:.1f} min (±15%) from {t1:.1f} min"
                    )

        # No per-type lifestyle assertions: recovery quality is a continuous
        # latent, and stress, sleep duration and sleep quality are its
        # indicators.

        # Resting HR — floor 38 bpm to accommodate trained endurance athletes
        if not (38 <= self.resting_hr_bpm <= 90):
            errors.append(
                f"resting_hr_bpm={self.resting_hr_bpm} outside [38, 90]"
            )

        # Preference validation
        if not (5 <= self.preferences.preferred_max_rpe <= 10):
            errors.append(
                f"preferred_max_rpe={self.preferences.preferred_max_rpe} outside [5, 10]"
            )
        if not (3 <= self.preferences.available_days_per_week <= 7):
            errors.append(
                f"available_days_per_week={self.preferences.available_days_per_week} "
                f"outside [3, 7]"
            )

        if errors:
            raise ValueError(
                f"RunnerProfile validation failed for '{self.runner_id}':\n"
                + "\n".join(f"  {e}" for e in errors)
            )

    def to_dict(self) -> dict:
        return {
            "runner_id":                    self.runner_id,
            "age":                          self.age,
            "gender":                       self.gender,
            "profile_type":                 self.profile_type,
            "age_division":                 self.age_division,
            "height_in":                    self.height_in,
            "weight_lbs":                   self.weight_lbs,
            "bmi":                          self.bmi,
            "resting_hr_bpm":               self.resting_hr_bpm,
            "est_hr_max_bpm":               self.est_hr_max_bpm,
            "est_hr_max_method":            self.est_hr_max_method,
            "vo2_proxy":                    self.vo2_proxy,
            "training_age_years":           self.training_age_years,
            "weekly_mileage_baseline_mi":   self.weekly_mileage_baseline_mi,
            "long_run_baseline_mi":         self.long_run_baseline_mi,
            "prior_5k_time_min":            self.prior_5k_time_min,
            "prior_10k_time_min":           self.prior_10k_time_min,
            "prior_half_marathon_time_min": self.prior_half_marathon_time_min,
            "prior_marathon_time_min":      self.prior_marathon_time_min,
            "goal_marathon_time_min":       self.goal_marathon_time_min,
            "sleep_hours_avg":              self.sleep_hours_avg,
            "sleep_quality_1to5":           self.sleep_quality_1to5,
            "stress_level_1to5":            self.stress_level_1to5,
            "hydration_oz_per_day":         self.hydration_oz_per_day,
            "macro_ratio":                  self.macro_ratio.to_dict(),
            "biomech_strength_1to5":        self.biomech_strength_1to5,
            "flexibility_1to5":             self.flexibility_1to5,
            "joint_mobility_1to5":          self.joint_mobility_1to5,
            "terrain_preference":           self.terrain_preference,
            "device_use":                   self.device_use,
            "prior_injury_12mo":            self.prior_injury_12mo,
            "preferences":                  self.preferences.to_dict(),
            "is_pilot":                     self.is_pilot,
            "wearable_source":              self.wearable_source,
        }


# ---------------------------------------------------------------------------
# Profile generation parameters by type
# ---------------------------------------------------------------------------

# The numerics come from latent_population.draw; experience_level and
# excluded_reason are derived from observables.

# Terrain preferences by profile type
_TERRAIN_OPTIONS: Dict[str, List[str]] = {
    "PA": ["road", "trail", "mixed"],
    "UW": ["road", "mixed"],
    "OW": ["road"],
    "HS": ["road", "mixed"],
    "SD": ["road"],
    "NM": ["road", "mixed"],
}

# Device use by profile type
_DEVICE_OPTIONS: Dict[str, List[str]] = {
    "PA": ["watch", "watch", "hr_strap"],
    "UW": ["watch", "hr_strap", "none"],
    "OW": ["watch", "hr_strap", "none"],
    "HS": ["watch", "watch", "hr_strap"],
    "SD": ["hr_strap", "none", "watch"],
    "NM": ["watch", "watch", "none"],
}

# Wearable device source — distribution reflects 2026 market share
_WEARABLE_OPTIONS: Dict[str, List[Optional[str]]] = {
    "PA": ["garmin_connect", "garmin_connect", "apple_healthkit",
           "apple_healthkit", "whoop", None],
    "UW": ["apple_healthkit", "garmin_connect", "oura_ring",
           "apple_healthkit", None, None],
    "OW": ["apple_healthkit", "apple_healthkit", "oura_ring",
           "google_health_connect", None, None],
    "HS": ["whoop", "whoop", "apple_healthkit",
           "garmin_connect", "oura_ring", None],
    "SD": ["oura_ring", "oura_ring", "apple_healthkit",
           "whoop", None, None],
    "NM": ["apple_healthkit", "garmin_connect", "apple_healthkit",
           "google_health_connect", "garmin_connect", None],
}

# Activity exclusions by profile type (cycled by runner number)
# Union pools for the contextual draws, replacing three per-type tables.
# Built from the tables' own values so the marginals are unchanged.
_TERRAIN_ALL:  List[str] = sorted({v for vs in _TERRAIN_OPTIONS.values() for v in vs})
_DEVICE_ALL:   List[str] = sorted({v for vs in _DEVICE_OPTIONS.values() for v in vs})
_WEARABLE_ALL: List[Optional[str]] = sorted(
    {v for vs in _WEARABLE_OPTIONS.values() for v in vs}, key=lambda x: (x is None, x)
)



# Marathon goal as a fraction of the runner's Riegel marathon estimate from
# the 5K race anchor: triangular on 0.90-1.02 with mode 0.97, so most runners
# target a small gain and some target parity or slightly slower (median
# 0.965, 10th-90th percentile 0.929-0.996, 6.7% above 1). A modeling
# assumption, not fitted or cited. Used for both the goal marathon time and
# the preferred target finish time, each with its own draw.
_GOAL_RATIO_LOW, _GOAL_RATIO_HIGH, _GOAL_RATIO_MODE = 0.90, 1.02, 0.97


# ---------------------------------------------------------------------------
# Preference generator
# ---------------------------------------------------------------------------

def _generate_preferences(
    index:            int,
    gender:           str,
    experience_level: str,
    rng:              random.Random,
    riegel_marathon:  float,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> RunnerPreferences:
    """
    Generate a RunnerPreferences object for a given runner.

    Preferences are systematically varied by profile type, with controlled
    randomization to ensure population-level diversity within each type.

    Args:
        profile_type:     PA | UW | OW | HS | SD
        gender:           F | M
        experience_level: novice | intermediate | advanced
        rng:              Seeded random generator
        number:           Runner number within the cell (1–4)
        riegel_marathon:  Runner's Riegel marathon estimate from the 5K race
                          anchor (minutes)

    Returns:
        RunnerPreferences object.
    """

    # Rest day preferences
    _obs = latent_population.draw(index, seed=GENERATION_SEED).observables
    _stored = stored_intake(_obs, non_vo2_sd)
    # Hoisted: `flexible_rest` below is conditioned on it.
    avail_days = _stored["available_days_per_week"]
    rest_days = _stored["preferred_rest_days_per_week"]
    rest_slots_pool = [1, 3, 5, 7]
    rest_slots = sorted(
        rng.sample(rest_slots_pool, min(rest_days, len(rest_slots_pool)))
    )
    if not rest_slots:
        rest_slots = [7]
    # Flexible rest days: a runner who trains more days a week has less
    # slack and more reason to move a rest day around. Conditioned on the
    # observable, not on the profile type.
    flexible_rest = rng.random() < 0.3 + 0.1 * max(0, avail_days - 4)

    # Activity exclusions, and the need to avoid high-impact work.
    #
    # Mechanism: per-stride joint loading rises with body mass, and tolerance
    # for it falls with reduced joint mobility. Both are observables, so the
    # exclusion does not depend on the profile type.
    #
    # The thresholds are authored, like the loadings, and are declared as
    # such rather than presented as measured.
    bmi_obs = _obs["bmi"]
    mobility = _obs["joint_mobility_1to5"]
    low_impact_pressure = (
        0.08
        + 0.030 * max(0.0, bmi_obs - 25.0)
        + 0.110 * max(0.0, 3.5 - mobility)
    )
    low_impact = rng.random() < min(low_impact_pressure, 0.85)

    excluded: List[str] = []
    if low_impact:
        excluded = sorted(HIGH_IMPACT_ACTIVITIES)
        excluded_reason = "injury_history" if low_impact_pressure > 0.35 else "preference"
    else:
        excluded_reason = "preference"

    # Intensity preferences
    # Integer.
    max_rpe = _stored["preferred_max_rpe"]

    # Long run day: unconditional. Weekend days stay likelier, which needs
    # no label.
    long_run_day = rng.choice([5, 6, 6, 7, 7])

    # Workout time: unconditional, with a morning-heavy marginal.
    workout_time = rng.choice(
        ["morning", "morning", "morning", "midday", "midday", "evening"]
    )

    # Target finish time: the runner's Riegel marathon estimate times the
    # improvement they target, as for the goal marathon time
    target_time = round(
        riegel_marathon * rng.triangular(_GOAL_RATIO_LOW, _GOAL_RATIO_HIGH, _GOAL_RATIO_MODE), 1
    )

    return RunnerPreferences(
        preferred_rest_days_per_week=rest_days,
        preferred_rest_day_slots=rest_slots,
        flexible_rest_days=flexible_rest,
        excluded_activity_types=sorted(excluded),
        excluded_reason=excluded_reason,
        preferred_max_rpe=max_rpe,
        prefers_low_impact=low_impact,
        available_days_per_week=avail_days,
        preferred_long_run_day=long_run_day,
        preferred_workout_time=workout_time,
        goal_race_distance="marathon",
        target_finish_time=target_time,
        experience_level=experience_level,
    )


# ---------------------------------------------------------------------------
# Profile generator
# ---------------------------------------------------------------------------

def _generate_profile(
    index: int,
    age_division: str,
    gender:       str,
    rng:          random.Random,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> RunnerProfile:
    """
    Generate a single RunnerProfile using systematic parameterization
    with controlled randomization.

    Args:
        profile_type: PA | UW | OW | HS | SD
        age_division: 20-29 | 30-39 | 40-49 | 50-59 | 60-69
        gender:       F | M
        number:       Runner number within the cell (1–4)
        rng:          Seeded random generator for reproducibility

    Returns:
        Validated RunnerProfile object.
    """

    # The fourteen numeric observables come from the continuous latent
    # population, not from per-type intervals. `experience_level` and
    # `excluded_reason` are handled below and are not numeric.
    #
    # Age adjustments and gender offsets are deliberately NOT applied
    # on top. The gates certified `latent_population.draw` output directly,
    # so adding authored offsets here would give the experimental cohort
    # different statistics from the certified one and the certification
    # would describe a population that is never simulated.
    #
    # The consequence is declared rather than hidden: age and gender no
    # longer influence any observable, so they carry no information about
    # injury. That is a realism defect -- Wright 2015 pools female sex at
    # OR 2.31 for lower-extremity stress fracture -- and its direction is
    # toward this study's null, since it removes two real sources of
    # static-trait readability.
    # The filed confirmatory range is drawn under the filed seed only, and that seed draws nothing
    # else (check_cohort_draw). Every stream below reads GENERATION_SEED, so this one check covers them all.
    check_cohort_draw(index, GENERATION_SEED, "profile")
    lat = latent_population.draw(index, seed=GENERATION_SEED)
    stored = stored_intake(lat.observables, non_vo2_sd)

    # Derived read-out, by a rule fixed before any cohort was drawn. Never
    # upstream of generation, validation, ids, volume caps or any model
    # feature -- it exists so results can be reported by archetype.
    profile_type = latent_population.derived_profile_type(lat)

    # Age and sex come from the latent draw, not from a stratum or a local
    # draw, because they shift the latents. Taking them
    # from anywhere else would decouple a runner's demographics from the
    # observables those demographics are supposed to have influenced.
    age = lat.age_years
    gender = "F" if lat.is_female else "M"
    age_division = _age_to_division_local(age)
    # The profile type is deliberately NOT in the runner id: anything that saw
    # a runner id could then read the hidden label without inferring anything.
    # The id is a global index.
    # `index` is supplied by the caller and is the runner's position in the
    # cohort, which is also the key `latent_population.draw` uses.
    runner_id = f"r{index:05d}"

    # Race performance not explained by VO2max (running economy, lactate
    # threshold, fatigue resistance). One multiplicative factor per runner,
    # drawn from its own stream so the main stream below is untouched; it
    # scales every race time and, through the Riegel marathon estimate, the
    # goal marathon time and the preferred target finish time (see
    # _non_vo2_performance_factor).
    non_vo2_factor = _non_vo2_performance_factor(runner_id, non_vo2_sd)

    # BMI and anthropometrics
    bmi = stored["bmi"]
    height_in  = rng.randint(62, 66) if gender == "F" else rng.randint(66, 72)
    height_m   = height_in * 0.0254
    weight_kg  = bmi * (height_m ** 2)
    weight_lbs = round(weight_kg * 2.20462, 1)

    # Resting HR
    resting_hr = stored["resting_hr_bpm"]

    # VO2 proxy, drawn no lower than the marathon capability floor for the
    # runner's training age (_vo2_floor). Training age is drawn next, so the
    # uniform draw is taken here and mapped onto the range once the floor is
    # known; every draw from rng keeps its place in the stream.
    training_age = stored["training_age_years"]
    vo2 = stored["vo2_proxy"]

    # Weekly and long run mileage
    weekly_mi   = stored["weekly_mileage_baseline_mi"]
    long_run_mi = round(weekly_mi * rng.uniform(0.22, 0.30), 1)

    # Experience level derived from training age and VO2
    if training_age >= 5.0 and vo2 >= 50.0:
        experience = "advanced"
    elif training_age >= 2.0 and vo2 >= 38.0:
        experience = "intermediate"
    else:
        experience = "novice"
    # `experience` is derived from training_age and vo2 above, both
    # observables, so it is not capped by label.

    # Goal marathon time — the runner's Riegel marathon estimate (below)
    # times the improvement they target. The ratio is drawn here to keep its
    # place in the stream.
    goal_ratio = rng.triangular(_GOAL_RATIO_LOW, _GOAL_RATIO_HIGH, _GOAL_RATIO_MODE)

    # ---------------------------------------------------------------------------
    # Race history — nullable prior times with population probabilities
    #
    # Each distance is conditional on the shorter distance being present.
    # Times are anchored to a 5K proxy and propagated via Riegel. The anchor
    # is the VO2-predicted 5K scaled by the non-VO2 performance factor, so all
    # four distances move together. The 10K, half and marathon are the exact
    # Riegel times from the anchor. The noise once added to them could carry
    # a time past the VDOT consistency limit (_vdot_limit) and added little:
    # the four times correlated at 0.995-0.999 with it in place. Its draws are
    # still taken and discarded, so every later draw from rng is unchanged.
    # ---------------------------------------------------------------------------
    # Race history, conditioned on training age rather than on the label.
    #
    # Mechanism: the chance of having raced a distance rises with years of
    # running, and falls with distance. The slopes and intercepts give a
    # 12-year runner 0.95 / 0.90 / 0.80 / 0.60 and a beginner
    # 0.55 / 0.40 / 0.20 / 0.10.
    def _race_prob(floor: float, slope: float, ceiling: float) -> float:
        return min(max(floor + slope * training_age, floor), ceiling)

    probs = {
        "5k":   _race_prob(0.50, 0.040, 0.95),
        "10k":  _race_prob(0.38, 0.045, 0.90),
        "half": _race_prob(0.17, 0.055, 0.80),
        "full": _race_prob(0.08, 0.045, 0.60),
    }

    # VO2-predicted 5K: the time a runner whose VDOT equals their effective
    # VDOT (vo2_proxy times the calibration coefficient for their training
    # status) is predicted to run (Daniels inverse). The race anchor is that
    # time scaled by the non-VO2 performance factor (used even if
    # prior_5k_time_min ends up null, to propagate consistent Riegel estimates
    # for longer distances). The draw that jittered the former linear 5K
    # formula is still taken and discarded, so every later draw from rng is
    # unchanged.
    rng.uniform(-1.5, 1.5)
    _vo2_predicted_5k = daniels.predicted_race_time(5.0, vo2, experience, training_age)
    _base_5k          = round(_vo2_predicted_5k * non_vo2_factor, 1)

    riegel_marathon        = _riegel(_base_5k, 5.0, 42.2)
    goal_marathon_time_min = round(riegel_marathon * goal_ratio, 1)

    # Every runner's prior_5k_time_min is the anchor, so the predictor always
    # has a race time to extrapolate from. The raced-5K draw is still taken,
    # and gates the 10K, half and marathon. The field does not record whether
    # the runner has raced a 5K, and no field does.
    raced_5k = rng.random() < probs["5k"]
    prior_5k_time_min: Optional[float] = _base_5k
    prior_10k_time_min: Optional[float] = None
    if raced_5k and rng.random() < probs["10k"]:
        rng.uniform(-1.0, 1.0)
        prior_10k_time_min = _riegel(_base_5k, 5.0, 10.0)
    prior_half_marathon_time_min: Optional[float] = None
    if prior_10k_time_min is not None and rng.random() < probs["half"]:
        rng.uniform(-3.0, 3.0)
        prior_half_marathon_time_min = _riegel(_base_5k, 5.0, 21.1)
    prior_marathon_time_min: Optional[float] = None
    if prior_half_marathon_time_min is not None and rng.random() < probs["full"]:
        rng.uniform(-5.0, 5.0)
        prior_marathon_time_min = riegel_marathon

    # Lifestyle
    sleep_hours   = stored["sleep_hours_avg"]
    sleep_quality = stored["sleep_quality_1to5"]
    stress        = stored["stress_level_1to5"]
    hydration     = rng.randint(60, 100)

    # Macro ratio: unconditional. Macronutrient preference is not a
    # consequence of any latent this generator models.
    carb  = rng.choice([50, 50, 55, 58, 60])
    prot  = rng.choice([20, 22, 23, 25, 25])
    macro = MacroRatio(carb, prot, 100 - carb - prot)

    # Biomechanical
    bio_str = stored["biomech_strength_1to5"]
    flex    = stored["flexibility_1to5"]
    mob     = stored["joint_mobility_1to5"]

    # Contextual
    # Terrain, device and wearable. There is no physiology by which an
    # archetype prefers trails or owns a particular watch, so each is drawn
    # unconditionally from the union of what the per-type tables offer.
    terrain         = rng.choice(_TERRAIN_ALL)
    device          = rng.choice(_DEVICE_ALL)
    wearable_source = rng.choice(_WEARABLE_ALL)
    # Prior injury: drawn from the tolerance latent, not from a per-type
    # template, and before the hazard exists so it is independent of the
    # susceptibility noise term and of capacity.
    prior_injury    = latent_population.prior_injury(
        lat, index, seed=GENERATION_SEED)

    prefs     = _generate_preferences(index, gender, experience, rng, riegel_marathon,
                                      non_vo2_sd)

    profile = RunnerProfile(
        runner_id=runner_id,
        age=age,
        gender=gender,
        profile_type=profile_type,
        height_in=height_in,
        weight_lbs=weight_lbs,
        bmi=bmi,
        resting_hr_bpm=resting_hr,
        vo2_proxy=vo2,
        training_age_years=training_age,
        weekly_mileage_baseline_mi=weekly_mi,
        long_run_baseline_mi=long_run_mi,
        prior_5k_time_min=prior_5k_time_min,
        prior_10k_time_min=prior_10k_time_min,
        prior_half_marathon_time_min=prior_half_marathon_time_min,
        prior_marathon_time_min=prior_marathon_time_min,
        goal_marathon_time_min=goal_marathon_time_min,
        sleep_hours_avg=sleep_hours,
        sleep_quality_1to5=sleep_quality,
        stress_level_1to5=stress,
        hydration_oz_per_day=hydration,
        macro_ratio=macro,
        biomech_strength_1to5=bio_str,
        flexibility_1to5=flex,
        joint_mobility_1to5=mob,
        terrain_preference=terrain,
        device_use=device,
        wearable_source=wearable_source,
        prior_injury_12mo=prior_injury,
        preferences=prefs,
    )
    _check_vdot_consistency(profile, non_vo2_sd)
    return profile


# ---------------------------------------------------------------------------
# Build all 240 profiles
# ---------------------------------------------------------------------------

PROFILE_TYPES    = ["PA", "UW", "OW", "HS", "SD", "NM"]
AGE_DIVISIONS    = ["20-29", "30-39", "40-49", "50-59", "60-69"]
GENDERS          = ["F", "M"]
# The experimental cohort size: at the 7.2% absorbing incidence target 240
# runners give ~17 events, and a 14-covariate model wants ~1,570 for 10
# events per covariate. 3,000 gives ~216 events and matches the cohort the
# gates are certified at.
COHORT_SIZE = 3000

RUNNERS_PER_CELL = 4   # retained for the archived 240-runner cohort only
# Key templates of the generator's own two streams. Each is hashed with
# SHA-256 into the seed of a random.Random. Recorded verbatim in the
# provenance file; the latent population's streams are keyed in
# latent_population and recorded from there.
RUNNER_STREAM_KEY  = "{seed}|runner|{index}"
NON_VO2_STREAM_KEY = "{seed}|non_vo2_performance|{runner_id}"
GENERATION_SEED  = 20261027   # cohort B; cohort A, the development cohort, is 42

# ---------------------------------------------------------------------------
# The confirmatory cohort
#
# Indices 2,000,000 to 2,002,999 (n = 3,000); one root seed, shared by the six members. The root replaces every
# cohort-level stream seed the generation reads: GENERATION_SEED here (the main, non_vo2_performance, latent,
# demographic, measurement and prior_injury streams), and runner_physiology's PHYSIOLOGY_SEED and PACE_SEED
# (runner_physiology.cohort_streams). The seed pairs keep setting adherence, wearable and week context
# (seeding.replicate_seed). Nothing is drawn at import; the range
# is generated by generate_confirmatory_member only, under the filed seed only.
# ---------------------------------------------------------------------------
CONFIRMATORY_SEED: int = 5987885685824728703
CONFIRMATORY_FIRST_INDEX: int = 2_000_000
CONFIRMATORY_SIZE: int = 3_000
CONFIRMATORY_MEMBERS: Tuple[str, ...] = (
    "C300-turnover", "C300-monotone", "C350-turnover", "C350-monotone", "C400-turnover", "C400-monotone")


class _TestOnlyOverride:
    """The one object that lets generate_confirmatory_member build a stand-in range under a stand-in seed."""

    def __repr__(self) -> str:
        return "TEST_ONLY_OVERRIDE"


TEST_ONLY_OVERRIDE = _TestOnlyOverride()
_GENERATED_RUNNER_ID = re.compile(r"r(\d{5,})")


def in_confirmatory_range(index: int) -> bool:
    """Whether a cohort index is one of the confirmatory cohort's filed indices."""
    return CONFIRMATORY_FIRST_INDEX <= index < CONFIRMATORY_FIRST_INDEX + CONFIRMATORY_SIZE


def runner_index(runner_id: str) -> Optional[int]:
    """The cohort index in a generated runner_id (r{index:05d}), or None for any other id."""
    m = _GENERATED_RUNNER_ID.fullmatch(runner_id)
    return int(m.group(1)) if m else None


def check_cohort_draw(index: Optional[int], seed: int, stream: str) -> None:
    """
    Refuse a draw that mixes the confirmatory cohort's filed range or its seed with anything else: an index in
    the filed range is drawn under the filed seed, and the filed seed draws nothing else (the use restriction).
    Every such stream passes through here before it draws.
    `index` is None for a runner whose id is not a generated one.
    """
    inside = index is not None and in_confirmatory_range(index)
    if inside != (seed == CONFIRMATORY_SEED):
        raise ValueError(
            f"refused: the {stream} stream would draw index {index} under seed {seed}; the confirmatory range "
            f"{CONFIRMATORY_FIRST_INDEX}-{CONFIRMATORY_FIRST_INDEX + CONFIRMATORY_SIZE - 1} is drawn under the "
            f"confirmatory seed only, and that seed draws nothing else")


@contextmanager
def generation_seed(seed: int) -> Iterator[None]:
    """GENERATION_SEED is `seed` inside the block and is restored on exit, as seeding.replicate_seed restores its
    own."""
    global GENERATION_SEED
    saved = GENERATION_SEED
    GENERATION_SEED = seed
    try:
        yield
    finally:
        GENERATION_SEED = saved


def _non_vo2_performance_factor(
    runner_id: str,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> float:
    """
    Return the runner's race-performance factor not explained by VO2max.

    The factor stands for running economy, lactate threshold and fatigue
    resistance: a runner with factor 1.10 races 10% slower than their VO2
    predicts, 0.90 races 10% faster. It is lognormal with median 1 and
    log-scale SD NON_VO2_PERFORMANCE_SD, truncated at
    +/-NON_VO2_PERFORMANCE_TRUNCATION_SD log-SDs: a draw outside the bound is
    rejected and redrawn from the same stream, so within the bound the
    distribution stays lognormal.

    It is drawn from its own stream, seeded from GENERATION_SEED and the
    runner_id with SHA-256, so it consumes nothing from the runner's main
    stream (_runner_rng) and leaves every other attribute unchanged.

    The standard normal draws do not depend on `non_vo2_sd`, so across a
    sweep of the magnitude each runner keeps the same z and only the scale
    changes.
    """
    key  = NON_VO2_STREAM_KEY.format(seed=GENERATION_SEED, runner_id=runner_id)
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")
    rng  = random.Random(seed)
    while True:
        z = rng.normalvariate(0.0, 1.0)
        if abs(z) <= NON_VO2_PERFORMANCE_TRUNCATION_SD:
            return math.exp(non_vo2_sd * z)


def _age_to_division_local(age: int) -> str:
    """The reporting age band for a drawn age."""
    for div in AGE_DIVISIONS:
        lo, hi = map(int, div.split("-"))
        if lo <= age <= hi:
            return div
    return AGE_DIVISIONS[-1]


def _runner_rng(
    index: int,
) -> random.Random:
    """
    Return an independent random stream for one runner.

    Keyed on the runner's cohort index alone, so no draw is conditioned on
    the hidden label.

    SHA-256 so the stream is stable across processes, unlike the salted
    built-in hash().
    """
    check_cohort_draw(index, GENERATION_SEED, "main")
    key  = RUNNER_STREAM_KEY.format(seed=GENERATION_SEED, index=index)
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")
    return random.Random(seed)


def build_profiles(
    size: int = COHORT_SIZE,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
) -> List[RunnerProfile]:
    """
    Generate `size` RunnerProfile objects.

    Each runner draws from its own index-keyed stream, so the cohort is
    reproducible and truncating or extending it leaves every other runner
    unchanged -- `build_profiles(100)` is the first 100 of
    `build_profiles(3000)`.

    Age and gender are drawn per runner rather than being strata. They
    influence no observable, which is a declared realism defect with its
    direction toward this study's null.

    `non_vo2_sd` is the race anchor's noise magnitude. The default is the
    status quo, not an operating point (see NON_VO2_PERFORMANCE_SD).
    """
    if not non_vo2_sd >= 0.0:
        raise ValueError(f"non_vo2_sd must be non-negative, got {non_vo2_sd}")
    profiles: List[RunnerProfile] = []
    for index in range(size):
        # Age and sex are taken from the latent draw inside
        # _generate_profile; the values passed here are placeholders that it
        # overwrites, kept only so the signature stays stable for callers.
        profiles.append(_generate_profile(
            index=index,
            age_division=AGE_DIVISIONS[0],
            gender=GENDERS[0],
            rng=_runner_rng(index),
            non_vo2_sd=non_vo2_sd,
        ))

    assert len(profiles) == size, f"Expected {size} profiles, got {len(profiles)}"
    return profiles


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT_DIR = os.path.join("data", "profiles")
DEFAULT_JSON_PATH  = os.path.join(DEFAULT_OUTPUT_DIR, "profiles.json")
DEFAULT_CSV_PATH   = os.path.join(DEFAULT_OUTPUT_DIR, "profiles.csv")


def save_profiles(
    profiles:  List[RunnerProfile],
    json_path: str = DEFAULT_JSON_PATH,
    csv_path:  str = DEFAULT_CSV_PATH,
) -> None:
    """
    Save profiles to JSON and CSV.

    Both are written with LF line endings whatever the platform, so the
    bytes, and therefore the SHA-256 recorded in the provenance file, are the
    same wherever the generator runs. `.gitattributes` marks both files
    `-text` so a checkout does not rewrite them either.
    """
    import csv

    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)

    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump([p.to_dict() for p in profiles], f, indent=2)
    print(f"[OK] Profiles JSON saved -> {json_path} ({len(profiles)} profiles)")

    if profiles:
        flat_rows = []
        for p in profiles:
            d     = p.to_dict()
            prefs = d.pop("preferences")
            macro = d.pop("macro_ratio")
            row   = {
                **d,
                **{f"macro_{k}": v for k, v in macro.items()},
                **{f"pref_{k}":  v for k, v in prefs.items()},
            }
            for key in list(row.keys()):
                if isinstance(row[key], list):
                    row[key] = "|".join(str(x) for x in row[key])
            flat_rows.append(row)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=flat_rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(flat_rows)
        print(f"[OK] Profiles CSV saved  -> {csv_path}")


# ---------------------------------------------------------------------------
# Provenance, written at generation time
#
# The record sits beside the two profile files it describes. It carries the
# seed, the cohort size, the anchor noise magnitude, the stream keys and the
# runner order, the hash of every source file the draw depends on, the
# interpreter version, and the SHA-256 of both output files. The order of
# draws within a runner's stream is fixed by the hashed source and is not
# transcribed: a hand-kept list would be a second copy free to drift from
# the code. No timestamp, so generating twice yields the same record.
# ---------------------------------------------------------------------------

PROVENANCE_FILENAME = "provenance.json"

# Every source file the generated cohort depends on, relative to the
# repository root. `_check_generation_sources` fails generation if one of
# these modules imports a src module that is not listed.
GENERATION_SOURCES: Tuple[str, ...] = (
    "src/data_gen/profile_generator.py",
    "src/data_gen/latent_population.py",
    "src/data_gen/daniels.py",
)

_SEEDED_RANDOM = "random.Random(int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest(), 'big'))"
_HASHED_UNIFORMS = ("uniforms from hashlib.sha256(f'{key}|{block}'), each 8-byte big-endian "
                    "word v giving (v + 0.5) / 2**64; key as built in latent_population")


def _repo_root() -> str:
    """The repository root: two levels above this package."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _file_sha256(path: str) -> str:
    """SHA-256 of a file's bytes."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _source_sha256(path: str) -> str:
    """
    SHA-256 of a source file with CRLF normalized to LF, so a Windows and a
    Unix checkout of the same commit hash the same.
    """
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def _check_generation_sources() -> None:
    """Raise if a generator module reads a src module GENERATION_SOURCES omits."""
    listed = {path[:-3].replace("/", ".") for path in GENERATION_SOURCES}
    for name in sorted(listed):
        module = sys.modules[__name__] if name == "src.data_gen.profile_generator" else sys.modules.get(name)
        if module is None:
            continue
        for value in vars(module).values():
            dep = value.__name__ if isinstance(value, types.ModuleType) else getattr(value, "__module__", None)
            if isinstance(dep, str) and dep.startswith("src.") and dep not in listed:
                raise RuntimeError(f"{name} reads {dep}, which GENERATION_SOURCES does not list")


def provenance_record(
    size: int,
    non_vo2_sd: float,
    outputs_sha256: Dict[str, str],
) -> Dict[str, object]:
    """The provenance record for a cohort of `size` built at `non_vo2_sd`."""
    root = _repo_root()
    return {
        "written_by": "src.data_gen.profile_generator.generate_cohort, at generation time",
        "generation_seed": GENERATION_SEED,
        "cohort_size": size,
        "non_vo2_performance_sd": non_vo2_sd,
        "non_vo2_performance_sd_status": "status quo, not an operating point",
        "non_vo2_performance_truncation_sd": NON_VO2_PERFORMANCE_TRUNCATION_SD,
        "draw_order": {
            "runners": "index 0 to cohort_size - 1 ascending; runner_id is r{index:05d}",
            "independence": "every stream is keyed on the seed and one runner's index or id, and "
                            "none is shared between runners, so build_profiles(n) is the first n "
                            "runners of build_profiles(N)",
            "within_a_stream": "fixed by the source files hashed under source_sha256",
            "streams": {
                "main": {"key": RUNNER_STREAM_KEY, "rng": _SEEDED_RANDOM},
                "non_vo2_performance": {
                    "key": NON_VO2_STREAM_KEY, "rng": _SEEDED_RANDOM,
                    "draw": "normalvariate(0, 1), redrawn while |z| exceeds the truncation; "
                            "factor exp(non_vo2_performance_sd * z)"},
                "latent": {"name": latent_population.STREAM_NAME, "rng": _HASHED_UNIFORMS},
                "demographic": {"name": latent_population.DEMOGRAPHIC_STREAM, "rng": _HASHED_UNIFORMS},
                "measurement": {"name": latent_population.MEASUREMENT_STREAM, "rng": _HASHED_UNIFORMS},
                "prior_injury": {"name": latent_population.PRIOR_INJURY_STREAM, "rng": _HASHED_UNIFORMS},
            },
        },
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "source_sha256": {path: _source_sha256(os.path.join(root, *path.split("/")))
                          for path in GENERATION_SOURCES},
        "source_sha256_method": "file text with CRLF normalised to LF",
        "outputs_sha256": dict(sorted(outputs_sha256.items())),
        "outputs_method": "file bytes as written, LF line endings",
    }


def generate_cohort(
    output_dir: str = DEFAULT_OUTPUT_DIR,
    size: int = COHORT_SIZE,
    non_vo2_sd: float = NON_VO2_PERFORMANCE_SD,
    overwrite: bool = False,
) -> Dict[str, object]:
    """
    Build the cohort, write profiles.json and profiles.csv into output_dir,
    hash them, and write the provenance record beside them.

    Refuses to replace existing profile files unless `overwrite` is set, so
    a store cannot be lost to an unintended regeneration.

    Returns the provenance record.
    """
    json_path = os.path.join(output_dir, "profiles.json")
    csv_path  = os.path.join(output_dir, "profiles.csv")
    prov_path = os.path.join(output_dir, PROVENANCE_FILENAME)
    existing = [path for path in (json_path, csv_path, prov_path) if os.path.exists(path)]
    if existing and not overwrite:
        raise FileExistsError(
            f"{', '.join(existing)} already exist. Move the store aside, or pass overwrite."
        )
    _check_generation_sources()
    save_profiles(build_profiles(size, non_vo2_sd), json_path, csv_path)
    record = provenance_record(
        size, non_vo2_sd,
        {"profiles.json": _file_sha256(json_path), "profiles.csv": _file_sha256(csv_path)},
    )
    with open(prov_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"[OK] Provenance saved    -> {prov_path}")
    return record


def _commit_sha() -> str:
    """The commit the generator is checked out at (recorded at generation). Raises if unread."""
    try:
        done = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=_repo_root(),
                              capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"the commit could not be read ({exc}); nothing is generated without it") from exc
    sha = (done.stdout or "").strip()
    if done.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"the commit could not be read (git exit {done.returncode}: "
                           f"{(done.stderr or '').strip()}); nothing is generated without it")
    return sha


def _tracked_changes(root: Optional[str] = None) -> List[str]:
    """
    The tracked files that differ from the commit checked out at `root` (default: this repository), staged or
    not, as `git status` lists them. Raises if the status cannot be read.

    Untracked files are not listed (`--untracked-files=no`). `git status` calls a file tracked when it is in the
    index, which at a clean checkout holds the commit's tree. The generator's own outputs (the profile store, the
    job folders) are untracked, and would otherwise refuse every run. `_untracked_code` lists the untracked or
    ignored files that could be imported, and `check_code_is_commit` refuses on either.
    """
    root = _repo_root() if root is None else root
    try:
        done = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain=v1", "-z",
                               "--untracked-files=no"],
                              cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              check=False)
    except OSError as exc:
        raise RuntimeError(f"the tree's status could not be read ({exc}); nothing is generated without it") from exc
    if done.returncode != 0:
        raise RuntimeError(f"the tree's status could not be read (git exit {done.returncode}: "
                           f"{(done.stderr or '').strip()}); nothing is generated without it")
    changed: List[str] = []
    entries = iter(e for e in (done.stdout or "").split("\0") if e)
    for entry in entries:                  # "XY path"; a rename or copy is followed by its source path
        changed.append(entry[3:])
        if "R" in entry[:2] or "C" in entry[:2]:
            next(entries, None)
    return changed


def _untracked_code(root: Optional[str] = None) -> List[str]:
    """
    The untracked or ignored paths under src/ at `root` (default: this repository), other than `__pycache__/`
    bytecode. Python could import any of them in place of the commit's code: an untracked
    package beside a tracked module of the same name, or an ignored compiled extension (.pyd) beside a .py.
    Raises if the status cannot be read. Untracked files outside src/ (the generator's outputs, the job folders)
    are not listed.
    """
    root = _repo_root() if root is None else root
    try:
        done = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain=v1", "-z",
                               "--untracked-files=all", "--ignored=matching", "--", "src"],
                              cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              check=False)
    except OSError as exc:
        raise RuntimeError(f"the tree's status could not be read ({exc}); nothing is generated without it") from exc
    if done.returncode != 0:
        raise RuntimeError(f"the tree's status could not be read (git exit {done.returncode}: "
                           f"{(done.stderr or '').strip()}); nothing is generated without it")
    loose: List[str] = []
    entries = iter(e for e in (done.stdout or "").split("\0") if e)
    for entry in entries:                  # "XY path"; a rename or copy is followed by its source path
        if entry[:2] in ("??", "!!") and "__pycache__" not in entry[3:].rstrip("/").split("/"):
            loose.append(entry[3:])
        elif "R" in entry[:2] or "C" in entry[:2]:
            next(entries, None)
    return loose


def check_code_is_commit(commit: str, root: Optional[str] = None) -> None:
    """
    Refuse unless the code at `root` (default: this repository) is the commit `commit`:
    no tracked file differs from it (`_tracked_changes`), and no untracked or ignored file under src/
    but `__pycache__/` bytecode could be imported in its place (`_untracked_code`). Raises RuntimeError with the
    paths; returns None when the code is the commit. The one check: confirmatory generation calls it, and a
    member run's code check can call it.
    """
    changed = _tracked_changes(root)
    if changed:
        shown = ", ".join(changed[:10]) + (f", and {len(changed) - 10} more" if len(changed) > 10 else "")
        raise RuntimeError(f"refused: {len(changed)} tracked file(s) differ from the commit {commit}, so the code "
                           f"is not the recorded commit; commit or restore them first: {shown}")
    loose = _untracked_code(root)
    if loose:
        shown = ", ".join(loose[:10]) + (f", and {len(loose) - 10} more" if len(loose) > 10 else "")
        raise RuntimeError(f"refused: {len(loose)} untracked or ignored file(s) under src/ could be imported in "
                           f"place of the commit {commit}'s code; remove them first: {shown}")


def generate_confirmatory_member(
    output_dir: str,
    member: str,
    first_index: int = CONFIRMATORY_FIRST_INDEX,
    size: int = CONFIRMATORY_SIZE,
    seed: int = CONFIRMATORY_SEED,
    overwrite: bool = False,
    test_only_override: Optional[object] = None,
) -> Dict[str, object]:
    """
    Generate one member of the generator family on the confirmatory cohort, write profiles.json, profiles.csv and the
    provenance record into output_dir, and return the record.

    In production use it takes the filed range, indices CONFIRMATORY_FIRST_INDEX to CONFIRMATORY_FIRST_INDEX +
    CONFIRMATORY_SIZE - 1, and the filed root, CONFIRMATORY_SEED, and refuses any other range or seed before
    anything is drawn. The six members share the one seed, so every member's profiles are the same
    runners; the member's name and number go into the record, and its C and world act when the arms run.

    The seed replaces GENERATION_SEED for the whole draw. The physiology and pace streams take it
    when the arms run, inside runner_physiology.cohort_streams(seed); a draw in the filed range under any other
    seed is refused (check_cohort_draw).

    The record carries the commit (`git rev-parse HEAD`) and n. Nothing is generated if the commit cannot
    be read. Existing profile files are not replaced unless `overwrite` is set.

    `test_only_override=TEST_ONLY_OVERRIDE` lets a test build a stand-in range under a stand-in seed. It refuses
    the filed seed and any range touching the filed one, so no test reaches the confirmatory cohort through it.

    Generation refuses, before anything is drawn or written, when any tracked file differs from
    the recorded commit (`_tracked_changes`): the code that runs is then not the commit the record names. The check
    applies with or without the test-only override.

    It also refuses on any untracked or ignored file under src/ but `__pycache__/` bytecode
    (`_untracked_code`), through `check_code_is_commit`. Untracked files outside src/ do not count.
    """
    if member not in CONFIRMATORY_MEMBERS:
        raise ValueError(f"refused: {member!r} is not a filed member; the members are {list(CONFIRMATORY_MEMBERS)}")
    filed = (first_index, size, seed) == (CONFIRMATORY_FIRST_INDEX, CONFIRMATORY_SIZE, CONFIRMATORY_SEED)
    if test_only_override is None:
        if not filed:
            raise ValueError(
                f"refused: the confirmatory cohort is indices {CONFIRMATORY_FIRST_INDEX} to "
                f"{CONFIRMATORY_FIRST_INDEX + CONFIRMATORY_SIZE - 1} under seed {CONFIRMATORY_SEED}, as filed; "
                f"got first_index {first_index}, size {size}, seed {seed}")
    elif test_only_override is not TEST_ONLY_OVERRIDE:
        raise TypeError("test_only_override takes TEST_ONLY_OVERRIDE only")
    else:
        touches = (first_index < CONFIRMATORY_FIRST_INDEX + CONFIRMATORY_SIZE
                   and CONFIRMATORY_FIRST_INDEX < first_index + size)
        if seed == CONFIRMATORY_SEED or touches:
            raise ValueError("refused: the test-only override is for a stand-in range under a stand-in seed; "
                             "it never reaches the confirmatory range or seed")
    if size < 1 or first_index < 0:
        raise ValueError(f"refused: first_index {first_index}, size {size}")
    commit = _commit_sha()
    check_code_is_commit(commit)
    json_path = os.path.join(output_dir, "profiles.json")
    csv_path  = os.path.join(output_dir, "profiles.csv")
    prov_path = os.path.join(output_dir, PROVENANCE_FILENAME)
    existing = [path for path in (json_path, csv_path, prov_path) if os.path.exists(path)]
    if existing and not overwrite:
        raise FileExistsError(
            f"{', '.join(existing)} already exist. Move the store aside, or pass overwrite."
        )
    _check_generation_sources()
    with generation_seed(seed):
        profiles = [_generate_profile(index=i, age_division=AGE_DIVISIONS[0], gender=GENDERS[0],
                                      rng=_runner_rng(i), non_vo2_sd=NON_VO2_PERFORMANCE_SD)
                    for i in range(first_index, first_index + size)]
        save_profiles(profiles, json_path, csv_path)
        record = provenance_record(
            size, NON_VO2_PERFORMANCE_SD,
            {"profiles.json": _file_sha256(json_path), "profiles.csv": _file_sha256(csv_path)},
        )
    record["written_by"] = ("src.data_gen.profile_generator.generate_confirmatory_member, at generation time")
    record["draw_order"]["runners"] = (f"index {first_index} to {first_index + size - 1} ascending; "
                                       "runner_id is r{index:05d}")
    record["commit"] = commit
    record["confirmatory"] = {
        "member": member,
        "member_number": CONFIRMATORY_MEMBERS.index(member),
        "members_filed": list(CONFIRMATORY_MEMBERS),
        "seed": seed,
        "first_index": first_index,
        "n": size,
        "study_cohort_n": COHORT_SIZE,
        "stream_seeds": {stream: seed for stream in (
            "main", "non_vo2_performance", "latent", "demographic", "measurement", "prior_injury",
            "physiology", "pace")},
        "stream_seeds_applied": "the first six here, at generation; physiology and pace when the arms run, inside "
                                "runner_physiology.cohort_streams(seed)",
        "not_replaced": "the seed pairs: adherence, wearable, week context and the global generators "
                        "(seeding.replicate_seed)",
        "test_only_override": test_only_override is not None,
    }
    with open(prov_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"[OK] Provenance saved    -> {prov_path}")
    return record


# ---------------------------------------------------------------------------
# The practice cohort (type_blind's tuning cohort)
#
# 300 runners at indices 3,000,000 to 3,000,299, a separate tuning cohort. Every
# cohort-level stream seed keeps its study-cohort value; the runners differ from the study runners by index alone. So
# each runner is built exactly as build_profiles builds one, at the module's GENERATION_SEED, which must be the study
# value; PHYSIOLOGY_SEED and PACE_SEED keep theirs when the search runs (src/simulation/type_blind_simulation.py).
# Nothing is drawn at import, and nothing here changes the study cohort's path.
# ---------------------------------------------------------------------------
PRACTICE_FIRST_INDEX: int = 3_000_000
PRACTICE_SIZE: int = 300
STUDY_GENERATION_SEED: int = 20261027   # GENERATION_SEED's value above; the practice cohort keeps it


def in_practice_range(index: Optional[int]) -> bool:
    """Whether a cohort index is one of the practice cohort's filed indices."""
    return index is not None and PRACTICE_FIRST_INDEX <= index < PRACTICE_FIRST_INDEX + PRACTICE_SIZE


def build_practice_profiles(
    first_index: int = PRACTICE_FIRST_INDEX,
    size: int = PRACTICE_SIZE,
) -> List[RunnerProfile]:
    """
    The practice cohort, indices PRACTICE_FIRST_INDEX to PRACTICE_FIRST_INDEX + PRACTICE_SIZE - 1, in index order,
    each runner built as build_profiles builds one (its index's own stream, the default non-VO2 noise), under the
    study cohort's seeds. Refuses any other range, and any GENERATION_SEED but the study cohort's, before
    anything is drawn.
    """
    if (first_index, size) != (PRACTICE_FIRST_INDEX, PRACTICE_SIZE):
        raise ValueError(
            f"refused: the practice cohort is indices {PRACTICE_FIRST_INDEX} to "
            f"{PRACTICE_FIRST_INDEX + PRACTICE_SIZE - 1}, as filed; got first_index {first_index}, "
            f"size {size}")
    if GENERATION_SEED != STUDY_GENERATION_SEED:
        raise ValueError(
            f"refused: the practice cohort is drawn at the study cohort's seeds; GENERATION_SEED is "
            f"{GENERATION_SEED}, not {STUDY_GENERATION_SEED}")
    return [_generate_profile(index=i, age_division=AGE_DIVISIONS[0], gender=GENDERS[0],
                              rng=_runner_rng(i), non_vo2_sd=NON_VO2_PERFORMANCE_SD)
            for i in range(first_index, first_index + size)]


# ---------------------------------------------------------------------------
# Profile loader
# ---------------------------------------------------------------------------

def load_profiles(json_path: str = DEFAULT_JSON_PATH) -> List[RunnerProfile]:
    """
    Load profiles from JSON and reconstruct RunnerProfile objects.

    Includes migration for profiles saved under the pre-marathon field names:
        prior_half_marathon_time  → prior_half_marathon_time_min
        goal_marathon_time        → goal_marathon_time_min
    Missing nullable fields default to None.

    Args:
        json_path: Path to profiles.json

    Returns:
        List of validated RunnerProfile objects.
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"profiles.json not found at '{json_path}'. "
            "Run profile_generator.py first."
        )

    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    profiles = []
    for d in raw:
        prefs_d = d.pop("preferences")
        macro_d = d.pop("macro_ratio")

        # Migrate legacy field names from pre-marathon schema
        if "prior_half_marathon_time" in d:
            d["prior_half_marathon_time_min"] = d.pop("prior_half_marathon_time")
        if "goal_marathon_time" in d:
            d["goal_marathon_time_min"] = d.pop("goal_marathon_time")

        # Default nullable fields absent from older saved files
        d.setdefault("prior_10k_time_min",           None)
        d.setdefault("prior_marathon_time_min",       None)
        d.setdefault("prior_half_marathon_time_min",  None)

        # Remove derived fields — recomputed in __post_init__
        d.pop("est_hr_max_bpm",    None)
        d.pop("est_hr_max_method", None)
        d.pop("age_division",      None)

        prefs = RunnerPreferences(
            preferred_rest_days_per_week=prefs_d["preferred_rest_days_per_week"],
            preferred_rest_day_slots=    prefs_d["preferred_rest_day_slots"],
            flexible_rest_days=          prefs_d["flexible_rest_days"],
            excluded_activity_types=     prefs_d["excluded_activity_types"],
            excluded_reason=             prefs_d["excluded_reason"],
            preferred_max_rpe=           prefs_d["preferred_max_rpe"],
            prefers_low_impact=          prefs_d["prefers_low_impact"],
            available_days_per_week=     prefs_d["available_days_per_week"],
            preferred_long_run_day=      prefs_d["preferred_long_run_day"],
            preferred_workout_time=      prefs_d["preferred_workout_time"],
            goal_race_distance=          prefs_d["goal_race_distance"],
            target_finish_time=          prefs_d["target_finish_time"],
            experience_level=            prefs_d["experience_level"],
        )
        macro = MacroRatio(
            carb_pct=    macro_d["carb_pct"],
            protein_pct= macro_d["protein_pct"],
            fat_pct=     macro_d["fat_pct"],
        )

        profiles.append(RunnerProfile(**d, macro_ratio=macro, preferences=prefs))

    return profiles


def get_pilot_profiles(
    profiles: Optional[List[RunnerProfile]] = None,
) -> List[RunnerProfile]:
    """
    Return pilot profiles (is_pilot=True) from the loaded profile set.

    Args:
        profiles: Pre-loaded profiles. If None, loads from default path.

    Returns:
        List of pilot RunnerProfile objects.
    """
    if profiles is None:
        profiles = load_profiles()
    return [p for p in profiles if p.is_pilot]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    """Generate the cohort with provenance and print its coverage."""
    from collections import Counter

    parser = argparse.ArgumentParser(description="Generate the runner cohort with provenance.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--size", type=int, default=COHORT_SIZE)
    parser.add_argument("--non-vo2-sd", type=float, default=NON_VO2_PERFORMANCE_SD)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace profile files already in --output-dir")
    args = parser.parse_args(argv)

    print(f"Generating {args.size} runner profiles (marathon cohort)...")
    generate_cohort(args.output_dir, args.size, args.non_vo2_sd, args.overwrite)
    profiles = load_profiles(os.path.join(args.output_dir, "profiles.json"))

    n = len(profiles)
    print(f"\nTotal profiles      : {n}")
    print(f"By profile type     : {dict(sorted(Counter(p.profile_type for p in profiles).items()))}")
    print(f"By experience level : "
          f"{dict(sorted(Counter(p.preferences.experience_level for p in profiles).items()))}")
    print(f"\nNullable field coverage (None count / {n}):")
    for name in ("prior_5k_time_min", "prior_10k_time_min",
                 "prior_half_marathon_time_min", "prior_marathon_time_min"):
        nulls = sum(1 for p in profiles if getattr(p, name) is None)
        print(f"  {name:<29}: {nulls:4d} null  ({nulls / n:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
