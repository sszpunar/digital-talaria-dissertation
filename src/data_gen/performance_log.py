"""
performance_log.py
------------------
Digital Talaria – Performance Log Schema

Defines the PerformanceLog dataclass representing a single synthetic runner's
daily training entry across the 20-week marathon simulation. Each log entry
captures the artifact's recommendation, the runner's simulated adherence
response, and constraint compliance flags for evaluation against RQ1–RQ4.

Marathon phase schedule — 20 weeks (Base 6 / Build 6 / Peak 5 / Taper 3):
    Base  : Weeks  1–6   (aerobic foundation, easy volume accumulation)
    Build : Weeks  7–12  (tempo and progression work, volume increases)
    Peak  : Weeks 13–17  (race-specific long runs, highest volume)
    Taper : Weeks 18–20  (volume reduction, intensity preserved, race prep)

The taper is the final 3 weeks before the marathon, which Daniels (2022,
ch. 16) programs separately.

Named MARATHON_PHASE_SCHEDULE to distinguish from other goal-distance
phase schedules (5K, 10K, half marathon) that will be defined in PlanContext
as the commercial platform expands beyond the dissertation study window.

References:
    Daniels (2022)             — Daniels' Running Formula, 4th ed., ch. 16 (the final 3 weeks before a marathon)
    Esteve-Lanao et al. (2007) — training intensity distribution
    Noakes (2003)              — Lore of Running (marathon periodization)
    Banister et al. (1975)     — training load and phase structure
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional

from src.data_gen.training_load import NON_RUNNING_ACTIVITIES, ZONE_OF_ACTIVITY

# The running activities, as runner_physiology.RUN_ACTIVITIES
# declares them (every zoned type but the two non-running sessions).
_RUNNING = frozenset(set(ZONE_OF_ACTIVITY) - NON_RUNNING_ACTIVITIES)

# ---------------------------------------------------------------------------
# Marathon periodization phase schedule — 20 weeks
# Base 6 / Build 6 / Peak 5 / Taper 3
# ---------------------------------------------------------------------------

MARATHON_PHASE_SCHEDULE: dict[int, str] = {
    1:  "base",
    2:  "base",
    3:  "base",
    4:  "base",
    5:  "base",
    6:  "base",
    7:  "build",
    8:  "build",
    9:  "build",
    10: "build",
    11: "build",
    12: "build",
    13: "peak",
    14: "peak",
    15: "peak",
    16: "peak",
    17: "peak",
    18: "taper",
    19: "taper",
    20: "taper",
}

# Backward-compatible alias — existing code referencing PHASE_SCHEDULE
# will continue to work during the migration period
PHASE_SCHEDULE = MARATHON_PHASE_SCHEDULE

SIMULATION_WEEKS = 20   # Total weeks in the marathon training plan

# ---------------------------------------------------------------------------
# Deterministic log metadata
#
# The simulation has no calendar dates, only week_number and day_number, so
# created_at places each entry on a nominal training calendar: week 1 day 1 is
# SIMULATION_EPOCH, a Monday, so the weekday matches day_number (day 1 =
# Monday, plan_catalog). log_id is a name-based UUID (uuid5) of the entry's
# identity in the corpus, assigned by LogStore.append, which knows the store
# directory that separates models, configurations and training from
# evaluation logs. Neither depends on the wall clock or a random draw, so the
# raw logs are identical between runs.
# ---------------------------------------------------------------------------

SIMULATION_EPOCH = datetime(2000, 1, 3)
LOG_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "talaria:performance-log")


def simulated_timestamp(week_number: int, day_number: int) -> str:
    """ISO timestamp of a week and day on the nominal training calendar."""
    day = SIMULATION_EPOCH + timedelta(days=7 * (week_number - 1) + day_number - 1)
    return day.isoformat(timespec="microseconds")


def log_id_for(store: str, runner_id: str, week_number: int, day_number: int,
               occurrence: int) -> str:
    """
    log_id of an entry: uuid5 of its store directory, runner, week, day and
    occurrence, the number of entries for that day already in the runner's
    file (0 unless a run appends to logs it did not clear).
    """
    key = f"{store}|{runner_id}|{week_number}|{day_number}|{occurrence}"
    return str(uuid.uuid5(LOG_ID_NAMESPACE, key))

# ---------------------------------------------------------------------------
# Valid activity types
# ---------------------------------------------------------------------------

VALID_ACTIVITY_TYPES = {
    # -- Aerobic base --------------------------------------------------------
    "easy_run",           # Conversational pace, aerobic base building
    "recovery_run",       # Very easy effort post hard workout
    "long_run",           # Weekly peak distance effort

    # -- Intensity work ------------------------------------------------------
    "tempo_run",          # Sustained comfortably hard effort, lactate threshold
    "interval",           # Structured repetitions at high intensity with rest
    "fartlek",            # Unstructured speed play mixing efforts within a run
    "speed_workout",      # Short, fast repetitions targeting neuromuscular dev
    "progression_run",    # Run that gradually increases pace from easy to tempo

    # -- Strength and terrain ------------------------------------------------
    "incline_repeat",     # Treadmill incline intervals simulating hill repeats

    # -- Cross-modal and recovery --------------------------------------------
    "cross_train",        # Non-running aerobic activity (cycling, swimming)
    "strength_train",     # Resistance or functional strength session

    # -- Rest ----------------------------------------------------------------
    "rest",               # Full rest day, no activity
}

# "disrupted" is a week lost to exogenous circumstance (travel, illness,
# weather), distinct from "skipped", which is a behavioral response to
# the plan. Conflating them corrupts every adherence metric, because a
# disrupted day is not evidence about the plan.
VALID_ADHERENCE_STATUSES = {"full", "partial", "skipped", "injury",
                            "disrupted"}


# ---------------------------------------------------------------------------
# The proposal a log entry carries
# ---------------------------------------------------------------------------

# The five plan fields a ProposedPlan proposes, by their shared suffix: the
# log's proposed_<suffix> holds the proposal, its prescribed_<suffix> the
# corrected, executed plan.
PROPOSAL_SUFFIXES = ("activity_type", "distance_mi", "duration_min",
                     "rpe_target", "weekly_volume_mi")
PROPOSED_FIELDS = tuple(f"proposed_{s}" for s in PROPOSAL_SUFFIXES)


def proposal_fields(proposed) -> dict:
    """
    The proposed_* fields of a log entry, read from the ProposedPlan the
    logging site passed to the constraint layer.
    """
    return {name: getattr(proposed, name) for name in PROPOSED_FIELDS}


def proposed_plan(entry: "PerformanceLog") -> dict:
    """
    The plan proposed for this entry, under the prescribed_* keys the
    plan-feature functions read.

    Every training builder's candidate-side plan dict reads its plan fields
    from here, never from entry.prescribed_*, which hold the corrected plan
    the runner executed. History positions and the rest-row filter keep
    reading the executed fields.

    Raises:
        ValueError: if any proposed_* field is None: such a log cannot train an arm.
    """
    missing = [name for name in PROPOSED_FIELDS if getattr(entry, name) is None]
    if missing:
        raise ValueError(
            f"log entry {entry.runner_id} week {entry.week_number} day {entry.day_number} has no "
            f"{', '.join(missing)}: it was written without them, so it cannot train an arm. "
            "Regenerate the training logs."
        )
    return {f"prescribed_{s}": getattr(entry, f"proposed_{s}") for s in PROPOSAL_SUFFIXES}


# ---------------------------------------------------------------------------
# Performance log entry
# ---------------------------------------------------------------------------

@dataclass
class PerformanceLog:
    """
    A single daily training log entry for one synthetic runner.

    Recommendation fields capture what the artifact prescribed.
    Response fields capture the simulated runner's actual output.
    Compliance fields support RQ1–RQ4 evaluation.
    """

    # -- Metadata ------------------------------------------------------------
    runner_id:      str
    week_number:    int    # 1–20
    day_number:     int    # 1–7
    training_phase: str    # base | build | peak | taper
    log_id:         str    = ""   # assigned by LogStore.append (log_id_for)
    created_at:     str    = ""   # set from week and day (simulated_timestamp)

    # -- Recommendation fields (artifact output) -----------------------------
    prescribed_activity_type:    str   = "easy_run"
    prescribed_distance_mi:      float = 0.0
    prescribed_duration_min:     float = 0.0
    prescribed_rpe_target:       int   = 5
    prescribed_weekly_volume_mi: float = 0.0

    # -- Simulated runner response fields ------------------------------------
    actual_distance_mi:  float = 0.0
    actual_duration_min: float = 0.0
    actual_rpe_reported: int   = 5
    adherence_status:    str   = "full"
    adherence_score:     float = 1.0

    # -- Constraint compliance fields (RQ1–RQ4) ------------------------------
    progressive_overload_compliant: bool  = True
    periodization_compliant:        bool  = True
    ten_percent_rule_compliant:     bool  = True
    weekly_volume_at_entry_mi:      float = 0.0

    # -- Disruption tracking -------------------------------------------------
    disruption_injury:     bool = False
    disruption_abstention: bool = False
    disruption_partial:    bool = False

    # -- Preference compliance -----------------------------------------------
    preference_compliant:         bool  = True   # plan respects runner preferences
    preference_alignment_score:   float = 1.0    # 0.0–1.0

    # -- Optional notes ------------------------------------------------------
    adaptation_notes: Optional[str] = None

    # -- Violation tracking --------------------------------------------------
    ten_percent_violation_count: int = 0

    # -- The proposal ---------------------------------------------------------
    # The plan the plan-maker proposed to the constraint layer, before any
    # correction: the ProposedPlan's own proposed_* fields (proposal_fields).
    # The prescribed_* fields above are the corrected plan the runner
    # executed, and history positions keep reading them. A training row's
    # candidate-side plan features read these, through proposed_plan(), so
    # that a learned plan-maker is trained on the fields it scores at
    # selection. proposed_plan() refuses an entry whose proposed_* fields are
    # None.
    proposed_activity_type:    Optional[str]   = None
    proposed_distance_mi:      Optional[float] = None
    proposed_duration_min:     Optional[float] = None
    proposed_rpe_target:       Optional[int]   = None
    proposed_weekly_volume_mi: Optional[float] = None

    def __post_init__(self) -> None:
        self._validate()
        if not self.created_at:
            self.created_at = simulated_timestamp(self.week_number, self.day_number)

    def _validate(self) -> None:
        errors: List[str] = []

        if not (1 <= self.week_number <= SIMULATION_WEEKS):
            errors.append(
                f"week_number {self.week_number} outside valid range "
                f"[1, {SIMULATION_WEEKS}]."
            )

        if not (1 <= self.day_number <= 7):
            errors.append(
                f"day_number {self.day_number} outside valid range [1, 7]."
            )

        expected_phase = MARATHON_PHASE_SCHEDULE.get(self.week_number)
        if expected_phase and self.training_phase != expected_phase:
            errors.append(
                f"training_phase '{self.training_phase}' does not match "
                f"expected phase '{expected_phase}' for week {self.week_number}."
            )

        if self.prescribed_activity_type not in VALID_ACTIVITY_TYPES:
            errors.append(
                f"prescribed_activity_type '{self.prescribed_activity_type}' "
                f"is not a valid activity."
            )

        if self.adherence_status not in VALID_ADHERENCE_STATUSES:
            errors.append(
                f"adherence_status '{self.adherence_status}' is not valid. "
                f"Must be one of {VALID_ADHERENCE_STATUSES}."
            )

        if not (0.0 <= self.adherence_score <= 1.0):
            errors.append(
                f"adherence_score {self.adherence_score} outside [0.0, 1.0]."
            )

        if not (1 <= self.prescribed_rpe_target <= 10):
            errors.append(
                f"prescribed_rpe_target {self.prescribed_rpe_target} "
                f"outside valid range [1, 10]."
            )

        if not (1 <= self.actual_rpe_reported <= 10):
            errors.append(
                f"actual_rpe_reported {self.actual_rpe_reported} "
                f"outside valid range [1, 10]."
            )

        if errors:
            raise ValueError(
                f"PerformanceLog validation failed for runner "
                f"'{self.runner_id}' (Week {self.week_number}, "
                f"Day {self.day_number}):\n  " + "\n  ".join(errors)
            )

    # -- Derived ------------------------------------------------------------

    @property
    def actual_pace_min_per_mi(self) -> Optional[float]:
        """
        The logged pace, minutes per mile: actual_duration_min /
        actual_distance_mi on an executed run (a running activity, status
        full or partial, distance > 0), and None otherwise. Derived, never
        stored, so time = distance x pace holds.
        """
        if (self.prescribed_activity_type in _RUNNING and self.adherence_status in ("full", "partial")
                and self.actual_distance_mi > 0.0):
            return self.actual_duration_min / self.actual_distance_mi
        return None

    # -- Convenience constructors --------------------------------------------

    @classmethod
    def rest_day(
        cls,
        runner_id:   str,
        week_number: int,
        day_number:  int,
    ) -> "PerformanceLog":
        """Create a validated rest day log entry."""
        return cls(
            runner_id=runner_id,
            week_number=week_number,
            day_number=day_number,
            training_phase=MARATHON_PHASE_SCHEDULE[week_number],
            prescribed_activity_type="rest",
            prescribed_distance_mi=0.0,
            prescribed_duration_min=0.0,
            prescribed_rpe_target=1,
            actual_distance_mi=0.0,
            actual_duration_min=0.0,
            actual_rpe_reported=1,
            adherence_status="full",
            adherence_score=1.0,
        )

    @classmethod
    def skipped_day(
        cls,
        runner_id:                   str,
        week_number:                 int,
        day_number:                  int,
        prescribed_activity_type:    str   = "easy_run",
        prescribed_distance_mi:      float = 0.0,
        prescribed_duration_min:     float = 0.0,
        prescribed_rpe_target:       int   = 5,
        prescribed_weekly_volume_mi: float = 0.0,
        weekly_volume_at_entry_mi:   float = 0.0,
    ) -> "PerformanceLog":
        """Create a validated skipped workout log entry."""
        return cls(
            runner_id=runner_id,
            week_number=week_number,
            day_number=day_number,
            training_phase=MARATHON_PHASE_SCHEDULE[week_number],
            prescribed_activity_type=prescribed_activity_type,
            prescribed_distance_mi=prescribed_distance_mi,
            prescribed_duration_min=prescribed_duration_min,
            prescribed_rpe_target=prescribed_rpe_target,
            prescribed_weekly_volume_mi=prescribed_weekly_volume_mi,
            actual_distance_mi=0.0,
            actual_duration_min=0.0,
            actual_rpe_reported=1,
            adherence_status="skipped",
            adherence_score=0.0,
            weekly_volume_at_entry_mi=weekly_volume_at_entry_mi,
        )