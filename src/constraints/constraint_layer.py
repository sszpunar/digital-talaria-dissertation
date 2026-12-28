"""
constraint_layer.py
-------------------
Digital Talaria – Week 5 Deliverable
Constraint and Adaptation Layer

Implements the rule-based constraint enforcement layer for the Digital
Talaria artifact. This module is a stateless validator and corrector —
it receives a proposed plan recommendation and returns a compliant,
corrected version along with a compliance report.

Three constraint rules are enforced, corresponding directly to RQ1–RQ3:

    RQ1 — Progressive Overload Constraint
        Weekly prescribed volume must not decrease across base, build,
        and peak phases unless a 10% Rule correction or disruption
        scenario is active. Disruption scenarios (partial adherence,
        full abstention, injury) trigger protective volume adjustments
        rather than progression.

    RQ2 — Periodization Constraint
        Recommended activity types must be appropriate for the current
        training phase. Violations are corrected by substituting the
        most appropriate permitted activity for the phase.

    RQ3 — 10% Rule Constraint
        Week-over-week volume increase must not exceed 10% of the
        previous week's actual completed volume. Violations are
        corrected by scaling the proposed volume back to the maximum
        permissible value.

Disruption handling (extends RQ1):
    Partial adherence  : Next week baseline = actual completed volume
    Full abstention    : Next week baseline = last non-zero volume * 0.80
    Injury             : Recovery week protocol — restricted activity
                         types and reduced volume regardless of phase

References:
    Daniels (2022)             — Daniels' Running Formula, 4th ed., ch. 16 (the final 3 weeks before a marathon)
    Kraemer & Ratamess (2004)  — progressive overload principles
    Nielsen et al. (2012)      — 10% Rule for injury prevention
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from src.data_gen.performance_log import PHASE_SCHEDULE, VALID_ACTIVITY_TYPES

# ---------------------------------------------------------------------------
# Periodization phase-to-activity mapping (RQ2)
# Based on Daniels (2022) and standard 10K coaching practice
# ---------------------------------------------------------------------------

PHASE_PERMITTED_ACTIVITIES: Dict[str, Set[str]] = {
    "base": {
        "easy_run",
        "recovery_run",
        "long_run",
        "progression_run",
        "cross_train",
        "strength_train",
        "incline_repeat",
        "rest",
    },
    "build": {
        "easy_run",
        "recovery_run",
        "long_run",
        "progression_run",
        "cross_train",
        "strength_train",
        "incline_repeat",
        "rest",
        "tempo_run",        # introduced in build
        "fartlek",          # introduced in build
        "interval",         # introduced in build
    },
    "peak": {
        "easy_run",
        "recovery_run",
        "long_run",
        "progression_run",
        "cross_train",
        "strength_train",
        "incline_repeat",
        "rest",
        "tempo_run",
        "fartlek",
        "interval",
        "speed_workout",    # introduced in peak only
    },
    "taper": {
        "easy_run",
        "recovery_run",
        "progression_run",
        "cross_train",
        "rest",
        # strength_train excluded — neuromuscular fatigue risk pre-race
        # incline_repeat excluded — same rationale
        # All high-intensity work excluded
    },
}

# Fallback activity substitutions when a violation is corrected
# Maps the violated activity to the most appropriate permitted substitute
PHASE_FALLBACK_ACTIVITY: Dict[str, str] = {
    "base":   "easy_run",
    "build":  "easy_run",
    "peak":   "easy_run",
    "taper":  "recovery_run",
}

# Activities permitted during injury recovery protocol
INJURY_RECOVERY_ACTIVITIES: Set[str] = {
    "recovery_run",
    "cross_train",
    "strength_train",
    "rest",
}

# 10% Rule constants (Nielsen et al., 2012)
TEN_PERCENT_RULE_CAP = 0.10          # Max week-over-week volume increase
RETURN_TO_RUN_REDUCTION = 0.20       # Volume reduction after full abstention week

# Minimum viable weekly volume (mi) — prevents near-zero baselines
MIN_WEEKLY_VOLUME_MI = 1.0

# The 10% Rule's capped volume where max_permissible > 0
# and round(max_permissible, 2) is 0.0: 0.01 mi, the smallest value the rounding to
# two decimals can express. Every other capped volume is round(max_permissible, 2).
TEN_PERCENT_RULE_MIN_CAP_MI = 0.01


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ProposedPlan:
    """
    A candidate training plan recommendation before constraint validation.
    Produced by the model and passed to the constraint layer for checking.
    """
    runner_id: str
    week_number: int
    day_number: int
    training_phase: str
    proposed_activity_type: str
    proposed_distance_mi: float
    proposed_duration_min: float
    proposed_rpe_target: int
    proposed_weekly_volume_mi: float        # cumulative target for the week
    previous_week_actual_volume_mi: float   # actual completed volume last week
    previous_week_prescribed_volume_mi: float
    is_injured: bool = False
    adherence_score_last_week: float = 1.0  # 0.0–1.0


@dataclass
class ConstraintReport:
    """
    The result of constraint validation for a single ProposedPlan.
    Contains the corrected plan values and a detailed compliance record.
    """
    runner_id: str
    week_number: int
    day_number: int
    training_phase: str

    # -- Corrected plan values -----------------------------------------------
    corrected_activity_type: str
    corrected_distance_mi: float
    corrected_duration_min: float
    corrected_rpe_target: int
    corrected_weekly_volume_mi: float

    # -- RQ1: Progressive overload compliance --------------------------------
    progressive_overload_compliant: bool
    progressive_overload_violation: Optional[str] = None
    progressive_overload_correction: Optional[str] = None

    # -- RQ2: Periodization compliance ---------------------------------------
    periodization_compliant: bool = True
    periodization_violation: Optional[str] = None
    periodization_correction: Optional[str] = None

    # -- RQ3: 10% Rule compliance --------------------------------------------
    ten_percent_rule_compliant: bool = True
    ten_percent_violation: Optional[str] = None
    ten_percent_correction: Optional[str] = None

    # -- Disruption scenario -------------------------------------------------
    disruption_scenario: Optional[str] = None   # None | partial | abstention | injury

    # -- Overall compliance --------------------------------------------------
    fully_compliant: bool = field(init=False)

    def __post_init__(self):
        self.fully_compliant = (
            self.progressive_overload_compliant
            and self.periodization_compliant
            and self.ten_percent_rule_compliant
        )


# ---------------------------------------------------------------------------
# Constraint layer
# ---------------------------------------------------------------------------

class ConstraintLayer:
    """
    Stateless constraint enforcement and correction layer.

    Validates a ProposedPlan against the three study constraints and
    returns a ConstraintReport containing corrected plan values and
    a full compliance record for RQ1–RQ3 evaluation.

    Usage:
        layer = ConstraintLayer()
        report = layer.validate(proposed_plan)
    """

    def validate(self, plan: ProposedPlan) -> ConstraintReport:
        """
        Validate a proposed plan recommendation against all constraints.

        Applies checks in the following order:
            1. Disruption detection (injury, abstention, partial adherence)
            2. 10% Rule check (RQ3)
            3. Progressive overload check (RQ1)
            4. Periodization activity type check (RQ2)

        Args:
            plan: ProposedPlan candidate recommendation.

        Returns:
            ConstraintReport with corrected values and compliance flags.
        """
        # Initialize corrected values from proposed values
        corrected_activity  = plan.proposed_activity_type
        corrected_distance  = plan.proposed_distance_mi
        corrected_duration  = plan.proposed_duration_min
        corrected_rpe       = plan.proposed_rpe_target
        corrected_volume    = plan.proposed_weekly_volume_mi

        # Compliance flags and messages
        overload_compliant      = True
        overload_violation      = None
        overload_correction     = None
        period_compliant        = True
        period_violation        = None
        period_correction       = None
        ten_pct_compliant       = True
        ten_pct_violation       = None
        ten_pct_correction      = None
        disruption_scenario     = None

        prev_actual   = plan.previous_week_actual_volume_mi
        prev_prescribed = plan.previous_week_prescribed_volume_mi

        # -- Step 1: Disruption detection ------------------------------------

        if plan.is_injured:
            disruption_scenario = "injury"
            corrected_activity, corrected_distance, corrected_duration, \
                corrected_rpe, corrected_volume = self._apply_injury_protocol(
                    plan, corrected_distance
                )

        elif prev_actual == 0.0 and plan.week_number > 1:
            disruption_scenario = "abstention"
            corrected_volume = self._return_to_run_volume(
                plan.previous_week_prescribed_volume_mi
            )
            corrected_distance = min(corrected_distance, corrected_volume)

        elif plan.adherence_score_last_week < 1.0 and prev_actual < prev_prescribed:
            disruption_scenario = "partial"
            # Use actual completed volume as baseline rather than prescribed
            corrected_volume = min(
                corrected_volume,
                prev_actual * (1 + TEN_PERCENT_RULE_CAP),
            )
            corrected_distance = min(corrected_distance, corrected_volume)

        # -- Step 2: 10% Rule check (RQ3) ------------------------------------

        if disruption_scenario != "injury" and plan.week_number > 1:
            baseline = prev_actual if prev_actual > 0 else max(
                prev_prescribed, MIN_WEEKLY_VOLUME_MI
            )
            max_permissible = baseline * (1 + TEN_PERCENT_RULE_CAP)

            if corrected_volume > max_permissible:
                ten_pct_compliant = False
                ten_pct_violation = (
                    f"Proposed weekly volume {corrected_volume:.1f} mi exceeds "
                    f"10% Rule maximum of {max_permissible:.1f} mi "
                    f"(baseline {baseline:.1f} mi)."
                )
                corrected_volume = round(max_permissible, 2)
                # A positive cap below 0.005 mi rounds to
                # 0.0, and run_day refuses a running day prescribed min(distance, 0.0).
                # In that case only, the volume is the smallest the rounding can
                # express; every other case is unchanged.
                if max_permissible > 0 and corrected_volume == 0.0:
                    corrected_volume = TEN_PERCENT_RULE_MIN_CAP_MI
                corrected_distance = min(corrected_distance, corrected_volume)
                ten_pct_correction = (
                    f"Weekly volume corrected to {corrected_volume:.1f} mi."
                )

        # -- Step 3: Progressive overload check (RQ1) ------------------------

        if disruption_scenario not in ("injury", "abstention"):
            if (
                plan.training_phase != "taper"
                and plan.week_number > 1
                and corrected_volume < prev_actual
                and prev_actual > 0
            ):
                overload_compliant = False
                overload_violation = (
                    f"Proposed weekly volume {corrected_volume:.1f} mi is less "
                    f"than previous week actual {prev_actual:.1f} mi during "
                    f"{plan.training_phase} phase."
                )
                corrected_volume = max(corrected_volume, prev_actual)
                corrected_distance = min(corrected_distance, corrected_volume)
                overload_correction = (
                    f"Weekly volume floor set to {corrected_volume:.1f} mi "
                    f"to maintain progressive overload."
                )

        # -- Duration follows distance ---------------------
        # Every step above can cut corrected_distance and none touched the
        # duration, so a shortened session kept the full session's minutes.
        # The duration is rescaled to the corrected distance at the proposed
        # session's own pace. Step 4 can substitute the activity type but
        # cannot fire; if it ever does, the session keeps
        # the proposed type's pace.
        corrected_duration = self._duration_at_proposed_pace(plan, corrected_distance)

        # -- Step 4: Periodization activity type check (RQ2) ----------------

        effective_phase = plan.training_phase
        permitted = (
            INJURY_RECOVERY_ACTIVITIES
            if disruption_scenario == "injury"
            else PHASE_PERMITTED_ACTIVITIES[effective_phase]
        )

        if corrected_activity not in permitted:
            period_compliant = False
            period_violation = (
                f"Activity '{corrected_activity}' is not permitted "
                f"during {effective_phase} phase."
            )
            corrected_activity = PHASE_FALLBACK_ACTIVITY[effective_phase]
            period_correction = (
                f"Activity substituted with '{corrected_activity}'."
            )

        return ConstraintReport(
            runner_id=plan.runner_id,
            week_number=plan.week_number,
            day_number=plan.day_number,
            training_phase=plan.training_phase,
            corrected_activity_type=corrected_activity,
            corrected_distance_mi=round(corrected_distance, 2),
            corrected_duration_min=round(corrected_duration, 1),
            corrected_rpe_target=corrected_rpe,
            corrected_weekly_volume_mi=round(corrected_volume, 2),
            progressive_overload_compliant=overload_compliant,
            progressive_overload_violation=overload_violation,
            progressive_overload_correction=overload_correction,
            periodization_compliant=period_compliant,
            periodization_violation=period_violation,
            periodization_correction=period_correction,
            ten_percent_rule_compliant=ten_pct_compliant,
            ten_percent_violation=ten_pct_violation,
            ten_percent_correction=ten_pct_correction,
            disruption_scenario=disruption_scenario,
        )

    # -- Disruption protocol helpers -----------------------------------------

    def _apply_injury_protocol(
        self,
        plan: ProposedPlan,
        current_distance: float,
    ):
        """
        Apply injury recovery protocol. Restricts activity to safe types
        and reduces volume to 50% of previous week's actual volume.
        """
        recovery_volume  = max(
            plan.previous_week_actual_volume_mi * 0.50,
            MIN_WEEKLY_VOLUME_MI,
        )
        recovery_distance = min(current_distance * 0.50, recovery_volume)
        recovery_duration = self._duration_at_proposed_pace(plan, recovery_distance)
        recovery_rpe      = min(plan.proposed_rpe_target, 4)
        # The "recovery_run" arm of this expression is UNREACHABLE TWICE OVER.
        # (1) This method has one call site, :263, and :260 guards it with
        #     `if plan.is_injured:` -- so `plan.is_injured` is True here
        #     whenever this line runs, and the ternary always yields "rest".
        # (2) `plan.is_injured` is False in every run this study makes:
        #     `simulate_adherence` has five return paths and none returns
        #     "injury", so this method is never entered at all.
        # Flagged, NOT deleted: the dormant-component rule flags dead paths
        # rather than omitting them, and simplifying the expression would be
        # a behavior-neutral edit to a live file without a license. The
        # path itself works -- injecting one "injury" status fires the
        # protocol on the next day -- and nothing feeds it.
        recovery_activity = "recovery_run" if not plan.is_injured else "rest"

        return (
            recovery_activity,
            round(recovery_distance, 2),
            round(recovery_duration, 1),
            recovery_rpe,
            round(recovery_volume, 2),
        )

    @staticmethod
    def _duration_at_proposed_pace(plan: ProposedPlan, distance_mi: float) -> float:
        """
        Minutes for distance_mi at the proposed session's pace, its proposed
        duration over its proposed distance. Zero for no distance. With no
        proposed distance there is no pace, and the proposed duration stands.
        """
        # The BRANCH ORDER, not
        # the rule, was the defect. "Zero for no distance" used to be tested
        # first, and for a session with no proposed distance (cross_train,
        # strength_train) distance_mi is 0.0 too, so it returned 0.0 and the
        # documented "the proposed duration stands" was unreachable. The no-pace
        # case is now tested first; only a session that HAD a proposed distance
        # and was corrected to zero returns zero. The rescaling of a running
        # session is unchanged.
        if plan.proposed_distance_mi <= 0.0:
            return plan.proposed_duration_min
        if distance_mi <= 0.0:
            return 0.0
        if distance_mi == plan.proposed_distance_mi:
            return plan.proposed_duration_min
        return plan.proposed_duration_min * distance_mi / plan.proposed_distance_mi

    def _return_to_run_volume(self, last_prescribed_volume: float) -> float:
        """
        Compute the return-to-run volume after a full abstention week.
        Sets volume to last prescribed volume minus 20% reduction.
        """
        return round(
            max(
                last_prescribed_volume * (1 - RETURN_TO_RUN_REDUCTION),
                MIN_WEEKLY_VOLUME_MI,
            ),
            2,
        )

    def validate_week(
        self,
        plans: List[ProposedPlan],
    ) -> List[ConstraintReport]:
        """
        Validate a list of ProposedPlan entries for a single runner's week.

        Args:
            plans: List of ProposedPlan entries, one per training day.

        Returns:
            List of ConstraintReport objects in the same order.
        """
        return [self.validate(p) for p in plans]

    def compliance_summary(
        self,
        reports: List[ConstraintReport],
    ) -> dict:
        """
        Compute aggregate compliance rates across a list of reports.
        Used by the evaluation module for RQ1–RQ3 metric computation.

        Returns:
            Dict with compliance rates and violation counts per constraint.
        """
        n = len(reports)
        if n == 0:
            return {"error": "No reports provided."}

        overload_compliant  = sum(r.progressive_overload_compliant for r in reports)
        period_compliant    = sum(r.periodization_compliant for r in reports)
        ten_pct_compliant   = sum(r.ten_percent_rule_compliant for r in reports)
        fully_compliant     = sum(r.fully_compliant for r in reports)

        disruptions = {
            "injury":     sum(1 for r in reports if r.disruption_scenario == "injury"),
            "abstention": sum(1 for r in reports if r.disruption_scenario == "abstention"),
            "partial":    sum(1 for r in reports if r.disruption_scenario == "partial"),
        }

        return {
            "total_entries":                    n,
            "overload_compliance_rate":         round(overload_compliant  / n, 4),
            "periodization_compliance_rate":    round(period_compliant    / n, 4),
            "ten_percent_compliance_rate":      round(ten_pct_compliant   / n, 4),
            "full_compliance_rate":             round(fully_compliant     / n, 4),
            "overload_violations":              n - overload_compliant,
            "periodization_violations":         n - period_compliant,
            "ten_percent_violations":           n - ten_pct_compliant,
            "disruption_counts":                disruptions,
        }