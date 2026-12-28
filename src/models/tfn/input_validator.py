"""
input_validator.py
------------------
Digital Talaria – Input Validation and Sanitization

OUTSIDE THE PIPELINE, and not a TFN component.
No module in src/ imports this one. Simulation profiles are generated
(profile_generator) or loaded (profile_loader) and never pass through it,
so in this study nothing is validated, sanitized or imputed by it. It is
exercised only by tests/tfn/test_tfn.py and read by preflight.py for
its vocabulary. It is not wired, deliberately.

Written to validate runner-provided data before it reaches the
RunnerProfile constructor, feature extractors, or any ML component. Catches:

    - Out-of-bounds values (age, BMI, HR, RPE, distances)
    - Implausible combinations (UW BMI with advanced experience)
    - Missing required fields
    - Type mismatches
    - Wearable data implausibility (HRV, HR, SpO2 ranges)
    - Preference schema violations

Validation strategy:
    HARD bounds  -- values outside physiological possibility -> reject
    SOFT bounds  -- values outside typical range -> flag, impute, continue
    COMBINATIONS -- cross-field logic -> flag or reject

Imputation strategy:
    When a field fails a SOFT bound check, the validator imputes a
    safe fallback value and records the imputation in the ValidationResult.
    Hard bound failures always produce a rejection -- no imputation.

    Nullable prior race time fields (prior_5k_time_min, prior_10k_time_min,
    prior_half_marathon_time_min, prior_marathon_time_min) are skipped by
    both hard and soft bound checks when None -- not every runner has raced
    every distance. goal_marathon_time_min is always required to be set and
    is subject to normal bounds checking.

Output:
    ValidationResult dataclass:
        valid:         bool        -- False = reject, do not construct profile
        errors:        List[str]   -- hard failures (field, reason)
        warnings:      List[str]   -- soft failures, imputed or flagged
        imputed:       Dict[str, Any] -- fields that were imputed and their
                                        original -> imputed values
        sanitized:     Dict[str, Any] -- cleaned field dict ready for
                                        RunnerProfile construction

Usage:
    validator = InputValidator()
    result = validator.validate_profile_dict(raw_dict)
    if not result.valid:
        handle_errors(result.errors)
    else:
        profile = RunnerProfile(**result.sanitized)

References:
    Tanaka et al. (2001)  -- HRmax = 208 - 0.7 x age
    WHO BMI classification (2023)
    Borg (1982)           -- RPE scale bounds
    ACSM (2022)           -- exercise testing contraindication bounds
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Validation bounds
# ---------------------------------------------------------------------------

# Hard bounds -- outside these = reject (physiologically impossible)
HARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age":                            (18,    80),
    "bmi":                            (13.0,  55.0),
    "resting_hr_bpm":                 (30,    110),
    "vo2_proxy":                      (20.0,  90.0),
    "sleep_hours_avg":                (2.0,   14.0),
    "sleep_quality_1to5":             (1,     5),
    "stress_level_1to5":              (1,     5),
    "biomech_strength_1to5":          (1,     5),
    "flexibility_1to5":               (1,     5),
    "joint_mobility_1to5":            (1,     5),
    "hydration_oz_per_day":           (20,    200),
    "weekly_mileage_baseline_mi":     (0.0,   150.0),
    "training_age_years":             (0.0,   40.0),
    "height_in":                      (48,    96),
    "weight_lbs":                     (80.0,  400.0),
    # Nullable prior race times -- bounds applied only when value is non-null
    "prior_5k_time_min":              (12.0,  60.0),
    "prior_10k_time_min":             (20.0,  120.0),
    "prior_half_marathon_time_min":   (60.0,  360.0),
    "prior_marathon_time_min":        (120.0, 720.0),
    # Goal time -- always set, always validated
    "goal_marathon_time_min":         (120.0, 720.0),
}

# Soft bounds -- outside these = warn + impute (unusual but possible)
SOFT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age":                            (18,    69),
    "bmi":                            (16.5,  45.0),
    "resting_hr_bpm":                 (38,    90),
    "vo2_proxy":                      (25.0,  80.0),
    "sleep_hours_avg":                (4.0,   10.0),
    "hydration_oz_per_day":           (40,    150),
    "weekly_mileage_baseline_mi":     (5.0,   100.0),
    "training_age_years":             (0.5,   30.0),
    # Nullable prior race times -- bounds applied only when value is non-null
    "prior_5k_time_min":              (14.0,  50.0),
    "prior_10k_time_min":             (22.0,  100.0),
    "prior_half_marathon_time_min":   (70.0,  300.0),
    "prior_marathon_time_min":        (140.0, 600.0),
    # Goal time -- always set, always validated
    "goal_marathon_time_min":         (140.0, 600.0),
}

# Safe imputation defaults (used when a soft bound is violated).
# Nullable prior race time fields are intentionally absent -- a null value
# is the correct fallback when no race history exists, not a numeric default.
IMPUTATION_DEFAULTS: Dict[str, Any] = {
    "age":                        35,
    "bmi":                        23.0,
    "resting_hr_bpm":             60,
    "vo2_proxy":                  40.0,
    "sleep_hours_avg":            7.0,
    "sleep_quality_1to5":         3,
    "stress_level_1to5":          3,
    "biomech_strength_1to5":      3,
    "flexibility_1to5":           3,
    "joint_mobility_1to5":        3,
    "hydration_oz_per_day":       80,
    "weekly_mileage_baseline_mi": 20.0,
    "training_age_years":         2.0,
    "goal_marathon_time_min":     270.0,
}

# Valid vocabulary values
VALID_GENDERS        = {"F", "M"}
VALID_PROFILE_TYPES  = {"PA", "UW", "OW", "HS", "SD", "NM"}
VALID_TERRAINS       = {"road", "trail", "track", "treadmill", "mixed"}
VALID_EXPERIENCE     = {"novice", "intermediate", "advanced"}
VALID_WORKOUT_TIMES  = {"morning", "midday", "evening", "flexible"}
VALID_ACTIVITY_TYPES = {
    "easy_run", "recovery_run", "long_run", "tempo_run",
    "interval", "fartlek", "speed_workout", "progression_run",
    "incline_repeat", "cross_train", "strength_train", "rest",
}
VALID_WEARABLE_SOURCES = {
    "apple_healthkit", "garmin_connect", "whoop",
    "oura_ring", "google_health_connect", "manual", "simulated", None,
}

# Wearable metric hard bounds
WEARABLE_HARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "hrv_rmssd_ms":         (5.0,   250.0),
    "hrv_sdnn_ms":          (5.0,   250.0),
    "resting_hr_bpm":       (30.0,  110.0),
    "spo2_pct":             (70.0,  100.0),
    "respiratory_rate":     (6.0,   40.0),
    "recovery_score":       (0.0,   1.0),
    "readiness_score":      (0.0,   1.0),
    "body_battery":         (0.0,   1.0),
    "total_sleep_hrs":      (0.0,   14.0),
    "sleep_efficiency_pct": (0.0,   1.0),
    "strain_score":         (0.0,   1.0),
    "acwr":                 (0.0,   5.0),
}

# Required profile fields -- goal_marathon_time_min is not in this set because
# it arrives as part of the profile dict but is validated via HARD_BOUNDS.
REQUIRED_PROFILE_FIELDS = {
    "runner_id", "age", "gender", "profile_type",
    "height_in", "weight_lbs", "bmi",
    "resting_hr_bpm", "vo2_proxy",
    "training_age_years", "weekly_mileage_baseline_mi",
    "sleep_hours_avg", "sleep_quality_1to5", "stress_level_1to5",
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    Result of input validation for a single data object.

    valid=False -> reject the input; errors contains the reason(s).
    valid=True  -> safe to proceed; check warnings for imputed fields.
    """
    valid:     bool
    errors:    List[str]      = field(default_factory=list)
    warnings:  List[str]      = field(default_factory=list)
    imputed:   Dict[str, Any] = field(default_factory=dict)
    sanitized: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    @property
    def n_imputed(self) -> int:
        return len(self.imputed)

    def summary(self) -> str:
        lines = [
            f"valid={self.valid}  errors={len(self.errors)}  "
            f"warnings={len(self.warnings)}  imputed={self.n_imputed}"
        ]
        for e in self.errors:
            lines.append(f"  ERROR  : {e}")
        for w in self.warnings:
            lines.append(f"  WARN   : {w}")
        for k, (orig, imp) in self.imputed.items():
            lines.append(f"  IMPUTED: {k} {orig!r} -> {imp!r}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Input validator
# ---------------------------------------------------------------------------

class InputValidator:
    """
    Validates and sanitizes runner input data before profile construction.

    Checks hard bounds (reject), soft bounds (warn + impute), vocabulary
    membership, required field presence, cross-field logic, and wearable
    metric plausibility.

    Nullable prior race time fields (prior_5k_time_min, prior_10k_time_min,
    prior_half_marathon_time_min, prior_marathon_time_min) are skipped by
    both bound checks when None. goal_marathon_time_min is always validated.

    All validation is stateless -- no runner history or population context
    is required. This makes the validator suitable for real-time use at
    the point of data entry.
    """

    def validate_profile_dict(
        self,
        raw:    Dict[str, Any],
        strict: bool = False,
    ) -> ValidationResult:
        """
        Validate a raw runner profile dictionary.

        Args:
            raw:    Dict of field name -> value as supplied by the user
                    or device. May contain extra keys (ignored safely).
            strict: If True, soft bound violations are treated as errors
                    rather than warnings. Use for batch validation where
                    imputation is not appropriate.

        Returns:
            ValidationResult. Use result.sanitized for profile construction
            when result.valid is True.
        """
        errors:  List[str]      = []
        warnings: List[str]     = []
        imputed:  Dict[str, Any] = {}
        data = dict(raw)

        # -- Required fields -------------------------------------------------
        missing = REQUIRED_PROFILE_FIELDS - set(data.keys())
        for f in sorted(missing):
            errors.append(f"Missing required field: '{f}'")

        if errors:
            return ValidationResult(
                valid=False, errors=errors,
                warnings=warnings, imputed=imputed, sanitized=data,
            )

        # -- Hard bounds -----------------------------------------------------
        # None values are skipped -- nullable prior race times are valid absent.
        for fname, (lo, hi) in HARD_BOUNDS.items():
            if fname not in data or data[fname] is None:
                continue
            try:
                val = float(data[fname])
            except (TypeError, ValueError):
                errors.append(
                    f"'{fname}': expected numeric, got {type(data[fname]).__name__}"
                )
                continue
            if not (lo <= val <= hi):
                errors.append(
                    f"'{fname}': value {val} outside hard bounds [{lo}, {hi}]"
                )

        if errors:
            return ValidationResult(
                valid=False, errors=errors,
                warnings=warnings, imputed=imputed, sanitized=data,
            )

        # -- Soft bounds (warn + impute) -------------------------------------
        # None values are skipped -- nullable prior race times are valid absent.
        for fname, (lo, hi) in SOFT_BOUNDS.items():
            if fname not in data or data[fname] is None:
                continue
            try:
                val = float(data[fname])
            except (TypeError, ValueError):
                continue
            if not (lo <= val <= hi):
                original = data[fname]
                default  = IMPUTATION_DEFAULTS.get(fname, val)
                msg = (
                    f"'{fname}': value {val} outside soft bounds [{lo}, {hi}]"
                    f" -- imputed to {default}"
                )
                if strict:
                    errors.append(msg)
                else:
                    warnings.append(msg)
                    imputed[fname] = (original, default)
                    data[fname]    = default

        if errors:
            return ValidationResult(
                valid=False, errors=errors,
                warnings=warnings, imputed=imputed, sanitized=data,
            )

        # -- Vocabulary checks -----------------------------------------------
        errs, warns = self._check_vocabularies(data)
        errors.extend(errs)
        warnings.extend(warns)

        # -- Cross-field logic (against original values before imputation) ----
        errs, warns = self._check_combinations(raw)
        errors.extend(errs)
        warnings.extend(warns)

        # -- Preference schema -----------------------------------------------
        if "preferences" in data and isinstance(data["preferences"], dict):
            errs, warns = self._check_preferences(data["preferences"])
            errors.extend(errs)
            warnings.extend(warns)

        # -- Wearable source -------------------------------------------------
        ws = data.get("wearable_source")
        if ws not in VALID_WEARABLE_SOURCES:
            warnings.append(
                f"'wearable_source': unknown value '{ws}' -- set to None"
            )
            data["wearable_source"] = None

        valid = len(errors) == 0
        return ValidationResult(
            valid=valid, errors=errors,
            warnings=warnings, imputed=imputed, sanitized=data,
        )

    def validate_wearable_dict(
        self,
        raw: Dict[str, Any],
    ) -> ValidationResult:
        """
        Validate a flat dict of wearable metric values.

        Checks hard bounds on all known wearable metrics. Fields outside
        hard bounds are set to None (not rejected) since wearable data
        is supplementary -- the system can operate without it.

        Args:
            raw: Dict of metric_name -> value.

        Returns:
            ValidationResult. sanitized contains cleaned values with
            out-of-bound fields set to None.
        """
        errors:   List[str]      = []
        warnings: List[str]      = []
        imputed:  Dict[str, Any] = {}
        data = dict(raw)

        for fname, (lo, hi) in WEARABLE_HARD_BOUNDS.items():
            if fname not in data or data[fname] is None:
                continue
            try:
                val = float(data[fname])
            except (TypeError, ValueError):
                warnings.append(
                    f"Wearable '{fname}': non-numeric value {data[fname]!r} "
                    f"-- set to None"
                )
                data[fname] = None
                continue
            if not (lo <= val <= hi):
                warnings.append(
                    f"Wearable '{fname}': {val} outside plausible range "
                    f"[{lo}, {hi}] -- set to None"
                )
                imputed[fname] = (val, None)
                data[fname]    = None

        return ValidationResult(
            valid=True, errors=errors,
            warnings=warnings, imputed=imputed, sanitized=data,
        )

    def validate_checkin_dict(
        self,
        raw: Dict[str, Any],
    ) -> ValidationResult:
        """
        Validate a daily check-in dictionary before contraindication evaluation.

        Ensures runner_id and checkin_date are present, and that all
        boolean symptom fields are actually boolean (not strings or ints).

        Args:
            raw: Dict of check-in field name -> value.

        Returns:
            ValidationResult. sanitized is safe to pass to DailyCheckin.
        """
        errors:   List[str] = []
        warnings: List[str] = []
        data = dict(raw)

        # Required identity fields
        if not data.get("runner_id"):
            errors.append("Check-in missing required field: 'runner_id'")
        if not data.get("checkin_date"):
            errors.append("Check-in missing required field: 'checkin_date'")

        if errors:
            return ValidationResult(
                valid=False, errors=errors, warnings=warnings, sanitized=data,
            )

        # Coerce boolean symptom fields
        bool_fields = {
            "chest_pain_reported", "palpitations_reported",
            "syncope_reported", "unusual_breathlessness",
            "fever_reported", "vomiting_reported",
            "diarrhea_reported", "systemic_illness",
            "unable_to_bear_weight", "joint_locking_reported",
            "significant_swelling", "acute_sharp_pain",
            "recent_procedure", "new_medication",
            "pregnancy_declared", "medical_clearance_pending",
        }
        for fname in bool_fields:
            val = data.get(fname)
            if val is None:
                continue
            if not isinstance(val, bool):
                try:
                    coerced = bool(int(val))
                    warnings.append(
                        f"Check-in '{fname}': coerced {val!r} -> {coerced}"
                    )
                    data[fname] = coerced
                except (TypeError, ValueError):
                    warnings.append(
                        f"Check-in '{fname}': non-boolean value {val!r} "
                        f"-- treating as unknown (None)"
                    )
                    data[fname] = None

        # Validate ACWR if present
        acwr = data.get("acwr_value")
        if acwr is not None:
            try:
                acwr = float(acwr)
                if acwr < 0.0 or acwr > 5.0:
                    warnings.append(
                        f"Check-in 'acwr_value': {acwr} outside [0, 5] -- set to None"
                    )
                    data["acwr_value"] = None
                else:
                    data["acwr_value"] = acwr
            except (TypeError, ValueError):
                warnings.append(
                    "Check-in 'acwr_value': non-numeric -- set to None"
                )
                data["acwr_value"] = None

        return ValidationResult(
            valid=True, errors=errors,
            warnings=warnings, sanitized=data,
        )

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _check_vocabularies(
        self,
        data: Dict[str, Any],
    ) -> Tuple[List[str], List[str]]:
        errors:   List[str] = []
        warnings: List[str] = []

        if data.get("gender") not in VALID_GENDERS:
            errors.append(
                f"'gender': '{data.get('gender')}' not in {VALID_GENDERS}"
            )
        if data.get("profile_type") not in VALID_PROFILE_TYPES:
            errors.append(
                f"'profile_type': '{data.get('profile_type')}' "
                f"not in {VALID_PROFILE_TYPES}"
            )
        if (data.get("terrain_preference") is not None
                and data["terrain_preference"] not in VALID_TERRAINS):
            warnings.append(
                f"'terrain_preference': unknown value '{data['terrain_preference']}'"
            )

        return errors, warnings

    def _check_combinations(
        self,
        data: Dict[str, Any],
    ) -> Tuple[List[str], List[str]]:
        errors:   List[str] = []
        warnings: List[str] = []

        pt  = data.get("profile_type", "")
        bmi = float(data.get("bmi", 0))
        age = float(data.get("age", 0))

        # UW BMI floor -- must be >= 16.5
        if pt == "UW" and bmi < 16.5:
            errors.append(
                f"UW profile BMI {bmi:.1f} is below clinical safety floor (16.5). "
                f"Medical review required before training prescription."
            )

        # OW BMI floor -- should be >= 25
        if pt == "OW" and bmi < 25.0:
            warnings.append(
                f"OW profile BMI {bmi:.1f} is below 25.0 -- profile type may be incorrect."
            )

        # Resting HR plausibility vs age
        rhr         = float(data.get("resting_hr_bpm", 60))
        rhr_ceiling = min(82, 30 + int(age * 0.5))
        if rhr > rhr_ceiling:
            warnings.append(
                f"Resting HR {rhr} bpm is unusually high for age {age:.0f} "
                f"(expected <= {rhr_ceiling} bpm). Confirm measurement accuracy."
            )

        # Goal marathon time vs experience level
        prefs = data.get("preferences", {})
        if isinstance(prefs, dict):
            exp  = prefs.get("experience_level", "")
            goal = float(data.get("goal_marathon_time_min", 270))
            if exp == "advanced" and goal > 240:
                warnings.append(
                    f"Advanced runner with goal marathon time {goal:.0f} min "
                    f"(>240 min) -- goal may be conservative."
                )
            if exp == "novice" and goal < 180:
                warnings.append(
                    f"Novice runner with goal marathon time {goal:.0f} min "
                    f"(<180 min) -- goal may be optimistic."
                )

        # Weekly mileage vs training age
        wm = float(data.get("weekly_mileage_baseline_mi", 0))
        ta = float(data.get("training_age_years", 0))
        if wm > 70 and ta < 2.0:
            warnings.append(
                f"High weekly mileage {wm:.0f} mi with low training age "
                f"{ta:.1f} years -- injury risk elevated."
            )

        return errors, warnings

    def _check_preferences(
        self,
        prefs: Dict[str, Any],
    ) -> Tuple[List[str], List[str]]:
        errors:   List[str] = []
        warnings: List[str] = []

        # Experience level
        exp = prefs.get("experience_level")
        if exp is not None and exp not in VALID_EXPERIENCE:
            errors.append(
                f"preferences.experience_level: '{exp}' not in {VALID_EXPERIENCE}"
            )

        # Preferred max RPE bounds
        rpe = prefs.get("preferred_max_rpe")
        if rpe is not None:
            try:
                rpe = int(rpe)
                if not (5 <= rpe <= 10):
                    warnings.append(
                        f"preferences.preferred_max_rpe: {rpe} outside [5, 10] "
                        f"-- clamped to nearest bound"
                    )
                    prefs["preferred_max_rpe"] = max(5, min(10, rpe))
            except (TypeError, ValueError):
                errors.append(
                    f"preferences.preferred_max_rpe: non-integer value {rpe!r}"
                )

        # Available days per week
        avail = prefs.get("available_days_per_week")
        if avail is not None:
            try:
                avail = int(avail)
                if not (3 <= avail <= 7):
                    warnings.append(
                        f"preferences.available_days_per_week: {avail} "
                        f"outside [3, 7] -- clamped"
                    )
                    prefs["available_days_per_week"] = max(3, min(7, avail))
            except (TypeError, ValueError):
                errors.append(
                    "preferences.available_days_per_week: non-integer"
                )

        # Excluded activity types
        excluded = prefs.get("excluded_activity_types", [])
        unknown  = set(excluded) - VALID_ACTIVITY_TYPES - {"rest"}
        if unknown:
            warnings.append(
                f"preferences.excluded_activity_types: unknown "
                f"activities {unknown} -- ignored"
            )

        return errors, warnings