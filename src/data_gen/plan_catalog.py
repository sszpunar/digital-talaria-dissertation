"""
plan_catalog.py
-----------------
Digital Talaria – Shared Plan Catalog
Marathon Cohort Edition — Preference-Filtered

Generates the weekly candidate plan catalog for all eleven simulation
pipelines (five baselines + six TFN ablation variants). Preference
filtering is applied here — before any model scores candidates — ensuring
a fair comparison across all models.

Architecture:
    All models receive the same preference-filtered candidate set.
    Models cannot recommend excluded activities or violate rest day
    preferences because those options are never in their candidate pool.
    TFN's advantage is learning which filtered candidates best match
    the runner's accumulated physiological state — not that it sees
    different candidates.

Volume progression — 20-week marathon plan:
    Weekly volume scales from the runner's baseline across four phases:

    Base (weeks 1–6):
        Start at 100% baseline, build to 120% by week 6

    Build (weeks 7–12):
        Continue from 120% to 145% of baseline by week 12

    Peak (weeks 13–17):
        148% to 155% of baseline, holding 150% in week 17 — highest
        volume weeks

    Taper (weeks 18–20):
        Step down from 120% to 85% of baseline — race prep

Volume multipliers are bounded by profile-type maximum weekly volumes:
    PA : 55 mi/week max
    UW : 35 mi/week max
    OW : 28 mi/week max
    HS : 32 mi/week max
    SD : 25 mi/week max

What each phase prescribes (PHASE_DAY_TEMPLATE, day 1 = Monday, before
preference adjustment). The day templates are the only source of prescribed
activities; there is no separate activity pool.
    Base  : easy_run, cross_train, recovery_run, long_run, progression_run,
            strength_train, rest
    Build : easy_run, tempo_run, recovery_run, long_run, fartlek,
            strength_train, rest
    Peak  : easy_run, interval, recovery_run, long_run, tempo_run,
            strength_train, rest
    Taper : easy_run, recovery_run, progression_run, easy_run, recovery_run,
            cross_train, rest
    Base, build and peak carry exactly one strength_train session, on day 6
    ahead of the day-7 rest. Taper carries no strength by design.

Running and non-running days:
    Weekly volume is divided equally across RUNNING days only. A day whose
    activity is in NON_RUNNING_ACTIVITIES (cross_train, strength_train) is
    prescribed 0.0 mi and NON_RUNNING_SESSION_MIN minutes, and its RPE from
    RPE_BY_ACTIVITY; it adds nothing to the week's running volume. So
    prescribed_weekly_volume_mi is the week's running total.

Unreachable activities:
    incline_repeat and speed_workout have RPE targets below and are built
    elsewhere in src/, but no day template prescribes them, so no runner is
    ever prescribed one. progression_run is prescribed in the base and taper
    templates and is admitted to the drift table (adherence_model.py).

RPE targets by activity:
    rest           : 1    recovery_run   : 3
    easy_run       : 4    cross_train    : 4
    strength_train : 6    progression_run: 6
    long_run       : 4    incline_repeat : 7
    fartlek        : 7    tempo_run      : 7
    interval       : 8    speed_workout  : 9

Preference filtering:
    For each runner, the catalog excludes:
        1. Activities in excluded_activity_types
        2. High-impact activities if prefers_low_impact is True
        3. Rest days are placed on preferred_rest_day_slots
        4. Activities with RPE > preferred_max_rpe are excluded, except
           that a long run is SCALED to the ceiling (kept, prescribed at
           preferred_max_rpe), and a disallowed quality session falls to
           the next permitted quality activity in QUALITY_FALLBACK_ORDER
           before easy_run (then progression_run, QUALITY_LAST_RESORT, if
           permitted, before easy_run). long_run is RPE 4, below every ceiling
           (5-10), so the scaling cannot fire. It is flagged
           LONG_RUN_CEILING_SCALING, off by default; see _filter_activity.
        5. Active days are capped at available_days_per_week, AFTER the
           filter: the cap ranks the sessions that are actually prescribed

    The active-day cap (4) drops days by KEEP_PRIORITY, not by calendar
    position: cross_train goes first, then strength_train, then any easy or
    recovery run after the week's first one, then the phase quality session,
    then the first easy or recovery run; the long run is protected
    absolutely, at every availability from 3 to 7. Where priority does not
    decide, the later calendar day is dropped first. At three or fewer
    available days every prescribed day is running (asserted, see
    TIME_ON_FEET_MAX_AVAILABLE_DAYS). The preference filter (1, 2, 4) runs
    BEFORE the cap, so the cap ranks the filtered sessions.
    It no longer removes the long run on an intensity
    ceiling (it scales it), and it re-prioritises quality work; an explicit
    exclusion of long_run, a disallowed easy/recovery/strength/cross day,
    and a quality slot with no permitted quality activity still become
    easy_run. There is no other relaxation of the filter.

References:
    Daniels (2005)             — Daniels' Running Formula
    Noakes (2003)              — Lore of Running
    Daniels (2022)             — Daniels' Running Formula, 4th ed., ch. 16 (the final 3 weeks before a marathon)
    Nielsen et al. (2012)      — 10% Rule volume progression
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.training_load import (
    NON_RUNNING_ACTIVITIES, runner_vdot, session_duration_min)

# NON_RUNNING_ACTIVITIES = {"cross_train", "strength_train"}. Membership
# decides whether a day receives running distance: a non-running day is
# prescribed 0.0 mi and NON_RUNNING_SESSION_MIN minutes, and weekly volume is
# divided across the remaining non-rest days. Imported from training_load, not
# re-declared here, so the catalog, the ground truth and the parity feature
# read ONE declaration of what is running.

# ---------------------------------------------------------------------------
# RPE targets by activity
# ---------------------------------------------------------------------------

# easy_run, long_run and cross_train are Zone 1 goals (the Pind cut, easy at
# RPE <= 4), set to 4. strength_train is 6.
RPE_BY_ACTIVITY: Dict[str, int] = {
    "rest":             1,
    "recovery_run":     3,
    "easy_run":         4,
    "cross_train":      4,
    "strength_train":   6,
    "progression_run":  6,
    "long_run":         4,
    "incline_repeat":   7,
    "fartlek":          7,
    "tempo_run":        7,
    "interval":         8,
    "speed_workout":    9,
}

# High-impact activities — excluded when prefers_low_impact=True
HIGH_IMPACT_ACTIVITIES: Set[str] = {"interval", "speed_workout", "incline_repeat"}

# ---------------------------------------------------------------------------
# Volume multipliers per week (index = week_number - 1)
# ---------------------------------------------------------------------------

# Marathon 20-week volume progression
# Base: gradual build; Build: moderate build; Peak: peak; Taper: step down
VOLUME_MULTIPLIERS: List[float] = [
    # Base phase — weeks 1–6
    1.00, 1.04, 1.08, 1.12, 1.16, 1.20,
    # Build phase — weeks 7–12
    1.25, 1.30, 1.35, 1.38, 1.42, 1.45,
    # Peak phase — weeks 13–17
    # Weeks 16 and 17 descend from the week-15 peak, 1.40 then 1.25.
    1.48, 1.52, 1.55, 1.40, 1.25,
    # Taper phase — weeks 18–20
    # 1.20, 1.00, 0.85: volume still falling each taper week while the taper keeps an intensity option; no
    # source sets the taper's volume.
    1.20, 1.00, 0.85,
]

assert len(VOLUME_MULTIPLIERS) == 20, "Must have exactly 20 multipliers"

# Maximum weekly volume, as a multiple of the runner's own baseline.
#
# A per-type dictionary of caps -- PA 55, UW 35, OW 28, HS 32, SD 25,
# NM 45 miles -- would make the hidden profile type readable from the volume
# cap, and therefore from the prescribed plan itself. A controller would not
# have to infer the type: it could read it off what it was permitted to
# prescribe.
# KEYED TO BASELINE WEEKLY VOLUME, NOT TO PHYSIOLOGY. The cap is this
# multiple of the runner's weekly_mileage_baseline_mi, a RunnerProfile field
# (max_weekly_volume, below). It is not keyed to any physiological quantity.
# The builder reads no parameter of the runner's drawn physiology
# (RunnerPhysiology): this module's first-party import closure is
# profile_generator, training_load, daniels and latent_population, none of
# which imports the ground-truth physiology, so the builder cannot compute
# the runner's own optimum w* (steady_state_optimum_au_per_day) even
# transitively. It does read vo2_proxy, through runner_vdot, for paces and
# session durations; vo2_proxy is also the physiology draw's baseline VO2max
# input, but at DIMINISHING_RETURNS_EXPONENT = 0.0 w* does not depend on it.
#
# The number 2.0 is grounded against STARTING volume only, on Knopp 2024's
# reported peak of roughly 2x starting volume across 92 sub-elite marathon
# plans. That figure has not been re-verified against the primary source.
# The ramp in VOLUME_MULTIPLIERS peaks at 1.55x, so at 2.0x the cap does not
# bind on the open-loop plan and constrains only arms that choose volume
# themselves -- which is what a safety cap is for.
MAX_VOLUME_BASELINE_MULTIPLE = 2.0

# Absolute ceiling in miles -- a hard safety rail, not a target.
#
# Set so it does not bind on the open-loop ramp even for the population's
# highest baseline: the marginal tops out at 55 mi/week and the ramp peaks
# at 1.55x, so 55 * 1.55 = 85.25 is the most the prescribed plan ever asks
# for. At 80 the rail clipped the plans of 4 of 240 runners, which
# contradicts the design intent stated above; at 90 the cap constrains
# only arms that choose their own volume, which is what it is for.
MAX_WEEKLY_VOLUME_ABS = 90.0

# Duration of every non-running session (cross_train, strength_train), minutes.
#
# CHOSEN, NO SOURCE. No figure for non-running session duration is at hand.
# 45 is a round number in the middle of the sweep and is deliberately NOT
# derived from a running-day distance at a running pace. AU is goal RPE x
# minutes, so this constant sets the ENTIRE dose of every non-running session.
# Declared, with its sweep.
NON_RUNNING_SESSION_MIN = 45.0
NON_RUNNING_SESSION_MIN_SWEEP = (30.0, 45.0, 60.0)


def max_weekly_volume(baseline_mi: float) -> float:
    """The runner's weekly volume cap, from their own baseline mileage."""
    return min(baseline_mi * MAX_VOLUME_BASELINE_MULTIPLE, MAX_WEEKLY_VOLUME_ABS)

# ---------------------------------------------------------------------------
# Default 7-day activity templates per phase
# ---------------------------------------------------------------------------

# Day-by-day activity assignments (before preference adjustment)
# Day 1 = Monday, Day 7 = Sunday
#
# The running templates before strength is wired in. strength_train is wired
# into base, build and peak below by REPLACING the day-6 recovery_run, so each
# of those weeks carries exactly one strength session followed by the day-7
# rest. Taper carries no strength by design. The replaced slot is checked at
# import: if a future edit moves recovery_run or the rest, the module refuses
# to load rather than silently moving the strength session.
#
# The design of the templates:
# - Base, day 5: progression_run. The base phase gets a moderate-intensity (Daniels M pace, RPE 6)
#   option. Esteve-Lanao's 80/12/8 distribution carries 12% in the moderate zone. progression_run is the only
#   quality type the constraint layer permits in base besides incline_repeat (constraint_layer.py,
#   PHASE_PERMITTED_ACTIVITIES), and the stronger dose of the two.
# - Taper, day 3: progression_run. Intensity is kept while volume falls, on the view that the presence of
#   intensity, not its distribution, is what matters, so the taper keeps one intensity option. The constraint layer
#   excludes all high-intensity work from the taper, so the moderate progression_run is the one it admits.
# - Base, build and peak, day 3: recovery_run. The day between the week's first quality day and the
#   long run is the easy day of a hard-easy pattern (Daniels). It also gives every build and peak pool a lighter
#   option than the easy run, for AT-2b's low tail.
# Each is a pool option, not a mandated session: AT-2b reads each distinct type as an action the week's pick can
# stamp, and every arm is handed the same pool (tests/test_action_space_same.py).
_PRE_STRENGTH_DAY_TEMPLATE: Dict[str, List[str]] = {
    "base": [
        "easy_run", "cross_train", "recovery_run",
        "long_run", "progression_run", "recovery_run", "rest",
    ],
    "build": [
        "easy_run", "tempo_run", "recovery_run",
        "long_run", "fartlek", "recovery_run", "rest",
    ],
    "peak": [
        "easy_run", "interval", "recovery_run",
        "long_run", "tempo_run", "recovery_run", "rest",
    ],
    "taper": [
        "easy_run", "recovery_run", "progression_run",
        "easy_run", "recovery_run", "cross_train", "rest",
    ],
}

STRENGTH_PHASES = ("base", "build", "peak")
STRENGTH_DAY_NUMBER = 6
STRENGTH_REPLACES_ACTIVITY = "recovery_run"


def _wire_strength(template: List[str]) -> List[str]:
    """The template with its day-6 recovery_run replaced by strength_train."""
    slot = STRENGTH_DAY_NUMBER - 1
    if template[slot] != STRENGTH_REPLACES_ACTIVITY or template[slot + 1] != "rest":
        raise ValueError(
            f"strength_train replaces day {STRENGTH_DAY_NUMBER} "
            f"{STRENGTH_REPLACES_ACTIVITY!r} ahead of the day-7 rest; the "
            f"template has {template[slot]!r}, {template[slot + 1]!r}")
    wired = list(template)
    wired[slot] = "strength_train"
    return wired


PHASE_DAY_TEMPLATE: Dict[str, List[str]] = {
    phase: (_wire_strength(t) if phase in STRENGTH_PHASES else list(t))
    for phase, t in _PRE_STRENGTH_DAY_TEMPLATE.items()
}


# Keep-priority for the active-day cap: when a runner has fewer available days
# than the template has active days, the days with the HIGHEST rank number are
# turned to rest first (lower is kept longer). Ties are broken by LATER
# calendar day first, wherever priority does not decide.
#
# CHOSEN, NO SOURCE. Declared, with the time-on-feet invariant below. The
# positional clause at rank 2 is the load-bearing choice:
# a FLAT priority that ranks all easy runs together gives a 3-day build runner
# easy_run, easy_run, long_run and NO quality session at all, which is worse
# than the positional cap it repairs. Protecting only the FIRST easy or
# recovery run gives easy_run, tempo_run, long_run at three days.
#   1 long_run           protected absolutely
#   2 first_easy         the FIRST easy_run or recovery_run in the template
#   3 quality            the phase quality session (QUALITY_ACTIVITIES)
#   4 later_easy         any LATER easy_run or recovery_run
#   5 strength_train
#   6 cross_train
# Read at call time, so a reorder takes effect (and is caught by the
# invariant below) without a reload.
KEEP_PRIORITY: Dict[str, int] = {
    "long_run":       1,
    "first_easy":     2,
    "quality":        3,
    "later_easy":     4,
    "strength_train": 5,
    "cross_train":    6,
}
EASY_ACTIVITIES = frozenset({"easy_run", "recovery_run"})
QUALITY_ACTIVITIES = frozenset({
    "tempo_run", "interval", "fartlek", "speed_workout", "progression_run", "incline_repeat"})

# The time-on-feet invariant: at this many available days or fewer, every
# prescribed day is running. Strength and cross-training are reserved for
# runners with spare weekly bandwidth. KEEP_PRIORITY delivers it today because
# strength_train and cross_train hold the two lowest ranks; that is emergent,
# so _cap_active_days ASSERTS it as a post-condition and raises if a reordered
# priority ever lets a non-running session survive.
TIME_ON_FEET_MAX_AVAILABLE_DAYS = 3


def _keep_rank(template: List[str], index: int) -> int:
    """KEEP_PRIORITY rank of the active day at index (lower is kept longer)."""
    activity = template[index]
    if activity == "long_run":
        role = "long_run"
    elif activity in EASY_ACTIVITIES:
        first = next(i for i, a in enumerate(template) if a in EASY_ACTIVITIES)
        role = "first_easy" if index == first else "later_easy"
    elif activity in QUALITY_ACTIVITIES:
        role = "quality"
    elif activity in ("strength_train", "cross_train"):
        role = activity
    else:
        raise KeyError(f"no keep-priority for activity {activity!r}")
    return KEEP_PRIORITY[role]


def _cap_active_days(template: List[str], available_days: int) -> List[str]:
    """
    The template with its active days capped at available_days, dropping the
    worst KEEP_PRIORITY rank first and, among equal ranks, the later calendar
    day first. Raises if a non-running session survives at
    TIME_ON_FEET_MAX_AVAILABLE_DAYS or fewer available days.
    """
    capped = list(template)
    active = [i for i, a in enumerate(capped) if a != "rest"]
    excess = len(active) - available_days
    if excess > 0:
        drop_order = sorted(active, key=lambda i: (_keep_rank(template, i), i), reverse=True)
        for i in drop_order[:excess]:
            capped[i] = "rest"
    if available_days <= TIME_ON_FEET_MAX_AVAILABLE_DAYS:
        survivors = [a for a in capped if a in NON_RUNNING_ACTIVITIES]
        if survivors:
            raise ValueError(
                f"time-on-feet invariant: at {available_days} available days every prescribed "
                f"day must be running; {survivors!r} survived the cap in {capped!r}")
    return capped


def _running_day_count(activities: List[str]) -> int:
    """
    Non-rest days that are running days, the divisor for weekly volume.
    Raises rather than dividing by one when there are none: a week whose
    active days are all non-running has no running day to carry its volume.
    """
    n = sum(1 for a in activities if a != "rest" and a not in NON_RUNNING_ACTIVITIES)
    if n == 0:
        raise ValueError(f"no running day to carry weekly volume in {activities!r}")
    return n

# ---------------------------------------------------------------------------
# Preference filtering helpers
# ---------------------------------------------------------------------------

def _effective_excluded(profile: RunnerProfile) -> Set[str]:
    """
    Return the effective set of excluded activities for a runner,
    combining explicit exclusions with low-impact preference.
    """
    excluded = set(profile.preferences.excluded_activity_types)
    if profile.preferences.prefers_low_impact:
        excluded |= HIGH_IMPACT_ACTIVITIES
    return excluded


# Re-prioritisation order for a DISALLOWED quality session (excluded, or above
# the runner's preferred_max_rpe): the first PERMITTED activity in ascending
# RPE, ties in the order listed; easy_run only if none is permitted. Quality sessions are deliberately
# NOT scaled: HIGH_INTENSITY_MIN_GOAL_RPE is 7 (training_load), so a tempo
# scaled to 6 would stop being high-intensity at all while the plan still
# named it a tempo. For the same reason progression_run (RPE 6), although in
# QUALITY_ACTIVITIES for the keep-priority, is not a fallback: falling to it
# would be that channel loss under another name.
QUALITY_FALLBACK_ORDER = ("tempo_run", "fartlek", "incline_repeat", "interval", "speed_workout")
if (any(RPE_BY_ACTIVITY[a] > RPE_BY_ACTIVITY[b]
        for a, b in zip(QUALITY_FALLBACK_ORDER, QUALITY_FALLBACK_ORDER[1:]))
        or not set(QUALITY_FALLBACK_ORDER) <= QUALITY_ACTIVITIES):
    raise ValueError("QUALITY_FALLBACK_ORDER must be quality activities in ascending RPE")

# The LAST RESORT before easy_run: when no activity in QUALITY_FALLBACK_ORDER is permitted (every one is RPE >= 7,
# so a runner whose ceiling is 6 has none), a disallowed quality session falls to progression_run if the runner's
# ceiling and exclusions permit it, and only then to easy_run. The high-intensity channel is lost either way for such
# a runner (progression_run is RPE 6, below HIGH_INTENSITY_MIN_GOAL_RPE, and no session is named as anything but
# itself), so the choice is between a moderate session (Daniels M) and an easy one; and since the base phase
# prescribes progression_run to every runner it permits, without this a ceiling-6 runner's build and peak weeks
# would carry less intensity than that runner's own base weeks.
QUALITY_LAST_RESORT = "progression_run"
if QUALITY_LAST_RESORT not in QUALITY_ACTIVITIES or QUALITY_LAST_RESORT in QUALITY_FALLBACK_ORDER:
    raise ValueError("QUALITY_LAST_RESORT must be a quality activity outside QUALITY_FALLBACK_ORDER")


# Dormancy flag: the long-run scaling (_filter_activity) is reached only by a long run whose RPE is above the
# runner's ceiling. With long_run at RPE 4 and every ceiling in [5, 10] (RunnerProfile._validate), no runner reaches
# it. Off (the default), reaching it raises; on, it scales as built.
# tests/test_plan_catalog_filter_reprioritise.py asserts the off state.
LONG_RUN_CEILING_SCALING: bool = False


def _filter_activity(
    activity:      str,
    excluded:      Set[str],
    max_rpe:       int,
    always_keep:   bool = False,
) -> str:
    """
    Return the activity to prescribe on an active day, before the cap ranks it.

    - Permitted (not excluded, RPE within max_rpe): the activity itself.
    - long_run above the ceiling: long_run, SCALED -- the caller prescribes
      it at min(RPE, max_rpe). An explicit exclusion of long_run still
      becomes easy_run.
    - A disallowed quality session: the first permitted activity in
      QUALITY_FALLBACK_ORDER, else QUALITY_LAST_RESORT if permitted, else
      easy_run.
    - Anything else disallowed: easy_run.

    Args:
        activity:    Proposed activity type.
        excluded:    Set of excluded activity types.
        max_rpe:     Runner's preferred_max_rpe ceiling.
        always_keep: If True, never substitute (used for explicit rest days).

    Returns:
        The activity to prescribe.
    """
    if always_keep:
        return activity
    if activity == "rest":
        return "rest"
    if activity in excluded:
        return _quality_fallback(excluded, max_rpe) if activity in QUALITY_ACTIVITIES else "easy_run"
    if RPE_BY_ACTIVITY.get(activity, 5) > max_rpe:
        if activity == "long_run":
            # SCALED, not substituted and not exempted: kept, and prescribed at the ceiling by
            # the caller's min(RPE, max_rpe). A long run at RPE 5 stays below
            # HIGH_INTENSITY_MIN_GOAL_RPE, so it moves between no channels.
            # long_run is RPE 4 (RPE_BY_ACTIVITY), below the lowest
            # ceiling the validation admits (5), so no runner is prescribed a long
            # run above its ceiling and this branch is unreachable from
            # build_plan_catalog. It is flagged LONG_RUN_CEILING_SCALING, off by
            # default: off, reaching it raises; on, it scales as built.
            if not LONG_RUN_CEILING_SCALING:
                raise ValueError(
                    f"long_run (RPE {RPE_BY_ACTIVITY['long_run']}) above a ceiling of {max_rpe}: the long-run scaling is "
                    f"dormant (LONG_RUN_CEILING_SCALING is False) and no validated runner reaches it")
            return "long_run"
        if activity in QUALITY_ACTIVITIES:
            return _quality_fallback(excluded, max_rpe)
        return "easy_run"
    return activity


def _quality_fallback(excluded: Set[str], max_rpe: int) -> str:
    """The first permitted quality activity in QUALITY_FALLBACK_ORDER, else QUALITY_LAST_RESORT if permitted, else
    easy_run."""
    for candidate in QUALITY_FALLBACK_ORDER:
        if candidate not in excluded and RPE_BY_ACTIVITY[candidate] <= max_rpe:
            return candidate
    if QUALITY_LAST_RESORT not in excluded and RPE_BY_ACTIVITY[QUALITY_LAST_RESORT] <= max_rpe:
        return QUALITY_LAST_RESORT
    return "easy_run"


def _resolve_rest_days(
    template:         List[str],
    profile:          RunnerProfile,
) -> List[str]:
    """
    Adjust the 7-day activity template to honor preferred_rest_day_slots.

    Places rest on the runner's preferred rest day slots. If the template
    already has rest on those slots, no change is needed. If not, moves
    the template rest day to the preferred slot.

    Args:
        template: 7-activity list (day 1 = index 0).
        profile:  RunnerProfile with preference schema.

    Returns:
        Adjusted 7-activity list with rest on preferred slots.
    """
    result = list(template)
    prefs  = profile.preferences

    preferred_slots = set(prefs.preferred_rest_day_slots)   # 1-indexed

    # Find existing rest days in template (0-indexed)
    existing_rest = {i for i, a in enumerate(result) if a == "rest"}

    # Convert preferred slots to 0-indexed
    preferred_0 = {s - 1 for s in preferred_slots if 1 <= s <= 7}

    # For each preferred rest slot not already resting
    for slot_0 in sorted(preferred_0):
        if slot_0 not in existing_rest:
            # Move an existing rest to this slot
            if existing_rest:
                old_rest = min(existing_rest)
                # Only move if the old rest slot isn't also preferred
                if old_rest not in preferred_0:
                    result[old_rest]  = result[slot_0]
                    result[slot_0]    = "rest"
                    existing_rest.discard(old_rest)
                    existing_rest.add(slot_0)

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_plan_catalog(
    week_number:    int,
    training_phase: str,
    profile:        RunnerProfile,
) -> List[dict]:
    """
    Build a preference-filtered 7-day plan catalog for a runner-week.

    Generates one candidate plan per day, applying volume progression,
    preference filtering, and rest day placement. The catalog is passed
    directly to the model's select_plan() method.

    All models receive the same filtered catalog — the preference
    filtering is upstream of model scoring, ensuring fair comparison.

    Args:
        week_number:    Current week (1–20).
        training_phase: Current phase (base, build, peak, taper).
        profile:        RunnerProfile with full preference schema.

    Returns:
        List of 7 plan dicts, one per day.
    """
    prefs     = profile.preferences
    excluded  = _effective_excluded(profile)
    max_rpe   = prefs.preferred_max_rpe

    # Compute weekly volume target
    multiplier   = VOLUME_MULTIPLIERS[week_number - 1]
    raw_volume   = profile.weekly_mileage_baseline_mi * multiplier
    max_vol      = max_weekly_volume(profile.weekly_mileage_baseline_mi)
    weekly_vol   = round(min(raw_volume, max_vol), 2)

    # Get day template and apply rest day preferences
    template = list(PHASE_DAY_TEMPLATE.get(training_phase, PHASE_DAY_TEMPLATE["base"]))
    template = _resolve_rest_days(template, profile)

    # Apply preference filters to each active day FIRST, so the cap
    # ranks the sessions that are actually prescribed
    template = ["rest" if activity == "rest" else _filter_activity(activity, excluded, max_rpe)
                for activity in template]

    # Cap active days at available_days_per_week, by KEEP_PRIORITY (ties: the later calendar day goes first)
    filtered = _cap_active_days(template, prefs.available_days_per_week)

    # Per-day distance: distribute weekly volume across RUNNING days only
    vdot         = runner_vdot(profile)
    n_running    = _running_day_count(filtered)
    day_distance = round(weekly_vol / n_running, 2)

    # Build candidate dicts
    candidates   = []
    week_vol_acc = 0.0

    for day_number, activity in enumerate(filtered, start=1):
        if activity == "rest":
            candidates.append({
                "week_number":                 week_number,
                "day_number":                  day_number,
                "training_phase":              training_phase,
                "prescribed_activity_type":    "rest",
                "prescribed_distance_mi":      0.0,
                "prescribed_duration_min":     0.0,
                "prescribed_rpe_target":       1,
                "prescribed_weekly_volume_mi": weekly_vol,
                "weekly_volume_at_entry_mi":   round(week_vol_acc, 2),
            })
        else:
            # min() is the long run's scaling; every other activity the
            # filter returns is already within max_rpe, so for it this is a no-op
            # (with long_run at 4 it is a no-op for every activity
            # while LONG_RUN_CEILING_SCALING is off)
            rpe = min(RPE_BY_ACTIVITY.get(activity, 5), max_rpe)
            if activity in NON_RUNNING_ACTIVITIES:
                # No running distance; duration from its own constant
                distance = 0.0
                duration = NON_RUNNING_SESSION_MIN
            else:
                distance = day_distance
                # The runner's pace for this session type
                duration = round(session_duration_min(vdot, activity, day_distance), 1)
            candidates.append({
                "week_number":                 week_number,
                "day_number":                  day_number,
                "training_phase":              training_phase,
                "prescribed_activity_type":    activity,
                "prescribed_distance_mi":      distance,
                "prescribed_duration_min":     duration,
                "prescribed_rpe_target":       rpe,
                "prescribed_weekly_volume_mi": weekly_vol,
                "weekly_volume_at_entry_mi":   round(week_vol_acc, 2),
            })
            week_vol_acc += distance

    return candidates


def build_generic_catalog(
    week_number:    int,
    training_phase: str,
    baseline_mi:    float,
    profile_type:   str = "PA",
    *,
    vdot:           float,
    available_days: int = 7,
) -> List[dict]:
    """
    Build an unfiltered 7-day catalog without a runner profile.

    Used by baseline models that generate training logs before profiles
    are available, and by the rule-based pre-simulation log generator.

    Args:
        week_number:    Current week (1–20).
        training_phase: Current phase.
        baseline_mi:    Weekly mileage baseline in miles.
        profile_type:   Profile type for volume cap lookup.
        vdot:           Effective VDOT that sets each session's pace. Required:
                        the catalog has no runner, and there is no default
                        pace.
        available_days: Active days allowed; the template is capped by
                        KEEP_PRIORITY, exactly as build_plan_catalog caps a
                        runner's. The default 7 caps nothing.

    Returns:
        List of 7 unfiltered plan dicts.
    """
    multiplier = VOLUME_MULTIPLIERS[week_number - 1]
    max_vol    = max_weekly_volume(baseline_mi)
    weekly_vol = round(min(baseline_mi * multiplier, max_vol), 2)

    template   = list(PHASE_DAY_TEMPLATE.get(training_phase, PHASE_DAY_TEMPLATE["base"]))
    template   = _cap_active_days(template, available_days)
    n_running  = _running_day_count(template)
    day_dist   = round(weekly_vol / n_running, 2)

    candidates   = []
    week_vol_acc = 0.0

    for day_number, activity in enumerate(template, start=1):
        if activity == "rest":
            candidates.append({
                "week_number":                 week_number,
                "day_number":                  day_number,
                "training_phase":              training_phase,
                "prescribed_activity_type":    "rest",
                "prescribed_distance_mi":      0.0,
                "prescribed_duration_min":     0.0,
                "prescribed_rpe_target":       1,
                "prescribed_weekly_volume_mi": weekly_vol,
                "weekly_volume_at_entry_mi":   round(week_vol_acc, 2),
            })
        else:
            rpe = RPE_BY_ACTIVITY.get(activity, 5)
            if activity in NON_RUNNING_ACTIVITIES:
                distance = 0.0
                duration = NON_RUNNING_SESSION_MIN
            else:
                distance = day_dist
                duration = round(session_duration_min(vdot, activity, day_dist), 1)
            candidates.append({
                "week_number":                 week_number,
                "day_number":                  day_number,
                "training_phase":              training_phase,
                "prescribed_activity_type":    activity,
                "prescribed_distance_mi":      distance,
                "prescribed_duration_min":     duration,
                "prescribed_rpe_target":       rpe,
                "prescribed_weekly_volume_mi": weekly_vol,
                "weekly_volume_at_entry_mi":   round(week_vol_acc, 2),
            })
            week_vol_acc += distance

    return candidates