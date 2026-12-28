"""
test_adherence_model.py
-----------------------
Digital Talaria – Adherence Model Test Suite
240-Runner Marathon Cohort Edition

Tests:
    1.  Rest days always return full adherence with zero distance
    2.  Skipped days are exactly the skip rule's, and return (0.0, 0.0, 1, "skipped", 0.0)
    3.  Full adherence days return status "full" and score x multiplier >= 0.85
    4.  Partial adherence days return status "partial"
    5.  The profile type does not reach the session
    6.  The activity does not reach the skip (recovery_run against interval)
    7.  The activity does not reach the skip (cross_train against speed_workout)
    8.  The RPE band does not reach the session's label
    9.  Per-day seed is reproducible — same inputs produce same output
    10. Different runner × day seeds produce different outputs
    11. Sleep quality does not reach the session
    12. Stress does not reach the session
    13. An excluded activity does not reach the session
    14. The preferred RPE ceiling does not reach the session
    15. All return values within valid PerformanceLog ranges (weeks 1–20)

Tests 2, 5-8 and 11-14 are read on the test cohort's first 48 runners, so that the skip set they compare is not
empty.
"""

import dataclasses

import pytest

from src.simulation.adherence_model import (
    simulate_adherence,
    skip_propensity,
    _execution_uniform,
)
from src.data_gen.profile_generator import PROFILE_TYPES
from src.simulation.runner_physiology import RUN_ACTIVITIES
from src.simulation.runner_physiology import PhysiologyReading
from src.simulation.week_context import week_context
from src.data_gen.plan_catalog import NON_RUNNING_SESSION_MIN

# simulate_adherence requires the runner's state reading. These tests hold the runner fresh and unit-sensitive
# and read the execution model (S0, S1, S2; adherence_model's module docstring).
NEUTRAL = PhysiologyReading.neutral()

n_samples = 20

# The sample for the cohort tests. One runner's 140 days hold under one skip in expectation at
# SKIP_RATE, so each property is read on the test cohort's first 48 runners and
# requires the skip set it compares to be non-empty.
DAYS_20W = [(w, d) for w in range(1, 21) for d in range(1, 8)]


def _outputs(runners, act, dist, rpe, edit=lambda p: p):
    """Every runner's session on every day of 20 weeks, keyed by (runner, week, day); edit changes the profile."""
    dur = None if act in RUN_ACTIVITIES else NON_RUNNING_SESSION_MIN
    return {(p.runner_id, w, d): simulate_adherence(physiology=NEUTRAL, profile=edit(p), activity_type=act,
                                                   prescribed_distance_mi=dist if dur is None else 0.0,
                                                   prescribed_rpe_target=rpe, week_number=w, day_number=d,
                                                   prescribed_duration_min=dur)
            for p in runners for w, d in DAYS_20W}


def _skipped(out):
    return {k for k, v in out.items() if v[3] == "skipped"}

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def profiles(test_cohort):
    # The declared test cohort (tests/conftest.py), not an on-disk file.
    return test_cohort


@pytest.fixture(scope="module")
def cohort48(profiles):
    return profiles[:48]


@pytest.fixture(scope="module")
def pa_profile(profiles):
    return next(p for p in profiles if p.profile_type == "PA")


@pytest.fixture(scope="module")
def uw_profile(profiles):
    return next(p for p in profiles if p.profile_type == "UW")


@pytest.fixture(scope="module")
def ow_profile(profiles):
    return next(p for p in profiles if p.profile_type == "OW")


@pytest.fixture(scope="module")
def hs_profile(profiles):
    return next(p for p in profiles if p.profile_type == "HS")


@pytest.fixture(scope="module")
def sd_profile(profiles):
    return next(p for p in profiles if p.profile_type == "SD")


# ---------------------------------------------------------------------------
# Test 1 — Rest days always return full adherence with zero distance
# ---------------------------------------------------------------------------

def test_01_rest_day_full_adherence_zero_distance(pa_profile):
    dist, dur, rpe, status, score = simulate_adherence(physiology=NEUTRAL,
        profile=pa_profile, activity_type="rest",
        prescribed_distance_mi=0.0, prescribed_rpe_target=1,
        week_number=1, day_number=7,
    )
    assert dist   == 0.0,    f"Rest day distance should be 0.0, got {dist}"
    assert dur    == 0.0,    f"Rest day duration should be 0.0, got {dur}"
    assert rpe    == 1,      f"Rest day RPE should be 1, got {rpe}"
    assert status == "full", f"Rest day status should be 'full', got {status}"
    assert score  == 1.0,    f"Rest day score should be 1.0, got {score}"
    print(f"Test 1  — Rest day                : dist={dist}  status={status}  score={score}  ✓")


# ---------------------------------------------------------------------------
# Test 2 — Skipped days are exactly the skip rule's, and return (0.0, 0.0, 1, "skipped", 0.0)
# ---------------------------------------------------------------------------

def test_02_skipped_days_are_the_skip_rules(cohort48):
    # A session reaching S1 (not disrupted) is skipped exactly when
    # _execution_uniform("skip", runner, week, day) < p_i, and a skip returns (0.0, 0.0, 1, "skipped", 0.0).
    out = _outputs(cohort48, "interval", 5.0, 8)
    reached = [k for k, v in out.items() if v[3] != "disrupted"]
    rule = {k for k in reached if _execution_uniform("skip", *k) < skip_propensity(k[0])}
    assert rule, "control: no skip in the sample, so the check would not bite"
    assert _skipped(out) == rule
    assert all(out[k] == (0.0, 0.0, 1, "skipped", 0.0) for k in rule)
    print(f"Test 2  — Skipped days            : {len(rule)} of {len(reached)} reaching S1, the rule's  ✓")


# ---------------------------------------------------------------------------
# Test 3 — Full adherence returns status "full" and score >= 0.85
# ---------------------------------------------------------------------------

def test_03_full_adherence_status_and_score(profiles):
    """
    "full" status is reachable, and when it occurs what was executed -- the
    score x the week's executed_load_multiplier -- is >= 0.85.

    This asserts the mechanism and nothing about who achieves it, because
    two stronger premises are both false.

    A "PA"-labeled runner cannot be assumed to adhere well: in the continuous
    latent population, mean sleep by label is 5.75 to 5.99 hours across all six
    types, so the label predicts nothing.

    Selecting the runner on observables also fails: over the cohort,
    runners who reach full adherence and those who never do are
    indistinguishable on sleep (5.86 against 5.97), sleep quality (3.06
    against 3.00), stress (3.04 against 3.05) and preferred RPE (7.54
    against 7.58), and the best-traits runner in the cohort -- 8.1h sleep,
    quality 5, stress 1 -- does not reach it. Adherence in this model is
    driven by the exogenous week context and the per-day draw, not by
    runner traits, so no observable identifies a runner who will reach full
    adherence on a given day.

    The skip is a runner's habit keyed by (runner, week, day), and the amount is
    the execution share; neither reads a runner trait.
    """
    for profile in profiles:
        for day in range(1, 21):
            dist, dur, rpe, status, score = simulate_adherence(physiology=NEUTRAL,
                profile=profile, activity_type="easy_run",
                prescribed_distance_mi=4.0, prescribed_rpe_target=5,
                week_number=1, day_number=day,
            )
            if status == "full":
                m = week_context(profile.runner_id, 1).executed_load_multiplier
                assert (score + 5e-5) * m >= 0.85   # score is returned rounded to 4 dp
                assert dist > 0.0
                print(f"Test 3  \u2014 Full adherence          : "
                      f"{profile.runner_id} day={day} score={score:.4f}  \u2713")
                return

    raise AssertionError(
        "No runner in the cohort reached full adherence in 20 days"
    )


# ---------------------------------------------------------------------------
# Test 4 — Partial adherence returns status "partial"
# ---------------------------------------------------------------------------

def test_04_partial_adherence_status(hs_profile):
    # A partial session comes from an under-reach (fatigue), an obligation or rounding. The search reads the
    # runner at the catalog's median fatigue term (about 0.22, FATIGUE_EXECUTION_GAIN's comment), where under-reach
    # fires.
    tired = PhysiologyReading(0.22, 1.0, 1.0, 1.0)
    partial_found = False
    for day in range(1, 141):
        week = ((day - 1) // 7) + 1
        dow  = ((day - 1) % 7) + 1
        dist, dur, rpe, status, score = simulate_adherence(physiology=tired,
            profile=hs_profile, activity_type="tempo_run",
            prescribed_distance_mi=5.0, prescribed_rpe_target=7,
            week_number=week, day_number=dow,
        )
        if status == "partial":
            # The label is the realized share, capped at 1.0, so a partial session's label is below the full cut.
            assert 0.0 < score < 0.85 + 5e-5   # 4-dp label
            partial_found = True
            print(f"Test 4  — Partial adherence       : week={week}  day={dow}  score={score:.4f}  ✓")
            break

    assert partial_found, "Expected at least one partial day for HS/tempo_run in 140 days"


# ---------------------------------------------------------------------------
# Test 5 — The profile type does not reach the session
# ---------------------------------------------------------------------------

def test_05_the_profile_type_does_not_reach_the_session(cohort48):
    base = _outputs(cohort48, "interval", 4.0, 8)
    assert _skipped(base), "control: no skip in the sample, so the check would not bite"
    for t in PROFILE_TYPES:
        assert _outputs(cohort48, "interval", 4.0, 8, lambda p: dataclasses.replace(p, profile_type=t)) == base, t
    print(f"Test 5  — Type does not reach     : {len(PROFILE_TYPES)} types, {len(base)} sessions identical  ✓")


# ---------------------------------------------------------------------------
# Test 6 — The activity does not reach the skip (recovery_run against interval)
# ---------------------------------------------------------------------------

def test_06_the_activity_does_not_reach_the_skip(cohort48):
    rec, itv = _outputs(cohort48, "recovery_run", 2.0, 3), _outputs(cohort48, "interval", 4.0, 8)
    assert _skipped(rec), "control: no skip in the sample, so the check would not bite"
    assert _skipped(rec) == _skipped(itv)
    print(f"Test 6  — Activity, skip          : recovery_run and interval skip the same {len(_skipped(rec))}  ✓")


# ---------------------------------------------------------------------------
# Test 7 — The activity does not reach the skip (cross_train against speed_workout)
# ---------------------------------------------------------------------------

def test_07_the_activity_does_not_reach_the_skip_running_or_not(cohort48):
    ct, sw = _outputs(cohort48, "cross_train", 0.0, 5), _outputs(cohort48, "speed_workout", 4.0, 9)
    assert _skipped(ct), "control: no skip in the sample, so the check would not bite"
    assert _skipped(ct) == _skipped(sw)
    print(f"Test 7  — Activity, skip          : cross_train and speed_workout skip the same {len(_skipped(ct))}  ✓")


# ---------------------------------------------------------------------------
# Test 8 — The RPE band does not reach the session's label
# ---------------------------------------------------------------------------

def test_08_the_rpe_band_does_not_reach_the_label(cohort48):
    # The executed RPE follows the target, so the label and the skip are compared, not the whole return.
    inb, outb = _outputs(cohort48, "easy_run", 4.0, 7), _outputs(cohort48, "easy_run", 4.0, 3)
    assert _skipped(inb), "control: no skip in the sample, so the check would not bite"
    assert _skipped(inb) == _skipped(outb)
    assert all(inb[k][4] == outb[k][4] for k in inb)
    print(f"Test 8  — RPE band                : RPE 7 and RPE 3 give the same {len(inb)} labels  ✓")


# ---------------------------------------------------------------------------
# Test 9 — Per-day seed is reproducible
# ---------------------------------------------------------------------------

def test_09_per_day_seed_reproducible(pa_profile):
    result_a = simulate_adherence(physiology=NEUTRAL,
        profile=pa_profile, activity_type="easy_run",
        prescribed_distance_mi=4.0, prescribed_rpe_target=5,
        week_number=13, day_number=2,  # week 13 = peak phase
    )
    result_b = simulate_adherence(physiology=NEUTRAL,
        profile=pa_profile, activity_type="easy_run",
        prescribed_distance_mi=4.0, prescribed_rpe_target=5,
        week_number=13, day_number=2,
    )
    assert result_a == result_b, f"Same inputs differ: {result_a} vs {result_b}"
    print(f"Test 9  — Reproducibility         : score={result_a[4]:.4f}  matches on repeat  ✓")


# ---------------------------------------------------------------------------
# Test 10 — Different runner × day seeds produce different outputs
# ---------------------------------------------------------------------------

def test_10_different_runner_seeds_differ(pa_profile, uw_profile):
    _, _, _, _, pa_score = simulate_adherence(physiology=NEUTRAL,
        profile=pa_profile, activity_type="easy_run",
        prescribed_distance_mi=4.0, prescribed_rpe_target=5,
        week_number=1, day_number=1,
    )
    _, _, _, _, uw_score = simulate_adherence(physiology=NEUTRAL,
        profile=uw_profile, activity_type="easy_run",
        prescribed_distance_mi=4.0, prescribed_rpe_target=5,
        week_number=1, day_number=1,
    )
    assert pa_score != uw_score, f"Different runners produced identical scores: {pa_score}"
    print(f"Test 10 — Different seeds differ  : PA={pa_score:.4f}  UW={uw_score:.4f}  ✓")


# ---------------------------------------------------------------------------
# Test 11 — Sleep quality does not reach the session
# ---------------------------------------------------------------------------

def test_11_sleep_quality_does_not_reach_the_session(cohort48):
    low = _outputs(cohort48, "easy_run", 3.0, 5, lambda p: dataclasses.replace(p, sleep_quality_1to5=1))
    high = _outputs(cohort48, "easy_run", 3.0, 5, lambda p: dataclasses.replace(p, sleep_quality_1to5=5))
    assert _skipped(low), "control: no skip in the sample, so the check would not bite"
    assert low == high
    print(f"Test 11 — Sleep does not reach    : quality 1 and 5 give the same {len(low)} sessions  ✓")


# ---------------------------------------------------------------------------
# Test 12 — Stress does not reach the session
# ---------------------------------------------------------------------------

def test_12_stress_does_not_reach_the_session(cohort48):
    low = _outputs(cohort48, "easy_run", 3.0, 5, lambda p: dataclasses.replace(p, stress_level_1to5=1))
    high = _outputs(cohort48, "easy_run", 3.0, 5, lambda p: dataclasses.replace(p, stress_level_1to5=5))
    assert _skipped(low), "control: no skip in the sample, so the check would not bite"
    assert low == high
    print(f"Test 12 — Stress does not reach   : stress 1 and 5 give the same {len(low)} sessions  ✓")


# ---------------------------------------------------------------------------
# Test 13 — An excluded activity does not reach the session
# ---------------------------------------------------------------------------

def test_13_an_excluded_activity_does_not_reach_the_session(profiles, cohort48):
    subject = next((p for p in profiles if p.preferences.excluded_activity_types), None)
    assert subject is not None, "no runner in the cohort has an exclusion"
    act = subject.preferences.excluded_activity_types[0]

    def exclusions(ex):
        return lambda p: dataclasses.replace(p, preferences=dataclasses.replace(p.preferences,
                                                                                excluded_activity_types=ex))
    excl = _outputs(cohort48, act, 4.0, 5, exclusions([act]))
    assert _skipped(excl), "control: no skip in the sample, so the check would not bite"
    assert excl == _outputs(cohort48, act, 4.0, 5, exclusions([]))
    print(f"Test 13 — Exclusion does not reach: {act} excluded or not gives the same {len(excl)} sessions  ✓")


# ---------------------------------------------------------------------------
# Test 14 — The preferred RPE ceiling does not reach the session
# ---------------------------------------------------------------------------

def test_14_the_preferred_rpe_ceiling_does_not_reach_the_session(cohort48):
    def ceiling(c):
        return lambda p: dataclasses.replace(p, preferences=dataclasses.replace(p.preferences, preferred_max_rpe=c))
    # The profile's own range is [5, 10] (RunnerProfile._validate); RPE 8 is above the one ceiling, below the other.
    low, high = _outputs(cohort48, "easy_run", 4.0, 8, ceiling(5)), _outputs(cohort48, "easy_run", 4.0, 8, ceiling(10))
    assert _skipped(low), "control: no skip in the sample, so the check would not bite"
    assert low == high
    print(f"Test 14 — Ceiling does not reach  : ceiling 5 and 10 at RPE 8 give the same {len(low)} sessions  ✓")


# ---------------------------------------------------------------------------
# Test 15 — All return values within valid ranges (sample 5 runners × 20 weeks)
# ---------------------------------------------------------------------------

def test_15_return_values_within_valid_ranges(profiles):
    # "disrupted" is a week lost to exogenous circumstance (week_context),
    # distinct from a behavioral skip.
    valid_statuses = {"full", "partial", "skipped", "disrupted"}
    violations     = []
    sample_profiles = profiles[:5]  # sample for speed

    for p in sample_profiles:
        for week in range(1, 21):   # all 20 weeks
            for day in range(1, 8):
                for activity in ["easy_run", "interval", "rest", "recovery_run"]:
                    dist, dur, rpe, status, score = simulate_adherence(physiology=NEUTRAL,
                        profile=p, activity_type=activity,
                        prescribed_distance_mi=4.0, prescribed_rpe_target=6,
                        week_number=week, day_number=day,
                    )
                    if not (0.0 <= score <= 1.0):
                        violations.append(f"{p.runner_id} w{week}d{day} {activity}: score={score}")
                    if not (1 <= rpe <= 10):
                        violations.append(f"{p.runner_id} w{week}d{day} {activity}: rpe={rpe}")
                    if status not in valid_statuses:
                        violations.append(f"{p.runner_id} w{week}d{day} {activity}: status={status}")
                    if dist < 0.0:
                        violations.append(f"{p.runner_id} w{week}d{day} {activity}: dist={dist}")

    n_calls = len(sample_profiles) * 20 * 7 * 4
    assert len(violations) == 0, "Validation violations:\n" + "\n".join(violations[:10])
    print(f"Test 15 — Value range validation  : {n_calls} calls (5 runners × 20 weeks × 7 days × 4 activities)  ✓")