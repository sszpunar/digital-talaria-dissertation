"""
test_plan_catalog_nonrunning.py
---------------------------------
Non-running sessions and strength training.

Non-running sessions (cross_train, strength_train) are prescribed no running
distance and NON_RUNNING_SESSION_MIN minutes; weekly volume is divided across
running days only; strength_train replaces the day-6 recovery_run in base,
build and peak and is absent from the taper; PHASE_ACTIVITY_POOL, which
nothing read, is gone.

Both generation entry points are exercised: build_plan_catalog over the
declared test cohort, and build_generic_catalog over a grid of baselines
and VDOTs.
"""
import pathlib

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen import training_load as tl
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE

ROOT = pathlib.Path(__file__).resolve().parents[1]
GENERIC_BASELINES = (10.0, 25.0, 40.0, 55.0)
GENERIC_VDOTS = (30.0, 45.0, 60.0)


def _is_running(activity: str) -> bool:
    return activity != "rest" and activity not in pc.NON_RUNNING_ACTIVITIES


@pytest.fixture(scope="module")
def all_weeks(test_cohort):
    """Every runner-week from both entry points, as lists of candidate dicts."""
    weeks = []
    for p in test_cohort:
        for w in range(1, 21):
            weeks.append(pc.build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p))
    for b in GENERIC_BASELINES:
        for v in GENERIC_VDOTS:
            for w in range(1, 21):
                weeks.append(pc.build_generic_catalog(w, MARATHON_PHASE_SCHEDULE[w], b, vdot=v))
    return weeks


def test_non_running_set_is_the_one_training_load_declaration():
    """The catalog reads the same declaration as the ground truth and parity feature."""
    assert pc.NON_RUNNING_ACTIVITIES is tl.NON_RUNNING_ACTIVITIES
    assert set(pc.NON_RUNNING_ACTIVITIES) == {"cross_train", "strength_train"}


def test_non_running_session_constant_is_declared_with_its_sweep():
    assert pc.NON_RUNNING_SESSION_MIN == 45.0
    assert pc.NON_RUNNING_SESSION_MIN_SWEEP == (30.0, 45.0, 60.0)
    assert pc.NON_RUNNING_SESSION_MIN in pc.NON_RUNNING_SESSION_MIN_SWEEP


def test_every_non_running_session_has_zero_distance_and_the_declared_duration(all_weeks):
    seen = 0
    for week in all_weeks:
        for c in week:
            if c["prescribed_activity_type"] in pc.NON_RUNNING_ACTIVITIES:
                seen += 1
                assert c["prescribed_distance_mi"] == 0.0, c
                assert c["prescribed_duration_min"] == pc.NON_RUNNING_SESSION_MIN, c
    assert seen > 0, "no non-running session was generated, so nothing was checked"


def test_no_running_session_has_zero_distance(all_weeks):
    for week in all_weeks:
        for c in week:
            if _is_running(c["prescribed_activity_type"]):
                assert c["prescribed_distance_mi"] > 0.0, c


def test_running_distances_sum_to_weekly_volume_within_rounding(all_weeks):
    for week in all_weeks:
        run = [c for c in week if _is_running(c["prescribed_activity_type"])]
        stated = week[0]["prescribed_weekly_volume_mi"]
        # each day's distance is rounded to 0.01 mi, so the sum is off by at most n x 0.005
        assert abs(sum(c["prescribed_distance_mi"] for c in run) - stated) <= 0.005 * len(run) + 1e-9, week


def test_weekly_volume_at_entry_counts_running_miles_only(all_weeks):
    for week in all_weeks:
        acc = 0.0
        for c in week:
            assert c["weekly_volume_at_entry_mi"] == round(acc, 2), c
            if _is_running(c["prescribed_activity_type"]):
                acc += c["prescribed_distance_mi"]


@pytest.mark.parametrize("phase", ["base", "build", "peak"])
def test_strength_session_in_base_build_and_peak(phase):
    assert pc.PHASE_DAY_TEMPLATE[phase].count("strength_train") == 1
    week = next(w for w, ph in MARATHON_PHASE_SCHEDULE.items() if ph == phase)
    acts = [c["prescribed_activity_type"]
            for c in pc.build_generic_catalog(week, phase, 40.0, vdot=45.0)]
    assert acts.count("strength_train") == 1, acts


def test_no_strength_session_in_taper(test_cohort):
    assert "strength_train" not in pc.PHASE_DAY_TEMPLATE["taper"]
    for w, ph in MARATHON_PHASE_SCHEDULE.items():
        if ph != "taper":
            continue
        for c in pc.build_generic_catalog(w, ph, 40.0, vdot=45.0):
            assert c["prescribed_activity_type"] != "strength_train"
        for p in test_cohort:
            for c in pc.build_plan_catalog(w, ph, p):
                assert c["prescribed_activity_type"] != "strength_train"


@pytest.mark.parametrize("phase", ["base", "build", "peak"])
def test_strength_replaces_the_day_six_recovery_run_ahead_of_the_day_seven_rest(phase):
    before = pc._PRE_STRENGTH_DAY_TEMPLATE[phase]
    after = pc.PHASE_DAY_TEMPLATE[phase]
    assert pc.STRENGTH_DAY_NUMBER == 6 and pc.STRENGTH_REPLACES_ACTIVITY == "recovery_run"
    assert before[5] == "recovery_run" and before[6] == "rest"
    assert after[5] == "strength_train" and after[6] == "rest"
    assert [a for i, a in enumerate(after) if i != 5] == [a for i, a in enumerate(before) if i != 5]


def test_strength_wiring_refuses_a_moved_slot():
    moved = ["easy_run", "cross_train", "easy_run", "long_run", "recovery_run", "easy_run", "rest"]
    with pytest.raises(ValueError, match="day 6"):
        pc._wire_strength(moved)
    no_rest = ["easy_run", "cross_train", "easy_run", "long_run", "easy_run", "recovery_run", "easy_run"]
    with pytest.raises(ValueError):
        pc._wire_strength(no_rest)


def test_a_week_with_no_running_day_raises_rather_than_dividing_by_one():
    with pytest.raises(ValueError, match="no running day"):
        pc._running_day_count(["cross_train", "strength_train", "rest", "rest", "rest", "rest", "rest"])
    assert pc._running_day_count(pc.PHASE_DAY_TEMPLATE["base"]) == 4


def test_phase_activity_pool_no_longer_exists():
    """Deleted as dead code (nothing read it); it must not come back, here or elsewhere in src/."""
    assert not hasattr(pc, "PHASE_ACTIVITY_POOL")
    hits = [str(f.relative_to(ROOT)) for f in (ROOT / "src").rglob("*.py")
            if "PHASE_ACTIVITY_POOL" in f.read_text(encoding="utf-8")]
    assert hits == [], hits
