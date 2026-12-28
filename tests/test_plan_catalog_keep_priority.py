"""
test_plan_catalog_keep_priority.py
------------------------------------

The active-day cap drops days by KEEP_PRIORITY (long run protected; first
easy run; quality; later easy runs; strength; cross-training), ties by later
calendar day first, and asserts the time-on-feet invariant: at three or fewer
available days every prescribed day is running.

The cap's properties are tested on what the cap emits -- build_generic_
catalog(available_days=...) and, for the declared test cohort, the
rest-resolved template passed through _cap_active_days -- because the
preference filter runs AFTER the cap and may still substitute easy_run for a
kept session (a runner whose max RPE is below the long run's 6, for one).
"""
import pathlib

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE

ROOT = pathlib.Path(__file__).resolve().parents[1]
AVAILABILITIES = (3, 4, 5, 6, 7)
WEEKS = {ph: [w for w, p in MARATHON_PHASE_SCHEDULE.items() if p == ph]
         for ph in ("base", "build", "peak", "taper")}


def _kept(phase, avail, week=None):
    week = week or WEEKS[phase][0]
    return [c["prescribed_activity_type"]
            for c in pc.build_generic_catalog(week, phase, 40.0, vdot=45.0, available_days=avail)
            if c["prescribed_activity_type"] != "rest"]


def _cap_output(profile, phase):
    """What the cap emits for a real runner: rest-resolved template, capped."""
    resolved = pc._resolve_rest_days(list(pc.PHASE_DAY_TEMPLATE[phase]), profile)
    return pc._cap_active_days(resolved, profile.preferences.available_days_per_week)


def _running_only_at_three():
    """THE INVARIANT, as a check: at availability 3 no prescribed day in any phase is non-running."""
    for phase, weeks in WEEKS.items():
        for w in weeks:
            kept = _kept(phase, 3, w)
            bad = [a for a in kept if a in pc.NON_RUNNING_ACTIVITIES]
            assert not bad, (phase, w, kept)


@pytest.mark.parametrize("avail", AVAILABILITIES)
@pytest.mark.parametrize("phase", ["base", "build", "peak"])
def test_every_base_build_peak_week_carries_a_long_run(phase, avail):
    for w in WEEKS[phase]:
        assert "long_run" in _kept(phase, avail, w)


def test_cap_output_keeps_the_long_run_for_every_runner(test_cohort):
    for p in test_cohort:
        for phase in ("base", "build", "peak"):
            assert "long_run" in _cap_output(p, phase), (p.runner_id, phase)


@pytest.mark.parametrize("avail", AVAILABILITIES)
@pytest.mark.parametrize("phase", ["build", "peak"])
def test_every_build_and_peak_week_carries_a_quality_session(phase, avail):
    for w in WEEKS[phase]:
        assert pc.QUALITY_ACTIVITIES & set(_kept(phase, avail, w))


def test_cap_output_keeps_a_quality_session_for_every_runner(test_cohort):
    for p in test_cohort:
        for phase in ("build", "peak"):
            assert pc.QUALITY_ACTIVITIES & set(_cap_output(p, phase)), (p.runner_id, phase)


def test_three_day_build_and_peak_weeks_are_exact():
    assert _kept("build", 3) == ["easy_run", "tempo_run", "long_run"]
    assert _kept("peak", 3) == ["easy_run", "interval", "long_run"]


@pytest.mark.parametrize("phase", ["base", "build", "peak"])
def test_strength_survives_at_six_and_seven_and_is_dropped_at_three_and_four(phase):
    for avail in (6, 7):
        assert "strength_train" in _kept(phase, avail)
    for avail in (3, 4):
        assert "strength_train" not in _kept(phase, avail)


def test_strength_at_five_is_dropped_in_build_and_peak_and_kept_in_base():
    """At five days base drops cross_train (rank 6) before strength (rank 5); build and peak have no cross_train."""
    assert "strength_train" not in _kept("build", 5)
    assert "strength_train" not in _kept("peak", 5)
    assert _kept("base", 5) == ["easy_run", "recovery_run", "long_run", "progression_run", "strength_train"]


def test_tie_break_drops_the_later_calendar_day_first():
    four_easy = ["easy_run", "easy_run", "easy_run", "easy_run", "rest", "rest", "rest"]
    assert pc._cap_active_days(four_easy, 2) == ["easy_run", "easy_run"] + ["rest"] * 5
    # build at 3: tempo (day 2) and fartlek (day 5) tie at rank 3; the later, fartlek, goes
    assert _kept("build", 4) == ["easy_run", "tempo_run", "long_run", "fartlek"]
    assert _kept("build", 3) == ["easy_run", "tempo_run", "long_run"]


def test_invariant_no_non_running_day_at_three_available_days():
    _running_only_at_three()


def test_invariant_holds_for_three_day_runners_in_the_cohort(test_cohort):
    three = [p for p in test_cohort if p.preferences.available_days_per_week <= 3]
    assert three, "no three-day runner in the test cohort, so nothing was checked"
    for p in three:
        for w, ph in MARATHON_PHASE_SCHEDULE.items():
            kept = [c["prescribed_activity_type"] for c in pc.build_plan_catalog(w, ph, p)]
            assert not [a for a in kept if a in pc.NON_RUNNING_ACTIVITIES], (p.runner_id, w, kept)


def test_invariant_postcondition_raises_if_a_non_running_day_survives(monkeypatch):
    monkeypatch.setitem(pc.KEEP_PRIORITY, "strength_train", 0)   # strength outranks everything
    with pytest.raises(ValueError, match="time-on-feet"):
        pc._cap_active_days(list(pc.PHASE_DAY_TEMPLATE["base"]), 3)
    with pytest.raises(ValueError, match="time-on-feet"):
        pc.build_generic_catalog(1, "base", 40.0, vdot=45.0, available_days=3)


def test_invariant_test_bites_under_a_reordered_priority(monkeypatch):
    """Strength ranked above a quality session: the post-condition raises AND, with it disabled, the invariant check fails."""
    # Ranked above a quality session, strength is kept at three days and both checks fail. Ranked between quality and
    # the later easy runs it would never be kept, because base's template holds a quality day (progression_run,
    # rank 3) that a three-day week keeps.
    monkeypatch.setitem(pc.KEEP_PRIORITY, "strength_train", pc.KEEP_PRIORITY["quality"] - 0.5)
    with pytest.raises(ValueError, match="time-on-feet"):
        _running_only_at_three()
    monkeypatch.setattr(pc, "TIME_ON_FEET_MAX_AVAILABLE_DAYS", 0)
    with pytest.raises(AssertionError):
        _running_only_at_three()


def test_flat_priority_would_leave_a_three_day_build_week_with_no_quality(monkeypatch):
    """Why rank 2 is positional: ranking every easy run together loses the quality session."""
    monkeypatch.setitem(pc.KEEP_PRIORITY, "later_easy", pc.KEEP_PRIORITY["first_easy"])
    assert _kept("build", 3) == ["easy_run", "recovery_run", "long_run"]


def test_generic_catalog_default_caps_nothing():
    for phase in WEEKS:
        assert _kept(phase, 7) == [a for a in pc.PHASE_DAY_TEMPLATE[phase] if a != "rest"]
        assert ([c["prescribed_activity_type"] for c in
                 pc.build_generic_catalog(WEEKS[phase][0], phase, 40.0, vdot=45.0)]
                == pc.PHASE_DAY_TEMPLATE[phase])


def test_always_available_no_longer_exists():
    assert not hasattr(pc, "ALWAYS_AVAILABLE")
    hits = [str(f.relative_to(ROOT)) for f in (ROOT / "src").rglob("*.py")
            if "ALWAYS_AVAILABLE" in f.read_text(encoding="utf-8")]
    assert hits == [], hits


def test_no_running_day_guard_still_raises():
    with pytest.raises(ValueError, match="no running day"):
        pc._running_day_count(["cross_train", "strength_train", "rest", "rest", "rest", "rest", "rest"])
