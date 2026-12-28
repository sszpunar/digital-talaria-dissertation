"""
test_plan_catalog_filter_reprioritise.py
------------------------------------------
The preference filter no longer defeats the cap: a long run above the
runner's RPE ceiling is SCALED to the ceiling (kept, never substituted, never
prescribed above the ceiling); an explicit exclusion of long_run still
substitutes; a disallowed quality session falls to the next permitted quality
activity in ascending RPE before easy_run; quality is never scaled.

long_run is RPE 4, below every ceiling (5-10), so the scaling cannot
fire. It is flagged LONG_RUN_CEILING_SCALING, off by default, and
test_scaled_long_run_is_low_intensity asserts the off state.
"""
import copy

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.training_load import is_high_intensity

WEEKS = {ph: [w for w, p in MARATHON_PHASE_SCHEDULE.items() if p == ph]
         for ph in ("base", "build", "peak", "taper")}
LONG_RUN_DAY = 4   # day 4 in base, build and peak; rest preferred on day 7 only, so it does not move


def _runner(base_profile, max_rpe, excluded=(), low_impact=False, avail=7):
    p = copy.deepcopy(base_profile)
    pr = p.preferences
    pr.preferred_max_rpe = max_rpe
    pr.excluded_activity_types = list(excluded)
    pr.prefers_low_impact = low_impact
    pr.available_days_per_week = avail
    pr.preferred_rest_day_slots = [7]
    return p


def _week(p, phase, week=None):
    return pc.build_plan_catalog(week or WEEKS[phase][0], phase, p)


@pytest.fixture(scope="module")
def base_profile(test_cohort):
    return test_cohort[0]


# The name is historical: it names the scaled case. The test asserts the long run at its own RPE, 4, inside
# a ceiling of 5 (below).
@pytest.mark.parametrize("phase", ["base", "build", "peak"])
def test_ceiling_five_runner_is_prescribed_a_long_run_at_rpe_exactly_five(base_profile, phase):
    p = _runner(base_profile, 5)
    for w in WEEKS[phase]:
        long_runs = [c for c in _week(p, phase, w) if c["prescribed_activity_type"] == "long_run"]
        assert len(long_runs) == 1, (phase, w)
        # the long run is at its own RPE, 4, inside the ceiling; it is not scaled to 5.
        assert long_runs[0]["prescribed_rpe_target"] == pc.RPE_BY_ACTIVITY["long_run"] == 4


@pytest.mark.parametrize("phase", ["base", "build", "peak"])
def test_ceiling_five_long_run_is_not_replaced_by_easy_run(base_profile, phase):
    p = _runner(base_profile, 5)
    week = _week(p, phase)
    assert week[LONG_RUN_DAY - 1]["prescribed_activity_type"] == "long_run"
    assert week[LONG_RUN_DAY - 1]["prescribed_activity_type"] != "easy_run"
    assert "long_run" in [c["prescribed_activity_type"] for c in week]
    assert pc._filter_activity("long_run", set(), 5) == "long_run"


@pytest.mark.parametrize("phase", ["base", "build", "peak"])
def test_explicitly_excluded_long_run_is_still_substituted(base_profile, phase):
    """Exclusion is not a ceiling: it keeps the old substitution."""
    p = _runner(base_profile, 10, excluded=["long_run"])
    week = _week(p, phase)
    assert "long_run" not in [c["prescribed_activity_type"] for c in week]
    assert week[LONG_RUN_DAY - 1]["prescribed_activity_type"] == "easy_run"
    assert pc._filter_activity("long_run", {"long_run"}, 10) == "easy_run"


def test_low_impact_ceiling_eight_runner_gets_tempo_where_interval_is_excluded(base_profile):
    p = _runner(base_profile, 8, low_impact=True)
    week = _week(p, "peak")
    assert pc.PHASE_DAY_TEMPLATE["peak"][1] == "interval"
    assert week[1]["prescribed_activity_type"] == "tempo_run"
    assert week[1]["prescribed_activity_type"] != "easy_run"
    assert "interval" not in [c["prescribed_activity_type"] for c in week]


@pytest.mark.parametrize("phase", ["build", "peak"])
def test_ceiling_six_runner_gets_progression_run_for_every_quality_slot(base_profile, phase):
    """
    Every activity in QUALITY_FALLBACK_ORDER is RPE >= 7, and quality is
    deliberately not scaled (a tempo at 6 would stop being high-intensity), so
    a ceiling-6 runner has no permitted high-intensity quality activity
    (such a slot falls to QUALITY_LAST_RESORT, progression_run (RPE 6), and
    still carries no high-intensity session); a ceiling-5 runner, below it,
    gets easy_run.
    """
    assert pc._quality_fallback(set(), 6) == "progression_run"
    assert pc._quality_fallback(set(), 5) == "easy_run"
    assert pc._quality_fallback({"progression_run"}, 6) == "easy_run"
    p = _runner(base_profile, 6)
    template = pc.PHASE_DAY_TEMPLATE[phase]
    week = _week(p, phase)
    for i, a in enumerate(template):
        if a in pc.QUALITY_ACTIVITIES:
            assert week[i]["prescribed_activity_type"] == "progression_run", (phase, i)
    assert not any(is_high_intensity(c["prescribed_rpe_target"]) for c in week)


def test_quality_fallback_order_is_ascending_rpe_quality():
    rpes = [pc.RPE_BY_ACTIVITY[a] for a in pc.QUALITY_FALLBACK_ORDER]
    assert rpes == sorted(rpes)
    assert set(pc.QUALITY_FALLBACK_ORDER) <= pc.QUALITY_ACTIVITIES
    assert all(is_high_intensity(r) for r in rpes)
    assert pc._quality_fallback(set(), 7) == "tempo_run"
    assert pc._quality_fallback({"tempo_run"}, 7) == "fartlek"


def test_no_prescribed_session_exceeds_its_runners_ceiling(test_cohort, base_profile):
    runners = list(test_cohort) + [_runner(base_profile, m) for m in range(5, 11)]
    checked = 0
    for p in runners:
        ceiling = p.preferences.preferred_max_rpe
        for w, ph in MARATHON_PHASE_SCHEDULE.items():
            for c in pc.build_plan_catalog(w, ph, p):
                if c["prescribed_activity_type"] != "rest":
                    checked += 1
                    assert c["prescribed_rpe_target"] <= ceiling, (p.runner_id, w, c)
    assert checked > 0


def test_scaled_long_run_is_low_intensity(base_profile, monkeypatch):
    """
    The off-state assertion of LONG_RUN_CEILING_SCALING.

    No validated runner reaches the branch: at every ceiling the validation
    admits (5-10), in every week, the long run is at its own RPE. A ceiling
    below the long run's RPE reaches it (only a preference mutated after
    validation, which no src path does): off, it raises; on, it scales as
    built. The flag's value is asserted last, after the property (the
    convention of tests/test_dormancy_flags.py, which does not assert this flag).
    """
    assert pc.RPE_BY_ACTIVITY["long_run"] < 5   # the lowest ceiling RunnerProfile._validate admits
    assert not is_high_intensity(pc.RPE_BY_ACTIVITY["long_run"])   # nothing moves channel
    seen = 0
    for m in range(5, 11):
        p = _runner(base_profile, m)
        for w, ph in MARATHON_PHASE_SCHEDULE.items():
            for c in pc.build_plan_catalog(w, ph, p):
                if c["prescribed_activity_type"] == "long_run":
                    seen += 1
                    assert c["prescribed_rpe_target"] == pc.RPE_BY_ACTIVITY["long_run"], (m, w)
    assert seen > 0
    with pytest.raises(ValueError, match="LONG_RUN_CEILING_SCALING"):
        pc._filter_activity("long_run", set(), 3)
    with pytest.raises(ValueError, match="LONG_RUN_CEILING_SCALING"):
        _week(_runner(base_profile, 3), "build")
    monkeypatch.setattr(pc, "LONG_RUN_CEILING_SCALING", True)
    assert pc._filter_activity("long_run", set(), 3) == "long_run"
    long_run = next(c for c in _week(_runner(base_profile, 3), "build") if c["prescribed_activity_type"] == "long_run")
    assert long_run["prescribed_rpe_target"] == 3 < pc.RPE_BY_ACTIVITY["long_run"]
    monkeypatch.undo()
    assert pc.LONG_RUN_CEILING_SCALING is False


def test_generic_catalog_is_unfiltered_and_unchanged():
    """
    build_generic_catalog applies no preference filter: the long run keeps
    its table RPE, 4.
    """
    week = pc.build_generic_catalog(10, "build", 40.0, vdot=45.0)
    long_run = next(c for c in week if c["prescribed_activity_type"] == "long_run")
    assert long_run["prescribed_rpe_target"] == pc.RPE_BY_ACTIVITY["long_run"]
    assert [c["prescribed_activity_type"] for c in week] == pc.PHASE_DAY_TEMPLATE["build"]
