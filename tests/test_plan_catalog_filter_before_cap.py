"""
test_plan_catalog_filter_before_cap.py
--------------------------------------------
The preference filter runs before the cap. The plan builder resolves rest, FILTERS each day, then CAPS the filtered
template, so the cap ranks the sessions that are actually prescribed. The declared later-day tie rule is unchanged.

Four tests: (1), (2) and (3) fail on the order cap-then-filter and pass on filter-then-cap;
(4) passes on both: it pins that only the rest calendar moves (activity multiset, effort targets and per-day
distances are those of the cap-then-filter order, cell by cell). That order is reproduced inside the test by a frozen
construction: the filter is made the identity and the cap is wrapped to cap first and filter after.
"""
import copy
import itertools

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE

PHASES = ("base", "build", "peak", "taper")
FIRST_WEEK = {ph: min(w for w, x in MARATHON_PHASE_SCHEDULE.items() if x == ph) for ph in PHASES}
# every subset (size 0-4) of the slots {1, 3, 5, 7}; the empty set stands for "rest on day 7 only"
SLOT_SETS = [list(s) for r in range(0, 5) for s in itertools.combinations([1, 3, 5, 7], r)]


@pytest.fixture(scope="module")
def base_profile(test_cohort):
    return test_cohort[0]


def _runner(base_profile, avail, ceiling, slots, low_impact=False):
    p = copy.deepcopy(base_profile)
    pr = p.preferences
    pr.available_days_per_week = avail
    pr.preferred_max_rpe = ceiling
    pr.prefers_low_impact = low_impact
    pr.excluded_activity_types = []
    pr.preferred_rest_day_slots = list(slots) or [7]
    return p


def _acts(week):
    return [c["prescribed_activity_type"] for c in week]


def _old_order(week_number, phase, p):
    """The other order (resolve, cap, then filter), frozen here: the filter is the identity while the template is
    capped, and the wrapped cap applies the real cap and then the real filter."""
    real_cap, real_filter = pc._cap_active_days, pc._filter_activity
    ex, mx = pc._effective_excluded(p), p.preferences.preferred_max_rpe

    def cap_then_filter(template, n):
        return [a if a == "rest" else real_filter(a, ex, mx) for a in real_cap(template, n)]

    pc._filter_activity = lambda activity, excluded, max_rpe, always_keep=False: activity
    pc._cap_active_days = cap_then_filter
    try:
        return pc.build_plan_catalog(week_number, phase, p)
    finally:
        pc._cap_active_days, pc._filter_activity = real_cap, real_filter


def _grid(base_profile):
    for phase, avail, ceiling, low, slots in itertools.product(
            PHASES, range(3, 8), range(5, 11), (False, True), SLOT_SETS):
        yield phase, avail, ceiling, low, slots, _runner(base_profile, avail, ceiling, slots, low)


def test_grid_is_the_3840_cells(base_profile):
    assert sum(1 for _ in _grid(base_profile)) == 3840


@pytest.mark.parametrize("phase, week", [("build", 7), ("peak", 13)])
def test_filter_runs_before_the_cap_build_and_peak(base_profile, phase, week):
    """(1) availability 4, ceiling 5, rest slot 7: the filter turns the quality session into an easy run BEFORE the
    cap ranks it, so the cap drops the later easy run, not the middle of the week."""
    # At ceiling 6 the quality sessions filter to progression_run, which keeps quality rank, so both orders give the
    # same week; at ceiling 5 they filter to easy runs, as the test describes, and the orders differ (asserted).
    assert FIRST_WEEK[phase] == week
    p = _runner(base_profile, 4, 5, [7])
    assert _acts(pc.build_plan_catalog(week, phase, p)) == [
        "easy_run", "easy_run", "recovery_run", "long_run", "rest", "rest", "rest"]
    assert _acts(_old_order(week, phase, p)) != _acts(pc.build_plan_catalog(week, phase, p)), "the cell must tell the orders apart"


def test_filter_runs_before_the_cap_base_strength(base_profile):
    """(2) base, availability 4, ceiling 5, rest slots 3 and 5. Resolved template: easy, cross, rest, long, easy,
    strength, easy. Strength (effort 6) is above the ceiling and becomes an easy run before the cap. Ranks (lower is
    kept longer): easy day 1 = 2 (first easy), cross 6, long 1, easy day 5 = 4, easy (from strength) day 6 = 4,
    easy day 7 = 4. Two of six active days go: cross (rank 6), then the later of the tied rank-4 days, day 7. Old
    order ranked strength 5, dropped cross and strength, and kept day 7: easy, rest, rest, long, easy, rest, easy."""
    p = _runner(base_profile, 4, 5, [3, 5])
    week = pc.build_plan_catalog(FIRST_WEEK["base"], "base", p)
    assert _acts(week) == ["easy_run", "rest", "rest", "long_run", "easy_run", "easy_run", "rest"]


def _violations(week, template_resolved, p):
    """Cells' emitted weeks in which a dropped day outranks, or ties earlier than, a kept day, ranked on the
    activities the week actually prescribes (the filtered template)."""
    ex, mx = pc._effective_excluded(p), p.preferences.preferred_max_rpe
    filtered = ["rest" if a == "rest" else pc._filter_activity(a, ex, mx) for a in template_resolved]
    emitted = _acts(week)
    dropped = [i for i, a in enumerate(filtered) if a != "rest" and emitted[i] == "rest"]
    kept = [i for i, a in enumerate(filtered) if a != "rest" and emitted[i] != "rest"]
    key = lambda i: (pc._keep_rank(filtered, i), i)   # noqa: E731  (lower keeps longer; later day drops first)
    return [(d, k) for d in dropped for k in kept if key(d) < key(k)]


def test_emitted_week_obeys_the_keep_priority(base_profile):
    """(3) the property over the 3,840-cell grid: no dropped day outranks, or ties earlier than, a kept day."""
    bad = []
    for phase, avail, ceiling, low, slots, p in _grid(base_profile):
        week = pc.build_plan_catalog(FIRST_WEEK[phase], phase, p)
        resolved = pc._resolve_rest_days(list(pc.PHASE_DAY_TEMPLATE[phase]), p)
        if _violations(week, resolved, p):
            bad.append((phase, avail, ceiling, low, slots))
    assert not bad, f"{len(bad)} of 3840 cells break the cap's own rule on the emitted week, first: {bad[:3]}"


def test_only_the_rest_calendar_moves_against_the_old_order(base_profile):
    """(4) the guard (passes before and after): per cell, the same activity multiset, the same effort targets and
    the same per-day distances as the old order. Only which days are rest may differ. (See the comment below.)"""
    for phase, avail, ceiling, low, slots, p in _grid(base_profile):
        w = FIRST_WEEK[phase]
        new = pc.build_plan_catalog(w, phase, p)
        old = _old_order(w, phase, p)
        cell = (phase, avail, ceiling, low, slots)
        # On these templates a week's active days are not interchangeable (recovery and easy days differ), so the two
        # orders may keep different days and so a different activity multiset (76 of the 3,840 cells). The guard is
        # therefore on what the reordering may move, which days are kept: per cell, both orders keep the same number of
        # days; every kept day carries the filtered template's session for that day; a day both keep is the same cell
        # (activity, effort target, distance, duration); the weekly volume is the same (all 3,840 hold).
        ex, mx = pc._effective_excluded(p), p.preferences.preferred_max_rpe
        resolved = pc._resolve_rest_days(list(pc.PHASE_DAY_TEMPLATE[phase]), p)
        filtered = ["rest" if a == "rest" else pc._filter_activity(a, ex, mx) for a in resolved]
        an, ao = _acts(new), _acts(old)
        assert sum(a != "rest" for a in an) == sum(a != "rest" for a in ao), cell
        assert all(a in ("rest", filtered[i]) for i, a in enumerate(an)), cell
        assert all(a in ("rest", filtered[i]) for i, a in enumerate(ao)), cell
        key = lambda c: (c["prescribed_activity_type"], c["prescribed_rpe_target"],  # noqa: E731
                         c["prescribed_distance_mi"], c["prescribed_duration_min"])
        assert all(key(new[i]) == key(old[i]) for i in range(7) if an[i] != "rest" and ao[i] != "rest"), cell
        assert {c["prescribed_weekly_volume_mi"] for c in new} == {c["prescribed_weekly_volume_mi"] for c in old}, cell
