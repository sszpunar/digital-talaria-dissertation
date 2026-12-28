"""
test_action_space_same.py
-----------------------------
The plan catalog is shared by every arm, so a change to it changes every
arm's action space identically. Asserted through each live configuration's own _run_week, and TFN-no-physio's, as
tests/test_dormancy_flags.py runs them: per runner, the pool handed to selection (ActionAudit.record_selection) is
the same in every arm, and equals the week's build_plan_catalog less its rest days.

And on the catalog itself: the redesigned base and taper weeks offer progression_run to a runner whose ceiling
and exclusions permit it.

NOT COVERED: one read week (leak_harness.READ_WEEK) for the arm runs; models stubbed, as in
test_dormancy_flags.py.
"""

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.simulation.action_audit import ActionAudit
from tests import leak_harness as LH
from tests.test_dormancy_flags import CONFIGS, _run, world   # noqa: F401  (world: the shared fixture)

_KEYS = ("day_number", "prescribed_activity_type", "prescribed_rpe_target", "prescribed_distance_mi",
         "prescribed_duration_min")


def _key(pool):
    return tuple(sorted(tuple(c[k] for k in _KEYS) for c in pool))


def _pools(world, config, monkeypatch):
    got = {}
    real = ActionAudit.record_selection

    def rec(self, runner_id, week, pool, selected):
        got[runner_id] = _key(pool)
        return real(self, runner_id, week, pool, selected)
    with monkeypatch.context() as m:
        m.setattr(ActionAudit, "record_selection", rec)
        _run(world, config)
    return got


def test_every_arm_is_handed_the_same_action_space(world, monkeypatch):
    w = LH.READ_WEEK
    want = {p.runner_id: _key([c for c in pc.build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                               if c["prescribed_activity_type"] != "rest"]) for p in world.P}
    for config in CONFIGS:
        assert _pools(world, config, monkeypatch) == want, f"{config}: a pool differs from the shared catalog's"


@pytest.mark.parametrize("phase", ["base", "taper"])
def test_the_redesigned_base_and_taper_offer_progression_run(test_cohort, phase):
    weeks = [w for w, ph in MARATHON_PHASE_SCHEDULE.items() if ph == phase]
    reached = 0
    for p in test_cohort[:60]:
        prefs = p.preferences
        permitted = (prefs.preferred_max_rpe >= pc.RPE_BY_ACTIVITY["progression_run"]
                     and "progression_run" not in prefs.excluded_activity_types)
        for w in weeks:
            types = {c["prescribed_activity_type"] for c in pc.build_plan_catalog(w, phase, p)}
            if permitted and prefs.available_days_per_week >= 5:
                assert "progression_run" in types, (p.runner_id, w, sorted(types))
                reached += 1
    assert reached > 0
