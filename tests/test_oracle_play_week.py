"""The class-preserving stamp at the oracle's counterfactual.

tests/test_class_preserving_stamp.py reaches the oracle
through `_run_week` with `_select_plan` stubbed, so `_play_week`, the oracle's 13th stamp site, never runs there.
Here `_play_week` itself runs, on base weeks whose catalog holds both classes, once with a running and once with a
non-running `selected`, and every ProposedPlan the constraint layer validates is checked:
- T1: no running type at 0.0 mi, and no non-running type carrying distance;
- T2: a non-rest day of the pick's class carries the pick's activity and RPE target; a day of the other class keeps
  its catalog activity and RPE target; a rest day is the catalog's.
"""
from __future__ import annotations

import pytest

from src.constraints.constraint_layer import ConstraintLayer
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.training_load import NON_RUNNING_ACTIVITIES, is_running
from src.data_gen.wearable_data import WearableSimulator
from src.simulation import run_world
from src.simulation.oracle_simulation import OracleSimulation
from src.simulation.runner_physiology import PhysiologyCohort

import tests.test_proposal_fields as proposal_tests

cohort = proposal_tests.cohort   # the module-scoped fixture, reused

WEEKS = range(1, 4)    # base phase: the template holds cross_train and strength_train days


class _Spy(ConstraintLayer):
    """The real layer; every ProposedPlan it validates is kept, in order."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def validate(self, plan, *a, **k):
        self.seen.append(plan)
        return super().validate(plan, *a, **k)


def _oracle(runners, layer):
    return proposal_tests._made(OracleSimulation, constraint=layer, _constraint=layer, label="oracle", config=None,
                      world=run_world.DEFAULT, _physiology=PhysiologyCohort(world=run_world.DEFAULT),
                      _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                      _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                      _prev_adherence={p.runner_id: 1.0 for p in runners},
                      _last_distance={p.runner_id: 0.0 for p in runners},
                      _injury_flags={p.runner_id: False for p in runners},
                      _log_history={p.runner_id: [] for p in runners})


def _mixed(candidates):
    return (any(is_running(c["prescribed_activity_type"]) for c in candidates)
            and any(c["prescribed_activity_type"] in NON_RUNNING_ACTIVITIES for c in candidates))


def _played(cohort, mode):
    """(catalog, selected, the ProposedPlans _play_week validated) for every mixed runner-week."""
    runners = cohort[:4]
    out = []
    for p in runners:
        for week in WEEKS:
            phase = MARATHON_PHASE_SCHEDULE[week]
            candidates = build_plan_catalog(week, phase, p)
            if not _mixed(candidates):
                continue
            pool = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            want = [c for c in pool if is_running(c["prescribed_activity_type"]) == (mode == "run")]
            selected = dict(want[0])
            layer = _Spy()
            sim = _oracle(runners, layer)
            wearable = WearableSimulator.generate(p, week_number=week, day_number=1)
            outcomes = sim._play_week(p, week, phase, candidates, selected, wearable)
            assert len(outcomes) == len(candidates) == len(layer.seen)
            out.append((candidates, selected, layer.seen))
    return out


@pytest.mark.parametrize("mode", ["run", "nonrun"])
def test_the_oracle_counterfactual_proposes_no_impossible_session(mode, cohort):
    played = _played(cohort, mode)
    assert played, "the cohort must hold a mixed week, or the test cannot bite"
    plans = [x for _, _, seen in played for x in seen]
    zero_runs = [x for x in plans if is_running(x.proposed_activity_type) and x.proposed_distance_mi <= 0.0]
    dist_nonrun = [x for x in plans if x.proposed_activity_type in NON_RUNNING_ACTIVITIES
                   and x.proposed_distance_mi > 0.0]
    assert not zero_runs and not dist_nonrun, (mode, len(zero_runs), len(dist_nonrun))


@pytest.mark.parametrize("mode", ["run", "nonrun"])
def test_the_oracle_counterfactual_stamps_its_own_class_only(mode, cohort):
    played = _played(cohort, mode)
    assert played
    other_class_days = 0
    for candidates, selected, seen in played:
        for tmpl, plan in zip(candidates, seen):
            assert plan.day_number == tmpl["day_number"]
            a = tmpl["prescribed_activity_type"]
            if a == "rest":
                assert (plan.proposed_activity_type, plan.proposed_rpe_target) == ("rest", tmpl["prescribed_rpe_target"])
            elif is_running(a) == is_running(selected["prescribed_activity_type"]):
                assert (plan.proposed_activity_type, plan.proposed_rpe_target) == \
                    (selected["prescribed_activity_type"], selected["prescribed_rpe_target"]), (mode, tmpl)
            else:
                other_class_days += 1
                assert (plan.proposed_activity_type, plan.proposed_rpe_target) == \
                    (a, tmpl["prescribed_rpe_target"]), (mode, tmpl)
    assert other_class_days > 0, "no day of the other class was played, so T2's second half did not bite"
