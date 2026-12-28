"""The class-preserving stamp, the gate and the strength-day abstention rule.

- T1, T2: every driver's week loop, with selection stubbed to force a running pick and then a non-running pick, on base
  weeks whose catalog holds both classes. No logged entry is a running type at 0.0 mi or a non-running type carrying
  distance (T1); every non-rest day of the pick's class carries the pick, and every day of the other class keeps its
  catalog activity and RPE target (T2).
- T3: stamp_day is the identity on a one-candidate pool, so the training-log generators' path is unchanged.
- T4: the gate (G), at both sites: on an RPE tie between cross_train (first in pool order) and easy_run, the routed
  pick is the running one.
- T8: an executed strength day (0.0 mi, its own duration) is not an abstention.

The week-loop construction is that of tests/test_proposal_fields.py, reused by import.
"""
from __future__ import annotations

import os

import pytest

from src.data_gen.log_store import LogStore
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.training_load import NON_RUNNING_ACTIVITIES, is_running
from src.simulation import run_world
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed

import tests.test_proposal_fields as proposal_tests

cohort = proposal_tests.cohort   # the module-scoped fixture, reused

LOOP_WEEKS = range(1, 4)      # base phase: the template holds cross_train and strength_train days


def _forced(pool, mode):
    want = [c for c in pool if is_running(c["prescribed_activity_type"]) == (mode == "run")]
    return want[0] if want else pool[0]


def _loop(name, mode, cohort, tmp_path, monkeypatch):
    from src.constraints.constraint_layer import ConstraintLayer
    monkeypatch.chdir(tmp_path)
    picks = {}

    def stub_select(*args, **kwargs):
        profile = kwargs.get("profile", args[0] if args else None)
        pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
        pick = _forced(pool, mode)
        picks[(profile.runner_id, pool[0]["week_number"])] = dict(pick)
        return pick

    mod_name, cls_name = proposal_tests.DRIVERS[name]
    module = proposal_tests._mod(mod_name)
    layer = module.NoConstraintLayer() if name == "TFN-no-constraint" else ConstraintLayer()
    runners = cohort[:4]
    store = LogStore(log_dir=os.path.join("loop_logs", name, mode))
    rec = type("Stub", (), {"select_plan": staticmethod(stub_select), "config": None})()
    sim = proposal_tests._made(getattr(module, cls_name), constraint=layer, _constraint=layer, store=store, _store=store,
                     recommender=rec, _recommender=rec, label=name, config=None, world=run_world.DEFAULT,
                     _physiology=PhysiologyCohort(world=run_world.DEFAULT),
                     _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                     _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                     _prev_adherence={p.runner_id: 1.0 for p in runners},
                     _last_distance={p.runner_id: 0.0 for p in runners},
                     _rec_adherence={p.runner_id: 1.0 for p in runners},   # the recommender's carry
                     _injury_flags={p.runner_id: False for p in runners},
                     _log_history={p.runner_id: [] for p in runners})
    if name == "two_tower":
        sim._select_plan = stub_select
    if name in proposal_tests.OWN_SELECTION:
        def own(p, week, phase, candidates, pool, wearable):
            pick = _forced(pool, mode)
            picks[(p.runner_id, week)] = dict(pick)
            return pick, None
        sim._select_plan = own
    with replicate_seed(42), store.buffered():
        for week in LOOP_WEEKS:
            if name == "TFN-no-fitness":
                sim._run_week(runners, [module._zero_fitness_features(p) for p in runners], week,
                              MARATHON_PHASE_SCHEDULE[week])
            else:
                sim._run_week(runners, week, MARATHON_PHASE_SCHEDULE[week])
    entries = [e for es in store.load_all_runners().values() for e in es]
    catalog = {(p.runner_id, w): build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                 for p in runners for w in LOOP_WEEKS}
    return entries, picks, catalog


def _mixed_weeks(catalog):
    return {k for k, cands in catalog.items()
            if any(is_running(c["prescribed_activity_type"]) for c in cands)
            and any(c["prescribed_activity_type"] in NON_RUNNING_ACTIVITIES for c in cands)}


@pytest.mark.parametrize("mode", ["run", "nonrun"])
@pytest.mark.parametrize("name", list(proposal_tests.DRIVERS))
def test_no_logged_session_crosses_the_running_boundary(name, mode, cohort, tmp_path, monkeypatch):
    entries, picks, catalog = _loop(name, mode, cohort, tmp_path, monkeypatch)
    assert _mixed_weeks(catalog), "the cohort must hold a mixed week, or the test cannot bite"
    zero_runs = [e for e in entries if is_running(e.proposed_activity_type) and e.proposed_distance_mi <= 0.0]
    dist_nonrun = [e for e in entries if e.proposed_activity_type in NON_RUNNING_ACTIVITIES
                   and e.proposed_distance_mi > 0.0]
    assert not zero_runs and not dist_nonrun, (name, mode, len(zero_runs), len(dist_nonrun))


@pytest.mark.parametrize("mode", ["run", "nonrun"])
@pytest.mark.parametrize("name", list(proposal_tests.DRIVERS))
def test_the_pick_lands_on_its_own_class_only(name, mode, cohort, tmp_path, monkeypatch):
    entries, picks, catalog = _loop(name, mode, cohort, tmp_path, monkeypatch)
    assert entries
    for e in entries:
        tmpl = catalog[(e.runner_id, e.week_number)][e.day_number - 1]
        a = tmpl["prescribed_activity_type"]
        if a == "rest":
            continue
        pick = picks[(e.runner_id, e.week_number)]
        if is_running(a) == is_running(pick["prescribed_activity_type"]):
            assert (e.proposed_activity_type, e.proposed_rpe_target) == \
                (pick["prescribed_activity_type"], pick["prescribed_rpe_target"]), (name, mode)
        else:
            assert (e.proposed_activity_type, e.proposed_rpe_target) == \
                (a, tmpl["prescribed_rpe_target"]), (name, mode, e.week_number, e.day_number)


def test_the_stamp_is_the_identity_on_a_one_candidate_pool(cohort):
    from src.simulation.harness_action_space import stamp_day
    n = 0
    for p in cohort:
        for w in range(1, 21):
            for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p):
                assert stamp_day(c, c) == c
                n += 1
    assert n == len(cohort) * 20 * 7


def _tied_pool():
    base = {"week_number": 2, "day_number": 1, "training_phase": "base", "prescribed_distance_mi": 0.0,
            "prescribed_duration_min": 45.0, "prescribed_weekly_volume_mi": 20.0, "weekly_volume_at_entry_mi": 0.0}
    return [dict(base, prescribed_activity_type="cross_train", prescribed_rpe_target=5),
            dict(base, day_number=3, prescribed_activity_type="easy_run", prescribed_rpe_target=5,
                 prescribed_distance_mi=4.0, prescribed_duration_min=40.0),
            dict(base, day_number=4, prescribed_activity_type="long_run", prescribed_rpe_target=6,
                 prescribed_distance_mi=4.0, prescribed_duration_min=40.0)]


def test_the_gate_takes_the_running_candidate_on_a_tie(cohort, monkeypatch):
    """G at TFNRecommender's gate (tfn_recommender.py)."""
    from src.models.tfn import tfn_recommender as tr
    monkeypatch.setattr(tr, "gate_routes", lambda anomaly: True)
    rec = object.__new__(tr.TFNRecommender)
    rec.config = tr.TFNConfig.tfn()
    rec._trained = True
    rec.contraindication_engine = None
    rec.anomaly_detector = type("A", (), {"detect": staticmethod(lambda **k: None)})()
    rec.load_ratio_rules_act = False
    rec._build_runner_context = lambda *a, **k: None
    pool = _tied_pool()
    assert pool[0]["prescribed_activity_type"] == "cross_train" and \
        pool[0]["prescribed_rpe_target"] == pool[1]["prescribed_rpe_target"]   # the tie, cross_train first
    pick = rec.select_plan(cohort[0], pool, [], 1.0, None)
    assert pick["prescribed_activity_type"] == "easy_run", pick["prescribed_activity_type"]


def test_the_no_physio_gate_takes_the_running_candidate_on_a_tie(cohort, monkeypatch):
    """G at TFNNoPhysioRecommender's gate (tfn_no_physio_simulation.py), the second gate site."""
    from src.simulation import tfn_no_physio_simulation as np_sim
    monkeypatch.setattr(np_sim, "gate_routes", lambda anomaly: True)
    rec = object.__new__(np_sim.TFNNoPhysioRecommender)
    rec._trained = True
    rec._contraindication_engine = None
    rec._anomaly_detector = type("A", (), {"detect": staticmethod(lambda **k: None)})()
    rec.load_ratio_rules_act = False
    rec._build_runner_context = lambda *a, **k: None
    pick = rec.select_plan(cohort[0], _tied_pool(), [], 1.0, None)
    assert pick["prescribed_activity_type"] == "easy_run", pick["prescribed_activity_type"]


def test_an_executed_strength_day_is_not_an_abstention():
    from src.evaluation.evaluator import Evaluator
    log = PerformanceLog(
        runner_id="r0", week_number=1, day_number=6, training_phase="base",
        prescribed_activity_type="strength_train", prescribed_distance_mi=0.0, prescribed_duration_min=45.0,
        prescribed_rpe_target=6, prescribed_weekly_volume_mi=20.0, weekly_volume_at_entry_mi=10.0,
        actual_distance_mi=0.0, actual_duration_min=36.0, actual_rpe_reported=6, adherence_status="partial",
        adherence_score=0.8, progressive_overload_compliant=True, periodization_compliant=True,
        ten_percent_rule_compliant=True,
        **{f: v for f, v in (("proposed_activity_type", "strength_train"), ("proposed_distance_mi", 0.0),
                             ("proposed_duration_min", 45.0), ("proposed_rpe_target", 6),
                             ("proposed_weekly_volume_mi", 20.0))})
    skipped = PerformanceLog(**{**log.__dict__, "day_number": 7, "actual_duration_min": 0.0,
                                "adherence_status": "skipped", "adherence_score": 0.0})
    ev = object.__new__(Evaluator)
    assert ev._metrics_from_logs([log])["disruption_abstention"] == 0
    assert ev._metrics_from_logs([log, skipped])["disruption_abstention"] == 1   # nothing executed still counts
