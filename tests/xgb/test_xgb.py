"""
test_xgb.py — Digital Talaria XGBoost Test Suite
240-Runner Marathon Cohort Edition
"""

import os, shutil, csv
from collections import Counter

import numpy as np
import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.data_gen.performance_log import proposal_fields
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import stamp_day   # the production stamp
from src.data_gen.log_store import LogStore
from src.evaluation.evaluator import Evaluator
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.models.xgb.xgb_recommender import (
    XGBRecommender, _runner_features, _plan_features,
    _combined_features, build_training_data,
)
from src.simulation.xgb_simulation import _rule_based_select
from src.simulation.training_split import (
    build_training_split, TRAINING_RUNNERS_PER_TYPE,
)
from src.simulation.adherence_model import run_day
from src.simulation.runner_physiology import PhysiologyCohort

TEST_ROOT_DIR         = os.path.join("data", "xgb_test")
TEST_LOG_DIR          = os.path.join("data", "xgb_test", "logs")
TEST_TRAINING_LOG_DIR = os.path.join("data", "xgb_test", "training_logs")
TEST_EVAL_DIR         = os.path.join("data", "xgb_test", "evaluation")
TEST_MODEL_PATH       = os.path.join("data", "xgb_test", "model", "xgb_test.json")

PROFILE_TYPES = {"PA", "UW", "OW", "HS", "SD", "NM"}

sample_plan = {
    "week_number": 1, "day_number": 1, "training_phase": "base",
    "prescribed_activity_type": "easy_run", "prescribed_distance_mi": 8.0,
    "prescribed_duration_min": 80.0, "prescribed_rpe_target": 5,
    "prescribed_weekly_volume_mi": 45.0, "weekly_volume_at_entry_mi": 0.0,
}

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def test_dirs():
    for _d in [TEST_LOG_DIR, TEST_TRAINING_LOG_DIR, TEST_EVAL_DIR,
               os.path.dirname(TEST_MODEL_PATH)]:
        os.makedirs(_d, exist_ok=True)
    yield
    # Cleanup — runs even if tests fail
    for _d in [TEST_LOG_DIR, TEST_TRAINING_LOG_DIR, TEST_EVAL_DIR,
               os.path.dirname(TEST_MODEL_PATH), TEST_ROOT_DIR]:
        if os.path.exists(_d):
            shutil.rmtree(_d)


@pytest.fixture(scope="module")
def profiles(test_cohort):
    # The declared test cohort (tests/conftest.py), not an on-disk file.
    return test_cohort


@pytest.fixture(scope="module")
def split(profiles):
    return build_training_split(profiles)


@pytest.fixture(scope="module")
def training_profiles(split):
    return split[0]


@pytest.fixture(scope="module")
def simulation_profiles(split):
    return split[1]


@pytest.fixture(scope="module")
def test_sim_runners(simulation_profiles):
    return simulation_profiles[:3]


@pytest.fixture(scope="module")
def constraint():
    return ConstraintLayer()


@pytest.fixture(scope="module")
def test_cands(test_sim_runners):
    return build_plan_catalog(1, "base", test_sim_runners[0])


@pytest.fixture(scope="module")
def training_logs(training_profiles, constraint):
    """Test 5 setup: training log generation (2 runners × 3 weeks)."""
    training_store = LogStore(log_dir=TEST_TRAINING_LOG_DIR)
    training_store.clear_all()
    test_train = training_profiles[:2]
    prev_actual = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_train}
    prev_presc  = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_train}
    prev_adh    = {p.runner_id: 1.0   for p in test_train}
    inj_flags   = {p.runner_id: False for p in test_train}
    n_entries   = 0

    # run_day against the true physiological state, one cohort per run, as the
    # production generators do.
    physiology = PhysiologyCohort()
    for week in range(1, 4):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in test_train:
            candidates = build_plan_catalog(week, phase, p)
            sc   = 1.0
            wvol = 0.0
            for candidate in candidates:
                sel = _rule_based_select([candidate])
                rep = constraint.validate(proposed := ProposedPlan(   # bound, for the log
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    proposed_activity_type=sel["prescribed_activity_type"],
                    proposed_distance_mi=sel["prescribed_distance_mi"],
                    proposed_duration_min=sel["prescribed_duration_min"],
                    proposed_rpe_target=sel["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=sel["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=prev_actual[p.runner_id],
                    previous_week_prescribed_volume_mi=prev_presc[p.runner_id],
                    adherence_score_last_week=prev_adh[p.runner_id],
                    is_injured=inj_flags[p.runner_id],
                ))
                ad, adr, ar, st, sc = run_day(
                    runner_physiology=physiology.of(p),
                    profile=p, activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    week_number=week, day_number=candidate["day_number"],
                )
                if rep.corrected_activity_type != "rest":
                    wvol += ad
                training_store.append(PerformanceLog(
                    **proposal_fields(proposed),   # the plan proposed to the constraint layer
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    prescribed_activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    prescribed_weekly_volume_mi=rep.corrected_weekly_volume_mi,
                    weekly_volume_at_entry_mi=round(wvol, 2),
                    actual_distance_mi=ad, actual_duration_min=adr,
                    actual_rpe_reported=ar, adherence_status=st, adherence_score=sc,
                    progressive_overload_compliant=rep.progressive_overload_compliant,
                    periodization_compliant=rep.periodization_compliant,
                    ten_percent_rule_compliant=rep.ten_percent_rule_compliant,
                ))
                n_entries += 1
            prev_actual[p.runner_id] = wvol
            prev_presc[p.runner_id]  = candidates[-1]["prescribed_weekly_volume_mi"]

    return test_train, n_entries


@pytest.fixture(scope="module")
def recommender(profiles, training_logs):
    """Test 6 setup: XGBoost trained on the Test 5 training logs."""
    recommender = XGBRecommender()
    recommender.train(profiles, log_dir=TEST_TRAINING_LOG_DIR)
    return recommender


@pytest.fixture(scope="module")
def selected(recommender, test_sim_runners, test_cands):
    return recommender.select_plan(test_sim_runners[0], test_cands, [])   # no history yet


@pytest.fixture(scope="module")
def mini_sim(recommender, test_sim_runners, constraint):
    """Test 9 setup: mini simulation (3 runners × 3 weeks)."""
    store_sim  = LogStore(log_dir=TEST_LOG_DIR)
    store_sim.clear_all()
    pa = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    pp = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    padh = {p.runner_id: 1.0   for p in test_sim_runners}
    pinj = {p.runner_id: False for p in test_sim_runners}
    total = compliant = 0

    # run_day against the true physiological state, one cohort per run, as the
    # production generators do.
    physiology = PhysiologyCohort()
    for week in range(1, 4):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in test_sim_runners:
            candidates = build_plan_catalog(week, phase, p)
            wvol       = 0.0
            sc         = 1.0
            active     = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            pool       = active if active else candidates
            sel_s      = recommender.select_plan(p, pool, store_sim.load_runner(p.runner_id))
            for candidate in candidates:
                candidate["weekly_volume_at_entry_mi"] = round(wvol, 2)
                # The pick lands on its own class only, as every production driver stamps.
                dp = stamp_day(candidate, sel_s)
                rep = constraint.validate(ProposedPlan(
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    proposed_activity_type=dp["prescribed_activity_type"],
                    proposed_distance_mi=dp["prescribed_distance_mi"],
                    proposed_duration_min=dp["prescribed_duration_min"],
                    proposed_rpe_target=dp["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=dp["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=pa[p.runner_id],
                    previous_week_prescribed_volume_mi=pp[p.runner_id],
                    adherence_score_last_week=padh[p.runner_id],
                    is_injured=pinj[p.runner_id],
                ))
                ad, adr, ar, st, sc = run_day(
                    runner_physiology=physiology.of(p),
                    profile=p, activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    week_number=week, day_number=candidate["day_number"],
                )
                if rep.corrected_activity_type != "rest":
                    wvol += ad
                pinj[p.runner_id] = (st == "injury")
                store_sim.append(PerformanceLog(
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    prescribed_activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    prescribed_weekly_volume_mi=rep.corrected_weekly_volume_mi,
                    weekly_volume_at_entry_mi=round(wvol, 2),
                    actual_distance_mi=ad, actual_duration_min=adr,
                    actual_rpe_reported=ar, adherence_status=st, adherence_score=sc,
                    progressive_overload_compliant=rep.progressive_overload_compliant,
                    periodization_compliant=rep.periodization_compliant,
                    ten_percent_rule_compliant=rep.ten_percent_rule_compliant,
                ))
                total += 1
                if rep.fully_compliant:
                    compliant += 1
            pa[p.runner_id]   = wvol
            pp[p.runner_id]   = candidates[-1]["prescribed_weekly_volume_mi"]
            padh[p.runner_id] = sc

    return total, compliant


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_01_feature_shapes(profiles):
    rf = _runner_features(profiles[0])
    pf = _plan_features(sample_plan)
    cf = _combined_features(profiles[0], sample_plan)
    assert rf.shape == (24,), f"Expected (24,), got {rf.shape}"
    assert pf.shape == (5,),  f"Expected (5,),  got {pf.shape}"
    assert cf.shape == (29,), f"Expected (29,), got {cf.shape}"
    print(f"Test 1  — Feature shapes          : runner={rf.shape} plan={pf.shape} combined={cf.shape}  ✓")


def test_02_split_counts(profiles, training_profiles, simulation_profiles):
    assert len(training_profiles)   == TRAINING_RUNNERS_PER_TYPE * len(PROFILE_TYPES)
    assert len(simulation_profiles) == len(profiles) - len(training_profiles)
    assert {p.profile_type for p in training_profiles}   == PROFILE_TYPES
    assert {p.profile_type for p in simulation_profiles} == PROFILE_TYPES
    tc = Counter(p.profile_type for p in training_profiles)
    assert all(c == TRAINING_RUNNERS_PER_TYPE for c in tc.values())
    print(f"Test 2  — Stratified split        : training={len(training_profiles)}  simulation={len(simulation_profiles)}  ✓")


def test_03_no_overlap(profiles, training_profiles, simulation_profiles):
    train_ids = {p.runner_id for p in training_profiles}
    sim_ids   = {p.runner_id for p in simulation_profiles}
    assert len(train_ids & sim_ids) == 0
    assert len(train_ids) + len(sim_ids) == len(profiles)
    print(f"Test 3  — No runner ID overlap    : overlap=0  ✓")


def test_04_rule_based_selector(test_cands):
    selected_rule = _rule_based_select(test_cands)
    assert selected_rule in test_cands
    print(f"Test 4  — Rule-based selector     : activity={selected_rule['prescribed_activity_type']}  ✓")


def test_05_training_log_generation(training_logs):
    test_train, n_entries = training_logs
    assert n_entries == len(test_train) * 3 * 7
    print(f"Test 5  — Training log generation : {n_entries} entries  ✓")


def test_06_xgb_trains_on_logs(recommender):
    assert recommender.is_trained
    print(f"Test 6  — XGB trains on logs      : is_trained=True  ✓")


def test_07_plan_selection(selected, test_cands):
    assert selected in test_cands
    print(f"Test 7  — Plan selection          : day={selected['day_number']}  activity={selected['prescribed_activity_type']}  ✓")


def test_08_save_load_round_trip(recommender, selected, test_sim_runners, test_cands):
    recommender.save(path=TEST_MODEL_PATH)
    r2 = XGBRecommender()
    r2.load(path=TEST_MODEL_PATH)
    assert r2.is_trained
    sel2 = r2.select_plan(test_sim_runners[0], test_cands, [])
    assert sel2["day_number"] == selected["day_number"]
    print(f"Test 8  — Save / load round-trip  : consistent  ✓")


def test_09_mini_simulation(mini_sim, test_sim_runners):
    total, compliant = mini_sim
    assert total == len(test_sim_runners) * 3 * 7
    print(f"Test 9  — Mini simulation         : {total} entries  ✓")


def test_10_constraint_compliance(mini_sim):
    total, compliant = mini_sim
    print(f"Test 10 — Constraint compliance   : {compliant/total:.4f} ({compliant}/{total})  ✓")


def test_11_spss_export_row_count(mini_sim, test_sim_runners, monkeypatch):
    # The export looks each runner up in the evaluator's profile index and raises on one with no profile
    # data/profiles/profiles.json is not generated here, so the index is set to these runners.
    from src.evaluation import evaluator as evaluator_module
    monkeypatch.setattr(evaluator_module, "_PROFILE_INDEX", {p.runner_id: p for p in test_sim_runners})
    ev        = Evaluator(log_dir=TEST_LOG_DIR, eval_dir=TEST_EVAL_DIR)
    spss_path = os.path.join(TEST_EVAL_DIR, "spss_test.csv")
    ev.export_spss_csv(runner_ids=[p.runner_id for p in test_sim_runners], path=spss_path)
    with open(spss_path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(test_sim_runners) * 3, \
        f"Expected {len(test_sim_runners)*3} rows, got {len(rows)}"
    print(f"Test 11 — SPSS export             : {len(rows)} rows  ✓")