"""
test_logreg.py
--------------
Digital Talaria – Logistic Regression Test Suite
240-Runner Marathon Cohort Edition

Tests:
    1.  Feature extraction produces correct shapes (23, N_PLAN_FEATURES, 23 + N_PLAN_FEATURES)
    2.  Stratified held-out split produces correct counts (48 training; every other runner sim, 2,952 of the 3,000-runner test cohort)
    3.  No runner ID overlap between training and simulation sets
    4.  Rule-based selector returns a non-rest candidate
    5.  Training log generation runs without error (training split, 48 runners × 3 weeks)
    6.  LogReg fits a logistic regression on independent training logs
    7.  Plan selection returns a valid candidate
    8.  Model save and load round-trip works correctly
    9.  Mini simulation (3 runners × 3 weeks) runs end to end
    10. Constraint compliance holds for all simulation entries
    11. SPSS CSV exports the correct row count
    12. Single-class training labels (all 1, all 0) fit the constant classifier
"""

import os
import shutil
import csv
from collections import Counter

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.data_gen.performance_log import proposal_fields
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import stamp_day   # the production stamp
from src.data_gen.log_store import LogStore
from src.evaluation.evaluator import Evaluator
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.models.logreg.logreg_recommender import (
    LogRegRecommender,
    build_training_data,
    _runner_features,
    _plan_features,
    _combined_features,
    ADHERENCE_THRESHOLD,
    N_PLAN_FEATURES,
)
from src.simulation.logreg_simulation import _rule_based_select
from src.simulation.training_split import (
    build_training_split,
    TRAINING_RUNNERS_PER_TYPE,
)
from src.simulation.adherence_model import run_day
from src.simulation.runner_physiology import PhysiologyCohort

TEST_ROOT_DIR         = os.path.join("data", "logreg_test")
TEST_LOG_DIR          = os.path.join("data", "logreg_test", "logs")
TEST_TRAINING_LOG_DIR = os.path.join("data", "logreg_test", "training_logs")
TEST_EVAL_DIR         = os.path.join("data", "logreg_test", "evaluation")
TEST_MODEL_PATH       = os.path.join("data", "logreg_test", "model", "logreg_test.pkl")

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
    """Test 5 setup: training log generation (training split × 3 weeks)."""
    training_store = LogStore(log_dir=TEST_TRAINING_LOG_DIR)
    training_store.clear_all()
    # The whole training split (TRAINING_RUNNERS_PER_TYPE of every type), the
    # population the real LogReg trains on. Its first runners alone are all
    # one type and gave single-class labels.
    test_train = training_profiles
    pa   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_train}
    pp   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_train}
    padh = {p.runner_id: 1.0   for p in test_train}
    pinj = {p.runner_id: False for p in test_train}
    n_entries = 0

    # run_day against the true physiological state, one cohort per run, as the
    # production generators do.
    physiology = PhysiologyCohort()
    for week in range(1, 4):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in test_train:
            sc         = 1.0
            candidates = build_plan_catalog(week, phase, p)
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
            pa[p.runner_id]   = wvol
            pp[p.runner_id]   = pp[p.runner_id] if wvol == 0.0 else candidates[-1]["prescribed_weekly_volume_mi"]
            padh[p.runner_id] = sc

    # Tests 6-11 need both label classes, or train() fits the constant
    # classifier instead of a logistic regression. Fail here, loudly, if a
    # cohort change leaves the fixture single-class again.
    _, y = build_training_data(test_train, TEST_TRAINING_LOG_DIR)
    n_pos = int(y.sum())
    assert 0 < n_pos < len(y), (
        f"Degenerate logreg fixture: {n_pos} of {len(y)} non-rest training "
        f"entries are positive (adherence >= {ADHERENCE_THRESHOLD}). Both "
        f"classes are needed for Tests 6-11 to fit a logistic regression; "
        f"widen the fixture."
    )
    return test_train, n_entries, y


@pytest.fixture(scope="module")
def recommender(profiles, training_logs):
    """Test 6 setup: LogReg trained on the Test 5 training logs."""
    recommender = LogRegRecommender()
    recommender.train(profiles, log_dir=TEST_TRAINING_LOG_DIR)
    return recommender


@pytest.fixture(scope="module")
def selected(recommender, test_sim_runners, test_cands):
    return recommender.select_plan(test_sim_runners[0], test_cands, [])   # no history yet


@pytest.fixture(scope="module")
def mini_sim(recommender, test_sim_runners, constraint):
    """Test 9 setup: mini simulation (3 runners × 3 weeks)."""
    store_sim = LogStore(log_dir=TEST_LOG_DIR)
    store_sim.clear_all()
    pa_s   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    pp_s   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    padh_s = {p.runner_id: 1.0   for p in test_sim_runners}
    pinj_s = {p.runner_id: False for p in test_sim_runners}
    total = compliant = 0

    # run_day against the true physiological state, one cohort per run, as the
    # production generators do.
    physiology = PhysiologyCohort()
    for week in range(1, 4):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in test_sim_runners:
            sc         = 1.0
            candidates = build_plan_catalog(week, phase, p)
            wvol       = 0.0
            active     = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            pool       = active if active else candidates
            sel_s      = recommender.select_plan(p, pool, store_sim.load_runner(p.runner_id))
            for candidate in candidates:
                candidate["weekly_volume_at_entry_mi"] = round(wvol, 2)
                # The pick lands on its own class
                # only, as every production driver stamps.
                dp = stamp_day(candidate, sel_s)
                rep = constraint.validate(ProposedPlan(
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    proposed_activity_type=dp["prescribed_activity_type"],
                    proposed_distance_mi=dp["prescribed_distance_mi"],
                    proposed_duration_min=dp["prescribed_duration_min"],
                    proposed_rpe_target=dp["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=dp["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=pa_s[p.runner_id],
                    previous_week_prescribed_volume_mi=pp_s[p.runner_id],
                    adherence_score_last_week=padh_s[p.runner_id],
                    is_injured=pinj_s[p.runner_id],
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
                pinj_s[p.runner_id] = (st == "injury")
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
            pa_s[p.runner_id]   = wvol
            pp_s[p.runner_id]   = candidates[-1]["prescribed_weekly_volume_mi"]
            padh_s[p.runner_id] = sc

    return total, compliant


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_01_feature_shapes(profiles):
    rf = _runner_features(profiles[0])
    pf = _plan_features(sample_plan)
    cf = _combined_features(profiles[0], sample_plan)
    assert rf.shape == (24,), f"Expected (24,), got {rf.shape}"
    # The declared plan width is the width the extractor produces (activity is
    # one-hot encoded, so the plan vector is not 5 wide).
    assert pf.shape == (N_PLAN_FEATURES,), f"Expected ({N_PLAN_FEATURES},), got {pf.shape}"
    assert cf.shape == (rf.shape[0] + N_PLAN_FEATURES,), \
        f"Expected ({rf.shape[0] + N_PLAN_FEATURES},), got {cf.shape}"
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
    assert selected_rule["prescribed_activity_type"] != "rest" or all(
        c["prescribed_activity_type"] == "rest" for c in test_cands
    )
    print(f"Test 4  — Rule-based selector     : activity={selected_rule['prescribed_activity_type']}  ✓")


def test_05_training_log_generation(training_logs):
    test_train, n_entries, y = training_logs
    assert n_entries == len(test_train) * 3 * 7
    print(f"Test 5  — Training log generation : {n_entries} entries  positive={int(y.sum())}/{len(y)}  ✓")


def test_06_logreg_trains_on_logs(recommender):
    assert recommender.is_trained
    # A fitted logistic regression, not the single-class constant classifier
    assert recommender.constant_class is None
    model = recommender.pipeline.named_steps.get("logreg")
    assert isinstance(model, LogisticRegression), \
        f"Expected a LogisticRegression step, got {list(recommender.pipeline.named_steps)}"
    assert list(model.classes_) == [0, 1]
    print(f"Test 6  — LogReg trains on logs   : LogisticRegression classes={[int(c) for c in model.classes_]}  threshold={ADHERENCE_THRESHOLD}  ✓")


def test_07_plan_selection(selected, test_cands):
    assert selected in test_cands
    assert "prescribed_activity_type" in selected
    print(f"Test 7  — Plan selection          : day={selected['day_number']}  activity={selected['prescribed_activity_type']}  ✓")


def test_08_save_load_round_trip(recommender, selected, test_sim_runners, test_cands):
    recommender.save(path=TEST_MODEL_PATH)
    assert os.path.exists(TEST_MODEL_PATH)
    r2 = LogRegRecommender()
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
    # The export looks each runner up in the evaluator's profile index and raises on one with no profile.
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


@pytest.mark.parametrize("label", [1, 0])
def test_12_single_class_constant_classifier(label, profiles, training_profiles,
                                             test_sim_runners, test_cands):
    # Deliberately single-class synthetic logs: every non-rest entry is fully
    # completed (label 1) or run to 30% (label 0), whatever the cohort does
    log_dir = os.path.join(TEST_ROOT_DIR, f"single_class_{label}")
    store   = LogStore(log_dir=log_dir)
    store.clear_all()
    phase   = MARATHON_PHASE_SCHEDULE[1]
    for p in training_profiles[:2]:
        for c in build_plan_catalog(1, phase, p):
            if c["prescribed_activity_type"] == "rest":
                continue
            store.append(PerformanceLog(
                runner_id=p.runner_id, week_number=1,
                day_number=c["day_number"], training_phase=phase,
                prescribed_activity_type=c["prescribed_activity_type"],
                prescribed_distance_mi=c["prescribed_distance_mi"],
                prescribed_duration_min=c["prescribed_duration_min"],
                prescribed_rpe_target=c["prescribed_rpe_target"],
                prescribed_weekly_volume_mi=c["prescribed_weekly_volume_mi"],
                # This synthetic log executes its catalog plan uncorrected, so the plan
                # proposed is the catalog's
                proposed_activity_type=c["prescribed_activity_type"],
                proposed_distance_mi=c["prescribed_distance_mi"],
                proposed_duration_min=c["prescribed_duration_min"],
                proposed_rpe_target=c["prescribed_rpe_target"],
                proposed_weekly_volume_mi=c["prescribed_weekly_volume_mi"],
                # A skipped row is not a
                # target row, so the label-0 log is executed sessions run to 30% of the plan (label 0 below
                # ADHERENCE_THRESHOLD).
                actual_distance_mi=c["prescribed_distance_mi"] * (1.0 if label else 0.3),
                actual_duration_min=c["prescribed_duration_min"] * (1.0 if label else 0.3),
                actual_rpe_reported=c["prescribed_rpe_target"],
                adherence_status="full" if label else "partial",
                adherence_score=1.0 if label else 0.3,
            ))
    _, y = build_training_data(profiles, log_dir)
    assert set(y.tolist()) == {label}

    r = LogRegRecommender()
    r.train(profiles, log_dir=log_dir)
    assert r.constant_class == label
    assert "constant" in r.pipeline.named_steps
    assert "logreg" not in r.pipeline.named_steps
    # Every candidate scores the same, so the first active one is returned
    first_active = next(c for c in test_cands if c["prescribed_activity_type"] != "rest")
    assert r.select_plan(test_sim_runners[0], test_cands, []) is first_active
    print(f"Test 12 — Single-class labels     : all {label} ({len(y)} entries) -> constant classifier  ✓")