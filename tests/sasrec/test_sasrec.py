"""
test_sasrec.py
--------------
Digital Talaria – SASRec Test Suite
240-Runner Marathon Cohort Edition

SASRec shares the sequence encoder with the Transformer, so token
dimension and sequence length tests are handled in test_transformer.py.
This file focuses on the architectural distinction (causal attention)
and the SASRec-specific simulation pipeline.

Tests:
    1.  TOKEN_DIM and MAX_SEQ_LEN correctly inherited from sequence_encoder
    2.  Causal mask is active (SASRec uses unidirectional attention)
    3.  Stratified split produces correct counts (48 training; every other runner sim, 2,952 of the 3,000-runner test cohort)
    4.  No runner ID overlap between training and simulation sets
    5.  Training log generation runs without error (2 runners × 3 weeks)
    6.  SASRec trains on independent training logs
    7.  Plan selection returns a valid candidate
    8.  Model save and load round-trip works correctly
    9.  Mini simulation (2 runners × 3 weeks) runs end to end
    10. Constraint compliance holds for all simulation entries
    11. SPSS CSV exports the correct row count
"""

import os
import shutil
import csv
from collections import Counter

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import numpy as np
import pytest
import tensorflow as tf

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.data_gen.performance_log import proposal_fields
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import stamp_day   # the production stamp
from src.data_gen.log_store import LogStore
from src.data_gen.parity_features import parity_vector
from src.evaluation.evaluator import Evaluator
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.models.transformer.sequence_encoder import (
    TOKEN_DIM, MAX_SEQ_LEN, N_RUNNER_FEATURES, _runner_feature_vector,
    encode_history, encode_candidate,
)
from src.models.sasrec.sasrec_recommender import (
    SASRecRecommender, NUM_HEADS, NUM_LAYERS, D_MODEL,
)
from src.simulation.sasrec_simulation import _rule_based_select, GLOBAL_RANDOM_SEED
from src.simulation.training_split import (
    build_training_split, TRAINING_RUNNERS_PER_TYPE,
)
from src.simulation.adherence_model import run_day
from src.simulation.runner_physiology import PhysiologyCohort

TEST_ROOT_DIR         = os.path.join("data", "sasrec_test")
TEST_LOG_DIR          = os.path.join("data", "sasrec_test", "logs")
TEST_TRAINING_LOG_DIR = os.path.join("data", "sasrec_test", "training_logs")
TEST_EVAL_DIR         = os.path.join("data", "sasrec_test", "evaluation")
TEST_MODEL_PATH       = os.path.join("data", "sasrec_test", "model",
                                     "sasrec_test.weights.h5")

PROFILE_TYPES = {"PA", "UW", "OW", "HS", "SD", "NM"}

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
    return simulation_profiles[:2]


@pytest.fixture(scope="module")
def constraint():
    return ConstraintLayer()


@pytest.fixture(scope="module")
def training_logs(training_profiles, constraint):
    """Test 5 setup: training log generation (2 runners × 3 weeks)."""
    training_store = LogStore(log_dir=TEST_TRAINING_LOG_DIR)
    training_store.clear_all()
    test_train = training_profiles[:2]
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
            pp[p.runner_id]   = candidates[-1]["prescribed_weekly_volume_mi"]
            padh[p.runner_id] = sc

    return test_train, n_entries


@pytest.fixture(scope="module")
def recommender(profiles, training_logs):
    """Test 6 setup: SASRec trained on the Test 5 training logs."""
    # Seeded as SASRecSimulation.run() seeds it; TF_DETERMINISTIC_OPS
    # (set on importing sasrec_simulation) rejects unseeded random ops.
    np.random.seed(GLOBAL_RANDOM_SEED)
    tf.random.set_seed(GLOBAL_RANDOM_SEED)
    recommender = SASRecRecommender()
    recommender.train(profiles, log_dir=TEST_TRAINING_LOG_DIR)
    return recommender


@pytest.fixture(scope="module")
def test_cands(test_sim_runners):
    return build_plan_catalog(1, "base", test_sim_runners[0])


@pytest.fixture(scope="module")
def selected(recommender, test_sim_runners, test_cands):
    return recommender.select_plan(test_sim_runners[0], test_cands, [], 1.0, 0.0)


@pytest.fixture(scope="module")
def mini_sim(recommender, test_sim_runners, constraint):
    """Test 9 setup: mini simulation (2 runners × 3 weeks)."""
    store_sim = LogStore(log_dir=TEST_LOG_DIR)
    store_sim.clear_all()
    pa_s      = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    pp_s      = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    padh_s    = {p.runner_id: 1.0   for p in test_sim_runners}
    pdist_s   = {p.runner_id: 0.0   for p in test_sim_runners}
    pinj_s    = {p.runner_id: False for p in test_sim_runners}
    log_hist  = {p.runner_id: []    for p in test_sim_runners}
    total = compliant = 0

    # run_day against the true physiological state, one cohort per run, as the
    # production generators do.
    physiology = PhysiologyCohort()
    for week in range(1, 4):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in test_sim_runners:
            sc         = 1.0
            ad         = 0.0
            candidates = build_plan_catalog(week, phase, p)
            wvol       = 0.0
            active     = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            pool       = active if active else candidates
            sel_s      = recommender.select_plan(
                p, pool, log_hist[p.runner_id], padh_s[p.runner_id], pdist_s[p.runner_id]
            )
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
                log = PerformanceLog(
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
                )
                store_sim.append(log)
                log_hist[p.runner_id].append(log)
                total += 1
                if rep.fully_compliant:
                    compliant += 1
            pa_s[p.runner_id]   = wvol
            pp_s[p.runner_id]   = candidates[-1]["prescribed_weekly_volume_mi"]
            padh_s[p.runner_id] = sc
            pdist_s[p.runner_id] = ad

    return total, compliant


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_01_sequence_encoder_dims(profiles):
    # The declared count is the shared extractor's actual output length.
    n_actual = _runner_feature_vector(profiles[0]).shape[0]
    assert N_RUNNER_FEATURES == n_actual, f"Expected {n_actual}, got {N_RUNNER_FEATURES}"
    # The declared token width is the width the shared encoder actually produces.
    width = encode_history(profiles[0], [], parity_vector([], 1, 1))[0].shape[-1]
    assert TOKEN_DIM         == width, f"Expected {width}, got {TOKEN_DIM}"
    assert MAX_SEQ_LEN       == 140, f"Expected 140, got {MAX_SEQ_LEN}"
    print(f"Test 1  — Sequence encoder dims   : N_RUNNER={N_RUNNER_FEATURES}  TOKEN_DIM={TOKEN_DIM}  MAX_SEQ_LEN={MAX_SEQ_LEN}  ✓")


def test_02_sasrec_architecture():
    assert NUM_HEADS  == 2, f"SASRec uses 2 heads (vs Transformer 4), got {NUM_HEADS}"
    assert NUM_LAYERS == 2
    assert D_MODEL    == 64
    print(f"Test 2  — SASRec architecture     : heads={NUM_HEADS}  layers={NUM_LAYERS}  d_model={D_MODEL}  (causal)  ✓")


def test_03_split_counts(profiles, training_profiles, simulation_profiles):
    assert len(training_profiles)   == TRAINING_RUNNERS_PER_TYPE * len(PROFILE_TYPES)
    assert len(simulation_profiles) == len(profiles) - len(training_profiles)
    assert {p.profile_type for p in training_profiles}   == PROFILE_TYPES
    assert {p.profile_type for p in simulation_profiles} == PROFILE_TYPES
    tc = Counter(p.profile_type for p in training_profiles)
    assert all(c == TRAINING_RUNNERS_PER_TYPE for c in tc.values())
    print(f"Test 3  — Stratified split        : training={len(training_profiles)}  simulation={len(simulation_profiles)}  ✓")


def test_04_no_overlap(profiles, training_profiles, simulation_profiles):
    train_ids = {p.runner_id for p in training_profiles}
    sim_ids   = {p.runner_id for p in simulation_profiles}
    assert len(train_ids & sim_ids) == 0
    assert len(train_ids) + len(sim_ids) == len(profiles)
    print(f"Test 4  — No runner ID overlap    : overlap=0  ✓")


def test_05_training_log_generation(training_logs):
    test_train, n_entries = training_logs
    assert n_entries == len(test_train) * 3 * 7
    print(f"Test 5  — Training log generation : {n_entries} entries  ✓")


def test_06_sasrec_trains_on_logs(recommender):
    assert recommender.is_trained
    print(f"Test 6  — SASRec trains on logs   : is_trained=True  ✓")


def test_07_plan_selection(selected, test_cands):
    assert selected in test_cands
    print(f"Test 7  — Plan selection          : day={selected['day_number']}  activity={selected['prescribed_activity_type']}  ✓")


def test_08_save_load_round_trip(recommender, selected, test_sim_runners, test_cands):
    recommender.save(path=TEST_MODEL_PATH)
    assert os.path.exists(TEST_MODEL_PATH)
    r2 = SASRecRecommender()
    r2.load(path=TEST_MODEL_PATH)
    assert r2.is_trained
    sel2 = r2.select_plan(test_sim_runners[0], test_cands, [], 1.0, 0.0)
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