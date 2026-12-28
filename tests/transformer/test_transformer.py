"""
test_transformer.py — Digital Talaria Transformer Test Suite
240-Runner Marathon Cohort Edition
"""

import os, shutil, csv, random
from collections import Counter

import numpy as np
import pytest
import tensorflow as tf

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.data_gen.performance_log import proposal_fields
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.log_store import LogStore
from src.data_gen.parity_features import parity_vector
from src.evaluation.evaluator import Evaluator
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.models.transformer.sequence_encoder import (
    TOKEN_DIM, N_RUNNER_FEATURES, N_PLAN_FEATURES, N_ADHERENCE_FEATURES, N_PARITY_FEATURES,
    MAX_SEQ_LEN, _runner_feature_vector, _plan_feature_vector,
    encode_history, encode_candidate, normalize_sequence,
)
from src.models.transformer.transformer_recommender import TransformerRecommender
from src.simulation.transformer_simulation import _rule_based_select, GLOBAL_RANDOM_SEED
from src.simulation.training_split import (
    build_training_split, TRAINING_RUNNERS_PER_TYPE,
)
from src.simulation.adherence_model import run_day
from src.simulation.runner_physiology import PhysiologyCohort

TEST_ROOT_DIR         = os.path.join("data", "transformer_test")
TEST_LOG_DIR          = os.path.join("data", "transformer_test", "logs")
TEST_TRAINING_LOG_DIR = os.path.join("data", "transformer_test", "training_logs")
TEST_EVAL_DIR         = os.path.join("data", "transformer_test", "evaluation")
TEST_MODEL_PATH       = os.path.join("data", "transformer_test", "model",
                                     "transformer_test.weights.h5")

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
def empty_history(profiles):
    """Test 4 setup: encode_history on an empty log; seq is reused by Test 6."""
    return encode_history(profiles[0], [], parity_vector([], 1, 1))


@pytest.fixture(scope="module")
def cands(test_sim_runners):
    return build_plan_catalog(1, "base", test_sim_runners[0])


@pytest.fixture(scope="module")
def training_logs(training_profiles, constraint):
    """Test 9 setup: training log generation (2 runners × 2 weeks)."""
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
    for week in range(1, 3):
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
    """Test 10 setup: Transformer trained on the Test 9 training logs."""
    # Seeded as TransformerSimulation.run() seeds it; TF_DETERMINISTIC_OPS
    # (set on importing transformer_simulation) rejects unseeded random ops.
    np.random.seed(GLOBAL_RANDOM_SEED)
    tf.random.set_seed(GLOBAL_RANDOM_SEED)
    recommender = TransformerRecommender()
    recommender.train(profiles, log_dir=TEST_TRAINING_LOG_DIR)
    return recommender


@pytest.fixture(scope="module")
def selected(recommender, test_sim_runners, cands):
    return recommender.select_plan(
        test_sim_runners[0], cands, [], 1.0, 0.0
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_01_token_dim(profiles):
    assert TOKEN_DIM == N_RUNNER_FEATURES + N_PLAN_FEATURES + N_ADHERENCE_FEATURES + N_PARITY_FEATURES
    # The declared count is the extractor's actual output length.
    assert N_RUNNER_FEATURES == _runner_feature_vector(profiles[0]).shape[0]
    # The declared token width is the width the encoder actually produces.
    assert TOKEN_DIM == encode_history(profiles[0], [], parity_vector([], 1, 1))[0].shape[-1]
    assert MAX_SEQ_LEN == 140
    print(f"Test 1  — TOKEN_DIM               : {TOKEN_DIM}  "
          f"({N_RUNNER_FEATURES}+{N_PLAN_FEATURES}+{N_ADHERENCE_FEATURES}={TOKEN_DIM})  ✓")


def test_02_runner_feature_vector_shape(profiles):
    rf = _runner_feature_vector(profiles[0])
    assert rf.shape == (N_RUNNER_FEATURES,), f"Expected ({N_RUNNER_FEATURES},), got {rf.shape}"
    print(f"Test 2  — Runner feature vector   : {rf.shape}  ✓")


def test_03_plan_feature_vector_shape():
    sample_plan = {
        "week_number": 1, "day_number": 1, "training_phase": "base",
        "prescribed_activity_type": "easy_run", "prescribed_distance_mi": 8.0,
        "prescribed_duration_min": 80.0, "prescribed_rpe_target": 5,
        "prescribed_weekly_volume_mi": 45.0, "weekly_volume_at_entry_mi": 0.0,
    }
    pf = _plan_feature_vector(sample_plan)
    assert pf.shape == (N_PLAN_FEATURES,)
    print(f"Test 3  — Plan feature vector     : {pf.shape}  ✓")


def test_04_encode_history_empty(empty_history):
    seq, mask = empty_history
    assert seq.shape  == (MAX_SEQ_LEN, TOKEN_DIM)
    assert mask.shape == (MAX_SEQ_LEN,)
    print(f"Test 4  — encode_history (empty)  : seq={seq.shape}  mask={mask.shape}  ✓")


def test_05_encode_candidate_shape(profiles, cands):
    token = encode_candidate(profiles[0], cands[0], 0.85, 5.0, parity_vector([], cands[0]["week_number"], 1))
    assert token.shape == (TOKEN_DIM,)
    print(f"Test 5  — encode_candidate        : {token.shape}  ✓")


def test_06_normalize_sequence(empty_history):
    seq, mask = empty_history
    # The call takes the three arguments of the signature;
    # identity statistics, since only the shape is asserted here
    stats = {"mean": np.zeros(TOKEN_DIM), "sd": np.ones(TOKEN_DIM), "zero_variance": [],
             "history_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)},   # no bound, stated
             "candidate_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}}
    norm = normalize_sequence(seq, mask, stats)
    assert norm.shape == (MAX_SEQ_LEN, TOKEN_DIM)
    print(f"Test 6  — normalize_sequence      : {norm.shape}  ✓")


def test_07_split_counts(profiles, training_profiles, simulation_profiles):
    assert len(training_profiles)   == TRAINING_RUNNERS_PER_TYPE * len(PROFILE_TYPES)
    assert len(simulation_profiles) == len(profiles) - len(training_profiles)
    assert {p.profile_type for p in training_profiles}   == PROFILE_TYPES
    assert {p.profile_type for p in simulation_profiles} == PROFILE_TYPES
    tc = Counter(p.profile_type for p in training_profiles)
    assert all(c == TRAINING_RUNNERS_PER_TYPE for c in tc.values())
    print(f"Test 7  — Stratified split        : training={len(training_profiles)}  simulation={len(simulation_profiles)}  ✓")


def test_08_no_overlap(training_profiles, simulation_profiles):
    train_ids = {p.runner_id for p in training_profiles}
    sim_ids   = {p.runner_id for p in simulation_profiles}
    assert len(train_ids & sim_ids) == 0
    print(f"Test 8  — No runner ID overlap    : overlap=0  ✓")


def test_09_training_log_generation(training_logs):
    test_train, n_entries = training_logs
    assert n_entries == len(test_train) * 2 * 7
    print(f"Test 9  — Training log generation : {n_entries} entries  ✓")


def test_10_transformer_trains(recommender):
    assert recommender.is_trained
    print(f"Test 10 — Transformer trains      : is_trained=True  ✓")


def test_11_plan_selection(selected, cands):
    assert selected in cands
    print(f"Test 11 — Plan selection          : day={selected['day_number']}  activity={selected['prescribed_activity_type']}  ✓")


def test_12_save_load_round_trip(recommender, selected, test_sim_runners, cands):
    recommender.save(path=TEST_MODEL_PATH)
    r2 = TransformerRecommender()
    r2.load(path=TEST_MODEL_PATH)
    assert r2.is_trained
    sel2 = r2.select_plan(test_sim_runners[0], cands, [], 1.0, 0.0)
    assert sel2["day_number"] == selected["day_number"]
    print(f"Test 12 — Save / load round-trip  : consistent  ✓")