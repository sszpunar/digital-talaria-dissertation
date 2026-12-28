"""
sequence_encoder.py
-------------------
Digital Talaria -- Transformer Model
Sequence Encoder

Converts a runner's PerformanceLog history into a fixed-length token
sequence suitable for input to the Transformer recommender. Also encodes
candidate plan dicts into single-step tokens for scoring at inference time.

Design rationale:
    Training is inherently sequential -- week 1 influences week 2, which
    influences week 3, and so on. The two-tower model captures this
    implicitly through online weight updates. The Transformer captures it
    explicitly: each prior daily log entry is treated as a token in a
    sequence, and multi-head self-attention learns which prior entries are
    most predictive of adherence for a given runner-plan pairing.

Token structure:
    Each token is a fixed-size float32 vector combining runner context,
    plan prescription, and adherence response for a single day. All tokens
    in a sequence share the same runner context features, allowing the
    attention mechanism to focus on how plan-prescription and adherence
    patterns evolve over time.

    Token dimension (TOKEN_DIM = 55):
        Runner context  (23 features) -- physiological, profile, and race
                                         history attributes
        Plan features   (20 features) -- prescription parameters, activity
                                         one-hot over 12 types
        Adherence signal( 3 features) -- adherence_score, actual_distance_mi,
                                         week_number (normalized position)
        Parity          ( 9 features) -- parity_features at the scored row's
                                         read day, the same in every token
                                         of the sequence

Sequence length:
    MAX_SEQ_LEN = 140 -- full 20-week x 7-day history
    Sequences shorter than MAX_SEQ_LEN are left-padded with zero vectors
    and accompanied by a boolean padding mask so the attention mechanism
    ignores padded positions.

Candidate encoding:
    At inference time, each candidate plan dict is encoded as a single
    token using the runner's current physiological features and the
    plan's prescription parameters. The adherence signal features are
    set to the runner's last observed adherence score and actual distance,
    giving the model a starting context for the recommendation step.

Vocabularies:
    All categorical fields use the same vocabulary constants as the
    XGBoost recommender and two-tower plan tower, ensuring consistent
    encoding across all thirteen models.

References:
    Vaswani et al. (2017)      -- Attention Is All You Need
    Covington et al. (2016)    -- two-tower architecture for recommendation
    Chen & Guestrin (2016)     -- XGBoost feature vocabulary reference
    Daniels (2022)             -- periodization phase structure (ch. 16)
"""

from __future__ import annotations

import os
# The start-up settings are declared in one place (src/models/keras_startup.py) and load before TensorFlow.
from src.models import keras_startup  # noqa: E402
keras_startup.configure()
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import numpy as np
import tensorflow as tf
from typing import Iterable, List, Optional, Tuple

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.profile_loader import require_profiles
from src.data_gen.wearable_data import WearableData
from src.data_gen.performance_log import PerformanceLog, VALID_ACTIVITY_TYPES, proposed_plan
from src.data_gen.validation_runners import validation_runners
from src.data_gen import near_zero_variance as nzv
from src.models import input_range as ir

# ---------------------------------------------------------------------------
# Token dimensions
# ---------------------------------------------------------------------------

# Runner context features -- matches XGBoost _runner_features() exactly.
# Includes all five marathon performance fields with 0.0 sentinels for
# nullable prior race times.
#   age, bmi, resting_hr_bpm, vo2_proxy, sleep_hours_avg,
#   sleep_quality_1to5, stress_level_1to5, biomech_strength_1to5,
#   flexibility_1to5, joint_mobility_1to5, weekly_mileage_baseline_mi,
#   gender (encoded),
#   preferred_max_rpe/10, available_days/7, prefers_low_impact,
#   n_excluded/12, experience_level (encoded),
#   prior_5k_time_min (0.0 if None), prior_10k_time_min (0.0 if None),
#   prior_half_marathon_time_min (0.0 if None),
#   prior_marathon_time_min (0.0 if None), goal_marathon_time_min
N_RUNNER_FEATURES = 24   # includes training_age_years

# Plan prescription features -- 9 fields (XGBoost's _plan_features() now reads
# fewer), activity one-hot:
#   week_number, day_number, prescribed_distance_mi,
#   prescribed_duration_min, prescribed_rpe_target,
#   prescribed_weekly_volume_mi, weekly_volume_at_entry_mi,
#   training_phase (encoded),
#   prescribed_activity_type one-hot over ACTIVITY_VOCAB
#     (= sorted(VALID_ACTIVITY_TYPES), 12 values, defined below)
N_PLAN_FEATURES = 8 + len(VALID_ACTIVITY_TYPES)

# The plan fields a candidate token carries as zero. The pick applies only
# its activity and RPE target to the week, each day keeping its own day
# number, distance, duration and entry volume,
# so a candidate is scored on what the week executes, as XGBoost's 5 plan
# features are. History tokens describe executed days and keep them.
UNEXECUTED_PLAN_FIELDS = (
    "day_number", "prescribed_distance_mi", "prescribed_duration_min",
    "weekly_volume_at_entry_mi",
)

# Adherence signal features appended to each token
#   adherence_score, actual_distance_mi, normalized_week_position
N_ADHERENCE_FEATURES = 3

# The plan fields a training candidate is built from, as build_training_data passes them
_CANDIDATE_FIELDS = (
    "week_number", "day_number", "prescribed_distance_mi", "prescribed_duration_min",
    "prescribed_rpe_target", "prescribed_weekly_volume_mi", "weekly_volume_at_entry_mi",
    "training_phase", "prescribed_activity_type",
)

# The parity set: the nine observable
# features of parity_features at the scored row's read day, appended to every
# token of the sequence, as the runner context is. Last in the token, so no
# other column moves.
N_PARITY_FEATURES = pf.N_PARITY_FEATURES

# Total token dimension: 23 + 20 + 3 + 9 = 55
TOKEN_DIM = N_RUNNER_FEATURES + N_PLAN_FEATURES + N_ADHERENCE_FEATURES + N_PARITY_FEATURES
PARITY_COLUMNS = slice(TOKEN_DIM - N_PARITY_FEATURES, TOKEN_DIM)

# Maximum sequence length -- full 20-week x 7-day history
MAX_SEQ_LEN = 140

# The token columns fixed before the plan starts, bounded to the training rows' range (corpus_statistics).
# In every token, the runner's description; in the candidate token, also its plan columns and its week position,
# against the TRAINING CANDIDATE tokens' range, not the history tokens' (a candidate's day_number is 0 by
# design, and the history tokens' is 1-7). Not bounded: a history token's plan, adherence and week columns (the
# runner's own executed days), the candidate's last adherence and distance, and the parity set, all built from
# the runner's own history
WEEK_POSITION_COLUMN      = N_RUNNER_FEATURES + N_PLAN_FEATURES + 2
HISTORY_BOUNDED_COLUMNS   = tuple(range(N_RUNNER_FEATURES))
CANDIDATE_BOUNDED_COLUMNS = tuple(range(N_RUNNER_FEATURES + N_PLAN_FEATURES)) + (WEEK_POSITION_COLUMN,)

# ---------------------------------------------------------------------------
# Vocabulary constants -- must match XGBoost and two-tower vocabularies
# ---------------------------------------------------------------------------

GENDER_VOCAB         = ["F", "M"]
PROFILE_TYPE_VOCAB   = ["HS", "NM", "OW", "PA", "SD", "UW"]  # sorted, matches XGB
PHASE_VOCAB          = ["base", "build", "peak", "taper"]
ACTIVITY_VOCAB       = sorted(VALID_ACTIVITY_TYPES)      # 12 values, sorted
EXPERIENCE_VOCAB     = ["novice", "intermediate", "advanced"]
TOTAL_ACTIVITY_COUNT = 12


# ---------------------------------------------------------------------------
# Vocabulary encoder
# ---------------------------------------------------------------------------

def _encode(value: str, vocab: List[str]) -> float:
    """
    Encode a categorical string to its vocabulary index as a float.
    Returns 0.0 if the value is not found (safe default).
    """
    try:
        return float(vocab.index(value))
    except ValueError:
        return 0.0


def _one_hot(value: str, vocab: List[str]) -> np.ndarray:
    """1.0 at value's position in vocab and 0.0 elsewhere; all 0.0 for a value not in vocab."""
    encoded = np.zeros(len(vocab), dtype=np.float32)
    if value in vocab:
        encoded[vocab.index(value)] = 1.0
    return encoded


# ---------------------------------------------------------------------------
# Runner feature extractor
# ---------------------------------------------------------------------------

def _runner_feature_vector(
    profile:  RunnerProfile,
    wearable: Optional['WearableData'] = None,
) -> np.ndarray:
    """
    Extract a float32 runner feature vector from a RunnerProfile.

    Matches the XGBoost _runner_features() implementation exactly so
    that all models operate on the same runner representation.

    Nullable prior race time fields use a 0.0 sentinel when None,
    consistent with the runner tower and XGBoost feature extractors.
    goal_marathon_time_min is always set and requires no sentinel.

    Feature layout (22 features):
        idx  0 -- age
        idx  1 -- bmi
        idx  2 -- resting_hr_bpm              (wearable override if available)
        idx  3 -- vo2_proxy
        idx  4 -- sleep_hours_avg             (wearable override if available)
        idx  5 -- sleep_quality_1to5          (wearable override if available)
        idx  6 -- stress_level_1to5
        idx  7 -- biomech_strength_1to5
        idx  8 -- flexibility_1to5
        idx  9 -- joint_mobility_1to5
        idx 10 -- weekly_mileage_baseline_mi
        idx 11 -- gender encoded
        idx 12 -- preferred_max_rpe / 10.0
        idx 13 -- available_days_per_week / 7.0
        idx 14 -- prefers_low_impact (0 or 1)
        idx 15 -- n_excluded_activities / 12.0
        idx 16 -- experience_level encoded
        idx 17 -- prior_5k_time_min           (0.0 if None)
        idx 18 -- prior_10k_time_min          (0.0 if None)
        idx 19 -- prior_half_marathon_time_min (0.0 if None)
        idx 20 -- prior_marathon_time_min     (0.0 if None)
        idx 21 -- goal_marathon_time_min      (always set)

    Returns:
        np.ndarray of shape (N_RUNNER_FEATURES,) = (24,): idx 22 prior_injury_12mo, idx 23 training_age_years
    """
    prefs    = profile.preferences
    excluded = set(prefs.excluded_activity_types)
    if prefs.prefers_low_impact:
        excluded |= {"interval", "speed_workout", "incline_repeat"}
    w = wearable.to_feature_vector_supplement() if wearable else {}

    return np.array([
        # Physiological (0–10)
        float(profile.age),
        float(profile.bmi),
        float(w.get("resting_hr_bpm")     or profile.resting_hr_bpm),
        float(profile.vo2_proxy),
        float(w.get("sleep_hours_dynamic") or profile.sleep_hours_avg),
        float(w.get("sleep_quality_dynamic") or profile.sleep_quality_1to5),
        float(profile.stress_level_1to5),
        float(profile.biomech_strength_1to5),
        float(profile.flexibility_1to5),
        float(profile.joint_mobility_1to5),
        float(profile.weekly_mileage_baseline_mi),
        # Categorical encoded (11)
        _encode(profile.gender, GENDER_VOCAB),
        # Preference (12–16)
        float(prefs.preferred_max_rpe)       / 10.0,
        float(prefs.available_days_per_week) / 7.0,
        float(prefs.prefers_low_impact),
        float(len(excluded))                 / float(TOTAL_ACTIVITY_COUNT),
        _encode(prefs.experience_level, EXPERIENCE_VOCAB),
        # Prior race times -- 0.0 sentinel when no race history (18–21)
        float(profile.prior_5k_time_min)            if profile.prior_5k_time_min            is not None else 0.0,
        float(profile.prior_10k_time_min)           if profile.prior_10k_time_min           is not None else 0.0,
        float(profile.prior_half_marathon_time_min) if profile.prior_half_marathon_time_min is not None else 0.0,
        float(profile.prior_marathon_time_min)      if profile.prior_marathon_time_min      is not None else 0.0,
        # Goal time -- always set, no sentinel needed (22)
        float(profile.goal_marathon_time_min),
        # Previous running injury, last 12 months (binary).
        #
        # Appended last so every existing index is unchanged. Added to all
        # five extractors together: these share a runner-representation
        # contract, and TFN previously read the old free-text
        # `injury_history` while no other architecture did, which gave the
        # model under test a signal its competitors lacked.
        float(profile.prior_injury_12mo),
        # Training age in years, as TFN's graph encoder reads it (graph_encoder._extract_node_features: the raw
        # float; this model scales it as it scales its other columns). Appended last, so every existing index is
        # unchanged. The generator uses this field in each runner's dose response.
        float(profile.training_age_years),
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Plan feature extractor
# ---------------------------------------------------------------------------

def _plan_feature_vector(plan: dict) -> np.ndarray:
    """
    Extract a float32 plan feature vector from a plan dict or
    PerformanceLog entry dict.

    The 9 plan fields of a token, activity one-hot. A candidate token passes UNEXECUTED_PLAN_FIELDS as zero
    (encode_candidate).

    Activity is one-hot, not an alphabetical index, which would make interval
    numerically between fartlek and long_run for no reason; TFN and logreg
    encode it the same way.

    Args:
        plan: Dict with keys:
            week_number, day_number, prescribed_distance_mi,
            prescribed_duration_min, prescribed_rpe_target,
            prescribed_weekly_volume_mi, weekly_volume_at_entry_mi,
            training_phase, prescribed_activity_type

    Returns:
        np.ndarray of shape (N_PLAN_FEATURES,) = (20,)
    """
    return np.concatenate([
        np.array([
            float(plan["week_number"]),
            float(plan["day_number"]),
            float(plan["prescribed_distance_mi"]),
            float(plan["prescribed_duration_min"]),
            float(plan["prescribed_rpe_target"]),
            float(plan["prescribed_weekly_volume_mi"]),
            float(plan["weekly_volume_at_entry_mi"]),
            _encode(plan["training_phase"], PHASE_VOCAB),
        ], dtype=np.float32),
        _one_hot(plan["prescribed_activity_type"], ACTIVITY_VOCAB),
    ])


# ---------------------------------------------------------------------------
# Token builder
# ---------------------------------------------------------------------------

def _parity_block(parity: np.ndarray) -> np.ndarray:
    """The parity vector as a token's last N_PARITY_FEATURES columns; its shape is checked."""
    v = np.asarray(parity, dtype=np.float32)
    if v.shape != (N_PARITY_FEATURES,):
        raise ValueError(f"parity must have shape ({N_PARITY_FEATURES},); got {v.shape}")
    return v


def _build_token(
    runner_vec:         np.ndarray,
    plan_vec:           np.ndarray,
    adherence_score:    float,
    actual_distance_mi: float,
    week_number:        int,
    parity_vec:         np.ndarray,
) -> np.ndarray:
    """
    Concatenate runner context, plan features, and adherence signal
    into a single token vector.

    The normalized week position (week_number / 20.0) encodes temporal
    location within the 20-week program, giving the Transformer a
    continuous positional signal without requiring a learned positional
    embedding table.

    Args:
        runner_vec:         Shape (23,) runner feature vector.
        plan_vec:           Shape (N_PLAN_FEATURES,) = (20,) plan feature vector.
        adherence_score:    Float in [0.0, 1.0].
        actual_distance_mi: Float, actual distance completed that day.
        week_number:        Int in [1, 20].

    Returns:
        np.ndarray of shape (TOKEN_DIM,) = (55,); parity_vec is the last 9
    """
    adherence_vec = np.array([
        float(adherence_score),
        float(actual_distance_mi),
        float(week_number) / 20.0,  # normalized temporal position
    ], dtype=np.float32)

    return np.concatenate([runner_vec, plan_vec, adherence_vec, _parity_block(parity_vec)])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def encode_history(
    profile:     RunnerProfile,
    log_history: List[PerformanceLog],
    parity:      np.ndarray,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Encode a runner's PerformanceLog history into a padded token sequence.

    Entries are ordered chronologically (week 1 day 1 -> week N day 7).
    If the history is shorter than MAX_SEQ_LEN, it is left-padded with
    zero vectors so that the most recent entries are always at the end
    of the sequence -- standard practice for sequential recommendation
    (Kang & McAuley, 2018).

    Args:
        profile:     RunnerProfile for this runner.
        log_history: List of PerformanceLog entries in chronological order.
                     May be empty (week 1, no prior history).
        parity:      The scored row's parity vector (parity_features.
                     parity_vector at its read day), carried by every
                     real token.

    Returns:
        sequence_tensor: float32 Tensor of shape (MAX_SEQ_LEN, TOKEN_DIM)
        padding_mask:    bool Tensor of shape (MAX_SEQ_LEN,)
                         True  = real token (attend to this position)
                         False = padding token (ignore this position)
    """
    runner_vec = _runner_feature_vector(profile)

    tokens: List[np.ndarray] = []
    for log in log_history[-MAX_SEQ_LEN:]:  # keep most recent if overlong
        plan_dict = {
            "week_number":                 log.week_number,
            "day_number":                  log.day_number,
            "prescribed_distance_mi":      log.prescribed_distance_mi,
            "prescribed_duration_min":     log.prescribed_duration_min,
            "prescribed_rpe_target":       log.prescribed_rpe_target,
            "prescribed_weekly_volume_mi": log.prescribed_weekly_volume_mi,
            "weekly_volume_at_entry_mi":   log.weekly_volume_at_entry_mi,
            "training_phase":              log.training_phase,
            "prescribed_activity_type":    log.prescribed_activity_type,
        }
        plan_vec = _plan_feature_vector(plan_dict)
        token    = _build_token(
            runner_vec,
            plan_vec,
            log.adherence_score,
            log.actual_distance_mi,
            log.week_number,
            parity,
        )
        tokens.append(token)

    # Left-pad to MAX_SEQ_LEN
    n_real    = len(tokens)
    n_padding = MAX_SEQ_LEN - n_real

    pad_token     = np.zeros(TOKEN_DIM, dtype=np.float32)
    padded_tokens = [pad_token] * n_padding + tokens

    sequence     = np.stack(padded_tokens, axis=0)  # (MAX_SEQ_LEN, TOKEN_DIM)
    padding_mask = np.array(
        [False] * n_padding + [True] * n_real,
        dtype=bool,
    )

    return (
        tf.constant(sequence,     dtype=tf.float32),
        tf.constant(padding_mask, dtype=tf.bool),
    )


def place_candidate(
    sequence:  np.ndarray,
    mask:      np.ndarray,
    candidate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Append the candidate token after an encoded history: the history moves
    one slot left and the candidate takes the final position, marked real.
    Used at all four sites that build a scored sequence -- sasrec and
    transformer, training and selection -- so the two arms and the two paths
    share one representation.

    The candidate is appended rather than written INTO position -1, which
    encode_history fills with the newest history entry; writing there would
    keep that entry out of both arms. The slot the shift leaves, slot 0, is
    padding whenever the history is shorter than MAX_SEQ_LEN, so nothing else
    changes.

    A history that fills all MAX_SEQ_LEN slots leaves none for the candidate,
    and this REFUSES it rather than dropping the oldest entry. The generator
    does not reach it: training rows see at most 139 entries and selections at
    most 133.

    Args:
        sequence:  (MAX_SEQ_LEN, TOKEN_DIM) encoded, normalized history.
        mask:      (MAX_SEQ_LEN,) bool, True = real token.
        candidate: (TOKEN_DIM,) candidate token, normalized likewise.

    Returns:
        (sequence, mask): new arrays; the inputs are not modified.

    Raises:
        ValueError: the history fills every slot.
    """
    seq = np.asarray(sequence)
    msk = np.asarray(mask, dtype=bool)
    if msk[0]:
        raise ValueError(
            f"a history of {int(msk.sum())} entries plus the candidate exceeds "
            f"MAX_SEQ_LEN={MAX_SEQ_LEN}; refused rather than dropping the oldest "
            "entry"
        )
    out_seq = np.empty_like(seq)
    out_seq[:-1] = seq[1:]
    out_seq[-1] = np.asarray(candidate, dtype=seq.dtype)
    out_mask = np.empty_like(msk)
    out_mask[:-1] = msk[1:]
    out_mask[-1] = True
    return out_seq, out_mask


def encode_candidate(
    profile:                 RunnerProfile,
    candidate:               dict,
    last_adherence_score:    float,
    last_actual_distance_mi: float,
    parity:                  np.ndarray,
) -> tf.Tensor:
    """
    Encode a single candidate plan dict as a token for inference scoring.

    The candidate's UNEXECUTED_PLAN_FIELDS enter as zero, at selection and
    in training, where each entry is encoded through this function.

    Args:
        profile:                 RunnerProfile for this runner.
        candidate:               Candidate plan dict.
        last_adherence_score:    Most recent adherence score for this runner.
        last_actual_distance_mi: Most recent actual distance completed.
        parity:                  The scored row's parity vector.

    Returns:
        float32 Tensor of shape (TOKEN_DIM,) = (55,)
    """
    runner_vec = _runner_feature_vector(profile)
    plan_vec   = _plan_feature_vector(
        {**candidate, **dict.fromkeys(UNEXECUTED_PLAN_FIELDS, 0.0)}
    )
    token      = _build_token(
        runner_vec,
        plan_vec,
        last_adherence_score,
        last_actual_distance_mi,
        candidate["week_number"],
        parity,
    )
    return tf.constant(token, dtype=tf.float32)


def encode_candidate_batch(
    profile:                 RunnerProfile,
    candidates:              List[dict],
    last_adherence_score:    float,
    last_actual_distance_mi: float,
    parity:                  np.ndarray,
) -> tf.Tensor:
    """
    Encode a list of candidate plan dicts as a batch of tokens.

    Returns:
        float32 Tensor of shape (n_candidates, TOKEN_DIM)
    """
    tokens = [
        encode_candidate(
            profile, c, last_adherence_score, last_actual_distance_mi, parity
        ).numpy()
        for c in candidates
    ]
    return tf.constant(np.stack(tokens, axis=0), dtype=tf.float32)


# ---------------------------------------------------------------------------
# Normalization on training-corpus statistics
# ---------------------------------------------------------------------------
#
# Every token -- history and candidate -- is z-scored with per-feature
# statistics taken over the real tokens of the TRAINING corpus, frozen at
# train() and saved beside the model weights. They are never computed from
# the sequence being normalized: a runner feature is the same constant in
# every token of a sequence, so per-sequence statistics map it to the same
# value whatever it is. Across the corpus different
# runners hold different values, so the runner channel survives.

def corpus_statistics(
    profiles: List[RunnerProfile],
    log_dir:  str,
    held_out: Optional[Iterable[str]] = None,
) -> dict:
    """
    Per-feature mean and SD over the real tokens of a training log corpus.

    Every runner whose logs are in log_dir and who is in profiles
    contributes each of its log entries ONCE, as the history token
    encode_history builds for it. In production log_dir holds the training
    split's logs only, so the statistics carry nothing from the runners the
    arm is later scored on; the contributing runner_ids are recorded so that
    this can be checked.

    The held-out runners contribute nothing. held_out is the set the arm
    early-stops on; it defaults to validation_runners of the runners in
    log_dir, the set every early-stopping arm holds out. The statistics are
    over the other runners' log entries, rest entries kept, and runner_ids
    lists those runners.

    A feature whose SD over the corpus is exactly 0 is listed under
    "zero_variance" and announced: it normalizes to exactly 0 everywhere
    (normalize_sequence, normalize_token), because the model sees no
    variation in it to learn from. A runner feature in that list is constant
    across the training runners, which is a finding about the feature set.

    Returns:
        dict with "mean", "sd" (float64 arrays of shape (TOKEN_DIM,)),
        "zero_variance" (feature indices), "n_tokens", "runner_ids", and
        "history_range" and "candidate_range", input_range ranges.
    """
    from src.data_gen.log_store import LogStore

    profile_map = {p.runner_id: p for p in profiles}
    tokens: List[np.ndarray] = []
    token_runners: List[np.ndarray] = []
    cand_tokens: List[np.ndarray] = []
    runner_ids: List[str] = []
    all_logs = LogStore(log_dir=log_dir).load_all_runners()
    # A log runner with no profile raises: skipping it silently would drop it from this arm's training rows
    require_profiles(all_logs, profile_map, "the profiles passed to corpus_statistics")
    if held_out is None:
        held_out = validation_runners(all_logs) if all_logs else frozenset()
    held_out = {str(r) for r in held_out}
    for runner_id, entries in sorted(all_logs.items()):
        profile = profile_map[runner_id]   # required above: every log runner has a profile
        if not entries or runner_id in held_out:
            continue
        entries = pf.observed(sorted(entries, key=lambda e: (e.week_number, e.day_number)))
        for start in range(0, len(entries), MAX_SEQ_LEN):
            chunk = entries[start:start + MAX_SEQ_LEN]
            seq, mask = encode_history(profile, chunk, np.zeros(N_PARITY_FEATURES))
            real = seq.numpy()[mask.numpy()].astype(np.float64)
            # The parity columns: each entry's token carries the parity
            # features the training rows of that entry's week carry, read at the
            # week's read day, (week, 1), so they are standardized over the values the rows hold.
            real[:, PARITY_COLUMNS] = np.stack(
                [pf.parity_vector(entries, e.week_number, 1) for e in chunk]
            ).astype(np.float32)
            tokens.append(real)
            token_runners.append(np.full(len(real), runner_id))
        # The runner's training candidate tokens, built as build_training_data builds them (every
        # non-rest entry, through encode_candidate), for the candidate slot's range; the carry-over and the
        # parity set are 0 here because those columns are not bounded
        # Missed entries are out of the view above, so, as in the builders, they add nothing to the candidate range
        for e in entries:
            if e.prescribed_activity_type != "rest":
                # The plan proposed, as the builders' candidate tokens read it
                cand_tokens.append(encode_candidate(profile, {**{k: getattr(e, k) for k in _CANDIDATE_FIELDS},
                                                              **proposed_plan(e)},
                                                    0.0, 0.0, np.zeros(N_PARITY_FEATURES)).numpy())
        runner_ids.append(runner_id)
    if not tokens:
        raise RuntimeError(f"No training tokens in '{log_dir}' for the given profiles.")
    corpus = np.concatenate(tokens, axis=0)
    # The runner-level near-zero-variance rule: a column it flags on
    # this corpus normalizes to 0 everywhere, as a zero-variance one does (near_zero_variance, below).
    flagged = [int(j) for j in np.flatnonzero(nzv.flagged_scaled_columns(corpus, np.concatenate(token_runners)))]
    if flagged:
        print(f"  [sequence_encoder] the runner-level near-zero-variance rule flags features {flagged}: they normalize to 0")
    sd = corpus.std(axis=0)
    zero = [int(j) for j in np.where(sd == 0.0)[0]]
    if zero:
        print(f"  [sequence_encoder] corpus SD is exactly 0 for features {zero}: "
              f"they normalize to 0 (they carry no information in this corpus)")
    return {
        "mean":          corpus.mean(axis=0),
        "sd":            sd,
        "zero_variance": zero,
        "near_zero_variance": flagged,
        "n_tokens":      int(corpus.shape[0]),
        "runner_ids":    runner_ids,
        # The fit runners' range, over the history tokens' runner columns and the candidate tokens'
        # bounded columns
        "history_range":   ir.fit_range(corpus, HISTORY_BOUNDED_COLUMNS),
        "candidate_range": ir.fit_range(np.stack(cand_tokens).astype(np.float64), CANDIDATE_BOUNDED_COLUMNS),
    }


def _range(stats: dict, key: str) -> dict:
    """The training range stats carries under key; statistics without one are refused."""
    if key not in stats:
        raise ValueError(f"the statistics carry no {key!r}: the training range is required")
    return stats[key]


def _standardize(x: np.ndarray, stats: dict) -> np.ndarray:
    """(x - mean) / sd per feature, float64; exactly 0 where the corpus SD is 0."""
    x = np.asarray(x, dtype=np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float64)
    sd = np.asarray(stats["sd"], dtype=np.float64)
    live = sd > 0.0
    # A flagged feature normalizes to 0, as a zero-variance one does. corpus_statistics and
    # load_normalization always carry the list; a hand-built statistic without it flags nothing
    live[list(stats.get("near_zero_variance", ()))] = False
    z = np.zeros_like(x)
    z[..., live] = (x[..., live] - mean[live]) / sd[live]
    return z


def normalize_sequence(
    sequence:     tf.Tensor,
    padding_mask: tf.Tensor,
    stats:        dict,
) -> tf.Tensor:
    """
    Z-score a token sequence on training-corpus statistics (corpus_statistics).

    The mask and the statistics are both REQUIRED: an optional mask with an
    all-positions default would silently treat padding as real the first time a caller
    omitted it. Padding positions stay exactly 0. Nothing is computed from the
    sequence itself.

    Args:
        sequence:     float32 Tensor of shape (MAX_SEQ_LEN, TOKEN_DIM).
        padding_mask: bool Tensor of shape (MAX_SEQ_LEN,); True = real.
        stats:        corpus_statistics' output (or load_normalization's).

    Returns:
        Normalized float32 Tensor of shape (MAX_SEQ_LEN, TOKEN_DIM).
    """
    real = np.asarray(padding_mask, dtype=bool)
    x = ir.clip(np.asarray(sequence), _range(stats, "history_range"))   # the runner's description
    z = np.where(real[:, np.newaxis], _standardize(x, stats), 0.0)
    return tf.constant(z, dtype=tf.float32)


def normalize_token(token: tf.Tensor, stats: dict) -> tf.Tensor:
    """
    Z-score one token (the candidate) on the same training-corpus statistics
    as the history it is placed among. Returns float32 (TOKEN_DIM,).
    """
    x = ir.clip(np.asarray(token), _range(stats, "candidate_range"))   # against the training candidates
    return tf.constant(_standardize(x, stats), dtype=tf.float32)


def normalization_path(weights_path: str) -> str:
    """Where an arm saves its statistics: beside its weights, derived from their path."""
    stem = weights_path[:-len(".weights.h5")] if weights_path.endswith(".weights.h5") \
        else os.path.splitext(weights_path)[0]
    return stem + ".normalisation.json"


def save_normalization(stats: dict, path: str) -> None:
    """
    Write corpus_statistics' output as JSON (two_tower's shape). `path` is
    required: no default is bound at definition, so redirecting an arm's
    weights path redirects its statistics with it.
    """
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "mean":          [float(x) for x in stats["mean"]],
            "sd":            [float(x) for x in stats["sd"]],
            "zero_variance": [int(j) for j in stats["zero_variance"]],
            "near_zero_variance": [int(j) for j in stats["near_zero_variance"]],
            "n_tokens":      int(stats["n_tokens"]),
            "runner_ids":    [str(r) for r in stats["runner_ids"]],
            "history_range":   ir.to_json(_range(stats, "history_range")),
            "candidate_range": ir.to_json(_range(stats, "candidate_range")),
        }, f, indent=1, sort_keys=True)


def load_normalization(path: str) -> dict:
    """The statistics save_normalization wrote; mean and SD as float64 arrays."""
    import json
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["mean"] = np.array(d["mean"], dtype=np.float64)
    d["sd"] = np.array(d["sd"], dtype=np.float64)
    if "near_zero_variance" not in d:   # refused if absent
        raise ValueError(f"{path}: no near-zero-variance list (near_zero_variance): saved in an older form; re-train the arm")
    for key in ("history_range", "candidate_range"):   # refused if absent
        d[key] = ir.from_json(d.get(key), f"{path} ({key})")
    return d
