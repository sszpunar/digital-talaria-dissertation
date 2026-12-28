"""
cross_attention_scorer.py
-------------------------
Digital Talaria – Talaria Fusion Network (TFN)
Component 3: Cross-Attention Plan Scorer

Implements a cross-attention mechanism that scores candidate training plans
against a runner's full physiological and collaborative context. The runner
context (Banister state + graph embedding) acts as the query; the plan
feature vector acts as the key-value source. Cross-attention allows the
scorer to learn which plan features matter most given the runner's current
state — a fundamentally different interaction model than any of the five
baselines.

Motivation from five-model results:
    Two-Tower (Tier 5) encodes runners and plans independently and scores
    via cosine similarity. This means the runner embedding and plan
    embedding are learned in separate spaces — the model cannot represent
    "this specific combination of runner state and plan intensity interacts
    in a particular way." Two-Tower underperformed on PA runners (0.9382,
    lowest of five) where ambitious plan selection is beneficial, and on
    taper phases (0.7898, lowest of five) where the interaction between
    fatigue state and prescribed intensity is critical.

    The Custom Transformer (Tier 4) attends over sequence history but
    does not explicitly attend over plan feature space — it scores
    candidates by appending the candidate token to the sequence and
    reading the last position, rather than computing explicit attention
    between runner state and plan features.

    Cross-attention directly addresses both gaps: the runner context
    queries the plan feature space to produce an interaction-aware
    adherence score.

Architecture:
    Input:
        runner_context : float32 (RUNNER_CONTEXT_DIM,) = (549,)
                         Concatenation of:
                           - Banister state    (3 floats, unclipped)
                           - Graph embedding   (32 floats)
                           - Profile features  (26 floats: the graph
                             encoder's 23 min-max-normalized continuous
                             node features, then experience level (3)
                             one-hot). profile_type is deliberately
                             absent: it is the generative latent, and
                             feeding it to the scorer is leakage. Do not
                             restore it.
                           - Parity features   (488, appended last)
        candidate_plan : float32 (PLAN_DIM,) = (19,)
                         The 5 plan fields XGBoost and LogReg read, with
                         phase (4) and activity (12) one-hot

    Processing:
        0. Standardize both inputs: every dimension is z-scored with the
           mean and SD of the scorer's training rows, fitted in train()
           and applied unchanged at selection (_standardize). A dimension
           constant in the training rows is set to 0.
        1. Project runner context → query vector Q  (ATTN_DIM,)
        2. Project plan features  → key vector K    (ATTN_DIM,)
        3. Project plan features  → value vector V  (ATTN_DIM,)
        4. Attention score: e = (Q · K) / sqrt(ATTN_DIM)
        5. Attention weight: α = sigmoid(e)   [single key-value pair]
        6. Context vector: c = α × V
        7. Fuse: z = concat([Q, c])           (2 * ATTN_DIM,)
        8. Output head: z → Dense(32, relu) → Dense(1, sigmoid)
           Predicts adherence score ∈ [0.0, 1.0]

    Note on attention formulation:
        Standard multi-head attention uses softmax over a set of key-value
        pairs. Here each candidate plan is scored independently (one at a
        time), so the attention reduces to a single scalar gate (sigmoid)
        rather than a softmax distribution. This is mathematically
        equivalent to single-query, single-key cross-attention and is the
        correct formulation for the plan-scoring setting where candidates
        are ranked by independent scores rather than jointly normalized.
        With use_attention=False (TFN-noA) the gate is held at α = 1, so
        c = V and the key projection is not read.

Dimensions:
    RUNNER_CONTEXT_DIM = 549   (Banister 3 + graph 32 + profile 26 + parity 488)
    PLAN_DIM           = 19   (3 numeric + phase 4 + activity 12)
    ATTN_DIM           = 64   (projection dimension for Q, K, V)
    HIDDEN_DIM         = 32   (output head hidden layer)
    OUTPUT_DIM         = 1    (adherence score)

Training:
    Supervised regression on (runner_context, plan_features, adherence_score)
    triples derived from the same independent pre-simulation training logs
    as the other four models. Loss: 2 x BCE against the adherence score,
    as in the multi-head scorer. Optimizer: Adam (lr=0.001).
    Early stopping on the validation loss (patience=5). Held out, when
    train() is given each row's runner: every row of the shared held-out
    runners, validation_runners() of those runners, the
    set every early-stopping arm holds out; a fifth of the rows otherwise.
    The standardization is fitted on the rows the scorer trains on, after
    the split; the validation rows are standardized with those statistics.
    Training applies inverted dropout to the hidden layer H at DROPOUT_RATE,
    the rate the MC Dropout wrapper drops H at inference; the validation
    loss and score() use none.

    Every configuration with use_scorer (all but TFN-B) trains this scorer,
    as the single-head CrossAttentionScorer in TFN-noMh and as
    multihead_scorer.MultiheadCrossAttentionScorer otherwise. There is no
    "TFN-BGC" configuration (the labels are
    tfn_recommender.ALL_LABELS).

Integration with TFN:
    Receives runner_context = concat(banister state (fitness, fatigue,
                                     readiness), graph_encoder.encode(runner_id),
                                     the runner's 26 profile features)
                              (TFNRecommender._build_runner_context)
    Receives plan_features  = _plan_features(candidate)  [LogReg's fields,
                                                          categories one-hot]
    Returns adherence score ∈ [0.0, 1.0] per candidate.
    Highest-scoring candidate is selected as the recommended plan.

Persistence:
    Model weights serialized to disk via numpy .npz format. save()'s
    default, for a scorer used on its own, is
    data/tfn/model/cross_attention_scorer.npz. TFNRecommender.save writes
    data/tfn/model/<config label>/scorer.npz instead.

References:
    Vaswani et al. (2017)      — Attention is All You Need
    Bahdanau et al. (2015)     — Neural Machine Translation by Jointly
                                 Learning to Align and Translate
    Luong et al. (2015)        — Effective Approaches to Attention-based NMT
    Covington et al. (2016)    — Two-Tower (peer model reference)
    Glorot & Bengio (2010)     — Xavier initialization
    Kingma & Ba (2014)         — Adam optimizer
"""

from __future__ import annotations

import os
import math
import numpy as np
from typing import Dict, Iterable, List, Optional, Tuple

from src.data_gen.performance_log import PerformanceLog
from src.data_gen.validation_runners import validation_runners
from src.models.stop_cause import format_stop_record, stop_record
from src.data_gen.near_zero_variance import runner_level_near_zero_variance
from src.models import input_range as ir

# ---------------------------------------------------------------------------
# Dimension constants
# ---------------------------------------------------------------------------

# Banister (3) + graph embedding (32) + profile features (26) + parity features.
#
# The profile block is `GRAPH_IN_DIM - len(PROFILE_CODE_COLUMNS) +
# len(EXPERIENCE_VOCAB)`, so it tracks the graph encoder's input width.
#
# It is a literal, because deriving it here would import from
# `tfn_recommender`, which imports this module. Instead `tfn_recommender`
# asserts at import that this equals the derived value, so a change
# to GRAPH_IN_DIM fails loudly at the definition rather than deep in a
# matmul.
#
# The parity features (src/data_gen/parity_features.py) are appended last.
RUNNER_CONTEXT_DIM = 549
PLAN_DIM           = 19   # 3 numeric plan features + phase (4) and activity (12) one-hot
ATTN_DIM           = 64   # Query / Key / Value projection dimension
HIDDEN_DIM         = 32   # Output head hidden layer dimension
OUTPUT_DIM         = 1    # Adherence score output

# Training hyperparameters
LEARNING_RATE    = 0.001
BATCH_SIZE       = 32
MAX_EPOCHS       = 100
EARLY_STOP_PAT   = 5
# The row fraction train() holds out when it is given no groups, a path no arm reaches;
# tests use it. With groups the held-out set is validation_runners' (src/data_gen/validation_runners.py)
VALIDATION_SPLIT = 0.20
# DROPOUT_RATE is CHOSEN, no source.
DROPOUT_RATE     = 0.1    # On H in training; the MC Dropout wrapper's inference rate

# Input standardization: the fitted statistics, saved with the weights, and
# the training-row SD at or below which a dimension is treated as constant;
# with each row's runner, a dimension the runner-level near-zero-variance
# rule flags is treated the same way.
# The training rows' range of the inputs fixed before the plan starts, saved with the statistics; a
# file saved without it is refused (_load_standardization). The context's Banister (0-2) and parity (61 on)
# columns are built from the runner's own history and are not bounded; the graph embedding and profile
# features (3-60) and every plan feature are bounded.
RANGE_NAMES = ("ctx_bound_columns", "ctx_lo", "ctx_hi", "plan_bound_columns", "plan_lo", "plan_hi")
BOUNDED_CONTEXT_COLUMNS = tuple(range(3, 61))
# The columns the graph block's g fills. With the block they are not
# standardized (mean 0, scale 1, outside the SD rule and the runner-level near-zero-variance rule), and their
# range is the pool runners' g, recomputed at each validation pass and taken from the kept epoch. The static
# range is then fitted on 35-60 alone. Without the block every column is as before
GRAPH_CONTEXT_COLUMNS = tuple(range(3, 35))
BOUNDED_CONTEXT_COLUMNS_WITH_GRAPH = tuple(c for c in BOUNDED_CONTEXT_COLUMNS if c not in GRAPH_CONTEXT_COLUMNS)
STANDARDIZATION_NAMES = ("ctx_mean", "ctx_scale", "plan_mean", "plan_scale") + RANGE_NAMES
ZERO_VARIANCE_SD      = 1e-6

# Plan feature vocabulary — identical to LogReg / XGBoost; one-hot here
PHASE_VOCAB    = ["base", "build", "peak", "taper"]
ACTIVITY_VOCAB = sorted([
    "easy_run", "recovery_run", "long_run", "tempo_run", "interval",
    "fartlek", "speed_workout", "progression_run", "incline_repeat",
    "cross_train", "strength_train", "rest",
])

# Default model save path
DEFAULT_SAVE_PATH = os.path.join(
    "data", "tfn", "model", "cross_attention_scorer.npz"
)


# ---------------------------------------------------------------------------
# Plan feature extraction — LogReg / XGBoost's fields, categories one-hot
# ---------------------------------------------------------------------------

def _one_hot(value: str, vocab: List[str]) -> np.ndarray:
    """1.0 at value's position in vocab and 0.0 elsewhere; all 0.0 for a value not in vocab."""
    encoded = np.zeros(len(vocab), dtype=np.float32)
    if value in vocab:
        encoded[vocab.index(value)] = 1.0
    return encoded


def _plan_features(plan: dict) -> np.ndarray:
    """
    Extract a 19-dimensional plan feature vector from a candidate plan dict.

    The 5 fields LogReg / XGBoost read. The 3 numeric ones enter as they
    are; phase and activity enter one-hot (4 and 12), not as codes.

    Only what the week executes is read. The pick applies its activity and
    RPE target to every active day of its own class (running or non-running),
    each day keeping its own distance,
    duration, day number and entry volume (tfn_simulation._run_week), so
    those four are not plan features. Week
    number, phase and weekly volume are the week's own.

    Args:
        plan: Candidate plan dict with prescription fields.

    Returns:
        float32 ndarray of shape (PLAN_DIM,) = (19,).
    """
    return np.concatenate([
        np.array([
            float(plan.get("prescribed_rpe_target",        5)),
            float(plan.get("prescribed_weekly_volume_mi",  0.0)),
            float(plan.get("week_number",                  1)),
        ], dtype=np.float32),
        _one_hot(plan.get("training_phase", "base"), PHASE_VOCAB),
        _one_hot(plan.get("prescribed_activity_type", "easy_run"), ACTIVITY_VOCAB),
    ])


# ---------------------------------------------------------------------------
# Weight initialization helpers
# ---------------------------------------------------------------------------

def _xavier(fan_in: int, fan_out: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Xavier uniform initialization (Glorot & Bengio, 2010), drawn from the
    instance's own generator. A
    RandomState(seed) gives the sequence np.random.seed(seed) gives the global
    generator.
    """
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)


def _zeros(shape: Tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def _bce_with_logits(logits: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy of sigmoid(logits) against y in [0, 1], computed from the logits."""
    return float(np.mean(np.maximum(logits, 0.0) - logits * y
                         + np.log1p(np.exp(-np.abs(logits)))))


# ---------------------------------------------------------------------------
# Cross-attention scorer — forward pass
# ---------------------------------------------------------------------------

class CrossAttentionScorer:
    """
    Cross-attention plan scorer for the Talaria Fusion Network.

    Scores each candidate plan by computing cross-attention between the
    runner's physiological + collaborative context (query) and the plan's
    feature vector (key-value). Serves as TFN Component 3.

    The scorer is trained via mini-batch gradient descent with Adam
    optimization and early stopping. All weights are stored as numpy
    arrays, and training is this class's own NumPy loop (train,
    _backward) in every configuration. No deep learning framework is
    involved, and there is no Keras training loop.

    Usage:
        scorer = CrossAttentionScorer()
        scorer.train(training_data)
        score = scorer.score(runner_context, plan_features)
        best_plan = scorer.select_plan(runner_context, candidates)
    """

    # False holds the gate at α = 1 (TFN-noA); a scorer built without
    # setting it has the gate
    use_attention: bool = True
    # The graph encoder train() trains with the scorer, held only while it runs
    _graph = None

    def __init__(self, random_seed: int = 42, use_attention: bool = True) -> None:
        # The instance's own generator; the global one is never
        # touched. It draws the initial weights and train()'s batch order (and
        # the row split of the groups=None path); seed_training_stream()
        # restarts it for a replicate. It draws no
        # held-out runner: they are validation_runners'.
        self._rng = np.random.RandomState(random_seed)
        self.use_attention = use_attention
        self._trained: bool = False
        self._history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": []
        }
        self._init_weights()
        self._init_standardization()
        self._dropout_rng = np.random.default_rng(random_seed)   # training dropout masks

    def seed_training_stream(self, seed: int) -> None:
        """
        Restart the generator train() draws its epoch shuffles from, at seed
        (MT19937, the stream np.random.seed(seed) gives). The TFN-replicate's
        one difference from TFN (replicate_matrix.py). The held-out runners
        are validation_runners', the same for TFN and
        the replicate, so only the shuffle order differs.
        """
        self._rng = np.random.RandomState(seed)

    @property
    def _label(self) -> str:
        """Display label for training logs. Override in subclasses."""
        return "CrossAttentionScorer"

    # -- Training dropout ----------------------------------------------------

    def _train_dropout(self, H: np.ndarray, dropout: bool) -> Tuple[np.ndarray, float]:
        """
        Inverted dropout on the hidden layer H at DROPOUT_RATE when dropout
        is set, the layer and rate the MC Dropout wrapper drops at inference.

        Returns H (masked and rescaled by 1 / (1 - DROPOUT_RATE), or as
        given) and the factor the ReLU gate's gradient carries for it: the
        rescaling, or 1.0. A dropped unit is 0, so the gate zeroes it.
        """
        if not dropout:
            return H, 1.0
        keep  = (self._dropout_rng.random(H.shape) > DROPOUT_RATE).astype(np.float32)
        scale = 1.0 / (1.0 - DROPOUT_RATE)
        return H * keep * scale, scale

    # -- Input standardization -----------------------------------------------

    def _init_standardization(self) -> None:
        """The identity (mean 0, scale 1) until train() fits the statistics."""
        self.ctx_mean   = _zeros((RUNNER_CONTEXT_DIM,))
        self.ctx_scale  = np.ones(RUNNER_CONTEXT_DIM, dtype=np.float32)
        self.plan_mean  = _zeros((PLAN_DIM,))
        self.plan_scale = np.ones(PLAN_DIM, dtype=np.float32)
        # no range until train() fits one
        for prefix in ("ctx", "plan"):
            setattr(self, f"{prefix}_bound_columns", np.zeros(0, dtype=np.int64))
            setattr(self, f"{prefix}_lo", np.zeros(0, dtype=np.float64))
            setattr(self, f"{prefix}_hi", np.zeros(0, dtype=np.float64))

    def _fit_standardization(
        self,
        R:      np.ndarray,
        P:      np.ndarray,
        groups: Optional[np.ndarray] = None,
        graph:  bool = False,
    ) -> None:
        """
        Fit the z-score of every input dimension on the scorer's training rows.

        mean and SD (population) are the rows' own, computed in float64.
        A dimension whose SD is at or below ZERO_VARIANCE_SD is constant in
        training: its scale is set to 0, so it is 0 in training and at
        selection alike. The weights reading a constant input get no
        gradient and keep their random initial values, so a deviation from
        it at selection would only pass through untrained weights.

        Given each row's runner (groups), a dimension that
        the runner-level near-zero-variance rule flags is treated the same
        way (src/data_gen/near_zero_variance.py: caret's nearZeroVar
        defaults on one row per runner, for the dimensions constant within
        every runner). It varies for too few runners for the weights to
        learn from it, so a deviation at selection would also pass only
        through weights that learned nothing about it. Without groups (the
        row path, tests only) the SD rule alone.

        Also the rows' range of BOUNDED_CONTEXT_COLUMNS and of every
        plan feature, which _standardize bounds every input to.

        With graph, GRAPH_CONTEXT_COLUMNS
        get mean 0 and scale 1 under neither rule, and the static range is
        fitted on BOUNDED_CONTEXT_COLUMNS_WITH_GRAPH; train() adds g's range.
        """
        for prefix, X in (("ctx", R), ("plan", P)):
            X64   = X.astype(np.float64)
            sd    = X64.std(axis=0)
            live  = sd > ZERO_VARIANCE_SD
            if groups is not None:
                live &= ~runner_level_near_zero_variance(X64, groups)
            scale = np.where(live, 1.0 / np.where(live, sd, 1.0), 0.0)
            mean  = X64.mean(axis=0)
            if graph and prefix == "ctx":
                # g's columns are not standardized, under neither rule
                cols = list(GRAPH_CONTEXT_COLUMNS)
                mean[cols]  = 0.0
                scale[cols] = 1.0
            setattr(self, f"{prefix}_mean",  mean.astype(np.float32))
            setattr(self, f"{prefix}_scale", scale.astype(np.float32))
        # The training rows' range of the context's columns 3-60 and of every plan feature;
        # with the graph block, of 35-60, g's range being the pool's
        ctx_cols = BOUNDED_CONTEXT_COLUMNS_WITH_GRAPH if graph else BOUNDED_CONTEXT_COLUMNS
        for prefix, X, cols in (("ctx", R, ctx_cols), ("plan", P, range(PLAN_DIM))):
            rng = ir.fit_range(X, cols)
            setattr(self, f"{prefix}_bound_columns", rng["columns"])
            setattr(self, f"{prefix}_lo", rng["lo"])
            setattr(self, f"{prefix}_hi", rng["hi"])

    def _standardize(
        self,
        runner_context: np.ndarray,
        plan_features:  np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        The inputs as the weights see them: z-scored with the training rows'
        statistics. _forward and _batch_forward take standardized inputs;
        score(), train() and the MC Dropout wrapper standardize first.
        Works on one sample or a batch.
        """
        # first bounded to the training rows' range (training, validation and selection rows alike)
        runner_context = ir.clip(runner_context, {"columns": self.ctx_bound_columns,
                                                  "lo": self.ctx_lo, "hi": self.ctx_hi})
        plan_features  = ir.clip(plan_features, {"columns": self.plan_bound_columns,
                                                 "lo": self.plan_lo, "hi": self.plan_hi})
        return (
            ((runner_context - self.ctx_mean) * self.ctx_scale).astype(np.float32),
            ((plan_features - self.plan_mean) * self.plan_scale).astype(np.float32),
        )

    def _init_weights(self) -> None:
        """Initialize all weight matrices with Xavier uniform."""
        # Query projection: runner_context → Q
        self.W_Q = _xavier(RUNNER_CONTEXT_DIM, ATTN_DIM, self._rng)
        self.b_Q = _zeros((ATTN_DIM,))

        # Key projection: plan_features → K
        self.W_K = _xavier(PLAN_DIM, ATTN_DIM, self._rng)
        self.b_K = _zeros((ATTN_DIM,))

        # Value projection: plan_features → V
        self.W_V = _xavier(PLAN_DIM, ATTN_DIM, self._rng)
        self.b_V = _zeros((ATTN_DIM,))

        # Output head: fused vector → hidden → score
        self.W_h = _xavier(2 * ATTN_DIM, HIDDEN_DIM, self._rng)
        self.b_h = _zeros((HIDDEN_DIM,))

        self.W_o = _xavier(HIDDEN_DIM, OUTPUT_DIM, self._rng)
        self.b_o = _zeros((OUTPUT_DIM,))

        # Adam optimizer moments — one pair per weight matrix
        self._adam_state: Dict[str, np.ndarray] = {}
        self._adam_t: int = 0

    # -- Forward pass --------------------------------------------------------

    def _forward(
        self,
        runner_context: np.ndarray,
        plan_features:  np.ndarray,
    ) -> Tuple[float, dict]:
        """
        Single-sample forward pass, on standardized inputs (_standardize).

        Args:
            runner_context: float32 (RUNNER_CONTEXT_DIM,)
            plan_features:  float32 (PLAN_DIM,)

        Returns:
            score:  Predicted adherence score ∈ [0.0, 1.0]
            cache:  Intermediate activations for backpropagation.
        """
        # 1. Project runner context → Q
        Q = runner_context @ self.W_Q + self.b_Q     # (ATTN_DIM,)

        # 2. Project plan features → K, V
        K = plan_features @ self.W_K + self.b_K     # (ATTN_DIM,)
        V = plan_features @ self.W_V + self.b_V     # (ATTN_DIM,)

        # 3. Attention score (scaled dot-product)
        scale = math.sqrt(float(ATTN_DIM))
        e     = float(np.clip(np.dot(Q, K) / scale, -30.0, 30.0))  # scalar

        # 4. Attention weight (sigmoid — single key-value pair)
        # Held at 1 without the gate (use_attention=False): C = V
        alpha = 1.0 / (1.0 + math.exp(-e)) if self.use_attention else 1.0   # scalar ∈ (0, 1]

        # 5. Context vector
        C = alpha * V                                 # (ATTN_DIM,)

        # 6. Fuse query and context
        Z = np.concatenate([Q, C])                   # (2 * ATTN_DIM,)

        # 7. Output head
        H = np.maximum(Z @ self.W_h + self.b_h, 0.0)  # ReLU (HIDDEN_DIM,)
        logit = float((H @ self.W_o + self.b_o).squeeze())

        # 8. Sigmoid output
        score = 1.0 / (1.0 + math.exp(-logit))

        cache = {
            "runner_context": runner_context,
            "plan_features":  plan_features,
            "Q": Q, "K": K, "V": V,
            "e": e, "alpha": alpha, "C": C, "Z": Z, "H": H,
            "logit": logit, "score": score,
        }
        return score, cache

    def _batch_forward(
        self,
        R: np.ndarray,   # (batch, RUNNER_CONTEXT_DIM)
        P: np.ndarray,   # (batch, PLAN_DIM)
        dropout: bool = False,
    ) -> Tuple[np.ndarray, dict]:
        """
        Batched forward pass for training efficiency, on standardized inputs.

        Args:
            R: Runner context batch (batch, RUNNER_CONTEXT_DIM)
            P: Plan feature batch   (batch, PLAN_DIM)
            dropout: Apply training dropout to H (_train_dropout).

        Returns:
            scores: float32 (batch,)
            cache:  Intermediate activations.
        """
        Q = R @ self.W_Q + self.b_Q   # (batch, ATTN_DIM)
        K = P @ self.W_K + self.b_K   # (batch, ATTN_DIM)
        V = P @ self.W_V + self.b_V   # (batch, ATTN_DIM)

        scale  = math.sqrt(float(ATTN_DIM))
        e      = np.clip((Q * K).sum(axis=1) / scale, -30.0, 30.0)  # (batch,)
        alpha  = 1.0 / (1.0 + np.exp(-e)) if self.use_attention else np.ones_like(e)   # (batch,) sigmoid, or 1
        C      = alpha[:, np.newaxis] * V              # (batch, ATTN_DIM)
        Z      = np.concatenate([Q, C], axis=1)        # (batch, 2*ATTN_DIM)
        H      = np.maximum(Z @ self.W_h + self.b_h, 0.0)  # (batch, HIDDEN_DIM)
        H, H_grad_scale = self._train_dropout(H, dropout)
        logits = (H @ self.W_o + self.b_o).squeeze(-1)     # (batch,)
        scores = 1.0 / (1.0 + np.exp(-logits))             # (batch,)

        cache  = {"Q": Q, "K": K, "V": V, "e": e, "alpha": alpha,
                  "C": C, "Z": Z, "H": H, "H_grad_scale": H_grad_scale,
                  "logits": logits}
        return scores, cache

    # -- Backpropagation -----------------------------------------------------

    def _backward(
        self,
        scores: np.ndarray,   # (batch,)
        y:      np.ndarray,   # (batch,)
        cache:  dict,
        R:      np.ndarray,   # (batch, RUNNER_CONTEXT_DIM)
        P:      np.ndarray,   # (batch, PLAN_DIM)
        return_dR: bool = False,
    ) -> dict:
        """
        Compute gradients via backpropagation through the forward pass.
        With return_dR it returns
        (grads, dL/dR), dL/dR = dL_dQ @ W_Q^T, the runner context's gradient.

        Applies 2 * (scores - y) / batch at the output logit: the gradient
        of 2 x BCE (_objective), as the multi-head scorer does, and as the
        single-head multi-task scorer applied to its adherence head.

        Args:
            scores: Predicted scores (batch,)
            y:      True adherence scores (batch,)
            cache:  Activations from _batch_forward
            R:      Runner context batch
            P:      Plan feature batch

        Returns:
            grads: Dict mapping weight name → gradient array
        """
        batch = float(len(scores))

        # 2 x BCE gradient w.r.t. logits
        dL_dlogit = 2.0 * (scores - y) / batch         # (batch,)

        H = cache["H"]   # (batch, HIDDEN_DIM)
        Z = cache["Z"]   # (batch, 2*ATTN_DIM)
        Q = cache["Q"]   # (batch, ATTN_DIM)
        K = cache["K"]   # (batch, ATTN_DIM)
        V = cache["V"]   # (batch, ATTN_DIM)
        C = cache["C"]   # (batch, ATTN_DIM)
        alpha = cache["alpha"][:, np.newaxis]   # (batch, 1)

        # Output head gradients
        dL_dWo = H.T @ dL_dlogit[:, np.newaxis]    # (HIDDEN_DIM, 1)
        dL_dbo = dL_dlogit.sum(axis=0, keepdims=True)
        dL_dH  = dL_dlogit[:, np.newaxis] @ self.W_o.T   # (batch, HIDDEN_DIM)

        # ReLU gradient, with training dropout's rescaling of the kept units
        gate   = (H > 0.0) * np.float32(cache.get("H_grad_scale", 1.0))
        dL_dZ = (dL_dH * gate) @ self.W_h.T    # (batch, 2*ATTN_DIM)
        dL_dWh = Z.T @ (dL_dH * gate)          # (2*ATTN_DIM, HIDDEN_DIM)
        dL_dbh = (dL_dH * gate).sum(axis=0)

        # Split dL_dZ into Q and C components
        dL_dQ_fuse = dL_dZ[:, :ATTN_DIM]            # (batch, ATTN_DIM)
        dL_dC      = dL_dZ[:, ATTN_DIM:]            # (batch, ATTN_DIM)

        # Context gradient
        dL_dalpha = (dL_dC * V).sum(axis=1, keepdims=True)   # (batch, 1)
        dL_dV     = dL_dC * alpha                            # (batch, ATTN_DIM)

        # Sigmoid attention gradient. With the gate held at 1, α(1 − α) = 0:
        # nothing reaches Q through e, and K gets no gradient
        scale      = math.sqrt(float(ATTN_DIM))
        dL_de      = dL_dalpha.squeeze(-1) * alpha.squeeze(-1) * (1.0 - alpha.squeeze(-1))
        dL_dQ_attn = dL_de[:, np.newaxis] * K / scale        # (batch, ATTN_DIM)
        dL_dK      = dL_de[:, np.newaxis] * Q / scale        # (batch, ATTN_DIM)

        dL_dQ = dL_dQ_fuse + dL_dQ_attn                     # (batch, ATTN_DIM)

        # Projection gradients
        dL_dWQ = R.T @ dL_dQ         # (RUNNER_CONTEXT_DIM, ATTN_DIM)
        dL_dbQ = dL_dQ.sum(axis=0)
        dL_dWK = P.T @ dL_dK         # (PLAN_DIM, ATTN_DIM)
        dL_dbK = dL_dK.sum(axis=0)
        dL_dWV = P.T @ dL_dV         # (PLAN_DIM, ATTN_DIM)
        dL_dbV = dL_dV.sum(axis=0)

        grads = {
            "W_Q": dL_dWQ, "b_Q": dL_dbQ,
            "W_K": dL_dWK, "b_K": dL_dbK,
            "W_V": dL_dWV, "b_V": dL_dbV,
            "W_h": dL_dWh, "b_h": dL_dbh,
            "W_o": dL_dWo, "b_o": dL_dbo.reshape(self.b_o.shape),
        }
        if return_dR:
            return grads, dL_dQ @ self.W_Q.T   # dL/dR, (batch, RUNNER_CONTEXT_DIM)
        return grads

    # -- The graph block's arrays ---------------------------------------------

    def _param(self, name: str) -> np.ndarray:
        """A trained array by weight name: G_<n> is the graph encoder's array n, any other name the scorer's."""
        if name.startswith("G_"):
            return getattr(self._graph, name[2:])
        return getattr(self, name)

    def _set_param(self, name: str, value: np.ndarray) -> None:
        """Set a trained array by weight name, as _param reads it."""
        if name.startswith("G_"):
            setattr(self._graph, name[2:], value)
        else:
            setattr(self, name, value)

    def _graph_snapshot(self) -> dict:
        """The graph's arrays as G_* weights while train() trains the block; otherwise nothing."""
        if self._graph is None:
            return {}
        return {f"G_{n}": getattr(self._graph, n).copy() for n in self._graph.weight_names()}

    def _graph_step(self, graph, R_b: np.ndarray, P_b: np.ndarray, y_b: np.ndarray,
                    runners: np.ndarray) -> Tuple[np.ndarray, dict, float, dict]:
        """
        One training batch with the graph block. Columns 3-34
        of R_b are filled with g for the batch's distinct runners. Training rows
        are not clipped: the range is the identity on them, so the clip mask
        is 1. Then the forward and backward pass run, and dL/dR's graph columns,
        summed per runner, are backpropagated through the block. Returns the
        scores, the cache, the loss and every gradient, the graph's as G_* for
        the one Adam step.
        """
        ids, inverse = np.unique(runners, return_inverse=True)
        G, gcache = graph._forward([str(r) for r in ids])
        cols = list(GRAPH_CONTEXT_COLUMNS)
        R_b[:, cols] = G.astype(np.float32)[inverse]
        scores, cache = self._batch_forward(R_b, P_b, dropout=True)
        loss = self._objective(scores, y_b, cache)
        grads, dR = self._backward(scores, y_b, cache, R_b, P_b, return_dR=True)
        dG = np.zeros((len(ids), len(cols)), dtype=np.float64)
        np.add.at(dG, inverse, dR[:, cols].astype(np.float64))
        for name, grad in graph._backward(gcache, dG).items():
            grads[f"G_{name}"] = grad
        return scores, cache, loss, grads

    def _fill_graph_columns(self, graph, R: np.ndarray, runners: np.ndarray) -> None:
        """Columns 3-34 of R, in place: each row's runner's current g, clipped to the pool runners' current
        range (validation rows)."""
        ids, inverse = np.unique(runners, return_inverse=True)
        G, _ = graph._forward([str(r) for r in ids])
        lo, hi = graph.pool_range()
        g = np.clip(G.astype(np.float32).astype(np.float64), lo, hi).astype(np.float32)
        R[:, list(GRAPH_CONTEXT_COLUMNS)] = g[inverse]

    # -- Adam optimizer ------------------------------------------------------

    def _adam_update(
        self,
        grads: dict,
        lr:    float = LEARNING_RATE,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps:   float = 1e-8,
    ) -> None:
        """Apply Adam parameter update (Kingma & Ba, 2014)."""
        self._adam_t += 1
        t = self._adam_t

        for name, grad in grads.items():
            param = self._param(name)   # a G_* name is the graph's array
            if f"{name}_m" not in self._adam_state:
                self._adam_state[f"{name}_m"] = np.zeros_like(param)
                self._adam_state[f"{name}_v"] = np.zeros_like(param)

            m = self._adam_state[f"{name}_m"]
            v = self._adam_state[f"{name}_v"]

            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * (grad ** 2)

            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)

            self._set_param(name, param - lr * m_hat / (np.sqrt(v_hat) + eps))
            self._adam_state[f"{name}_m"] = m
            self._adam_state[f"{name}_v"] = v

    # -- Objective -----------------------------------------------------------

    def _objective(self, scores: np.ndarray, y: np.ndarray, cache: dict) -> float:
        """2 x BCE, the loss _backward differentiates. train() reports it and early-stops on it."""
        return 2.0 * _bce_with_logits(cache["logits"], y)

    # -- Training ------------------------------------------------------------

    def train(
        self,
        runner_contexts: np.ndarray,   # (n, RUNNER_CONTEXT_DIM)
        plan_features:   np.ndarray,   # (n, PLAN_DIM)
        targets:         np.ndarray,   # (n,)
        groups:          Optional[np.ndarray] = None,   # (n,) runner_id
        held_out:        Optional[Iterable[str]] = None,   # runner_ids
        graph=None,                                       # GraphEncoder
    ) -> None:
        """
        Train the cross-attention scorer via mini-batch Adam gradient descent.

        With groups, every row of the held-out runners is
        held out for early stopping. held_out is the set the arm passes
        (TFNRecommender.train, TFNNoPhysioRecommender.train: the set their
        graph pool and profile features are fitted without); given groups
        alone it is validation_runners(unique(groups)), the shared set every
        early-stopping arm holds out (src/data_gen/validation_runners.py).
        Neither takes a draw from this scorer's generator, so the set moves
        with neither random_seed nor seed_training_stream. Without groups
        the split is by row, int(n x VALIDATION_SPLIT) rows drawn from the
        generator: no arm reaches it; tests use it. The
        standardization is fitted on the training rows, after the split,
        and both splits are standardized with it before the first epoch.
        Training batches pass through dropout on H (_train_dropout); the
        validation pass does not.

        Args:
            runner_contexts: Runner context vectors (Banister + graph +
                             profile), unstandardized.
                             Shape (n, RUNNER_CONTEXT_DIM).
            plan_features:   Plan feature vectors, unstandardized.
                             Shape (n, PLAN_DIM).
            targets:         Adherence score labels. Shape (n,).
            groups:          Each row's runner_id. Shape (n,).
            held_out:        The held-out runner_ids; needs groups. Defaults
                             to validation_runners(unique(groups)).
            graph:           The graph encoder,
                             fitted with its response table; needs groups.
                             Columns 3-34 are then g, refilled per batch
                             after the one-time standardization, and
                             the block trains in the same Adam steps, its
                             arrays in every snapshot. With None, there is
                             no graph block.
        """
        n = len(targets)
        if graph is not None and groups is None:
            raise ValueError("the graph block reads each row's runner: graph needs groups")
        if groups is None:
            if held_out is not None:
                raise ValueError("held_out names runners: it needs groups, each row's runner_id")
            # The row path, no arm's: shuffle before splitting
            val_size = int(n * VALIDATION_SPLIT)
            idx      = self._rng.permutation(n)
            split    = f"val={val_size}"
        else:
            # Every row of the shared held-out runners
            groups   = np.asarray(groups)
            runners  = np.unique(groups)
            held     = sorted(validation_runners(runners) if held_out is None else {str(r) for r in held_out})
            is_val   = np.isin(groups, held)
            val_size = int(is_val.sum())
            if val_size == 0 or val_size == n:
                raise ValueError(f"the held-out runners leave {n - val_size} training and {val_size} "
                                 f"validation rows of {n}: both must be non-empty")
            idx      = np.concatenate([np.flatnonzero(~is_val), np.flatnonzero(is_val)])
            split    = f"val={val_size} ({int(np.isin(runners, held).sum())} of {len(runners)} runners)"
        train_size = n - val_size

        R_tr, R_val = runner_contexts[idx[:train_size]], runner_contexts[idx[train_size:]]
        P_tr, P_val = plan_features[idx[:train_size]],   plan_features[idx[train_size:]]
        y_tr, y_val = targets[idx[:train_size]],          targets[idx[train_size:]]
        g_tr = g_val = None
        if graph is not None:   # each row's runner, for g
            g_tr, g_val = groups[idx[:train_size]], groups[idx[train_size:]]

        # Standardize every input with the training rows' statistics
        # With the training rows' runners, for the runner-level rule
        self._fit_standardization(R_tr, P_tr, groups=None if groups is None else groups[idx[:train_size]],
                                  graph=graph is not None)
        R_tr,  P_tr  = self._standardize(R_tr,  P_tr)
        R_val, P_val = self._standardize(R_val, P_val)

        print(f"[{self._label}] Training on {train_size} entries  "
              f"{split}  max_epochs={MAX_EPOCHS}  "
              f"patience={EARLY_STOP_PAT}  dropout={DROPOUT_RATE}")

        best_val_loss  = float("inf")
        self._graph    = graph   # its arrays are G_* weights until training ends
        best_weights   = self._snapshot_weights()
        patience_count = 0
        best_epoch     = 0       # the epoch whose weights are kept (0: the initial weights)
        stopped_by_patience = False

        for epoch in range(1, MAX_EPOCHS + 1):
            # Mini-batch training
            perm       = self._rng.permutation(train_size)
            train_loss = 0.0
            n_batches  = 0

            for start in range(0, train_size, BATCH_SIZE):
                batch_idx = perm[start:start + BATCH_SIZE]
                R_b = R_tr[batch_idx]
                P_b = P_tr[batch_idx]
                y_b = y_tr[batch_idx]

                if graph is None:
                    scores, cache = self._batch_forward(R_b, P_b, dropout=True)
                    loss          = self._objective(scores, y_b, cache)
                    grads         = self._backward(scores, y_b, cache, R_b, P_b)
                else:   # g filled, then one Adam step over both
                    scores, cache, loss, grads = self._graph_step(graph, R_b, P_b, y_b, g_tr[batch_idx])
                self._adam_update(grads)

                train_loss += loss
                n_batches  += 1

            train_loss /= max(n_batches, 1)

            # Validation loss
            if graph is not None:   # g, clipped to the pool's current range
                self._fill_graph_columns(graph, R_val, g_val)
            val_scores, val_cache = self._batch_forward(R_val, P_val)
            val_loss              = self._objective(val_scores, y_val, val_cache)

            self._history["train_loss"].append(train_loss)
            self._history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                best_weights   = self._snapshot_weights()
                patience_count = 0
                best_epoch     = epoch
            else:
                patience_count += 1

            if patience_count >= EARLY_STOP_PAT:
                print(f"[{self._label}] Early stopping at epoch {epoch}  "
                      f"best_val_loss={best_val_loss:.6f}")
                stopped_by_patience = True
                break

        self._restore_weights(best_weights)
        if graph is not None:
            # The kept epoch's arrays are restored; its pool range of g bounds columns 3-34
            # at selection, merged ahead of the static range of 35-60
            graph.mark_trained()
            self._graph = None
            self.ctx_bound_columns = np.concatenate([np.array(GRAPH_CONTEXT_COLUMNS, dtype=np.int64),
                                                     self.ctx_bound_columns])
            self.ctx_lo = np.concatenate([graph.clip_lo, self.ctx_lo])
            self.ctx_hi = np.concatenate([graph.clip_hi, self.ctx_hi])
        self._trained = True
        epochs_run    = len(self._history["train_loss"])
        print(f"[{self._label}] Training complete  "
              f"epochs={epochs_run}  best_val_loss={best_val_loss:.6f}")
        # What ended this call's training (epoch, not the cumulative history, counts it)
        self.stop_record = stop_record(stopped_by_patience, best_epoch, epoch, MAX_EPOCHS)
        print(f"[{self._label}] {format_stop_record(self.stop_record)}")
        # The kept epoch's validation loss, the arm's own selection score
        self.best_val_loss = float(best_val_loss)

    # -- Inference -----------------------------------------------------------

    def score(
        self,
        runner_context: np.ndarray,
        plan_features:  np.ndarray,
    ) -> float:
        """
        Score a single runner-plan pair.

        Args:
            runner_context: float32 (RUNNER_CONTEXT_DIM,)
            plan_features:  float32 (PLAN_DIM,)

        Returns:
            Predicted adherence score ∈ [0.0, 1.0].

        Raises:
            RuntimeError: If called before train() or load().
        """
        if not self._trained:
            raise RuntimeError(
                "CrossAttentionScorer must be trained before scoring. "
                "Call scorer.train() first."
            )
        score, _ = self._forward(*self._standardize(runner_context, plan_features))
        return score

    def select_plan(
        self,
        runner_context: np.ndarray,
        candidates:     List[dict],
    ) -> dict:
        """
        Score all candidate plans and return the highest-scoring one.

        Args:
            runner_context: float32 (RUNNER_CONTEXT_DIM,)
            candidates:     List of candidate plan dicts.

        Returns:
            The candidate dict with the highest predicted adherence score.

        Raises:
            RuntimeError: If called before train() or load().
        """
        if not self._trained:
            raise RuntimeError(
                "CrossAttentionScorer must be trained before selecting plans."
            )

        best_score     = -float("inf")
        best_candidate = candidates[0]

        for candidate in candidates:
            if candidate.get("prescribed_activity_type") == "rest":
                continue
            plan_feat = _plan_features(candidate)
            s         = self.score(runner_context, plan_feat)
            if s > best_score:
                best_score     = s
                best_candidate = candidate

        return best_candidate

    @property
    def is_trained(self) -> bool:
        """True if the scorer has been trained or loaded."""
        return self._trained

    # -- Weight snapshot / restore -------------------------------------------

    def _snapshot_weights(self) -> dict:
        """Return a deep copy of all weight matrices, the graph's too while it trains."""
        snapshot = {
            name: getattr(self, name).copy()
            for name in ["W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V",
                         "W_h", "b_h", "W_o", "b_o"]
        }
        snapshot.update(self._graph_snapshot())
        return snapshot

    def _restore_weights(self, snapshot: dict) -> None:
        """Restore weights from a snapshot (used by early stopping)."""
        for name, val in snapshot.items():
            self._set_param(name, val.copy())

    # -- Persistence ---------------------------------------------------------

    def _load_standardization(self, data) -> None:
        """The saved statistics; a file saved without the training range is refused."""
        self._init_standardization()
        missing = [name for name in RANGE_NAMES if name not in data]
        if missing:
            raise ValueError(f"no training range {missing} in the saved scorer: saved without one; retrain")
        for name in STANDARDIZATION_NAMES:
            if name in data:
                setattr(self, name, data[name])

    def save(self, path: str = DEFAULT_SAVE_PATH) -> None:
        """Serialize all weight matrices and the input standardization to a .npz file."""
        if not self._trained:
            raise RuntimeError("Cannot save an untrained scorer.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path,
                 W_Q=self.W_Q, b_Q=self.b_Q,
                 W_K=self.W_K, b_K=self.b_K,
                 W_V=self.W_V, b_V=self.b_V,
                 W_h=self.W_h, b_h=self.b_h,
                 W_o=self.W_o, b_o=self.b_o,
                 **{name: getattr(self, name) for name in STANDARDIZATION_NAMES})
        print(f"[CrossAttentionScorer] Saved -> {path}")

    def load(self, path: str = DEFAULT_SAVE_PATH) -> None:
        """Load weight matrices and the input standardization from a .npz file."""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No saved scorer found at '{path}'. Run training first."
            )
        data     = np.load(path)
        self.W_Q = data["W_Q"]; self.b_Q = data["b_Q"]
        self.W_K = data["W_K"]; self.b_K = data["b_K"]
        self.W_V = data["W_V"]; self.b_V = data["b_V"]
        self.W_h = data["W_h"]; self.b_h = data["b_h"]
        self.W_o = data["W_o"]; self.b_o = data["b_o"]
        self._load_standardization(data)
        self._trained = True
        print(f"[CrossAttentionScorer] Loaded <- {path}")

