"""
sasrec_recommender.py
---------------------
Digital Talaria – SASRec Model
Self-Attentive Sequential Recommender (Canonical Baseline)

Implements a domain-adapted SASRec (Kang & McAuley, 2018) as the canonical
sequential Transformer baseline (Tier 3) in the Digital Talaria five-model
comparison study. Serves as the direct foil for the custom Transformer
(Tier 4), enabling an empirical demonstration that the adherence-score
reformulation outperforms the standard next-item prediction objective on
this domain.

Architectural distinction from the custom Transformer (Tier 4):
    The defining characteristic of SASRec versus the custom Transformer
    is the causal (unidirectional) attention mask. SASRec's attention
    mechanism allows each position to attend only to prior positions in
    the sequence — not future positions. This is enforced via a causal
    mask (upper triangular -inf bias) identical to the original paper.

    The custom Transformer (Tier 4) uses bidirectional attention, allowing
    each token to attend to all positions in the sequence. Bidirectional
    attention is appropriate for the adherence-score regression objective
    because the full sequence context is available at training time.
    SASRec's causal constraint is appropriate for the standard next-item
    prediction setting where future interactions are not yet observed.

    This architectural difference is the primary dissertation argument:
    the adherence-score reformulation (Tier 4) outperforms the standard
    next-item objective (Tier 3 / SASRec) because adherence prediction
    benefits from full sequence context.

Architecture (Kang & McAuley, 2018 — domain adapted):
    Input     : padded token sequence of shape (MAX_SEQ_LEN, TOKEN_DIM)
                shared with the custom Transformer via sequence_encoder.py
    Projection: Dense(D_MODEL) — projects TOKEN_DIM → D_MODEL
    Attention : 2 × SASRecLayer
                    CausalMultiHeadAttention(num_heads=2, key_dim=D_MODEL//2)
                    + residual + LayerNorm (Post-LN, per original paper)
                    + FeedForward(D_FF) + residual + LayerNorm
    Pooling   : last real (non-padding) token position
    Output    : Dense(32, relu) → Dense(1, sigmoid)
                Predicts adherence score ∈ [0.0, 1.0] for each candidate

Architecture decisions relative to custom Transformer:
    Post-LN normalization — matches original SASRec paper (Kang & McAuley,
    2018). The custom Transformer uses Pre-LN (Xiong et al., 2020) for
    more stable gradients on small datasets.

    NUM_HEADS = 2 — SASRec original uses 1 head; 2 heads gives slightly
    richer attention without exceeding the domain-adapted parameter budget.
    The custom Transformer uses 4 heads.

    Causal mask — SASRec's defining constraint. Enforced via an upper-
    triangular boolean mask that prevents each position from attending
    to future positions. The custom Transformer has no such constraint.

Shared infrastructure:
    SASRec reuses the sequence_encoder.py TOKEN_DIM=34, MAX_SEQ_LEN=140,
    encode_history(), encode_candidate(), and normalize_sequence() from
    the custom Transformer. This ensures that the only architectural
    difference between Tier 3 and Tier 4 is the attention mechanism and
    training objective — not the input representation.

Training:
    Supervised regression on (sequence, adherence_score) pairs from the
    same independent pre-simulation training logs as the custom Transformer.
    Loss: mean squared error. Optimizer: Adam, lr=0.001. Early stopping
    on validation MSE with patience=5. Validation: the shared held-out
    runners' rows (src/data_gen/validation_runners.py).

    Note on "standard SASRec objective": The original SASRec paper uses
    binary cross-entropy over next-item prediction (hit rate / NDCG).
    This domain adaptation trains on adherence score regression instead,
    maintaining the causal attention architecture while aligning the
    evaluation metric with the other four models. This is the methodological
    choice to defend in Chapter 4: SASRec's causal constraint is tested
    against the same adherence-score target as all other models.

Inference:
    Identical to the custom Transformer: for each candidate plan, the
    runner's log history is encoded as a padded sequence. The candidate
    is appended as the final sequence position. The model predicts an
    adherence score for that position. The highest-scoring candidate is
    selected.

References:
    Kang & McAuley (2018)      — Self-Attentive Sequential Recommendation
    Vaswani et al. (2017)      — Attention Is All You Need
    Xiong et al. (2020)        — On Layer Normalization in the Transformer
    Kingma & Ba (2014)         — Adam optimizer
    Chen & Guestrin (2016)     — XGBoost (peer model reference)
    Daniels (2022)             — periodization phase structure (ch. 16)
    Kraemer & Ratamess (2004)  — progressive overload principles
    Nielsen et al. (2012)      — 10% Rule for injury prevention
"""

from __future__ import annotations

import os
# The declared start-up, in one place (src/models/keras_startup.py), before TensorFlow
# loads.
from src.models import keras_startup  # noqa: E402
keras_startup.configure()
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from typing import List, Optional, Tuple

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.profile_loader import require_profiles
from src.data_gen.performance_log import PerformanceLog, proposed_plan
from src.data_gen.log_store import LogStore
from src.data_gen.validation_runners import validation_runners
from src.models.keras_inference import graph_inference
from src.models.stop_cause import format_stop_record, keras_stop_record
from src.models.transformer.sequence_encoder import (
    TOKEN_DIM,
    MAX_SEQ_LEN,
    encode_history,
    encode_candidate,
    place_candidate,
    normalize_sequence,
    normalize_token,
    corpus_statistics,
    normalization_path,
    save_normalization,
    load_normalization,
)

# ---------------------------------------------------------------------------
# Architecture hyperparameters
# ---------------------------------------------------------------------------

D_MODEL      = 64    # Projection and attention model dimension (matches custom Transformer)
D_FF         = 128   # Feed-forward inner dimension (matches custom Transformer)
NUM_HEADS    = 2     # SASRec uses fewer heads than custom Transformer (4)
NUM_LAYERS   = 2     # Same depth as custom Transformer for fair comparison
DROPOUT_RATE = 0.1   # Dropout in attention and feed-forward sub-layers
# The output head's hidden width, named so the tuning width multiplier can reach it.
HEAD_HIDDEN  = 32
# The tuning hook: src/tuning/tuning_harness.py records the setting here when it applies it in a trial's or a
# cell's own process (it sets D_MODEL, D_FF, HEAD_HIDDEN and DROPOUT_RATE, read at call time below). None:
# nothing is changed.
TUNING_SETTING = None

# Training hyperparameters — identical to custom Transformer for fair comparison
LEARNING_RATE    = 0.001
BATCH_SIZE       = 32
MAX_EPOCHS       = 100
EARLY_STOP_PAT   = 5
# Validation is the shared held-out runners' rows (src/data_gen/validation_runners.py), not
# Keras's last fraction of the rows; VALIDATION_SPLIT is retired

# Default model save path
DEFAULT_MODEL_PATH = os.path.join(
    "data", "sasrec", "model", "sasrec_recommender.weights.h5"
)


# ---------------------------------------------------------------------------
# SASRec encoder layer — causal (unidirectional) attention
# ---------------------------------------------------------------------------

class SASRecLayer(keras.layers.Layer):
    """
    Single SASRec encoder layer: causal multi-head self-attention followed
    by a position-wise feed-forward network, each with a residual
    connection and Post-LN layer normalization (original paper convention).

    The causal mask prevents each position from attending to future
    positions, enforcing the unidirectional constraint that defines
    SASRec's sequential recommendation paradigm. This is the primary
    architectural distinction from the custom Transformer (Tier 4), which
    uses bidirectional attention.

    Post-LN is used here (layer norm after residual) to match the original
    SASRec implementation. The custom Transformer uses Pre-LN.

    Args:
        d_model:      Model dimension (input and output).
        num_heads:    Number of attention heads.
        d_ff:         Inner dimension of the feed-forward network.
        dropout_rate: Dropout probability.
    """

    def __init__(
        self,
        d_model:      int,
        num_heads:    int,
        d_ff:         int,
        dropout_rate: float,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.d_model      = d_model
        self.num_heads    = num_heads
        self.d_ff         = d_ff
        self.dropout_rate = dropout_rate

        # Causal multi-head self-attention
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate,
        )
        self.drop_attn = layers.Dropout(dropout_rate)
        self.ln_1      = layers.LayerNormalization(epsilon=1e-6)   # Post-LN

        # Position-wise feed-forward
        self.ff_1    = layers.Dense(d_ff,    activation="relu")
        self.ff_2    = layers.Dense(d_model, activation=None)
        self.drop_ff = layers.Dropout(dropout_rate)
        self.ln_2    = layers.LayerNormalization(epsilon=1e-6)   # Post-LN

    def call(
        self,
        x:            tf.Tensor,
        causal_mask:  Optional[tf.Tensor] = None,
        training:     bool = False,
    ) -> tf.Tensor:
        """
        Forward pass for one SASRec encoder layer.

        Args:
            x:           Input tensor of shape (batch, seq_len, d_model).
            causal_mask: Boolean keep-mask of shape
                         (1 or batch, 1, seq_len, seq_len): True = attend.
                         Future positions are False, and so are
                         padding keys when the model has a padding mask.
                         If None, no causal constraint is applied.
            training:    Whether in training mode.

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        # Causal self-attention (Post-LN: norm after residual)
        attn_out = self.attention(
            query=x,
            value=x,
            key=x,
            attention_mask=causal_mask,
            training=training,
        )
        x = self.ln_1(x + self.drop_attn(attn_out, training=training))

        # Feed-forward (Post-LN: norm after residual)
        ff_out = self.ff_2(self.ff_1(x))
        x = self.ln_2(x + self.drop_ff(ff_out, training=training))

        return x

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "d_model":      self.d_model,
            "num_heads":    self.num_heads,
            "d_ff":         self.d_ff,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ---------------------------------------------------------------------------
# SASRec model
# ---------------------------------------------------------------------------

class SASRecModel(keras.Model):
    """
    Full SASRec model as a Keras model.

    Accepts a padded token sequence and predicts an adherence score for
    the final (most recent) token position — which at inference time holds
    the candidate plan token.

    The causal mask is constructed internally at call time based on the
    sequence length. Each position i can only attend to positions j ≤ i.

    This model is not called directly; use SASRecRecommender which wraps
    it with train(), select_plan(), save(), and load().
    """

    def __init__(
        self,
        d_model:      int   = D_MODEL,
        num_heads:    int   = NUM_HEADS,
        d_ff:         int   = D_FF,
        num_layers:   int   = NUM_LAYERS,
        dropout_rate: float = DROPOUT_RATE,
        head_hidden:  int   = HEAD_HIDDEN,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.d_model      = d_model
        self.num_heads    = num_heads
        self.d_ff         = d_ff
        self.num_layers   = num_layers
        self.dropout_rate = dropout_rate

        # Project TOKEN_DIM → D_MODEL
        self.input_projection = layers.Dense(
            d_model, activation=None, name="input_projection"
        )

        # Stack of SASRec encoder layers
        self.encoder_layers = [
            SASRecLayer(d_model, num_heads, d_ff,
                        dropout_rate, name=f"sasrec_{i}")
            for i in range(num_layers)
        ]

        # Output head — identical to custom Transformer
        self.head_dense   = layers.Dense(head_hidden, activation="relu", name="head_dense")
        self.head_output  = layers.Dense(1,  activation="sigmoid", name="output")
        self.head_dropout = layers.Dropout(dropout_rate)

    def _build_causal_mask(self, seq_len: int) -> tf.Tensor:
        """
        Build a causal boolean KEEP-mask of shape (1, 1, seq_len, seq_len).

        True on and below the diagonal (present and past: attend), False
        above it (future: blocked). Keras MultiHeadAttention expects a
        keep-mask and casts what it is given to bool
        (multi_head_attention.py:674); an additive bias
        (0 allowed, -1e9 blocked) would be inverted by that cast, which would fully
        mask the scored query and leave history dead.

        The mask is broadcast over batch and head dimensions.

        Args:
            seq_len: Sequence length.

        Returns:
            bool Tensor of shape (1, 1, seq_len, seq_len).
        """
        # Lower-triangular matrix of ones (attend to current and past)
        mask = tf.linalg.band_part(
            tf.ones((seq_len, seq_len), dtype=tf.float32), -1, 0
        )
        # Shape: (1, 1, seq_len, seq_len) for broadcasting
        return tf.cast(mask, tf.bool)[tf.newaxis, tf.newaxis, :, :]

    def call(
        self,
        inputs,
        training: bool = False,
    ) -> tf.Tensor:
        """
        Forward pass.

        Args:
            inputs:   Either a tuple (sequences, padding_mask) from
                      model.fit(), or a single sequence tensor.
                      sequences: float32 (batch, MAX_SEQ_LEN, TOKEN_DIM)
                      padding_mask: bool (batch, MAX_SEQ_LEN), True = real.
                      ANDed into the causal keep-mask:
                      the encoder LEFT-pads, so causality excludes no
                      padding and the mask has to.
            training: Whether in training mode.

        Returns:
            float32 Tensor of shape (batch, 1) — predicted adherence score
            for the last sequence position.
        """
        if isinstance(inputs, (list, tuple)):
            sequences, padding_mask = inputs[0], inputs[1]
        else:
            sequences, padding_mask = inputs, None

        # Project input tokens to model dimension
        x        = self.input_projection(sequences)   # (batch, seq_len, d_model)
        seq_len  = tf.shape(x)[1]

        # Build causal mask — enforces unidirectional attention
        causal_mask = self._build_causal_mask(
            MAX_SEQ_LEN   # use fixed length for consistency across calls
        )
        # Keep a key only if it is causal AND real.
        # Shape (batch, 1, seq_len, seq_len), boolean.
        if padding_mask is not None:
            causal_mask = tf.logical_and(
                causal_mask,
                tf.cast(padding_mask, tf.bool)[:, tf.newaxis, tf.newaxis, :],
            )

        # Pass through stacked SASRec encoder layers with causal mask
        for enc_layer in self.encoder_layers:
            x = enc_layer(x, causal_mask=causal_mask, training=training)

        # Extract last sequence position — candidate token at inference time
        last_token = x[:, -1, :]   # (batch, d_model)

        # Output head
        out = self.head_dropout(last_token, training=training)
        out = self.head_dense(out)
        out = self.head_output(out)   # (batch, 1)

        return out

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "d_model":      self.d_model,
            "num_heads":    self.num_heads,
            "d_ff":         self.d_ff,
            "num_layers":   self.num_layers,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ---------------------------------------------------------------------------
# Training data builder — shared with custom Transformer
# ---------------------------------------------------------------------------

def build_training_data(
    profiles: List[RunnerProfile],
    log_dir:  str,
    stats:    dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build (sequences, masks, targets, runner_ids) training arrays from PerformanceLog
    entries in the given log directory.

    Identical to transformer_recommender.build_training_data() — SASRec
    and the custom Transformer train on the same data representation. The
    only difference is the attention mechanism used to process it.

    Args:
        profiles: All runner profiles (for feature extraction lookup).
        log_dir:  Directory containing per-runner JSON log files.

    Returns:
        sequences: float32 array of shape (n_entries, MAX_SEQ_LEN, TOKEN_DIM)
        masks:     bool array of shape (n_entries, MAX_SEQ_LEN)
        targets:   float32 array of shape (n_entries,)
        runner_ids: str array of shape (n_entries,), each row's runner

    Raises:
        RuntimeError: If no valid training entries are found.
    """
    store       = LogStore(log_dir=log_dir)
    profile_map = {p.runner_id: p for p in profiles}

    all_sequences: List[np.ndarray] = []
    all_masks:     List[np.ndarray] = []
    all_targets:   List[float]      = []
    all_runner_ids: List[str]       = []

    all_logs = store.load_all_runners()

    # A log runner with no profile raises; skipping it would drop it from this arm's training rows
    require_profiles(all_logs, profile_map, "the profiles passed to sasrec build_training_data")
    for runner_id, entries in all_logs.items():
        profile = profile_map[runner_id]   # required above: every log runner has a profile

        entries_sorted = pf.observed(sorted(   # the plan-makers' view, rows and inputs alike
            entries, key=lambda e: (e.week_number, e.day_number)
        ))

        last_adherence   = 1.0
        last_actual_dist = 0.0
        # Each row is read at its week's read day, as select_plan reads it: the
        # history before the week, the parity set at (week, 1), and the rolling carry-over as it stood
        # at the week's first entry: the last non-rest entry before the week, which is what the selector
        # receives. (week, index of the week's first entry, carry-over then)
        week_start = (None, 0, last_adherence, last_actual_dist)

        for i, entry in enumerate(entries_sorted):
            if entry.week_number != week_start[0]:
                week_start = (entry.week_number, i, last_adherence, last_actual_dist)
            history = entries_sorted[:week_start[1]]

            if entry.prescribed_activity_type == "rest":
                # Rest is in no arm's selection pool and scores 1.0 by construction
                # (adherence_model.simulate_adherence), so it is not a training row; logreg's criterion. The entry stays in
                # later rows' history. The carry-over does not advance past it: the selector's last_adh and
                # last_dist move only on a non-rest day (the simulations' _run_week), so a rest day's 1.0 and
                # zero distance do not stand in for the last session.
                continue

            # The observed view on entries_sorted means a missed session is no row, no history and no
            # carry-over: the carry advances only on an observed non-rest entry, as the selector's does.

            # the parity set, in every token; at the week's read day
            parity = pf.parity_vector(entries_sorted, entry.week_number, 1)
            seq_tensor, mask_tensor = encode_history(profile, history, parity)
            seq_norm                = normalize_sequence(seq_tensor, mask_tensor, stats)

            candidate_dict = {
                "week_number":                 entry.week_number,
                "day_number":                  entry.day_number,
                "weekly_volume_at_entry_mi":   entry.weekly_volume_at_entry_mi,
                "training_phase":              entry.training_phase,
                # the plan proposed, not the corrected plan executed
                **proposed_plan(entry),
            }
            candidate_token = normalize_token(encode_candidate(
                profile, candidate_dict, week_start[2], week_start[3], parity
            ), stats)

            # appended after the history, not written over its newest entry
            seq_np, mask_np = place_candidate(
                seq_norm.numpy(), mask_tensor.numpy(), candidate_token.numpy()
            )

            all_sequences.append(seq_np)
            all_masks.append(mask_np)
            all_targets.append(float(entry.adherence_score))
            all_runner_ids.append(runner_id)

            last_adherence   = entry.adherence_score
            last_actual_dist = entry.actual_distance_mi

    if not all_sequences:
        raise RuntimeError(
            f"No valid training entries found in '{log_dir}'. "
            "Ensure the pre-simulation has been run before training."
        )

    sequences = np.stack(all_sequences, axis=0).astype(np.float32)
    masks     = np.stack(all_masks,     axis=0)
    targets   = np.array(all_targets,   dtype=np.float32)

    return sequences, masks, targets, np.array(all_runner_ids)


# ---------------------------------------------------------------------------
# SASRec recommender — public API
# ---------------------------------------------------------------------------

class SASRecRecommender:
    """
    Self-attentive sequential recommender (SASRec) for Digital Talaria.

    Serves as the canonical sequential Transformer baseline (Tier 3) in
    the five-model architectural comparison study. Directly comparable to
    the custom Transformer (Tier 4), with the causal attention constraint
    as the primary architectural distinction.

    Exposes the same train() / select_plan() / save() / load() interface
    as TransformerRecommender, enabling symmetric simulation runners.

    The log_history and last_adherence / last_actual_distance arguments
    required by select_plan() match the TransformerRecommender interface
    exactly, so the SASRec simulation runner is a near-identical clone of
    transformer_simulation.py with model references swapped.

    Usage:
        recommender = SASRecRecommender()
        recommender.train(profiles, log_dir="data/sasrec/training_logs")
        best_plan = recommender.select_plan(
            profile, candidates, log_history, last_adherence, last_distance
        )
    """

    def __init__(self) -> None:
        self.model:    Optional[SASRecModel] = None
        self._trained: bool = False
        self.normalization: Optional[dict] = None   # training-corpus statistics
        self._forward = None   # graph-mode forward pass, built after train() / load()

    @property
    def is_trained(self) -> bool:
        """True if the model has been successfully trained or loaded."""
        return self._trained

    # -- Training ------------------------------------------------------------

    def train(
        self,
        profiles: List[RunnerProfile],
        log_dir:  str,
    ) -> None:
        """
        Build training data from independent pre-simulation logs and train
        the SASRec model via supervised regression.

        The held-out runners' rows validate, as in every
        early-stopping arm. Early stopping monitors
        validation MSE with patience=EARLY_STOP_PAT. Identical training
        configuration to the custom Transformer for fair comparison.

        Args:
            profiles: All runner profiles (for feature extraction).
            log_dir:  Directory containing independent pre-simulation logs.
        """
        # The shared held-out runners of the runners whose logs train this arm. The
        # training-corpus statistics, computed once and frozen, are over the other runners'
        # log entries, rest kept; they normalize every row, the held-out runners' too, and selection
        held_out = validation_runners(LogStore(log_dir=log_dir).load_all_runners())
        self.normalization = corpus_statistics(profiles, log_dir, held_out=held_out)
        print("[SASRec] Building training dataset from logs...")
        sequences, masks, targets, runner_ids = build_training_data(profiles, log_dir, self.normalization)
        is_val = np.isin(runner_ids, sorted(held_out))
        if not is_val.any() or is_val.all():
            raise ValueError(f"the held-out runners leave {int((~is_val).sum())} training and "
                             f"{int(is_val.sum())} validation rows of {len(is_val)}")
        print(
            f"[SASRec] Training on {int((~is_val).sum())} entries, validating on {int(is_val.sum())} "
            f"({len(held_out)} held-out runners)  "
            f"seq_len={sequences.shape[1]}  token_dim={sequences.shape[2]}"
        )

        self.model = SASRecModel(
            d_model=D_MODEL,
            num_heads=NUM_HEADS,
            d_ff=D_FF,
            num_layers=NUM_LAYERS,
            dropout_rate=DROPOUT_RATE,
            head_hidden=HEAD_HIDDEN,
        )

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="mse",
            metrics=["mae"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=EARLY_STOP_PAT,
                restore_best_weights=True,
                verbose=0,
            )
        ]

        # Build model variables via dummy forward pass before fit()
        dummy_seq  = tf.zeros((1, MAX_SEQ_LEN, TOKEN_DIM), dtype=tf.float32)
        dummy_mask = tf.ones((1, MAX_SEQ_LEN), dtype=tf.bool)
        _ = self.model((dummy_seq, dummy_mask), training=False)

        self.model.fit(
            x=[sequences[~is_val], masks[~is_val]],
            y=targets[~is_val],
            batch_size=BATCH_SIZE,
            epochs=MAX_EPOCHS,
            validation_data=([sequences[is_val], masks[is_val]], targets[is_val]),
            callbacks=callbacks,
            verbose="auto",
        )

        self._trained = True
        self._forward = graph_inference(self.model, (dummy_seq, dummy_mask))
        epochs_run = len(self.model.history.history["loss"])
        print(f"[SASRec] Training complete. Epochs run: {epochs_run}")
        # What ended training, read from the EarlyStopping callback after fit
        self.stop_record = keras_stop_record(callbacks[0], epochs_run, MAX_EPOCHS)
        print(f"[SASRec] {format_stop_record(self.stop_record)}")

    # -- Inference -----------------------------------------------------------

    def select_plan(
        self,
        profile:              RunnerProfile,
        candidates:           List[dict],
        log_history:          List[PerformanceLog],
        last_adherence:       float,
        last_actual_distance: float,
    ) -> dict:
        """
        Score each candidate plan using causal attention over log history
        and return the highest-scoring candidate.

        For each candidate, the runner's log history is encoded as a padded
        sequence. The candidate token is placed at the final sequence
        position. The SASRec model predicts an adherence score using causal
        attention — each position attends only to prior positions. The
        highest-scoring candidate is selected.

        Identical inference procedure to TransformerRecommender.select_plan(),
        allowing direct comparison of bidirectional vs. causal attention
        in the same evaluation framework.

        Args:
            profile:              Runner profile for feature extraction.
            candidates:           List of candidate plan dicts (1 per day).
            log_history:          Runner's full log history to date.
            last_adherence:       Most recent adherence score.
            last_actual_distance: Most recent actual distance completed.

        Returns:
            The candidate dict with the highest predicted adherence score.

        Raises:
            RuntimeError: If called before train() or load().
        """
        if not self._trained or self.model is None:
            raise RuntimeError(
                "SASRecRecommender must be trained before calling "
                "select_plan(). Call recommender.train() first."
            )
        if self.normalization is None:
            raise RuntimeError(
                "No training-corpus normalization statistics: they are computed "
                "by train() and restored by load(), never from the sequence scored."
            )

        # the parity set at the pool's read day, in every token
        parity = pf.parity_vector(log_history, *pf.pool_read_day(candidates))
        seq_tensor, mask_tensor = encode_history(profile, log_history, parity)
        seq_norm                = normalize_sequence(seq_tensor, mask_tensor, self.normalization)
        # The candidate's slot is real, and the candidate is appended after the
        # history rather than written over its newest entry: place_candidate does both.
        seq_hist, mask_hist     = seq_norm.numpy(), mask_tensor.numpy()

        best_score     = -float("inf")
        best_candidate = candidates[0]

        for candidate in candidates:
            candidate_token = normalize_token(encode_candidate(
                profile, candidate, last_adherence, last_actual_distance, parity
            ), self.normalization)

            seq_np, mask_np = place_candidate(seq_hist, mask_hist, candidate_token.numpy())

            seq_batch  = tf.constant(seq_np[np.newaxis, :, :], dtype=tf.float32)
            mask_batch = tf.constant(mask_np[np.newaxis, :], dtype=tf.bool)

            score = float(
                self._forward(seq_batch, mask_batch)[0, 0].numpy()
            )

            if score > best_score:
                best_score     = score
                best_candidate = candidate

        return best_candidate

    # -- Persistence ---------------------------------------------------------

    def save(self, path: str = DEFAULT_MODEL_PATH) -> None:
        """Serialize trained model weights to disk."""
        if not self._trained or self.model is None:
            raise RuntimeError(
                "Cannot save an untrained model. Call train() first."
            )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_weights(path)
        # Training-corpus statistics, frozen at train(), beside the weights
        save_normalization(self.normalization, normalization_path(path))
        print(f"[SASRec] Model saved -> {path}")

    def load(self, path: str = DEFAULT_MODEL_PATH) -> None:
        """Deserialize previously saved model weights from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No saved model found at '{path}'. "
                "Run the SASRec simulation first to generate a model."
            )
        self.model = SASRecModel(
            d_model=D_MODEL,
            num_heads=NUM_HEADS,
            d_ff=D_FF,
            num_layers=NUM_LAYERS,
            dropout_rate=DROPOUT_RATE,
            head_hidden=HEAD_HIDDEN,
        )
        dummy_seq  = tf.zeros((1, MAX_SEQ_LEN, TOKEN_DIM), dtype=tf.float32)
        dummy_mask = tf.ones((1, MAX_SEQ_LEN), dtype=tf.bool)
        _ = self.model((dummy_seq, dummy_mask), training=False)
        self.model.load_weights(path)
        norm_path = normalization_path(path)
        if not os.path.exists(norm_path):
            raise FileNotFoundError(
                f"No normalization statistics at '{norm_path}' beside the SASRec weights."
            )
        self.normalization = load_normalization(norm_path)
        self._trained = True
        self._forward = graph_inference(self.model, (dummy_seq, dummy_mask))
        print(f"[SASRec] Model loaded <- {path}")