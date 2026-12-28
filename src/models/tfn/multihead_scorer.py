"""
multihead_scorer.py
-------------------
Digital Talaria – Talaria Fusion Network (TFN)
Multi-Head Cross-Attention Scorer

Extends CrossAttentionScorer with multi-head attention. Instead of a
single Q/K/V projection at ATTN_DIM=64, this scorer computes N_HEADS
parallel attention heads at HEAD_DIM = ATTN_DIM // N_HEADS = 16 each,
then concatenates and projects back to ATTN_DIM before the output head.

Architecture per head h ∈ {0 … N_HEADS-1}:

    Q_h = runner_context @ W_Q_h + b_Q_h    (HEAD_DIM,)
    K_h = plan_features  @ W_K_h + b_K_h    (HEAD_DIM,)
    V_h = plan_features  @ W_V_h + b_V_h    (HEAD_DIM,)
    α_h = sigmoid(Q_h · K_h / √HEAD_DIM)   (held at 1 when use_attention is False)
    C_h = α_h × V_h                         (HEAD_DIM,)

Multi-head concatenation:

    C_all = concat([C_0, C_1, ..., C_{N-1}])  (ATTN_DIM,)
    Q_all = concat([Q_0, Q_1, ..., Q_{N-1}])  (ATTN_DIM,)
    Z     = concat([Q_all, C_all])             (2 × ATTN_DIM,)
    H     = ReLU(Z @ W_h + b_h)               (HIDDEN_DIM,)
    score = sigmoid(H @ W_o + b_o)            scalar

Motivation:
    The single-head scorer attends to plan features through one lens.
    Multi-head attention allows simultaneous specialization:
        Head 0: RPE and intensity alignment
        Head 1: Volume and load compatibility
        Head 2: Activity type fit with runner context
        Head 3: Temporal context (week/phase position)
    These specializations emerge from training — they are not hard-coded.

Backward compatibility:
    Fully compatible with CrossAttentionScorer interface:
        scorer.score()        → adherence score (float)
        scorer.select_plan()  → highest-adherence candidate
        scorer.train()        → trains all heads jointly
        scorer.save/load()    → serializes all head weights

Can be combined with MultitaskCrossAttentionScorer via
MultiheadMultitaskScorer (defined at the bottom of this file).

References:
    Vaswani et al. (2017)  — Attention Is All You Need (multi-head attention)
    Michel et al. (2019)   — Are Sixteen Heads Really Better than One?
    Voita et al. (2019)    — Analyzing Multi-Head Self-Attention
"""

from __future__ import annotations

import math
import os
import numpy as np
from typing import Dict, List, Optional, Tuple

from src.models.tfn.cross_attention_scorer import (
    CrossAttentionScorer,
    _plan_features,
    _xavier, _zeros,
    _bce_with_logits,
    RUNNER_CONTEXT_DIM, PLAN_DIM, ATTN_DIM, HIDDEN_DIM,
    LEARNING_RATE, BATCH_SIZE, MAX_EPOCHS, EARLY_STOP_PAT, VALIDATION_SPLIT,
    STANDARDIZATION_NAMES,
)

# ---------------------------------------------------------------------------
# Multi-head constants
# ---------------------------------------------------------------------------

N_HEADS  = 4                        # number of parallel attention heads
HEAD_DIM = ATTN_DIM // N_HEADS      # = 16 per head

assert ATTN_DIM % N_HEADS == 0, (
    f"ATTN_DIM ({ATTN_DIM}) must be divisible by N_HEADS ({N_HEADS})"
)

DEFAULT_MH_SAVE_PATH = os.path.join(
    "data", "tfn", "model", "multihead_scorer.npz"
)


# ---------------------------------------------------------------------------
# Multi-head cross-attention scorer
# ---------------------------------------------------------------------------

class MultiheadCrossAttentionScorer(CrossAttentionScorer):
    """
    Multi-head extension of CrossAttentionScorer.

    Replaces the single Q/K/V projection with N_HEADS parallel heads,
    each attending at HEAD_DIM = ATTN_DIM // N_HEADS. Head outputs are
    concatenated and passed through the same output head as the parent.

    Fully backward-compatible — the same .train(), .score(), .select_plan(),
    .save(), and .load() interface as CrossAttentionScorer.
    """

    def __init__(self, random_seed: int = 42, use_attention: bool = True) -> None:
        # Do NOT call super().__init__() — it initializes single-head weights
        # we're replacing. Replicate only the non-weight initialization.
        self._rng = np.random.RandomState(random_seed)   # its own generator, not the global one
        self.use_attention = use_attention   # False holds every head's gate at 1 (TFN-noA)
        self._trained: bool = False
        self._history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": []
        }
        self._adam_state: Dict[str, np.ndarray] = {}
        self._adam_t: int = 0
        self._init_weights()
        self._init_standardization()
        self._dropout_rng = np.random.default_rng(random_seed)   # training dropout masks

    @property
    def _label(self) -> str:
        return "MultiheadScorer"

    def _init_weights(self) -> None:
        """Initialize N_HEADS sets of Q/K/V projections + shared output head."""
        for h in range(N_HEADS):
            setattr(self, f"W_Q_{h}", _xavier(RUNNER_CONTEXT_DIM, HEAD_DIM, self._rng))
            setattr(self, f"b_Q_{h}", _zeros((HEAD_DIM,)))
            setattr(self, f"W_K_{h}", _xavier(PLAN_DIM, HEAD_DIM, self._rng))
            setattr(self, f"b_K_{h}", _zeros((HEAD_DIM,)))
            setattr(self, f"W_V_{h}", _xavier(PLAN_DIM, HEAD_DIM, self._rng))
            setattr(self, f"b_V_{h}", _zeros((HEAD_DIM,)))

        # Output head: same shape as parent (2*ATTN_DIM → HIDDEN_DIM → 1)
        self.W_h = _xavier(2 * ATTN_DIM, HIDDEN_DIM, self._rng)
        self.b_h = _zeros((HIDDEN_DIM,))
        self.W_o = _xavier(HIDDEN_DIM, 1, self._rng)
        self.b_o = _zeros((1,))

    def _head_names(self) -> List[str]:
        """All per-head weight names."""
        names = []
        for h in range(N_HEADS):
            names += [f"W_Q_{h}", f"b_Q_{h}",
                      f"W_K_{h}", f"b_K_{h}",
                      f"W_V_{h}", f"b_V_{h}"]
        return names

    def _all_weight_names(self) -> List[str]:
        return self._head_names() + ["W_h", "b_h", "W_o", "b_o"]

    # -- Forward pass -------------------------------------------------------

    def _forward(
        self,
        runner_context: np.ndarray,   # (RUNNER_CONTEXT_DIM,)
        plan_features:  np.ndarray,   # (PLAN_DIM,)
    ) -> Tuple[float, dict]:
        """Multi-head forward pass — single sample."""
        # the buffers take the input's dtype, float32 in production
        Q_all = np.zeros(ATTN_DIM, dtype=runner_context.dtype)
        C_all = np.zeros(ATTN_DIM, dtype=runner_context.dtype)
        head_caches = []
        scale = math.sqrt(float(HEAD_DIM))

        for h in range(N_HEADS):
            W_Q_h = getattr(self, f"W_Q_{h}")
            b_Q_h = getattr(self, f"b_Q_{h}")
            W_K_h = getattr(self, f"W_K_{h}")
            b_K_h = getattr(self, f"b_K_{h}")
            W_V_h = getattr(self, f"W_V_{h}")
            b_V_h = getattr(self, f"b_V_{h}")

            Q_h = runner_context @ W_Q_h + b_Q_h   # (HEAD_DIM,)
            K_h = plan_features  @ W_K_h + b_K_h   # (HEAD_DIM,)
            V_h = plan_features  @ W_V_h + b_V_h   # (HEAD_DIM,)

            e_h     = float(np.clip(np.dot(Q_h, K_h) / scale, -30.0, 30.0))
            alpha_h = 1.0 / (1.0 + math.exp(-e_h)) if self.use_attention else 1.0
            C_h     = alpha_h * V_h                  # (HEAD_DIM,)

            s = h * HEAD_DIM
            e = s + HEAD_DIM
            Q_all[s:e] = Q_h
            C_all[s:e] = C_h
            head_caches.append({
                "Q_h": Q_h, "K_h": K_h, "V_h": V_h,
                "e_h": e_h, "alpha_h": alpha_h, "C_h": C_h,
            })

        Z = np.concatenate([Q_all, C_all])                       # (2*ATTN_DIM,)
        H = np.maximum(Z @ self.W_h + self.b_h, 0.0)            # (HIDDEN_DIM,)
        logit = float((H @ self.W_o + self.b_o).squeeze())
        score = 1.0 / (1.0 + math.exp(-logit))

        cache = {
            "runner_context": runner_context,
            "plan_features":  plan_features,
            "Q_all": Q_all, "C_all": C_all,
            "Z": Z, "H": H, "logit": logit, "score": score,
            "heads": head_caches,
            # Aliases for parent compatibility
            "alpha": head_caches[0]["alpha_h"],
        }
        return score, cache

    def _batch_forward(
        self,
        R: np.ndarray,   # (batch, RUNNER_CONTEXT_DIM)
        P: np.ndarray,   # (batch, PLAN_DIM)
        dropout: bool = False,
    ) -> Tuple[np.ndarray, dict]:
        """Multi-head batched forward pass; dropout applies training dropout to H."""
        batch = R.shape[0]
        scale = math.sqrt(float(HEAD_DIM))

        # the buffers take R's dtype, float32 in production, so a float64 check runs
        Q_all = np.zeros((batch, ATTN_DIM), dtype=R.dtype)
        C_all = np.zeros((batch, ATTN_DIM), dtype=R.dtype)
        head_caches = []

        for h in range(N_HEADS):
            W_Q_h = getattr(self, f"W_Q_{h}")
            b_Q_h = getattr(self, f"b_Q_{h}")
            W_K_h = getattr(self, f"W_K_{h}")
            b_K_h = getattr(self, f"b_K_{h}")
            W_V_h = getattr(self, f"W_V_{h}")
            b_V_h = getattr(self, f"b_V_{h}")

            Q_h = R @ W_Q_h + b_Q_h             # (batch, HEAD_DIM)
            K_h = P @ W_K_h + b_K_h             # (batch, HEAD_DIM)
            V_h = P @ W_V_h + b_V_h             # (batch, HEAD_DIM)

            e_h     = np.clip((Q_h * K_h).sum(axis=1) / scale, -30.0, 30.0)
            alpha_h = (1.0 / (1.0 + np.exp(-e_h)) if self.use_attention
                       else np.ones_like(e_h))                    # (batch,)
            C_h     = alpha_h[:, np.newaxis] * V_h               # (batch, HEAD_DIM)

            s = h * HEAD_DIM
            e = s + HEAD_DIM
            Q_all[:, s:e] = Q_h
            C_all[:, s:e] = C_h
            head_caches.append({
                "Q_h": Q_h, "K_h": K_h, "V_h": V_h,
                "e_h": e_h, "alpha_h": alpha_h, "C_h": C_h,
            })

        Z      = np.concatenate([Q_all, C_all], axis=1)          # (batch, 2*ATTN_DIM)
        H      = np.maximum(Z @ self.W_h + self.b_h, 0.0)        # (batch, HIDDEN_DIM)
        H, H_grad_scale = self._train_dropout(H, dropout)
        logits = (H @ self.W_o + self.b_o).squeeze(-1)            # (batch,)
        scores = 1.0 / (1.0 + np.exp(-logits))                   # (batch,)

        cache = {
            "Q_all": Q_all, "C_all": C_all,
            "Z": Z, "H": H, "H_grad_scale": H_grad_scale, "logits": logits,
            "heads": head_caches,
        }
        return scores, cache

    # -- Backpropagation ----------------------------------------------------

    def _backward(
        self,
        scores: np.ndarray,
        y:      np.ndarray,
        cache:  dict,
        R:      np.ndarray,
        P:      np.ndarray,
        return_dR: bool = False,
    ) -> dict:
        """Multi-head backprop. With return_dR it returns
        (grads, dL/dR), dL/dR = sum_h dQ_h @ W_Q_h^T."""
        batch  = scores.shape[0]
        Z      = cache["Z"]
        H      = cache["H"]
        logits = cache["logits"]
        heads  = cache["heads"]

        # Output head gradients
        d_out  = (scores - y) * 2.0 / batch       # (batch,)
        dW_o   = H.T @ d_out[:, np.newaxis]
        db_o   = d_out.sum(keepdims=True)

        dH     = d_out[:, np.newaxis] @ self.W_o.T  # (batch, HIDDEN_DIM)
        dH    *= (H > 0).astype(float) * cache.get("H_grad_scale", 1.0)   # ReLU gate, dropout rescaling

        dW_h   = Z.T @ dH
        db_h   = dH.sum(axis=0)

        dZ     = dH @ self.W_h.T                    # (batch, 2*ATTN_DIM)
        dQ_all = dZ[:, :ATTN_DIM]
        dC_all = dZ[:, ATTN_DIM:]

        grads  = {"W_h": dW_h, "b_h": db_h, "W_o": dW_o, "b_o": db_o}
        scale  = math.sqrt(float(HEAD_DIM))
        dR     = np.zeros_like(R)   # dL/dR, used only with return_dR

        for h in range(N_HEADS):
            hc = heads[h]
            s  = h * HEAD_DIM
            e  = s + HEAD_DIM

            dQ_h   = dQ_all[:, s:e]              # (batch, HEAD_DIM)
            dC_h   = dC_all[:, s:e]              # (batch, HEAD_DIM)

            alpha_h = hc["alpha_h"]              # (batch,)
            Q_h     = hc["Q_h"]
            K_h     = hc["K_h"]
            V_h     = hc["V_h"]

            # Gradient through C_h = alpha_h * V_h
            d_alpha_h = (dC_h * V_h).sum(axis=1)    # (batch,)
            dV_h      = alpha_h[:, np.newaxis] * dC_h

            # Gradient through alpha_h = sigmoid(e_h)
            d_e_h = d_alpha_h * alpha_h * (1.0 - alpha_h)

            # Gradient through e_h = (Q_h · K_h) / scale
            dQ_h  = dQ_h + d_e_h[:, np.newaxis] * K_h / scale
            dK_h  =        d_e_h[:, np.newaxis] * Q_h / scale

            grads[f"W_Q_{h}"] = R.T @ dQ_h
            grads[f"b_Q_{h}"] = dQ_h.sum(axis=0)
            grads[f"W_K_{h}"] = P.T @ dK_h
            grads[f"b_K_{h}"] = dK_h.sum(axis=0)
            grads[f"W_V_{h}"] = P.T @ dV_h
            grads[f"b_V_{h}"] = dV_h.sum(axis=0)
            if return_dR:
                dR = dR + dQ_h @ getattr(self, f"W_Q_{h}").T

        if return_dR:
            return grads, dR
        return grads

    # -- Objective ----------------------------------------------------------

    def _objective(self, scores: np.ndarray, y: np.ndarray, cache: dict) -> float:
        """2 x BCE: _backward applies 2 * (scores - y) / batch at the output logit."""
        return 2.0 * _bce_with_logits(cache["logits"], y)

    # -- Snapshot / restore -------------------------------------------------

    def _snapshot_weights(self) -> dict:
        snapshot = {name: getattr(self, name).copy()
                    for name in self._all_weight_names()}
        snapshot.update(self._graph_snapshot())   # the graph's arrays while it trains
        return snapshot

    def _restore_weights(self, snapshot: dict) -> None:
        for name, val in snapshot.items():
            self._set_param(name, val.copy())

    # -- Persistence --------------------------------------------------------

    def save(self, path: str = DEFAULT_MH_SAVE_PATH) -> None:
        if not self._trained:
            raise RuntimeError("Cannot save untrained scorer.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **{name: getattr(self, name)
                          for name in self._all_weight_names()
                          + list(STANDARDIZATION_NAMES)})
        print(f"[MultiheadScorer] Saved -> {path}")

    def load(self, path: str = DEFAULT_MH_SAVE_PATH) -> None:
        data = np.load(path)
        for name in self._all_weight_names():
            setattr(self, name, data[name])
        self._load_standardization(data)
        self._trained = True
        print(f"[MultiheadScorer] Loaded <- {path}")

    def describe_config(self) -> str:
        return (f"MultiheadCrossAttentionScorer  "
                f"n_heads={N_HEADS}  head_dim={HEAD_DIM}  "
                f"attn_dim={ATTN_DIM}  trained={self._trained}")


# ---------------------------------------------------------------------------
# Combined multi-head + multi-task scorer
# ---------------------------------------------------------------------------

class MultiheadMultitaskScorer(MultiheadCrossAttentionScorer):
    """
    Combined multi-head attention + multi-task output scorer.

    Merges MultiheadCrossAttentionScorer (N_HEADS attention heads) with
    the secondary injury risk and overtraining prediction heads from
    MultitaskCrossAttentionScorer.

    This is the most capable TFN scorer configuration.

    Output:
        Head 1: adherence_score    (primary, used for plan selection)
        Head 2: injury_risk_score  (secondary safety signal)
        Head 3: overtraining_score (secondary load signal)
    """

    def __init__(self, random_seed: int = 42) -> None:
        super().__init__(random_seed=random_seed)
        # Add secondary output heads
        self.W_inj = _xavier(HIDDEN_DIM, 1, self._rng)
        self.b_inj = _zeros((1,))
        self.W_otr = _xavier(HIDDEN_DIM, 1, self._rng)
        self.b_otr = _zeros((1,))

    @property
    def _label(self) -> str:
        return "MultiheadMultitaskScorer"

    def _all_weight_names(self) -> List[str]:
        return (super()._all_weight_names()
                + ["W_inj", "b_inj", "W_otr", "b_otr"])

    def _forward(
        self,
        runner_context: np.ndarray,
        plan_features:  np.ndarray,
    ) -> Tuple[float, dict]:
        score, cache = super()._forward(runner_context, plan_features)
        H = cache["H"]

        logit_inj = float((H @ self.W_inj + self.b_inj).squeeze())
        logit_otr = float((H @ self.W_otr + self.b_otr).squeeze())
        cache["score_inj"] = 1.0 / (1.0 + math.exp(-logit_inj))
        cache["score_otr"] = 1.0 / (1.0 + math.exp(-logit_otr))
        return score, cache

    def _batch_forward(
        self,
        R: np.ndarray,
        P: np.ndarray,
        dropout: bool = False,
    ) -> Tuple[np.ndarray, dict]:
        scores, cache = super()._batch_forward(R, P, dropout)
        H = cache["H"]
        logits_inj = (H @ self.W_inj + self.b_inj).squeeze(-1)
        logits_otr = (H @ self.W_otr + self.b_otr).squeeze(-1)
        cache["logits_inj"] = logits_inj
        cache["logits_otr"] = logits_otr
        cache["scores_inj"] = 1.0 / (1.0 + np.exp(-logits_inj))
        cache["scores_otr"] = 1.0 / (1.0 + np.exp(-logits_otr))
        return scores, cache

    def _backward(
        self,
        scores: np.ndarray,
        y:      np.ndarray,
        cache:  dict,
        R:      np.ndarray,
        P:      np.ndarray,
        y_inj:  Optional[np.ndarray] = None,
        y_otr:  Optional[np.ndarray] = None,
        lambda_adh: float = 0.60,
        lambda_inj: float = 0.25,
        lambda_otr: float = 0.15,
    ) -> dict:
        """Multi-head + multi-task backward pass."""
        batch  = scores.shape[0]
        H      = cache["H"]
        logits_inj = cache.get("logits_inj", np.zeros(batch))
        logits_otr = cache.get("logits_otr", np.zeros(batch))

        # Primary head gradient
        d_adh = (scores - y) * 2.0 / batch

        # Secondary gradients (BCE)
        if y_inj is not None:
            s_inj = 1.0 / (1.0 + np.exp(-logits_inj))
            d_inj = (s_inj - y_inj) / batch
        else:
            d_inj = np.zeros(batch)

        if y_otr is not None:
            s_otr = 1.0 / (1.0 + np.exp(-logits_otr))
            d_otr = (s_otr - y_otr) / batch
        else:
            d_otr = np.zeros(batch)

        dW_o   = H.T @ d_adh[:, np.newaxis] * lambda_adh
        db_o   = d_adh.sum(keepdims=True)    * lambda_adh
        dW_inj = H.T @ d_inj[:, np.newaxis] * lambda_inj
        db_inj = d_inj.sum(keepdims=True)    * lambda_inj
        dW_otr = H.T @ d_otr[:, np.newaxis] * lambda_otr
        db_otr = d_otr.sum(keepdims=True)    * lambda_otr

        # Combined gradient back into shared hidden
        dH  = (d_adh[:, np.newaxis] * lambda_adh   @ self.W_o.T
             + d_inj[:, np.newaxis] * lambda_inj    @ self.W_inj.T
             + d_otr[:, np.newaxis] * lambda_otr    @ self.W_otr.T)
        dH *= (H > 0).astype(float) * cache.get("H_grad_scale", 1.0)

        # Override cache H gradient for parent backward
        cache_mod = dict(cache)
        cache_mod["_dH_override"] = dH

        # Build a synthetic d_out that encodes the combined dH signal
        # Parent backward recomputes dH from d_out — we bypass by
        # calling the multi-head gradient computation directly
        grads = self._mh_backward_with_dH(dH, cache, R, P)

        # Add secondary head gradients
        grads["W_inj"] = dW_inj
        grads["b_inj"] = db_inj
        grads["W_otr"] = dW_otr
        grads["b_otr"] = db_otr
        grads["W_o"]   = dW_o
        grads["b_o"]   = db_o

        return grads

    def _objective(
        self,
        scores:     np.ndarray,
        y:          np.ndarray,
        cache:      dict,
        lambda_adh: float = 0.60,
    ) -> float:
        """lambda_adh x 2 x BCE: with no secondary labels, as train() calls it, _backward applies
        lambda_adh * 2 * (scores - y) / batch at the adherence logit and nothing to the other heads."""
        return lambda_adh * 2.0 * _bce_with_logits(cache["logits"], y)

    def _mh_backward_with_dH(
        self,
        dH:    np.ndarray,    # (batch, HIDDEN_DIM) — pre-gated
        cache: dict,
        R:     np.ndarray,
        P:     np.ndarray,
    ) -> dict:
        """
        Compute multi-head gradients given a pre-computed dH.
        Used by _backward to avoid re-deriving dH from d_out.
        """
        Z      = cache["Z"]
        H      = cache["H"]
        heads  = cache["heads"]
        scale  = math.sqrt(float(HEAD_DIM))

        dW_h = Z.T @ dH
        db_h = dH.sum(axis=0)

        dZ     = dH @ self.W_h.T
        dQ_all = dZ[:, :ATTN_DIM]
        dC_all = dZ[:, ATTN_DIM:]

        grads = {"W_h": dW_h, "b_h": db_h}

        for h in range(N_HEADS):
            hc = heads[h]
            s  = h * HEAD_DIM
            e  = s + HEAD_DIM

            dQ_h    = dQ_all[:, s:e]
            dC_h    = dC_all[:, s:e]
            alpha_h = hc["alpha_h"]
            Q_h     = hc["Q_h"]
            K_h     = hc["K_h"]
            V_h     = hc["V_h"]

            d_alpha_h = (dC_h * V_h).sum(axis=1)
            dV_h      = alpha_h[:, np.newaxis] * dC_h
            d_e_h     = d_alpha_h * alpha_h * (1.0 - alpha_h)

            dQ_h  = dQ_h + d_e_h[:, np.newaxis] * K_h / scale
            dK_h  =        d_e_h[:, np.newaxis] * Q_h / scale

            grads[f"W_Q_{h}"] = R.T @ dQ_h
            grads[f"b_Q_{h}"] = dQ_h.sum(axis=0)
            grads[f"W_K_{h}"] = P.T @ dK_h
            grads[f"b_K_{h}"] = dK_h.sum(axis=0)
            grads[f"W_V_{h}"] = P.T @ dV_h
            grads[f"b_V_{h}"] = dV_h.sum(axis=0)

        return grads

    def describe_config(self) -> str:
        return (f"MultiheadMultitaskScorer  "
                f"n_heads={N_HEADS}  head_dim={HEAD_DIM}  "
                f"attn_dim={ATTN_DIM}  trained={self._trained}")