"""
test_rng_isolation.py
-------------------------
The TFN constructors reseeded NumPy's global generator: a construction inside
a replicate_seed block replaced the replicate's stream with the constructor's
seed, and the scorer's validation split and batch order were whatever global
state preceded train(). Each now holds its own generator. The held-out runners are validation_runners', drawn from no generator,
and the scorer's generator draws its batch order only.

(1) constructing GraphEncoder or either scorer leaves the global state as it was;
(2) a scorer trained after one global reseed is the scorer trained after
    another, for both scorer classes: train() reads no global state;
(3) seed_training_stream(s) gives the stream np.random.seed(s) gave the global
    generator. That stream draws the replicate's epoch shuffles only.
"""

import contextlib
import io

import numpy as np
import pytest

from src.models.tfn.cross_attention_scorer import PLAN_DIM, RUNNER_CONTEXT_DIM, CrossAttentionScorer
from src.models.tfn.graph_encoder import GraphEncoder
from src.models.tfn.multihead_scorer import MultiheadCrossAttentionScorer

CLASSES = [GraphEncoder, CrossAttentionScorer, MultiheadCrossAttentionScorer]
SCORERS = [CrossAttentionScorer, MultiheadCrossAttentionScorer]

_g = np.random.default_rng(0)
R = _g.normal(size=(40, RUNNER_CONTEXT_DIM)).astype(np.float32)
P = _g.normal(size=(40, PLAN_DIM)).astype(np.float32)
Y = _g.uniform(0.0, 1.0, 40).astype(np.float32)
GROUPS = np.repeat([f"r{i}" for i in range(10)], 4)


def _state():
    s = np.random.get_state()
    return s[0], s[1].copy(), s[2], s[3], s[4]


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_construction_leaves_the_global_generator_alone(cls):
    np.random.seed(1234)
    before = _state()
    with contextlib.redirect_stdout(io.StringIO()):
        cls(random_seed=42)
    after = _state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def _trained(cls, global_seed):
    with contextlib.redirect_stdout(io.StringIO()):
        s = cls(random_seed=7)
        np.random.seed(global_seed)
        s.train(R, P, Y, groups=GROUPS)
    return {k: v for k, v in vars(s).items() if isinstance(v, np.ndarray)}


@pytest.mark.parametrize("cls", SCORERS, ids=lambda c: c.__name__)
def test_training_reads_no_global_state(cls):
    a, b = _trained(cls, 1), _trained(cls, 2)
    assert a and a.keys() == b.keys()
    assert all(np.array_equal(a[k], b[k]) for k in a), [k for k in a if not np.array_equal(a[k], b[k])]


def test_seed_training_stream_is_the_global_reseed_it_replaces():
    s = CrossAttentionScorer(random_seed=42)
    s.seed_training_stream(542)
    np.random.seed(542)
    assert np.array_equal(s._rng.permutation(50), np.random.permutation(50))
