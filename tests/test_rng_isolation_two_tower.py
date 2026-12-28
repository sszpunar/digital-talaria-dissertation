"""
test_rng_isolation_two_tower.py
-------------------------------
TwoTowerPretrain.__init__ calls tf.keras.utils.set_random_seed, which reseeds `random` and np.random as well as
TensorFlow, so without restoring them, constructing the pretrainer would replace the caller's streams -- inside a
replicate_seed block too. The constructor puts both back once the towers are built.

(1) a construction leaves `random` and np.random as it found them, outside any
    block and inside replicate_seed;
(2) the towers it builds do not depend on the caller's streams.
Not covered, by design: TensorFlow's and Keras's global seed, which the
constructor still sets (the tower build reads it).
"""

import contextlib
import io
import random

import numpy as np
import pytest

from src.training import two_tower_pretrain as pre


def _draws():
    return [float(x) for x in np.random.random_sample(4)], [random.random() for _ in range(4)]


def _construct(seed=42):
    with contextlib.redirect_stdout(io.StringIO()):
        return pre.TwoTowerPretrain(seed=seed)


def test_construction_leaves_random_and_numpy_alone():
    from src.simulation.seeding import replicate_seed
    random.seed(1234)
    np.random.seed(1234)
    control = _draws()
    random.seed(1234)
    np.random.seed(1234)
    _construct()
    assert _draws() == control, "outside any block, constructing the pretrainer replaced the streams"
    with replicate_seed(99):
        control = _draws()
    with replicate_seed(99):
        _construct()
        got = _draws()
    assert got == control, "inside replicate_seed, constructing the pretrainer replaced the block's streams"


def test_towers_do_not_depend_on_the_callers_streams(test_cohort):
    built = []
    for s in (1, 2):
        random.seed(s)
        np.random.seed(s)
        t = _construct()
        with contextlib.redirect_stdout(io.StringIO()):
            t._build_model_variables(list(test_cohort[:1]))
        built.append([w.copy() for w in t.runner_tower.get_weights() + t.plan_tower.get_weights()])
    assert len(built[0]) > 0 and len(built[0]) == len(built[1])
    assert all(np.array_equal(a, b) for a, b in zip(*built))
