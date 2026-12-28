"""
test_constant_columns.py
----------------------------
two_tower accepts a column that is exactly constant over its fit rows and passes it through unscaled (mean 0 and
SD 1 in the stored statistics, so (x - mean) / (SD + 1e-8) is x itself in float32), instead of refusing it. Every
other column is standardized. Constancy is tested itself (max == min), not by the SD: a
nonzero constant has a nonzero float32 SD.
Pinned here:
- a constant column, zero or nonzero, comes out of the scaler unchanged, and a later deviation in it (at selection)
  reaches the towers at its raw value;
- a non-constant column is scaled with rows.mean(0), rows.std(0), bit for bit;
- the module's other check holds (a non-empty 2-D array);
- two_tower builds its dataset and fits on rows with constant columns.
"""

import copy

import numpy as np
import pytest

from src.data_gen.validation_runners import validation_runners
from src.models import input_range as ir
from tests import leak_harness as LH

N_RUNNERS = 13     # as tests/test_input_range.py: 11 fit runners and 2 held out
NONZERO = np.float32(23.7)


def _rows() -> np.ndarray:
    rows = np.random.default_rng(7).normal(size=(60, 4)).astype(np.float32)
    rows[:, 1] = NONZERO       # a nonzero constant: its float32 SD is not 0 (the trap)
    rows[:, 3] = 0.0           # a zero constant, as the 12 high-intensity lags on the study cohort
    return rows


# ---------------------------------------------------------------------------- the scaler itself

def test_a_constant_column_is_accepted_and_comes_out_of_the_scaler_unchanged():
    rows = _rows()
    assert rows.std(axis=0)[1] != 0.0, "the float32 SD of a nonzero constant is not 0: the trap the check avoids"
    assert ir.constant_columns(rows, "toy").tolist() == [1, 3]
    mean, sd = ir.standardization(rows, "toy")
    assert mean.dtype == rows.dtype and sd.dtype == rows.dtype
    assert mean[[1, 3]].tolist() == [0.0, 0.0] and sd[[1, 3]].tolist() == [1.0, 1.0]
    z = (rows - mean) / (sd + 1e-8)                       # two_tower's formula, training and selection alike
    assert z.dtype == np.float32
    assert z[:, [1, 3]].tobytes() == rows[:, [1, 3]].tobytes(), "a constant column was scaled"
    later = np.array([[0.0, 31.0, 0.0, 5.5]], dtype=np.float32)   # a later deviation in both constant columns
    assert ((later - mean) / (sd + 1e-8))[0, [1, 3]].tolist() == [31.0, 5.5]


def test_a_non_constant_column_is_scaled_as_before():
    rows = _rows()
    mean, sd = ir.standardization(rows, "toy")
    live = [0, 2]
    assert mean[live].tobytes() == rows.mean(axis=0)[live].tobytes()
    assert sd[live].tobytes() == rows.std(axis=0)[live].tobytes()
    no_constant = np.random.default_rng(8).normal(size=(30, 5)).astype(np.float32)
    m2, s2 = ir.standardization(no_constant, "toy")
    assert m2.tobytes() == no_constant.mean(axis=0).tobytes() and s2.tobytes() == no_constant.std(axis=0).tobytes()


def test_the_constancy_test_is_exact_and_the_shape_check_is_kept():
    rows = _rows()
    rows[0, 1] = np.float32(23.71)                        # no longer constant: scaled as any other column
    assert ir.constant_columns(rows, "toy").tolist() == [3]
    mean, sd = ir.standardization(rows, "toy")
    assert mean[1] == rows.mean(axis=0)[1] and sd[1] == rows.std(axis=0)[1]
    for bad in (np.zeros((0, 3), np.float32), np.zeros(4, np.float32)):
        with pytest.raises(ValueError, match="non-empty 2-D"):
            ir.standardization(bad, "toy")
        with pytest.raises(ValueError, match="non-empty 2-D"):
            ir.constant_columns(bad, "toy")


# ---------------------------------------------------------------------------- two_tower

@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    from src.simulation.training_split import build_training_split
    training, _ = build_training_split(test_cohort)
    P = copy.deepcopy(list(training[:N_RUNNERS]))
    for p in P:
        p.bmi = float(NONZERO)                            # a nonzero constant profile column
    d = str(tmp_path_factory.mktemp("constant_columns_logs"))
    with LH.quiet():
        LH.gen_logs(P, d)
    return {"P": P, "d": d, "held": validation_runners(p.runner_id for p in P)}


@pytest.fixture(scope="module")
def tt(world):
    """two_tower's dataset with bmi constant and the last parity column forced to 0.0 on every row."""
    from src.training import two_tower_pretrain as ttp
    real = ttp.pf.parity_vector

    def last_zero(*a, **k):
        v = np.array(real(*a, **k), copy=True)
        v[-1] = 0.0
        return v
    stats: dict = {}
    with LH.patched(ttp, "TRAINING_DIR", world["d"]), LH.patched(ttp.pf, "parity_vector", last_zero), LH.quiet():
        out = ttp._build_numpy_dataset(world["P"], stats=stats, held_out=world["held"])
    return {"out": out, "stats": stats}


def test_two_tower_accepts_constant_columns_and_passes_them_through_unscaled(world, tt):
    from src.models.two_tower import runner_tower as rt
    out, st = tt["out"], tt["stats"]
    r_cont = out[0]
    j_bmi = [n for n, v in enumerate(rt.extract_continuous_features(world["P"][0])) if np.float32(v) == NONZERO]
    assert len(j_bmi) == 1, "bmi not found among the runner tower's continuous features"
    j = j_bmi[0]
    assert st["runner_mean"][j] == 0.0 and st["runner_std"][j] == 1.0
    assert st["runner_mean"][-1] == 0.0 and st["runner_std"][-1] == 1.0
    assert np.all(r_cont[:, j] == NONZERO), "the constant profile column was scaled"
    assert np.all(r_cont[:, -1] == 0.0)
    live = st["runner_std"] != 1.0
    assert live.sum() > 10, "too few live columns: the fixture would not show the rest scaled as before"


def test_a_later_deviation_in_a_constant_parity_column_reaches_the_towers_unscaled(world, tt):
    from src.models.two_tower import runner_tower as rt
    from src.data_gen import parity_features as pf
    st = tt["stats"]
    stats4 = (st["runner_mean"], st["runner_std"], st["runner_lo"], st["runner_hi"])
    par = np.zeros((1, pf.N_PARITY_FEATURES))
    par[0, -1] = 7.5
    got = rt.profiles_to_tensors([world["P"][0]], par, stats=stats4)[0].numpy()
    assert got[0, -1] == np.float32(7.5), f"a deviation in a constant column was scaled: {got[0, -1]}"


def test_two_tower_fits_on_rows_with_constant_columns(world, tt):
    import tensorflow as tf
    from src.training import two_tower_pretrain as ttp
    r_cont, r_gender, p_cont, p_act, p_phase, tgt, rids = tt["out"]
    fit = ~np.isin(rids, sorted(world["held"]))
    pre = ttp.TwoTowerPretrain(seed=3)
    pre._build_model_variables(world["P"])
    before = [w.numpy().copy() for w in pre.runner_tower.trainable_variables]
    losses = []
    idx = np.flatnonzero(fit)
    for start in range(0, min(len(idx), 4 * ttp.BATCH_SIZE), ttp.BATCH_SIZE):   # a short fit: four batches
        b = idx[start:start + ttp.BATCH_SIZE]
        losses.append(float(pre._train_batch(tf.constant(r_cont[b]), tf.constant(r_gender[b]),
                                             tf.constant(p_cont[b]), tf.constant(p_act[b]),
                                             tf.constant(p_phase[b]), tf.constant(tgt[b])).numpy()))
    assert len(losses) == 4 and all(np.isfinite(losses)), losses
    after = pre.runner_tower.trainable_variables
    assert any(not np.array_equal(a, b.numpy()) for a, b in zip(before, after)), "no weight moved"
