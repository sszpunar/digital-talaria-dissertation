"""
test_two_tower_validation_split.py
----------------------------------
The two_tower arm stops early, and keeps the weights of the epoch, on its validation loss, with patience
EARLY_STOP_PAT. The validation rows are every row of the shared held-out runners, validation_runners of the training
runners, as in every early-stopping arm; the normalization statistics are fitted on the training runners' rows only.

(1) the held-out runners' rows are in no _train_batch call, and every other row is in one, each epoch;
(2) the validation pass changes no weight and takes no optimizer step;
(3) a toy case where the two losses disagree: the training loss improves every epoch, the validation loss is best
    at epoch 2. Training stops at epoch 2 + EARLY_STOP_PAT, and the weights kept are epoch 2's;
(4) two_tower trains on every row but the held-out runners', in builder order, whichever rows they hold;
(5) in every epoch, the validation loss is computed on exactly the held-out rows, in order (per epoch, not over the
    run);
(6) a tie in validation loss is not an improvement;
(7) the kept epoch is the best on the validation rows, not on all rows (through the real _validation_loss);
(8) the validation loss is the mean over the held-out rows, however it is batched: the best
    validation loss run() reports is the per-row mean squared error, which an unweighted mean of batch means
    is not when the last batch is short;
(9) the normalization statistics are the training runners' rows' mean and SD.
No model is fitted: _train_batch is replaced by a spy that takes no gradient step, and the data are synthetic or
the test cohort's. Every fixture has three runners, of which validation_runners holds out one.
"""

import re

import numpy as np
import pytest
import tensorflow as tf

from src.data_gen import parity_features as pf
from src.data_gen.validation_runners import validation_runners
from src.models.two_tower.plan_tower import N_PLAN_CONTINUOUS_FEATURES
from src.models.two_tower.runner_tower import extract_continuous_features
from src.training import two_tower_pretrain as ttp
from tests import leak_harness as LH

N_RUNNERS = 3


class _Run:
    """TwoTowerPretrain.run() with its I/O redirected into tmp and _train_batch replaced by a spy.

    The spy records each training batch's targets by epoch, calls step(pretrainer, epoch) before returning, and
    returns loss(epoch) as the batch's training loss. Shuffling is the identity, so the batches are the training
    rows in order. self.epoch counts run()'s np.random.permutation calls, one at the start of each epoch.
    """

    def __init__(self, monkeypatch, tmp_path, profiles, arrays=None, log_dir=None, max_epochs=10,
                 loss=lambda epoch: 1.0 / epoch, step=None):
        self.seen, self.epoch = {}, 0
        for k in ("NORMALIZATION_PATH", "SPLIT_LOG_PATH", "REPORT_PATH"):
            monkeypatch.setattr(ttp, k, str(tmp_path / k.lower()))
        monkeypatch.setattr(ttp, "RUNNER_WEIGHTS", str(tmp_path / "runner_tower.weights.h5"))
        monkeypatch.setattr(ttp, "PLAN_WEIGHTS", str(tmp_path / "plan_tower.weights.h5"))
        monkeypatch.setattr(ttp, "TRAINING_DIR", str(log_dir or tmp_path))
        monkeypatch.setattr(ttp, "MAX_EPOCHS", max_epochs)
        monkeypatch.setattr(ttp, "load_profiles", lambda *a, **k: list(profiles))
        monkeypatch.setattr(ttp, "build_training_split", lambda ps: (list(ps), []))
        for name in ("_write_split_log", "_generate_training_logs", "save_normalization",
                     "remove_pretrain_manifest", "write_pretrain_manifest"):
            monkeypatch.setattr(ttp, name, lambda *a, **k: None)
        monkeypatch.setattr(ttp, "expected_pretrain_manifest", lambda *a, **k: {})
        if arrays is not None:
            monkeypatch.setattr(ttp, "_build_numpy_dataset", lambda *a, **k: tuple(x.copy() for x in arrays))
        real_permutation = np.random.permutation

        def permutation(x):                      # one call per epoch: count it, keep the rows in order
            self.epoch += 1
            return np.arange(x) if isinstance(x, (int, np.integer)) else real_permutation(x)
        monkeypatch.setattr(np.random, "permutation", permutation)
        run = self

        def spy(this, r_cont, r_gender, p_cont, p_activity, p_phase, target):
            run.seen.setdefault(run.epoch, []).append(np.asarray(target.numpy()))
            if step is not None:
                step(this, run.epoch)
            return tf.constant(loss(run.epoch), tf.float32)
        monkeypatch.setattr(ttp.TwoTowerPretrain, "_train_batch", spy)
        self.pretrainer = ttp.TwoTowerPretrain(seed=42)
        self.report = str(tmp_path / "report_path")
        with LH.quiet():
            self.pretrainer.run()

    def targets(self, epoch):
        return np.concatenate(self.seen[epoch])


def _toy(profiles, targets, runner_ids=None, seed=0):
    """Synthetic rows of the towers' shapes, with each row's runner (the builder's seventh array); every categorical
    index 0. By default the rows cycle through the profiles' runners, so no runner's rows are contiguous."""
    n = len(targets)
    rng = np.random.default_rng(seed)
    width = len(extract_continuous_features(profiles[0])) + pf.N_PARITY_FEATURES
    z = np.zeros(n, np.int32)
    if runner_ids is None:
        runner_ids = [profiles[i % len(profiles)].runner_id for i in range(n)]
    return (rng.normal(size=(n, width)).astype(np.float32), z,
            rng.normal(size=(n, N_PLAN_CONTINUOUS_FEATURES)).astype(np.float32), z.copy(), z.copy(),
            np.asarray(targets, np.float32), np.asarray(runner_ids))


def _split(profiles, arrays):
    """The shared rule: every row of validation_runners(the training runners) validates; the rest train."""
    held = validation_runners(p.runner_id for p in profiles)
    is_val = np.isin(arrays[-1], sorted(held))
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


@pytest.fixture
def three(test_cohort):
    profiles = list(test_cohort[:N_RUNNERS])
    assert len(validation_runners(p.runner_id for p in profiles)) == 1
    return profiles


def test_validation_rows_take_no_gradient_step(monkeypatch, tmp_path, three):
    n = 103
    arrays = _toy(three, np.arange(1, n + 1) / 1000.0)
    run = _Run(monkeypatch, tmp_path, three, arrays=arrays, max_epochs=3)
    tr, va = _split(three, arrays)
    train_t, val_t = set(arrays[5][tr].tolist()), set(arrays[5][va].tolist())   # the target is [5]
    assert run.seen and val_t, "no training batch ran, or no row validates"
    for epoch in run.seen:
        got = run.targets(epoch).tolist()
        stepped = val_t & set(got)
        assert not stepped, f"epoch {epoch}: {len(stepped)} of {len(val_t)} validation rows took a gradient step"
        assert sorted(got) == sorted(train_t), f"epoch {epoch}: the training rows are not each in one batch"


def test_the_validation_pass_changes_no_weight(three):
    t = ttp.TwoTowerPretrain(seed=42)
    t._build_model_variables(three[:1])
    before = [w.copy() for w in t.runner_tower.get_weights() + t.plan_tower.get_weights()]
    steps = int(t.optimizer.iterations.numpy())
    loss = t._validation_loss(*_toy(three, np.full(20, 0.5))[:6])   # 6 tensors
    after = t.runner_tower.get_weights() + t.plan_tower.get_weights()
    assert np.isfinite(loss)
    assert all(np.array_equal(b, a) for b, a in zip(before, after)), "the validation pass moved a weight"
    assert int(t.optimizer.iterations.numpy()) == steps, "the validation pass took an optimizer step"


def test_stopping_and_kept_weights_follow_validation_loss(monkeypatch, tmp_path, three):
    # The training loss, 1/epoch, improves every epoch. The validation targets are 0, and the spy puts the towers at
    # all-zero weights in epoch 2 only (score 0: validation loss 0, the least possible) and at their initial weights
    # otherwise (unit embeddings: validation loss above 0). So the best validation epoch is 2, and the best training
    # epoch is the last.
    n = 50
    arrays = list(_toy(three, np.full(n, 0.5)))
    _, va = _split(three, arrays)
    arrays[5][va] = 0.0
    init = {}

    def step(this, epoch):
        towers = (this.runner_tower, this.plan_tower)
        if not init:
            init["w"] = [t.get_weights() for t in towers]
        for t, w in zip(towers, init["w"]):
            t.set_weights([np.zeros_like(x) for x in w] if epoch == 2 else w)
    run = _Run(monkeypatch, tmp_path, three, arrays=tuple(arrays), max_epochs=10, step=step)
    assert len(run.seen) == 2 + ttp.EARLY_STOP_PAT, (
        f"stopped after {len(run.seen)} epochs; the validation loss is best at epoch 2, so the rule stops at "
        f"{2 + ttp.EARLY_STOP_PAT}")
    t = run.pretrainer
    t.runner_tower.load_weights(ttp.RUNNER_WEIGHTS)
    t.plan_tower.load_weights(ttp.PLAN_WEIGHTS)
    kept = t.runner_tower.get_weights() + t.plan_tower.get_weights()
    assert all(not np.any(w) for w in kept), "the weights kept are not the best validation epoch's (epoch 2)"


@pytest.mark.parametrize("layout", ["cycled", "held_out_first", "held_out_last"])
def test_two_tower_trains_on_every_row_but_the_held_out_runners(monkeypatch, tmp_path, three, layout):
    # Which rows validate follows the runners, not the rows' position
    n = 37
    held = sorted(validation_runners(p.runner_id for p in three))[0]
    others = [p.runner_id for p in three if p.runner_id != held]
    ids = {"cycled": None,
           "held_out_first": [held] * 8 + [others[i % 2] for i in range(n - 8)],
           "held_out_last": [others[i % 2] for i in range(n - 8)] + [held] * 8}[layout]
    arrays = _toy(three, np.arange(1, n + 1) / 10000.0, runner_ids=ids)
    run = _Run(monkeypatch, tmp_path, three, arrays=arrays, max_epochs=1)
    tr, _ = _split(three, arrays)
    assert np.array_equal(run.targets(1), arrays[5][tr]), (
        f"two_tower trained on {len(run.targets(1))} rows; every row but the held-out runner's is {len(tr)} of {n}")


def test_validation_loss_is_taken_over_the_validation_rows_in_every_epoch(monkeypatch, tmp_path, three):
    # The validation loss is computed on exactly the held-out rows, in their order, per epoch. Each call is labeled with
    # the epoch it falls in (the permutation count), and each epoch's targets, concatenated over its calls, must be the
    # validation rows once: a run that skipped epoch 1's pass and validated twice in epoch 2 would pass an assertion
    # over the run, and fails this one.
    n = 103
    arrays = _toy(three, np.arange(1, n + 1) / 1000.0)
    _, va = _split(three, arrays)
    given, box = {}, {}

    def vloss(this, *args, **kwargs):
        target = np.asarray(kwargs.get("target", args[-1] if args else None)).copy()
        given.setdefault(box["run"].epoch, []).append(target)
        return 1.0
    monkeypatch.setattr(ttp.TwoTowerPretrain, "_validation_loss", vloss)
    real_init = _Run.__init__

    def init(self, *a, **k):                       # expose the run to the spy before run() starts
        box["run"] = self
        real_init(self, *a, **k)
    monkeypatch.setattr(_Run, "__init__", init)
    run = _Run(monkeypatch, tmp_path, three, arrays=arrays, max_epochs=3)
    assert sorted(given) == sorted(run.seen), (
        f"validation passes in epochs {sorted(given)}; training ran in epochs {sorted(run.seen)}")
    for epoch in run.seen:
        got = np.concatenate(given[epoch])
        assert np.array_equal(got, arrays[5][va]), (
            f"epoch {epoch}: the validation loss saw {len(got)} targets, not the {len(va)} validation rows once")


def test_a_tie_in_validation_loss_is_not_an_improvement(monkeypatch, tmp_path, three):
    # As Keras's EarlyStopping (strict improvement), a tie does not reset patience. The
    # validation loss is 1.0 at epoch 1, 0.5 at epoch 2, and 0.5 again at every later epoch, so training stops at
    # epoch 2 + EARLY_STOP_PAT. A non-strict comparison would keep training to max_epochs.
    calls = {"n": 0}

    def vloss(this, *args, **kwargs):
        calls["n"] += 1
        return 1.0 if calls["n"] == 1 else 0.5
    monkeypatch.setattr(ttp.TwoTowerPretrain, "_validation_loss", vloss)
    n = 50
    run = _Run(monkeypatch, tmp_path, three, arrays=_toy(three, np.full(n, 0.5)), max_epochs=20)
    assert len(run.seen) == 2 + ttp.EARLY_STOP_PAT, (
        f"stopped after {len(run.seen)} epochs; the best validation loss is epoch 2's and later epochs only tie it")


def _scores(pretrainer, arrays):
    r = pretrainer.runner_tower(tuple(tf.constant(a) for a in arrays[0:2]), training=False)
    p = pretrainer.plan_tower(tuple(tf.constant(a) for a in arrays[2:5]), training=False)
    return tf.reduce_sum(r * p, axis=-1).numpy().astype(np.float64)


def test_the_kept_epoch_is_the_best_on_the_validation_rows_not_on_all_rows(monkeypatch, tmp_path, three):
    # A behavioral case through the real _validation_loss. The towers take fixed weights W0
    # at every epoch but epoch 2, when they take zeros (every score 0). The training rows' targets are W0's own
    # scores and the validation rows' targets are 0. So on the validation rows epoch 2 is best (loss 0 against
    # W0's mean square score), while on all rows W0's epochs are best (the training rows fit exactly). The rule
    # stops at 2 + EARLY_STOP_PAT and keeps zeros; a loss over all rows would stop at 1 + EARLY_STOP_PAT and keep W0.
    n = 50
    arrays = list(_toy(three, np.zeros(n)))
    tr, va = _split(three, arrays)
    ref = ttp.TwoTowerPretrain(seed=42)
    ref._build_model_variables(three[:1])
    w0 = [ref.runner_tower.get_weights(), ref.plan_tower.get_weights()]
    s = _scores(ref, arrays).astype(np.float32)
    targets = s.copy()
    targets[va] = 0.0
    arrays[5] = targets
    all_rows_w0, all_rows_zero = float(np.mean(s[va] ** 2)) * len(va) / n, float(np.mean(s[tr] ** 2)) * len(tr) / n
    assert np.mean(s[va] ** 2) > 0 and all_rows_w0 < all_rows_zero, "the two losses do not disagree: the check would not bite"

    def step(this, epoch):
        for t, w in zip((this.runner_tower, this.plan_tower), w0):
            t.set_weights([np.zeros_like(x) for x in w] if epoch == 2 else w)
    run = _Run(monkeypatch, tmp_path, three, arrays=tuple(arrays), max_epochs=20, step=step)
    assert len(run.seen) == 2 + ttp.EARLY_STOP_PAT, (
        f"stopped after {len(run.seen)} epochs; on the validation rows the best epoch is 2, on all rows it is 1")
    t = run.pretrainer
    t.runner_tower.load_weights(ttp.RUNNER_WEIGHTS)
    t.plan_tower.load_weights(ttp.PLAN_WEIGHTS)
    assert all(not np.any(w) for w in t.runner_tower.get_weights() + t.plan_tower.get_weights()), (
        "the weights kept are not the best validation epoch's (epoch 2)")


def test_the_validation_loss_is_the_mean_over_rows_however_it_is_batched(monkeypatch, tmp_path, three):
    # The held-out runner has BATCH_SIZE + 6 rows, so a batched pass ends on a batch of 6.
    # The towers keep their initial weights (the spy takes no step) and one epoch runs, so the best validation loss
    # run() reports is that epoch's. It must be the mean squared error over every held-out row; an unweighted mean
    # of the batch means weights the short batch's rows BATCH_SIZE / 6 times as much, and is checked to differ.
    held = sorted(validation_runners(p.runner_id for p in three))[0]
    others = [p.runner_id for p in three if p.runner_id != held]
    n_val = ttp.BATCH_SIZE + 6
    ids = [held] * n_val + [others[i % 2] for i in range(40)]
    arrays = list(_toy(three, np.zeros(len(ids)), runner_ids=ids))
    _, va = _split(three, arrays)
    targets = np.zeros(len(ids), np.float32)
    targets[va[-6:]] = 25.0                       # the short batch's rows are far from every score
    arrays[5] = targets
    run = _Run(monkeypatch, tmp_path, three, arrays=tuple(arrays), max_epochs=1)
    sq = (_scores(run.pretrainer, [a[va] for a in arrays]) - targets[va].astype(np.float64)) ** 2
    per_row = float(sq.mean())
    chunks = [sq[i:i + ttp.BATCH_SIZE] for i in range(0, len(sq), ttp.BATCH_SIZE)]
    unweighted = float(np.mean([c.mean() for c in chunks]))
    assert abs(unweighted - per_row) > 1.0, "the two combinations do not differ: the check would not bite"
    with open(run.report, encoding="utf-8") as f:
        reported = float(re.search(r"Best val_loss\s*:\s*([-\d.]+)", f.read()).group(1))
    assert abs(reported - per_row) <= 1e-6 * max(1.0, per_row), (
        f"run() reported a best validation loss of {reported}; the mean over the {len(va)} held-out rows is "
        f"{per_row:.6f} (an unweighted mean of batch means: {unweighted:.6f})")


def test_the_normalization_statistics_are_the_training_runners_rows(monkeypatch, tmp_path, three):
    # On logs from logreg's training-log generator, the statistics run() saves are the mean and SD of the
    # training runners' rows, re-derived here from the rows the builder returns: un-normalized with the statistics,
    # every row's raw value is the builder's own, and the training rows' mean and SD are the statistics; the
    # held-out runner's rows alone would give others (the check bites)
    LH.gen_logs(three, str(tmp_path))
    monkeypatch.setattr(ttp, "TRAINING_DIR", str(tmp_path))
    stats = {}
    with LH.quiet(), LH.without_constant_column_check():   # a small fixture; the constant-column check is pinned elsewhere
        out = ttp._build_numpy_dataset(three, stats=stats)
    assert len(out) == 7, f"the builder returns {len(out)} arrays; the seventh is each row's runner"
    rids = out[6]
    is_val = np.isin(rids, sorted(validation_runners(p.runner_id for p in three)))
    assert is_val.any() and (~is_val).any()
    for arr, mean, std in ((out[0], "runner_mean", "runner_std"), (out[2], "plan_mean", "plan_std")):
        raw = arr.astype(np.float64) * (stats[std].astype(np.float64) + 1e-8) + stats[mean]
        # A column exactly constant over the training rows is stored with mean 0 and SD 1 and passed through unscaled
        # (input_range.standardization), so its statistics are not the rows' mean and SD. Those columns are checked as
        # constant over the training rows; every other column against the mean and SD.

        passed = (stats[mean] == 0.0) & (stats[std] == 1.0)
        fit = raw[~is_val]
        assert (fit[:, passed] == fit[:1, passed]).all(), f"{mean}: a passed-through column is not constant"
        assert np.allclose(fit[:, ~passed].mean(axis=0), stats[mean][~passed], rtol=1e-5, atol=1e-4), mean
        assert np.allclose(fit[:, ~passed].std(axis=0), stats[std][~passed], rtol=1e-4, atol=1e-4), std
        assert not np.allclose(raw[is_val].mean(axis=0), stats[mean], rtol=1e-5, atol=1e-4), (
            f"{mean}: the held-out rows' mean equals the training rows': the check would not bite")
