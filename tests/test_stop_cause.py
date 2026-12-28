"""
test_stop_cause.py
-----------------------
Every early-stopping arm, two_tower, sasrec, transformer and the TFN scorer, trains under one procedure (Adam at
0.001, batches of 32, at most 100 epochs, patience 5 on the shared held-out runners, the best epoch kept) and records
what ended its training.

(1) the drift guard: the four arms' MAX_EPOCHS, BATCH_SIZE, LEARNING_RATE and EARLY_STOP_PAT are equal, and are 100,
    32, 0.001 and 5;
(2) per arm, a toy fit the epoch limit ends records "max_epochs" and the last epoch as the kept one when the
    validation loss improves every epoch;
(3) per arm, a toy fit patience ends (a validation loss that never improves after epoch 1) records "patience",
    epoch 1 as the kept epoch and 1 + EARLY_STOP_PAT epochs run.
Fixtures are synthetic. Every toy fit is on a few rows: no arm is fitted on the study cohort. two_tower's run() has
its I/O redirected (tests/test_two_tower_validation_split.py's harness, its _train_batch a spy); the sequence arms'
train() has its data builders replaced by synthetic tensors; the scorer is fitted directly.
"""

import numpy as np
import pytest

from src.models import stop_cause as sc
from src.models.sasrec import sasrec_recommender as sas
from src.models.tfn import cross_attention_scorer as cas
from src.models.tfn.multihead_scorer import MultiheadCrossAttentionScorer
from src.models.transformer import transformer_recommender as trf
from src.models.transformer.sequence_encoder import MAX_SEQ_LEN, TOKEN_DIM
from src.training import two_tower_pretrain as ttp
from tests import leak_harness as LH
from tests.test_two_tower_validation_split import _Run, _toy, three  # noqa: F401  (three is a fixture)

ARMS = {"two_tower": ttp, "sasrec": sas, "transformer": trf, "tfn_scorer": cas}


# ---------------------------------------------------------------------------- (1) the drift guard

def test_the_four_arms_share_one_training_procedure():
    got = {name: (m.MAX_EPOCHS, m.BATCH_SIZE, m.LEARNING_RATE, m.EARLY_STOP_PAT) for name, m in ARMS.items()}
    assert len(set(got.values())) == 1, f"the early-stopping arms' training procedures differ: {got}"
    assert set(got.values()) == {(100, 32, 0.001, 5)}, got


# ---------------------------------------------------------------------------- two_tower

def test_two_tower_cap_ends_training(monkeypatch, tmp_path, three):
    n = 30
    calls = iter(range(10 ** 6))                     # a validation loss that improves every epoch
    monkeypatch.setattr(ttp.TwoTowerPretrain, "_validation_loss", lambda self, *a: 1.0 / (2 + next(calls)))
    run = _Run(monkeypatch, tmp_path, three, arrays=_toy(three, np.full(n, 0.5)), max_epochs=3)
    assert run.pretrainer.stop_record == sc.stop_record(False, 3, 3, 3)
    assert "stop cause max_epochs  kept epoch 3" in open(run.report, encoding="utf-8").read()


def test_two_tower_patience_ends_training(monkeypatch, tmp_path, three):
    n = 30
    monkeypatch.setattr(ttp.TwoTowerPretrain, "_validation_loss", lambda self, *a: 0.25)
    run = _Run(monkeypatch, tmp_path, three, arrays=_toy(three, np.full(n, 0.5)), max_epochs=20)
    assert run.pretrainer.stop_record == sc.stop_record(True, 1, 1 + ttp.EARLY_STOP_PAT, 20)
    assert "stop cause patience  kept epoch 1" in open(run.report, encoding="utf-8").read()


# ---------------------------------------------------------------------------- sasrec and transformer

class _NoLogs:
    def __init__(self, log_dir=None):
        pass

    def load_all_runners(self):
        return {}


def _fit_sequence_arm(module, cls, monkeypatch, max_epochs, learning_rate):
    """train() on 24 synthetic sequences of 4 runners, one held out; the corpus builders replaced."""
    rng = np.random.default_rng(0)
    n = 24
    seqs = rng.normal(size=(n, MAX_SEQ_LEN, TOKEN_DIM)).astype(np.float32)
    masks = np.zeros((n, MAX_SEQ_LEN), bool)
    masks[:, -5:] = True
    targets = rng.uniform(size=n).astype(np.float32)
    ids = np.array([f"r{i % 4}" for i in range(n)])
    monkeypatch.setattr(module, "LogStore", _NoLogs)
    monkeypatch.setattr(module, "validation_runners", lambda runners: {"r3"})
    monkeypatch.setattr(module, "corpus_statistics", lambda *a, **k: None)
    monkeypatch.setattr(module, "build_training_data", lambda *a, **k: (seqs, masks, targets, ids))
    monkeypatch.setattr(module, "MAX_EPOCHS", max_epochs)
    monkeypatch.setattr(module, "LEARNING_RATE", learning_rate)
    rec = cls()
    with LH.quiet():
        rec.train([], "unused")
    return rec


@pytest.mark.parametrize("module,cls", [(sas, sas.SASRecRecommender), (trf, trf.TransformerRecommender)],
                         ids=["sasrec", "transformer"])
def test_sequence_arm_cap_ends_training(module, cls, monkeypatch):
    rec = _fit_sequence_arm(module, cls, monkeypatch, max_epochs=2, learning_rate=0.001)
    r = rec.stop_record
    assert (r["stop_cause"], r["epochs_run"], r["max_epochs"]) == ("max_epochs", 2, 2), r
    assert r["kept_epoch"] in (1, 2), r


@pytest.mark.parametrize("module,cls", [(sas, sas.SASRecRecommender), (trf, trf.TransformerRecommender)],
                         ids=["sasrec", "transformer"])
def test_sequence_arm_patience_ends_training(module, cls, monkeypatch):
    # learning rate 0: the weights never move, so the validation loss never improves after epoch 1
    rec = _fit_sequence_arm(module, cls, monkeypatch, max_epochs=20, learning_rate=0.0)
    assert rec.stop_record == sc.stop_record(True, 1, 1 + module.EARLY_STOP_PAT, 20), rec.stop_record


# ---------------------------------------------------------------------------- the TFN scorer, single- and multi-head

def _scorer_data(n=60):
    rng = np.random.default_rng(1)
    R = rng.normal(size=(n, cas.RUNNER_CONTEXT_DIM))
    P = rng.normal(size=(n, cas.PLAN_DIM))
    y = rng.uniform(size=n)
    groups = np.array([f"r{i % 5}" for i in range(n)])
    return R, P, y, groups


@pytest.mark.parametrize("cls", [cas.CrossAttentionScorer, MultiheadCrossAttentionScorer],
                         ids=["single_head", "multi_head"])
def test_scorer_cap_ends_training(cls, monkeypatch):
    monkeypatch.setattr(cas, "MAX_EPOCHS", 2)
    s = cls(random_seed=3)
    monkeypatch.setattr(s, "_objective", lambda scores, y, cache, _c=iter(range(10 ** 6)): 1.0 / (2 + next(_c)))
    R, P, y, g = _scorer_data()
    with LH.quiet():
        s.train(R, P, y, groups=g, held_out={"r4"})
    assert s.stop_record == sc.stop_record(False, 2, 2, 2), s.stop_record


@pytest.mark.parametrize("cls", [cas.CrossAttentionScorer, MultiheadCrossAttentionScorer],
                         ids=["single_head", "multi_head"])
def test_scorer_patience_ends_training(cls, monkeypatch):
    monkeypatch.setattr(cas, "MAX_EPOCHS", 20)
    s = cls(random_seed=3)
    monkeypatch.setattr(s, "_adam_update", lambda grads, *a, **k: None)   # no step: the validation loss is constant
    R, P, y, g = _scorer_data()
    with LH.quiet():
        s.train(R, P, y, groups=g, held_out={"r4"})
    assert s.stop_record == sc.stop_record(True, 1, 1 + cas.EARLY_STOP_PAT, 20), s.stop_record


def test_keras_record_reads_the_callback():
    class CB:
        stopped_epoch, best_epoch = 0, 99
    assert sc.keras_stop_record(CB, 100, 100) == sc.stop_record(False, 100, 100, 100)
    CB.stopped_epoch, CB.best_epoch = 11, 6
    assert sc.keras_stop_record(CB, 12, 100) == sc.stop_record(True, 7, 12, 100)
