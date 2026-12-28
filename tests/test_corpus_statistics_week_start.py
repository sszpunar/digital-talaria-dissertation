"""
The week-start rule at the sequence arms' corpus statistics.

`sequence_encoder.corpus_statistics` standardizes each token feature over the corpus of log entries, one token per
entry. Its parity columns are meant to be standardized "over the values the rows hold". Every token of
the training row for (w, d) carries the parity set of its week's read day, (w, 1). So the corpus's parity columns
must hold, for each entry, the parity set its week's training rows carry.

On a small log written by logreg's training-log generator (LH.gen_logs, four test-cohort training runners), for
sasrec and transformer:

- The training rows' parity values are read from each arm's own build_training_data, built with identity statistics
  (the raw values). Every real token of a row carries one parity set, and every runner-week has a row.
- corpus_statistics' parity mean and SD equal the mean and SD of those values, one per log entry in the corpus's
  order, to 1e-12. The corpus is the training runners' entries: the held-out runner's,
  validation_runners of the four, are not in it.
- The log has entries on days 2-7, where an entry's own-day parity and its week's differ, so the check bites.

No model is fitted. Nothing here selects, scores an outcome or reads a limb.
"""
from __future__ import annotations

import copy
import importlib

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.parity_features import MISSED_STATUSES
from src.data_gen.log_store import LogStore
from src.data_gen.validation_runners import validation_runners
from src.models.transformer import sequence_encoder as se
from src.simulation.training_split import build_training_split
from tests import leak_harness as LH

PC = se.PARITY_COLUMNS
ARMS = {"sasrec": "src.models.sasrec.sasrec_recommender", "transformer": "src.models.transformer.transformer_recommender"}


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    training, _ = build_training_split(copy.deepcopy(test_cohort))
    P = training[:4]
    d = str(tmp_path_factory.mktemp("corpus_week_start"))
    with LH.quiet():
        LH.gen_logs(P, d)
        stats = se.corpus_statistics(P, d)
    stored = {rid: sorted(es, key=lambda e: (e.week_number, e.day_number))
              for rid, es in sorted(LogStore(log_dir=d).load_all_runners().items())}
    return {"P": P, "d": d, "stats": stats, "stored": stored}


@pytest.mark.parametrize("arm", list(ARMS))
def test_corpus_parity_statistics_are_those_of_the_training_rows_parity_values(world, arm):
    mod = importlib.import_module(ARMS[arm])
    ident = {"mean": np.zeros(se.TOKEN_DIM), "sd": np.ones(se.TOKEN_DIM), "zero_variance": [],
             "history_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)},   # no bound, stated
             "candidate_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}}
    with LH.quiet():
        seqs, masks, _, _ = mod.build_training_data(world["P"], world["d"], ident)   # + runner ids
    # Missed entries are no training row.
    keys = [(rid, e.week_number) for rid, es in world["stored"].items() for e in es
            if e.prescribed_activity_type != "rest" and e.adherence_status not in MISSED_STATUSES]
    assert len(keys) == len(seqs)

    week_parity = {}
    for k, s, m in zip(keys, np.asarray(seqs), np.asarray(masks)):
        real = s[m.astype(bool)][:, PC]
        assert (real == real[-1]).all(), f"{arm}: a row's tokens carry more than one parity set"
        prev = week_parity.setdefault(k, real[-1])
        assert np.array_equal(prev, real[-1]), f"{arm}: two rows of {k} carry different parity sets"

    held_out = validation_runners(world["stored"])   # not in the corpus
    assert len(held_out) == 1
    # The corpus is the view, so a missed session is no token.
    entries = [(rid, e) for rid, es in world["stored"].items() for e in pf.observed(es) if rid not in held_out]
    assert any(e.day_number > 1 for _, e in entries)
    # The builder builds rows for every runner, the held-out runner's included; only the
    # corpus statistics leave it out. So the equality holds over every runner.
    # A week whose non-rest sessions were all missed has no
    # training row, while its entries stay in the corpus (history reads the log as logged). Those weeks' corpus tokens
    # carry the parity set at the week's read day, the rule the rows use, computed here.
    # The weeks are the view's.
    every = {(rid, e.week_number) for rid, es in world["stored"].items() for e in pf.observed(es)}
    rowed = {(rid, e.week_number) for rid, es in world["stored"].items() for e in es
             if e.prescribed_activity_type != "rest" and e.adherence_status not in MISSED_STATUSES}
    assert rowed == set(week_parity), "a runner-week with an executed session and no row, or a row with none"
    assert every - rowed, "no week lost whole: the branch below is not exercised"
    for rid, w in every - rowed:
        week_parity[(rid, w)] = pf.parity_vector(pf.observed(world["stored"][rid]), w, 1).astype(np.float32)
    held = np.stack([week_parity[(rid, e.week_number)] for rid, e in entries]).astype(np.float64)

    st = world["stats"]
    assert st["n_tokens"] == len(entries)
    assert np.allclose(np.asarray(st["mean"])[PC], held.mean(axis=0), rtol=0, atol=1e-12), f"{arm}: parity mean"
    assert np.allclose(np.asarray(st["sd"])[PC], held.std(axis=0), rtol=0, atol=1e-12), f"{arm}: parity SD"
