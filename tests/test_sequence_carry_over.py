"""
The sequence arms' candidate-token carry-over is the value the selector receives: the last non-rest entry.

At week w, sasrec's and transformer's simulations pass select_plan (last_adh, last_dist), which start at (1.0, 0.0)
and are set by a day's adherence score and actual distance only when that day's corrected activity is not rest
(sasrec_simulation.py and transformer_simulation.py, _run_week). The log entry carries that corrected activity. So
the selector receives the last non-rest entry before (w, 1), or (1.0, 0.0) if there is none.

On a small log written by logreg's training-log generator (LH.gen_logs, four test-cohort training runners), for
sasrec and transformer, with identity statistics (the raw values):

- Every training row's candidate token carries, in its adherence and distance carry-over columns, that value.
- The log has weeks whose last entry before (w, 1) is a rest day with values that differ from the last non-rest
  entry's, so the check bites: the last-entry rule (rest included) fails it.

No model is fitted. Nothing here runs a simulation, selects, scores an outcome or reads a limb.
"""
from __future__ import annotations

import copy
import importlib

import numpy as np
import pytest

from src.data_gen.log_store import LogStore
from src.data_gen.parity_features import MISSED_STATUSES, observed
from src.models.transformer import sequence_encoder as se
from src.simulation.training_split import build_training_split
from tests import leak_harness as LH

ARMS = {"sasrec": "src.models.sasrec.sasrec_recommender", "transformer": "src.models.transformer.transformer_recommender"}
CARRY = [se.N_RUNNER_FEATURES + se.N_PLAN_FEATURES, se.N_RUNNER_FEATURES + se.N_PLAN_FEATURES + 1]


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    training, _ = build_training_split(copy.deepcopy(test_cohort))
    P = training[:4]
    d = str(tmp_path_factory.mktemp("carry_over"))
    with LH.quiet():
        LH.gen_logs(P, d)
    stored = {rid: sorted(es, key=lambda e: (e.week_number, e.day_number))
              for rid, es in LogStore(log_dir=d).load_all_runners().items()}
    return {"P": P, "d": d, "stored": stored}


def _before_week(es, w):
    # The selector's history, and so its carry, is the view.
    return [e for e in observed(es) if e.week_number < w]


def _selector_value(es, w):
    """What the selector receives at week w: the last non-rest entry before (w, 1), else (1.0, 0.0)."""
    nonrest = [e for e in _before_week(es, w) if e.prescribed_activity_type != "rest"]
    return (nonrest[-1].adherence_score, nonrest[-1].actual_distance_mi) if nonrest else (1.0, 0.0)


def _last_entry_value(es, w):
    """The last-entry rule: the last entry before (w, 1), rest included."""
    h = _before_week(es, w)
    return (h[-1].adherence_score, h[-1].actual_distance_mi) if h else (1.0, 0.0)


@pytest.mark.parametrize("arm", list(ARMS))
def test_candidate_carry_over_is_the_selectors_value(world, arm):
    mod = importlib.import_module(ARMS[arm])
    ident = {"mean": np.zeros(se.TOKEN_DIM), "sd": np.ones(se.TOKEN_DIM), "zero_variance": [],
             "history_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)},   # no bound, stated
             "candidate_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}}
    with LH.quiet():
        seqs, masks, _, _ = mod.build_training_data(world["P"], world["d"], ident)   # + runner ids
    # Missed entries are no training row.
    keys = [(rid, e.week_number) for rid, es in world["stored"].items() for e in es
            if e.prescribed_activity_type != "rest" and e.adherence_status not in MISSED_STATUSES]
    assert len(keys) == len(seqs) and np.asarray(masks)[:, -1].all()

    exp = np.array([_selector_value(world["stored"][rid], w) for rid, w in keys], dtype=np.float32)
    old = np.array([_last_entry_value(world["stored"][rid], w) for rid, w in keys], dtype=np.float32)
    assert (exp != old).any(axis=1).sum() > 0, "no row where the two rules differ: the check would not bite"

    got = np.asarray(seqs)[:, -1, CARRY]
    bad = [(keys[i], tuple(got[i]), tuple(exp[i])) for i in np.flatnonzero((got != exp).any(axis=1))]
    assert not bad, f"{arm}: {len(bad)} of {len(keys)} rows carry another value than the selector's, e.g. {bad[:3]}"
