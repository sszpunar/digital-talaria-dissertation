"""
At the first generation of the training logs, the matrix
counts, for each of the 36 week shapes, the runner-weeks that give a training row, in the 48 and in the 39, writes the
count beside the run's manifest, and flags any shape with none for disclosure.

A runner-week of a training
runner is put in the shape the committed rule gives it (tests/test_training_split_coverage.py: the phase and the
set of non-rest types of the week stamped from the behavior pick, weeks 1 to 20); it gives a training row if any of
its entries in the plan-makers' observed view (parity_features.observed) is not a rest day, which is every learned
arm's row rule. The 39 are the 48 less validation_runners.

Stand-in logs below are constructed entries (no generator). The cells are the matrix's own (run_cell) on the declared
test cohort (tests/conftest.py, indices 1,100,000 up), never the study cohort, at stand-in seeds (T, R).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import types

import pytest

from src.data_gen import parity_features as pf
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.validation_runners import validation_runners
from src.simulation.harness_action_space import behavior_pick, stamp_day
from src.simulation.training_split import build_training_split

import tests.test_training_split_coverage as cov
from tests.test_matrix_configs import matrix  # noqa: F401  (the fixture: test cohort, FROZEN, N cut)

T, R = 900401, 900402          # stand-ins (test_matrix_configs.test_the_stand_in_seeds_are_not_filed)
WORLD = "turnover"
MISSED = sorted(pf.MISSED_STATUSES)[0]


@pytest.fixture(scope="module")
def training(test_cohort):
    tr, _ = build_training_split(list(test_cohort))
    return tr


def _stand_in_logs(training, missed=lambda rid, w, shape: False):
    """Each training runner's 140 entries: each week's days as the committed rule stamps them (prescribed and proposed
    the stamped type); every day observed ("full") unless missed(runner, week, shape), which marks the week's non-rest
    days missed."""
    logs = {}
    for p in training:
        entries = []
        for w in cov.WEEKS:
            ph = MARATHON_PHASE_SCHEDULE[w]
            cands = build_plan_catalog(w, ph, p)
            days = [stamp_day(c, behavior_pick(cands, p.runner_id, w)) for c in cands]
            shape = cov.kind(ph, days)
            drop = missed(p.runner_id, w, shape)
            for i, d in enumerate(days):
                t = d["prescribed_activity_type"]
                entries.append(types.SimpleNamespace(
                    week_number=w, day_number=i + 1, prescribed_activity_type=t, proposed_activity_type=t,
                    adherence_status=MISSED if (drop and t != "rest") else "full"))
        logs[p.runner_id] = entries
    return logs


def _by_shape(count):
    return {(s["phase"], frozenset(s["types"])): s for s in count["shapes"]}


def _rule_counts(training):
    """Runner-weeks per shape under the committed rule, in the 48 and the 39 (cov.drawn_support)."""
    held = validation_runners(p.runner_id for p in training)
    return cov.drawn_support(training), cov.drawn_support(p for p in training if p.runner_id not in held), held


# --- the rule: the committed one, not a second -------------------------------------------------------------------------

def test_the_matrix_shape_domain_and_shape_are_the_committed_rules(training):
    from src.simulation import replicate_matrix as M
    assert M.SHAPE_DOMAIN_36 == cov.DOMAIN_36 and len(M.SHAPE_DOMAIN_36) == 36
    for p in training[:12]:
        for w in cov.WEEKS:
            ph = MARATHON_PHASE_SCHEDULE[w]
            cands = build_plan_catalog(w, ph, p)
            want = cov.kind(ph, [stamp_day(c, behavior_pick(cands, p.runner_id, w)) for c in cands])
            assert M.rule_week_shape(p, w) == want


# --- the count on stand-in logs ----------------------------------------------------------------------------------------

def test_every_observed_runner_week_gives_a_row_in_its_shape(training):
    from src.simulation import replicate_matrix as M
    count = M.count_rows_by_shape(training, _stand_in_logs(training))
    s48, s39, held = _rule_counts(training)
    assert count["training_runners"] == len(training) == 48 and count["held_out_runners"] == len(held) == 9
    by = _by_shape(count)
    assert set(by) == cov.DOMAIN_36 and len(count["shapes"]) == 36
    for k, s in by.items():
        assert (s["rw48"], s["rw39"]) == (s48[k], s39[k]), k
        assert (s["row48"], s["row39"]) == (s48[k], s39[k]), k            # every week observed: each gives a row
    assert count["outside_domain_runner_weeks"] == sum(v for k, v in s48.items() if k not in cov.DOMAIN_36)
    assert count["proposed_vs_rule_shape_mismatch"] == 0
    assert count["split_runners_without_logs"] == 0 and count["log_runners_not_in_split"] == 0
    assert count["disclose"] == [{"phase": k[0], "types": sorted(k[1]), "none_in": [n for n, v in (("48", s48[k]),
                                 ("39", s39[k])) if v == 0]} for k in sorted(cov.DOMAIN_36, key=lambda s: (s[0],
                                 sorted(s[1]))) if s48[k] == 0 or s39[k] == 0]


def test_a_shape_whose_runner_weeks_are_all_missed_is_dropped_and_flagged(training):
    """The plant: a log set that drops a shape (every runner-week of it missed on every non-rest day)."""
    from src.simulation import replicate_matrix as M
    s48, s39, _ = _rule_counts(training)
    target = next(k for k in sorted(cov.DOMAIN_36, key=lambda s: (s[0], sorted(s[1]))) if s48[k] and s39[k])
    count = M.count_rows_by_shape(training, _stand_in_logs(training, missed=lambda rid, w, shape: shape == target))
    s = _by_shape(count)[target]
    assert (s["rw48"], s["rw39"], s["row48"], s["row39"]) == (s48[target], s39[target], 0, 0)
    flagged = {(d["phase"], frozenset(d["types"])): d["none_in"] for d in count["disclose"]}
    assert flagged[target] == ["48", "39"]
    for k, other in _by_shape(count).items():
        if k != target:
            assert (other["row48"], other["row39"]) == (s48[k], s39[k]), k


def test_a_shape_with_rows_only_in_the_held_out_runners_is_flagged_for_the_39(training):
    from src.simulation import replicate_matrix as M
    s48, s39, held = _rule_counts(training)
    target = next(k for k in sorted(cov.DOMAIN_36, key=lambda s: (s[0], sorted(s[1]))) if s48[k] > s39[k] > 0)
    count = M.count_rows_by_shape(training, _stand_in_logs(
        training, missed=lambda rid, w, shape: shape == target and rid not in held))
    s = _by_shape(count)[target]
    assert s["row39"] == 0 and s["row48"] == s48[target] - s39[target] > 0
    flagged = {(d["phase"], frozenset(d["types"])): d["none_in"] for d in count["disclose"]}
    assert flagged[target] == ["39"]


def test_a_training_runner_without_logs_gives_no_row(training):
    from src.simulation import replicate_matrix as M
    logs = _stand_in_logs(training)
    gone = training[0].runner_id
    del logs[gone]
    count = M.count_rows_by_shape(training, logs)
    assert count["split_runners_without_logs"] == 1
    assert sum(s["row48"] for s in count["shapes"]) == sum(s["rw48"] for s in count["shapes"]) - sum(
        1 for w in cov.WEEKS if M.rule_week_shape(training[0], w) in cov.DOMAIN_36)


# --- the matrix's cells -----------------------------------------------------------------------------------------------

def _run(M, config):
    with contextlib.redirect_stdout(io.StringIO()):
        rc = M.run_cell(config, T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=M.run_world.DEFAULT_C)
    assert rc == 0, open(M.FAILURES_LOG, encoding="utf-8").read() if os.path.exists(M.FAILURES_LOG) else rc
    run = M._run_dir(config, T, R, WORLD, M.run_world.DEFAULT_C)
    return run, json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))


def test_a_matrix_cell_writes_the_count_beside_its_manifest(matrix, test_cohort):
    M, arms = matrix
    from src.data_gen.log_store import LogStore
    from src.evaluation import estimand as E
    run, meta = _run(M, "logreg")
    path = os.path.join(run, M.TRAINING_ROWS_FILE)
    assert os.path.isfile(path) and os.path.isfile(os.path.join(run, "meta.json"))
    raw = open(path, "rb").read()
    assert meta["files"][M.TRAINING_ROWS_FILE] == M._sha256(raw)          # under the run's manifest
    count = json.loads(raw)
    arm = arms[0]
    training, _ = build_training_split(list(test_cohort))
    want = M.count_rows_by_shape(training, LogStore(log_dir=arm.training_dir).load_all_runners())
    assert {k: count[k] for k in want} == want                            # the cell's own training logs
    assert (count["config"], count["world"], count["training_seed"]) == ("logreg", WORLD, T)
    assert count["member"] == E.member_of(WORLD, M.run_world.DEFAULT_C)
    assert count["training_logs_sha256"] == meta["training"]["training_logs_sha256"]
    lines = [json.loads(x) for x in open(M.DISCLOSE_LOG, encoding="utf-8")] if os.path.exists(M.DISCLOSE_LOG) else []
    assert bool(lines) == bool(count["disclose"])
    for line in lines:
        assert line["evaluation_pairs"] == [[T, R]] and line["disclose"] == count["disclose"]


def test_a_cell_whose_logs_drop_a_shape_writes_a_disclosure_line(matrix, test_cohort, monkeypatch):
    """The plant, through the matrix: after the cell's training logs are generated (and the arm trained), every
    runner-week of one shape the cell's logs give rows for is marked missed; the cell flags it."""
    M, _ = matrix
    from src.data_gen.log_store import LogStore
    training, _ = build_training_split(list(test_cohort))
    s48, s39, _ = _rule_counts(training)
    target = next(k for k in sorted(cov.DOMAIN_36, key=lambda s: (s[0], sorted(s[1]))) if s48[k] and s39[k])
    real_train = M._Arm._train

    def train_then_drop(self):
        real_train(self)
        store = LogStore(log_dir=self.training_dir)
        logs = store.load_all_runners()
        by_id = {p.runner_id: p for p in training}
        for rid, entries in logs.items():
            for w in cov.WEEKS:
                if M.rule_week_shape(by_id[rid], w) == target:
                    for e in entries:
                        if e.week_number == w and e.prescribed_activity_type != "rest":
                            e.adherence_status = MISSED
        store.clear_all()
        for rid in sorted(logs):
            store.append_many(logs[rid])
    monkeypatch.setattr(M._Arm, "_train", train_then_drop)
    run, meta = _run(M, "logreg")
    count = json.load(open(os.path.join(run, M.TRAINING_ROWS_FILE), encoding="utf-8"))
    s = _by_shape(count)[target]
    assert s["rw48"] == s48[target] and s["row48"] == 0 and s["row39"] == 0
    lines = [json.loads(x) for x in open(M.DISCLOSE_LOG, encoding="utf-8")]
    assert len(lines) == 1 and lines[0]["config"] == "logreg" and lines[0]["evaluation_pairs"] == [[T, R]]
    assert {"phase": target[0], "types": sorted(target[1]), "none_in": ["48", "39"]} in lines[0]["disclose"]


def test_a_configuration_without_training_logs_writes_no_count(matrix):
    M, _ = matrix
    run, meta = _run(M, "heuristic")
    assert not os.path.exists(os.path.join(run, M.TRAINING_ROWS_FILE))
    assert M.TRAINING_ROWS_FILE not in meta["files"]
