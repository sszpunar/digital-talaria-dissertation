"""
test_heuristic.py
-----------------
Digital Talaria – the heuristic reference arm

oracle_simulation.HeuristicSimulation, the runner-blind reference: the
largest (activity type, RPE target) group in the pool, ties to the group
that appears first, read from the pool alone; its own store and outputs;
and its place in the replicate matrix's arm list.
"""

import os

import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation import oracle_simulation as O
from src.simulation import replicate_matrix as M


@pytest.fixture(scope="module")
def profiles(test_cohort):
    # The declared test cohort (tests/conftest.py), not an on-disk file.
    return test_cohort


@pytest.fixture(scope="module")
def sims(tmp_path_factory, profiles):
    """Both arms, built in a directory of their own: constructing one creates its store.
    profiles is requested first because the loader reads a path relative to the working directory."""
    here = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("heuristic"))
    try:
        yield O.HeuristicSimulation(), O.OracleSimulation()
    finally:
        os.chdir(here)


def _c(activity, rpe, day):
    return {"prescribed_activity_type": activity, "prescribed_rpe_target": rpe, "day_number": day}


def test_largest_group_first_candidate(sims):
    pool = [_c("tempo_run", 7, 1), _c("easy_run", 4, 2), _c("easy_run", 4, 3),
            _c("tempo_run", 7, 4), _c("easy_run", 4, 5)]
    pick, outcomes = sims[0]._select_plan(None, 1, "base", pool, pool, None)
    assert pick is pool[1] and outcomes is None


def test_ties_go_to_the_first_group(sims):
    pool = [_c("long_run", 5, 1), _c("easy_run", 4, 2), _c("easy_run", 4, 3), _c("long_run", 5, 4)]
    assert sims[0]._select_plan(None, 1, "base", pool, pool, None)[0] is pool[0]


def test_reads_the_pool_alone(sims, profiles):
    for week in (1, 9, 15, 19):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in profiles[:12]:
            candidates = build_plan_catalog(week, phase, p)
            pool = [c for c in candidates if c["prescribed_activity_type"] != "rest"] or candidates
            groups = [(c["prescribed_activity_type"], c["prescribed_rpe_target"]) for c in pool]
            best = max(dict.fromkeys(groups), key=groups.count)
            pick = sims[0]._select_plan(None, None, None, None, pool, None)[0]
            assert pick is pool[groups.index(best)]


def test_own_store_and_outputs(sims):
    heuristic, oracle = sims
    assert heuristic.store.log_dir == O.HEURISTIC_LOG_DIR and heuristic.eval_dir == O.HEURISTIC_EVAL_DIR
    assert oracle.store.log_dir == O.LOG_DIR and oracle.eval_dir == os.path.dirname(O.SPSS_PATH)


def test_in_the_matrix():
    assert M.MODULES["heuristic"] == ("oracle_simulation", "HeuristicSimulation")
    # type_blind, the side variant and the two rungs follow the twenty, so these read positions 18,
    # 19 and 17.
    assert M.CONFIGS[18:20] == ["heuristic", "oracle"]
    # type_blind-ll follows the 24, so the count is 25.
    assert len(M.CONFIGS) == len(set(M.CONFIGS)) == 25
    assert M.TFN_REPLICATES == {"TFN-replicate": "TFN"} and M.CONFIGS[17] == "TFN-replicate"
    assert M.TFN_LABELS[6:] == ["TFN-noA", "TFN-B"] and "TFN-noW" not in M.CONFIGS
