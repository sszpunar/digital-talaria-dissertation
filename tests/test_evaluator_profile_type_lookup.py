"""
test_evaluator_profile_type_lookup.py
-------------------------------------
The evaluator takes each runner's profile type from the evaluator's profile
index, as _build_spss_rows does, not from the runner_id: live ids are
r{index:05d} and carry no "-". It raises on a runner_id with no profile,
naming every such id.

On logs from a real generator (logreg's rule-based one), for runners of the
declared test cohort with their own live ids:
  1.  evaluate() returns, and by_profile_type's keys are exactly the
      profile types the index gives those runners; each key's
      total_entries is the sum of its runners' entries;
  2.  the keys follow the index, not the id: the same logs under an index
      that assigns other types give those other types;
  3.  a runner_id missing from the index raises ValueError naming it,
      and an empty index (what _profile_index() returns when
      load_profiles() fails) names every id;
  4.  the profile type reaches only by_profile_type: two indexes that
      differ only in profile_type give reports identical in every other
      key.
Only ids, type labels and entry counts are printed; no arm's statistic
exists here.
"""

import dataclasses
import json
import os
import re
import types

import pytest

from src.evaluation import evaluator
from src.evaluation.evaluator import Evaluator

LIVE_ID = re.compile(r"r\d{5,}")          # r{index:05d}: five digits at least (test cohort: r1100000...)
N_RUNNERS = 4


@pytest.fixture(scope="module")
def runners(test_cohort):
    return list(test_cohort[:N_RUNNERS])


@pytest.fixture(scope="module")
def log_dir(runners, tmp_path_factory):
    """20 weeks of logs for the runners, written by logreg's rule-based generator."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.simulation import logreg_simulation as lr
    d = str(tmp_path_factory.mktemp("type_lookup_logs"))
    saved = lr.TRAINING_DIR
    lr.TRAINING_DIR = d
    try:
        lr.LogRegSimulation._generate_training_logs(types.SimpleNamespace(constraint=ConstraintLayer()), runners)
    finally:
        lr.TRAINING_DIR = saved
    return d


def evaluate(log_dir, tmp_path, runners, index, monkeypatch):
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", index)
    return Evaluator(log_dir=log_dir, eval_dir=str(tmp_path / "eval")).evaluate(
        runner_ids=[r.runner_id for r in runners])


def test_per_type_keys_come_from_the_profiles(runners, log_dir, tmp_path, monkeypatch):
    """Live-form ids evaluate, and the per-type keys are the profiles' own types."""
    assert all(LIVE_ID.fullmatch(r.runner_id) for r in runners)
    report = evaluate(log_dir, tmp_path, runners, {r.runner_id: r for r in runners}, monkeypatch)
    by_type, by_runner = report["by_profile_type"], report["by_runner"]
    expected = {}
    for r in runners:
        expected.setdefault(r.profile_type, []).append(r.runner_id)
    print(f"ids {[r.runner_id for r in runners]}; types from the index {expected}; "
          f"keys {sorted(by_type)}; entries {[(k, v['total_entries']) for k, v in sorted(by_type.items())]}")
    assert report["scope"]["total_entries"] > 0
    assert set(by_type) == set(expected)
    for pt, ids in expected.items():
        assert by_type[pt]["total_entries"] == sum(by_runner[i]["total_entries"] for i in ids)


def test_keys_follow_the_index_not_the_id(runners, log_dir, tmp_path, monkeypatch):
    """The same logs under an index assigning other types report those types."""
    relabel = {r.runner_id: dataclasses.replace(r, profile_type=("PA" if i % 2 else "UW"))
               for i, r in enumerate(runners)}
    report = evaluate(log_dir, tmp_path, runners, relabel, monkeypatch)
    print(f"relabeled index -> keys {sorted(report['by_profile_type'])}")
    assert set(report["by_profile_type"]) == {"PA", "UW"}


def test_missing_profile_raises_naming_the_ids(runners, log_dir, tmp_path, monkeypatch):
    """An id with no profile raises, and the message names it; an empty index names every id."""
    partial = {r.runner_id: r for r in runners[1:]}
    with pytest.raises(ValueError) as one:
        evaluate(log_dir, tmp_path, runners, partial, monkeypatch)
    print(f"one missing: {one.value}")
    assert runners[0].runner_id in str(one.value) and str(one.value).startswith("1 runner_id")
    assert all(r.runner_id not in str(one.value) for r in runners[1:])
    with pytest.raises(ValueError) as every:
        evaluate(log_dir, tmp_path, runners, {}, monkeypatch)
    print(f"empty index: {every.value}")
    assert str(every.value).startswith(f"{len(runners)} runner_id")
    assert all(r.runner_id in str(every.value) for r in runners)


def test_profile_type_reaches_only_by_profile_type(runners, log_dir, tmp_path, monkeypatch):
    """Two indexes differing only in profile_type give reports identical outside by_profile_type."""
    own = evaluate(log_dir, tmp_path, runners, {r.runner_id: r for r in runners}, monkeypatch)
    other = evaluate(log_dir, tmp_path, runners,
                     {r.runner_id: dataclasses.replace(r, profile_type="SD") for r in runners}, monkeypatch)
    keys = sorted(own)
    differ = [k for k in keys if json.dumps(own[k], sort_keys=True) != json.dumps(other[k], sort_keys=True)]
    print(f"report keys {keys}; differing between the two indexes: {differ}")
    assert keys == sorted(other)
    assert differ == (["by_profile_type"] if set(own["by_profile_type"]) != {"SD"} else [])
