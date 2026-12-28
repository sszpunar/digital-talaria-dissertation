"""
test_evaluator_spss_profile_fields.py
-------------------------------------

Evaluator._build_spss_rows must not write blank demographics (profile_type "", gender "", age 0 and
age_division "") for a runner_id with no profile in the evaluator's profile index, which would let an SPSS
export made without the cohort on disk say nothing. It raises, through the same check the per-type cut
uses, naming every missing id and their count.

On logs from a real generator (logreg's rule-based one), for runners of the
declared test cohort with their own live ids:
  (1)  with an empty index (what _profile_index() returns when
          load_profiles() fails) export_spss_csv raises ValueError naming
          every id and their count, and writes no file;
  (2)  with one runner missing, it raises naming that id alone;
  (3)  with every runner in the index, every row carries that runner's
          profile_type, gender, age and age division from the profile.
Only ids, type labels and row counts are printed; no arm's statistic.
"""

import csv
import os
import types

import pytest

from src.evaluation import evaluator
from src.evaluation.evaluator import Evaluator

N_RUNNERS = 3


@pytest.fixture(scope="module")
def runners(test_cohort):
    return list(test_cohort[:N_RUNNERS])


@pytest.fixture(scope="module")
def log_dir(runners, tmp_path_factory):
    """20 weeks of logs for the runners, written by logreg's rule-based generator."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.simulation import logreg_simulation as lr
    d = str(tmp_path_factory.mktemp("spss_fields_logs"))
    saved = lr.TRAINING_DIR
    lr.TRAINING_DIR = d
    try:
        lr.LogRegSimulation._generate_training_logs(types.SimpleNamespace(constraint=ConstraintLayer()), runners)
    finally:
        lr.TRAINING_DIR = saved
    return d


def export(log_dir, tmp_path, runners, index, monkeypatch):
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", index)
    path = str(tmp_path / "eval" / "spss_export.csv")
    Evaluator(log_dir=log_dir, eval_dir=str(tmp_path / "eval")).export_spss_csv(
        runner_ids=[r.runner_id for r in runners], path=path)
    return path


def test_export_raises_naming_every_id_when_the_index_is_empty(runners, log_dir, tmp_path, monkeypatch):
    """An empty index raises, naming every id and the count, and no file is written."""
    with pytest.raises(ValueError) as e:
        export(log_dir, tmp_path, runners, {}, monkeypatch)
    print(f"empty index: {e.value}")
    assert str(e.value).startswith(f"{len(runners)} runner_id")
    assert all(r.runner_id in str(e.value) for r in runners)
    assert not os.path.exists(tmp_path / "eval" / "spss_export.csv")


def test_export_raises_naming_only_the_missing_id(runners, log_dir, tmp_path, monkeypatch):
    """One runner missing raises, naming that id and no other."""
    with pytest.raises(ValueError) as e:
        export(log_dir, tmp_path, runners, {r.runner_id: r for r in runners[1:]}, monkeypatch)
    print(f"one missing: {e.value}")
    assert str(e.value).startswith("1 runner_id") and runners[0].runner_id in str(e.value)
    assert all(r.runner_id not in str(e.value) for r in runners[1:])


def test_export_writes_the_profile_fields(runners, log_dir, tmp_path, monkeypatch):
    """Every row carries its runner's profile_type, gender, age and age division from the profile."""
    path = export(log_dir, tmp_path, runners, {r.runner_id: r for r in runners}, monkeypatch)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_id = {r.runner_id: r for r in runners}
    print(f"rows {len(rows)}; per runner (type, gender, age, division): "
          f"{sorted({(row['runner_id'], row['profile_type'], row['gender'], row['age'], row['age_division']) for row in rows})}")
    assert {row["runner_id"] for row in rows} == set(by_id)
    for row in rows:
        p = by_id[row["runner_id"]]
        assert row["profile_type"] == p.profile_type and row["profile_type"] != ""
        assert row["gender"] == p.gender and row["gender"] != ""
        assert row["age"] == str(int(p.age)) and int(row["age"]) > 0
        assert row["age_division"] == evaluator._age_to_division(int(p.age)) != ""
