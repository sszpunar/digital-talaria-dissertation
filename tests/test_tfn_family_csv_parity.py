"""
test_tfn_family_csv_parity.py
-----------------------------
The four TFN-family arms' _write_by_type_csv and _write_by_phase_csv write the
evaluator's dict whole, as the five baselines do.

On one constructed evaluation -- two runners with the cohort's own live ids,
the evaluator's profile index set to those two, logs from logreg's rule-based
generator, every adherence_score set to 0.75 by construction -- each TFN-family
writer is checked:
  1.  every column is the label or a key the evaluator returns, and every
      cell is that key's value (a column naming a key the evaluator does
      not return is constant zero by construction);
  2.  the header, and the bytes, equal every baseline's on the same report;
  3.  the files the matrix collects (replicate_matrix.EVAL_FILES) are
      present, read as bytes and parse to the baselines' columns.
Only labels, column names, avg_adherence_score (0.75 by construction) and
total_entries (a count) are printed; no arm's statistic exists here.
"""

import csv
import dataclasses
import hashlib
import importlib
import json
import os
import types

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

TFN_FAMILY = ["tfn", "tfn_no_constraint", "tfn_no_fitness", "tfn_no_physio"]
BASELINES = ["logreg", "xgb", "sasrec", "transformer", "two_tower"]
REFERENCES = ["oracle"]                       # heuristic inherits oracle's module functions
# (file, writer, the report's breakdown, the label column the baselines write)
FILES = [("by_profile_type.csv", "_write_by_type_csv", "by_profile_type", "profile_type"),
         ("by_phase.csv",        "_write_by_phase_csv", "by_phase",        "training_phase")]
CASES = [(arm, f) for arm in TFN_FAMILY for f in FILES]
cases = pytest.mark.parametrize("arm,spec", CASES, ids=[f"{a}-{f[0][:-4]}" for a, f in CASES])


def module(arm):
    return importlib.import_module(f"src.simulation.{arm}_simulation")


def constructed_report(cohort, d):
    """One real Evaluator.evaluate report on a constructed fixture whose mean adherence is 0.75 by construction."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.evaluation import evaluator
    from src.evaluation.evaluator import Evaluator
    from src.simulation import logreg_simulation as lr
    runners = list(cohort[:2])     # live ids
    logs = os.path.join(d, "logs")
    saved = lr.TRAINING_DIR
    lr.TRAINING_DIR = logs
    try:
        lr.LogRegSimulation._generate_training_logs(types.SimpleNamespace(constraint=ConstraintLayer()), runners)
    finally:
        lr.TRAINING_DIR = saved
    for f in os.listdir(logs):
        if f.endswith(".json"):
            p = os.path.join(logs, f)
            with open(p, encoding="utf-8") as fh:
                e = json.load(fh)
            for row in e:
                row["adherence_score"] = 0.75
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(e, fh)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluator, "_PROFILE_INDEX", {r.runner_id: r for r in runners})
        return Evaluator(log_dir=logs, eval_dir=os.path.join(d, "eval")).evaluate(
            runner_ids=[r.runner_id for r in runners])


@pytest.fixture(scope="module")
def report(test_cohort, tmp_path_factory):
    return constructed_report(test_cohort, str(tmp_path_factory.mktemp("b12")))


def write(arm, spec, report, d):
    name, writer, _, _ = spec
    path = os.path.join(d, arm, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    getattr(module(arm), writer)(report, path)
    with open(path, "rb") as f:
        data = f.read()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return data, reader.fieldnames, list(reader)


@cases
def test_writes_the_evaluators_dict(arm, spec, report, tmp_path):
    """Every column is the label or an evaluator key, and every cell is that key's value."""
    name, _, breakdown, label = spec
    _, header, rows = write(arm, spec, report, str(tmp_path))
    keys = set(next(iter(report[breakdown].values())))
    first = header[0]
    invented = [c for c in header[1:] if c not in keys]
    shown = {c: [r[c] for r in rows] for c in header[1:] if c in invented + ["avg_adherence_score", "total_entries"]}
    print(f"[{arm} {name}] label column {first!r}, rows {[r[first] for r in rows]}; "
          f"columns the evaluator never returns {invented}; {shown}")
    assert not invented, f"{arm} {name}: constant-zero columns by construction: {invented}"
    assert [r[first] for r in rows] and {r[first] for r in rows} == set(report[breakdown])
    for r in rows:
        for c in header[1:]:
            assert r[c] == str(report[breakdown][r[first]][c]), f"{arm} {name}: {r[first]}.{c}"
    zero = [c for c in header[1:] if all(float(r[c]) == 0 for r in rows)]
    print(f"[{arm} {name}] columns that are 0 on this fixture -- real zeros, keys the evaluator returns: {zero}")


@cases
def test_column_set_matches_the_baselines(arm, spec, report, tmp_path):
    """The same columns as every baseline's file -- and the same bytes, on the same report."""
    name = spec[0]
    mine, header, _ = write(arm, spec, report, str(tmp_path))
    theirs = {b: write(b, spec, report, str(tmp_path)) for b in BASELINES + REFERENCES}
    print(f"[{arm} {name}] {arm:18s} {header}")
    for b, (_, h, _) in theirs.items():
        print(f"[{arm} {name}] {b:18s} {h}")
    for b, (data, h, _) in theirs.items():
        assert h == header, f"{arm} {name}: columns differ from {b}'s"
        assert data == mine, f"{arm} {name}: bytes differ from {b}'s"


def test_matrix_collects_both_files(report, tmp_path):
    """The files replicate_matrix collects are present, read as bytes and parse to the baselines' columns."""
    from src.simulation import replicate_matrix
    collected = [s for s in FILES if s[0] in replicate_matrix.EVAL_FILES]
    assert [s[0] for s in collected] == ["by_profile_type.csv", "by_phase.csv"]
    for arm in TFN_FAMILY:
        eval_dir = str(tmp_path / arm)
        for spec in collected:
            write(arm, spec, report, eval_dir)
        for spec in collected:
            path = os.path.join(eval_dir, arm, spec[0])
            assert os.path.isfile(path)                                    # as _check_outputs
            data = open(path, "rb").read()                                 # as _write_run
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            _, base_header, _ = write("logreg", spec, report, str(tmp_path / "logreg"))
            print(f"[{arm}] {spec[0]}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]}, "
                  f"{len(rows)} rows, columns = logreg's: {reader.fieldnames == base_header}")
            assert len(rows) == len(report[spec[2]])
            assert reader.fieldnames == base_header
