"""
A resume under another code marker keeps a finished matrix cell when the filed equivalence record for that pair of markers
names each differing file's exact old and new sha256 and covers the cell's configuration; otherwise it is refused
(src/simulation/study_orchestrator.py, module docstring "Marker change", "Finished matrix cells").

Constructed ledgers, outputs, markers and records in a temporary directory, on the run's own plan, as
tests/test_marker_change.py's; nothing runs a search or a cell.
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from src.simulation import study_orchestrator as J
from tests.test_marker_change import (   # noqa: F401
    CO, LL, NEW, OLD, TB, _files, _finish, _keep_checkpoint, _markers, _start, here, plan)

RM_PY, ORCH_PY = "src/simulation/replicate_matrix.py", "src/simulation/study_orchestrator.py"
CELL = "fill:study:C300-turnover/logreg/t42"
TB_CELL = "study:C300-turnover/type_blind/t42"
CEILING = "study:C300-turnover/ceiling-open/t42"
COVERS = ["logreg", "type_blind"]


def _cell(key):
    """A finished matrix cell's output written, and its ledger entry."""
    out = "data/replicates/" + key.replace(":", "_") + "/meta.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(key.encode())
    return {"event": "finished", "unit": key,
            "outputs": {out: [len(key), hashlib.sha256(key.encode()).hexdigest()]}}


def _tables():
    return _files(**{RM_PY: "f" * 64, ORCH_PY: "e" * 64})


def _record(old=OLD, new=NEW, covers=COVERS, **files):
    return {"schema": J.EQUIVALENCE_SCHEMA, "schema_version": 1, "old_marker_sha256": old, "new_marker_sha256": new,
            "files": {RM_PY: ["0" * 64, "f" * 64], ORCH_PY: ["1" * 64, "e" * 64], **files},
            "covers_configs": list(covers)}


def _check(plan, entries, record, tables=None):   # noqa: F811
    old, new = tables or _tables()
    return J.marker_change_check(plan, [{"event": "open", "marker_sha256": OLD}, *entries], old, new,
                                 equivalence=record)


def test_a_covered_finished_cell_is_kept_only_with_the_record(plan, here):   # noqa: F811
    entries = [_finish(plan, TB), _cell(CELL), _cell(TB_CELL)]
    _, problems, carried = _check(plan, entries, _record())
    assert problems == [] and carried == {"finished": [TB, CELL, TB_CELL], "checkpoint": []}
    _, problems, _ = _check(plan, entries, None)
    assert [p.split(" ")[0] for p in problems] == [CELL, TB_CELL]


def test_a_cell_the_record_does_not_cover_is_refused(plan, here):   # noqa: F811
    _, problems, _ = _check(plan, [_cell(CELL), _cell(CEILING)], _record())
    assert problems == [f"{CEILING} (finished): {RM_PY}, {ORCH_PY} in its import closure"]


@pytest.mark.parametrize("pair", [["0" * 64, "d" * 64], ["d" * 64, "f" * 64], ["f" * 64, "0" * 64]])
def test_other_bytes_than_the_records_are_refused(plan, here, pair):   # noqa: F811
    _, problems, _ = _check(plan, [_cell(CELL)], _record(**{RM_PY: pair}))
    assert problems == [f"{CELL} (finished): {RM_PY} in its import closure"]


def test_a_differing_file_the_record_does_not_name_is_refused(plan, here):   # noqa: F811
    tables = _files(**{RM_PY: "f" * 64, ORCH_PY: "e" * 64, "src/evaluation/headline.py": "9" * 64})
    _, problems, _ = _check(plan, [_cell(CELL)], _record(), tables)
    assert problems == [f"{CELL} (finished): src/evaluation/headline.py in its import closure"]


def test_a_covered_cells_moved_output_is_refused(plan, here):   # noqa: F811
    entry = _cell(CELL)
    with open(next(iter(entry["outputs"])), "ab") as f:
        f.write(b" ")
    _, problems, _ = _check(plan, [entry], _record())
    assert len(problems) == 1 and "recorded" in problems[0]


def test_the_record_excuses_no_search_no_checkpoint_and_no_analysis_call(plan, here):   # noqa: F811
    path = "src/simulation/type_blind.py"
    tables = _files(**{path: "f" * 64})
    _keep_checkpoint(LL)
    out = "analysis_out.json"
    with open(out, "wb") as f:
        f.write(b"x")
    analysis = {"event": "finished", "unit": "analysis/headline",
                "outputs": {out: [1, hashlib.sha256(b"x").hexdigest()]}}
    record = _record(covers=COVERS + ["type_blind:C300-turnover", "type_blind-ll:C350-turnover", "headline"],
                     **{path: ["2" * 64, "f" * 64]})
    _, problems, _ = _check(plan, [_finish(plan, TB), analysis], record, tables)
    assert [p.split(" ")[0] for p in problems] == [TB, LL, "analysis/headline"]


# --- the record on disk ---------------------------------------------------------------------------------------------

def _file(folder, name, doc):
    raw = (json.dumps(doc) + "\n").encode()
    (folder / name).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_the_record_is_found_by_both_markers_and_a_malformed_or_second_one_refuses(tmp_path):
    assert J.equivalence_record(OLD, NEW, str(tmp_path)) is None
    sha = _file(tmp_path, "marker_change_equivalence_a.json", _record())
    path, got, doc = J.equivalence_record(OLD, NEW, str(tmp_path))
    assert (os.path.basename(path), got, doc) == ("marker_change_equivalence_a.json", sha, _record())
    assert J.equivalence_record(OLD, "c" * 64, str(tmp_path)) is None
    assert J.equivalence_record(NEW, OLD, str(tmp_path)) is None
    _file(tmp_path, "marker_change_equivalence_b.json", _record())
    with pytest.raises(J.Refused, match="2 equivalence records"):
        J.equivalence_record(OLD, NEW, str(tmp_path))
    for bad in ({**_record(), "schema": "x"}, {**_record(), "covers_configs": []},
                {**_record(), "files": {RM_PY: "f" * 64}}, []):
        _file(tmp_path, "marker_change_equivalence_b.json", bad)
        with pytest.raises(J.Refused, match="is not an equivalence record"):
            J.equivalence_record(OLD, NEW, str(tmp_path))


def _opened(plan, marker):   # noqa: F811
    ledger = J.Ledger(J.LEDGER_PATH)
    ledger.append("open", plan="plan.json", plan_sha256="p" * 64, stand_in=None, marker_sha256=marker)
    for e in (_finish(plan, TB), _finish(plan, CO), _cell(CELL)):
        ledger.append("finished", **{k: v for k, v in e.items() if k != "event"})
    ledger.close()


def test_run_accepts_with_the_record_and_ledgers_its_sha256(plan, here, monkeypatch):   # noqa: F811
    old, new = _markers(here, *_tables(), monkeypatch)
    _opened(plan, old)
    sha = _file(here / "diagnostics", "marker_change_equivalence_x.json", _record(old, new))
    rc, ran, events = _start(plan, monkeypatch, new)
    assert (rc, ran) == (J.EXIT_DONE, True) and events[-2:] == ["marker_change", "open"]
    line = J.read_ledger(J.LEDGER_PATH)[0][-2]
    assert line["finished_kept"] == [TB, CO, CELL] and line["differing"] == [RM_PY, ORCH_PY]
    assert line["equivalence"]["sha256"] == sha
    assert line["equivalence"]["path"].endswith("marker_change_equivalence_x.json")


@pytest.mark.parametrize("doc", [None, "another pair", "malformed"])
def test_run_refuses_without_a_good_record_and_writes_nothing(plan, here, monkeypatch, capsys, doc):   # noqa: F811
    old, new = _markers(here, *_tables(), monkeypatch)
    _opened(plan, old)
    if doc is not None:
        _file(here / "diagnostics", "marker_change_equivalence_x.json",
              _record(old, "c" * 64) if doc == "another pair" else {"schema": "x"})
    with open(J.LEDGER_PATH, "rb") as f:
        before = f.read()
    rc, ran, _ = _start(plan, monkeypatch, new)
    with open(J.LEDGER_PATH, "rb") as f:
        assert (rc, ran, f.read()) == (J.EXIT_REFUSED, False, before)
    assert ("is not an equivalence record" if doc == "malformed" else "in its import closure") in capsys.readouterr().out
