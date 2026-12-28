"""
The study run's orchestrator resumes a ledger under another code marker only when (a) every file that differs between the
two markers lies outside the import closure of every finished unit and of every rung search with a kept checkpoint,
the closures computed from the code, and (b) every finished unit's recorded outputs are on disk as recorded. Then a
"marker_change" line is appended and the start goes on; otherwise it is refused
(src/simulation/study_orchestrator.py, module docstring "Marker change").

The plan is the study run's own (plans/confirmatory_plan.json), so the units, their searches and their outputs are
the real ones; the closures are computed from this repository's src/. The ledgers, outputs and markers are
constructed in a temporary working directory. Nothing runs a search or a cell: `_Run.execute` is replaced in the two
run() tests, which check the refusal and the ledger lines before anything is executed.
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from src.evaluation import acceptance
from src.simulation import study_orchestrator as J

PLAN_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "plans", "confirmatory_plan.json")
OLD, NEW = "a" * 64, "b" * 64
TB = "rungs/type_blind:C300-turnover"
CO = "rungs/ceiling-open:C300-turnover"
LL = "rungs/type_blind-ll:C350-turnover"
CELL = "fill:study:C300-turnover/logreg/t42"


@pytest.fixture
def plan():
    with open(PLAN_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _out(plan, key):
    name, uid = key.split("/", 1)
    phase = next(p for p in plan["phases"] if p["name"] == name)
    return next(u for u in phase["units"] if u["id"] == uid)["out"]


def _finish(plan, key, body=b"a schedule record\n"):
    """The unit's output written and its finished line, as the launcher ledgers it."""
    out = _out(plan, key)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(body)
    return {"event": "finished", "unit": key, "out": out,
            "outputs": {out: [len(body), hashlib.sha256(body).hexdigest()]}}


def _keep_checkpoint(key):
    os.makedirs(os.path.join(J.unit_workdir(key), J.CHECKPOINT_DIR))


def _files(**changed):
    """A marker table: two files that no search reaches, and any changed file given, by path."""
    base = {"src/simulation/replicate_matrix.py": "0" * 64, "src/simulation/study_orchestrator.py": "1" * 64,
            "src/simulation/type_blind.py": "2" * 64, "src/evaluation/headline.py": "3" * 64}
    return base, {**base, **changed}


# --- (a): a differing file in a closure refuses; outside every closure, accepted ------------------------------------

def test_refused_when_a_differing_file_is_in_a_finished_units_closure(plan, here):
    old, new = _files(**{"src/simulation/type_blind.py": "f" * 64})   # imported by type_blind_simulation
    entries = [{"event": "open", "marker_sha256": OLD}, _finish(plan, TB)]
    differing, problems, _ = J.marker_change_check(plan, entries, old, new)
    assert differing == ["src/simulation/type_blind.py"]
    assert len(problems) == 1 and problems[0].startswith(f"{TB} (finished): src/simulation/type_blind.py"), problems


def test_refused_when_a_differing_file_is_in_a_kept_checkpoints_closure(plan, here):
    old, new = _files(**{"src/simulation/type_blind.py": "f" * 64})
    _keep_checkpoint(LL)
    differing, problems, carried = J.marker_change_check(plan, [{"event": "open", "marker_sha256": OLD}], old, new)
    assert problems == [f"{LL} (kept checkpoint): src/simulation/type_blind.py in its import closure"]
    assert carried == {"finished": [], "checkpoint": [LL]}


def test_accepted_when_every_differing_file_is_outside_every_closure(plan, here):
    old, new = _files(**{"src/simulation/replicate_matrix.py": "f" * 64,
                         "src/simulation/study_orchestrator.py": "e" * 64})
    entries = [{"event": "open", "marker_sha256": OLD}, _finish(plan, TB), _finish(plan, CO)]
    _keep_checkpoint(LL)
    differing, problems, carried = J.marker_change_check(plan, entries, old, new)
    assert differing == ["src/simulation/replicate_matrix.py", "src/simulation/study_orchestrator.py"]
    assert problems == []
    assert carried == {"finished": [TB, CO], "checkpoint": [LL]}


def test_a_finished_matrix_cells_closure_is_every_src_file(plan, here):
    """A finished cell's meta.json records _code_sha256 over all of src/, so any differing src file refuses."""
    old, new = _files(**{"src/simulation/replicate_matrix.py": "f" * 64})
    out = os.path.join("data", "x")
    os.makedirs("data")
    with open(out, "wb") as f:
        f.write(b"x")
    entries = [{"event": "open", "marker_sha256": OLD},
               {"event": "finished", "unit": CELL, "outputs": {out: [1, hashlib.sha256(b"x").hexdigest()]}}]
    _, problems, _ = J.marker_change_check(plan, entries, old, new)
    assert problems == [f"{CELL} (finished): src/simulation/replicate_matrix.py in its import closure"]
    cell_phase = next(p for p in plan["phases"] if p["name"] == "fill:study:C300-turnover")
    assert "src/simulation/replicate_matrix.py" in J.unit_closure(cell_phase, CELL)


def test_the_search_closures_are_the_records_own_provenance_closures(plan):
    """unit_closure of a rung search is log_provenance.source_closure of the module run_unit runs it in, the closure
    the schedule record's sources_sha256 hashes; run_unit's dispatch names exactly SEARCH_MODULES' modules."""
    import inspect
    from src.data_gen import log_provenance
    from src.simulation import reference_rungs_simulation as RRS
    from src.simulation import type_blind_simulation as TBS
    searches = plan["phases"][0]
    for key, module in ((TB, TBS), (LL, TBS), (CO, RRS)):
        want = set(log_provenance.source_closure(module.__file__))
        assert J.unit_closure(searches, key) == want
        assert "src/simulation/study_orchestrator.py" not in want and "src/simulation/replicate_matrix.py" not in want
    src = inspect.getsource(J.run_unit)
    assert "type_blind_simulation as TBS" in src and "reference_rungs_simulation as RRS" in src
    assert set(J.SEARCH_MODULES) == set(J.SEARCHES)


# --- (b): a finished output whose bytes moved refuses ---------------------------------------------------------------

def test_refused_when_a_finished_outputs_hash_moved(plan, here):
    old, new = _files(**{"src/simulation/replicate_matrix.py": "f" * 64})
    entry = _finish(plan, TB)
    with open(entry["out"], "ab") as f:
        f.write(b" ")
    _, problems, _ = J.marker_change_check(plan, [{"event": "open", "marker_sha256": OLD}, entry], old, new)
    assert len(problems) == 1 and problems[0].startswith(f"{TB} (finished): {entry['out']}: 19 bytes"), problems


def test_refused_when_a_finished_output_is_missing_and_kept_when_only_at_partial(plan, here):
    old, new = _files(**{"src/simulation/replicate_matrix.py": "f" * 64})
    entry = _finish(plan, TB)
    os.replace(entry["out"], entry["out"] + J.PARTIAL_SUFFIX)   # the crash between the ledger line and the rename
    _, problems, _ = J.marker_change_check(plan, [{"event": "open", "marker_sha256": OLD}, entry], old, new)
    assert problems == []
    os.remove(entry["out"] + J.PARTIAL_SUFFIX)
    _, problems, _ = J.marker_change_check(plan, [{"event": "open", "marker_sha256": OLD}, entry], old, new)
    assert problems == [f"{TB} (finished): {entry['out']}: missing"]


# --- the marker the run is under ------------------------------------------------------------------------------------

def test_the_marker_in_force_follows_the_chain_of_marker_change_lines():
    opened = {"event": "open", "marker_sha256": OLD}
    assert J.ledger_marker([]) is None
    assert J.ledger_marker([opened, {"event": "open", "marker_sha256": OLD}]) == OLD
    change = {"event": "marker_change", "old_marker_sha256": OLD, "new_marker_sha256": NEW}
    assert J.ledger_marker([opened, change, {"event": "open", "marker_sha256": NEW}]) == NEW
    with pytest.raises(J.Refused, match="marker then in force"):
        J.ledger_marker([opened, {"event": "marker_change", "old_marker_sha256": "c" * 64,
                                  "new_marker_sha256": NEW}])


def test_a_cell_launched_before_a_marker_change_is_not_adopted(plan, here):
    """Matrix phases run on the new code: a cell pending in a matrix started under the old marker is cleaned and
    re-run, never adopted (module docstring, "Marker change" and "Adoption"); one pending after it may be."""
    other = "fill:study:C300-turnover/logreg/t1042"
    ledger = J.Ledger(J.LEDGER_PATH)
    ledger.append("open", marker_sha256=OLD)
    ledger.append("matrix_start", phase="fill:study:C300-turnover", pending=[CELL])
    assert CELL in J._Run(plan, PLAN_PATH, ledger, None, None)._launched
    ledger.append("marker_change", old_marker_sha256=OLD, new_marker_sha256=NEW)
    ledger.append("open", marker_sha256=NEW)
    ledger.append("matrix_start", phase="fill:study:C300-turnover", pending=[other])
    assert J._Run(plan, PLAN_PATH, ledger, None, None)._launched == {other}
    ledger.close()


# --- run(): accepted with its ledger line, or refused with nothing written ------------------------------------------

def _markers(here, old_files, new_files, monkeypatch):
    """Two marker files in a diagnostics folder (the old kept by its first 8, the new live); returns their sha256."""
    folder = here / "diagnostics"
    folder.mkdir()
    shas = []
    for name, files in (("code_marker_old.json", old_files), ("code_marker.json", new_files)):
        raw = (json.dumps({"marker": acceptance.CODE_MARKER_KIND, "files": files}, indent=1, sort_keys=True)
               + "\n").encode("utf-8")
        (folder / name).write_bytes(raw)
        shas.append(hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(acceptance, "CODE_MARKER", folder / "code_marker.json")
    return shas


def _start(plan, monkeypatch, marker):
    """run() with this marker, the plan, and execute replaced (it records that it ran)."""
    ran = []
    monkeypatch.delenv(J.STAND_IN_ENV, raising=False)
    monkeypatch.setattr(J, "_check_marker", lambda: marker)
    monkeypatch.setattr(J, "load_plan", lambda path, stand_in=False: (plan, "p" * 64))
    monkeypatch.setattr(J._Run, "execute", lambda self: ran.append(True) or J.EXIT_DONE)
    rc = J.run(PLAN_PATH)
    return rc, bool(ran), [e["event"] for e in J.read_ledger(J.LEDGER_PATH)[0]]


def _opened(plan, marker, *finished):
    ledger = J.Ledger(J.LEDGER_PATH)
    ledger.append("open", plan="plan.json", plan_sha256="p" * 64, stand_in=None, marker_sha256=marker)
    for key in finished:
        e = _finish(plan, key)
        ledger.append("finished", unit=key, out=e["out"], outputs=e["outputs"])
    ledger.close()


def test_run_accepts_a_marker_change_outside_every_closure_and_ledgers_it(plan, here, monkeypatch):
    old_files, new_files = _files(**{"src/simulation/replicate_matrix.py": "f" * 64})
    old, new = _markers(here, old_files, new_files, monkeypatch)
    _opened(plan, old, TB, CO)
    _keep_checkpoint(LL)
    rc, ran, events = _start(plan, monkeypatch, new)
    assert (rc, ran) == (J.EXIT_DONE, True)
    assert events == ["open", "finished", "finished", "marker_change", "open"]
    change = J.read_ledger(J.LEDGER_PATH)[0][3]
    assert (change["old_marker_sha256"], change["new_marker_sha256"]) == (old, new)
    assert change["differing"] == ["src/simulation/replicate_matrix.py"]
    assert (change["finished_kept"], change["checkpoints_kept"]) == ([TB, CO], [LL])
    assert J.ledger_marker(J.read_ledger(J.LEDGER_PATH)[0]) == new
    rc, ran, events = _start(plan, monkeypatch, new)   # the next start is under the new marker: no second change
    assert (rc, ran) == (J.EXIT_DONE, True) and events.count("marker_change") == 1


def test_run_refuses_a_marker_change_inside_a_closure_and_writes_nothing(plan, here, monkeypatch, capsys):
    old_files, new_files = _files(**{"src/simulation/type_blind.py": "f" * 64})
    old, new = _markers(here, old_files, new_files, monkeypatch)
    _opened(plan, old, TB)
    before = open(J.LEDGER_PATH, "rb").read()
    rc, ran, _ = _start(plan, monkeypatch, new)
    assert (rc, ran) == (J.EXIT_REFUSED, False)
    assert open(J.LEDGER_PATH, "rb").read() == before
    assert "src/simulation/type_blind.py in its import closure" in capsys.readouterr().out


def test_run_refuses_when_the_old_marker_is_not_kept(plan, here, monkeypatch, capsys):
    old_files, new_files = _files(**{"src/simulation/replicate_matrix.py": "f" * 64})
    _, new = _markers(here, old_files, new_files, monkeypatch)
    _opened(plan, "c" * 64, TB)
    before = open(J.LEDGER_PATH, "rb").read()
    rc, ran, _ = _start(plan, monkeypatch, new)
    assert (rc, ran) == (J.EXIT_REFUSED, False) and open(J.LEDGER_PATH, "rb").read() == before
    assert "cannot be shown" in capsys.readouterr().out
