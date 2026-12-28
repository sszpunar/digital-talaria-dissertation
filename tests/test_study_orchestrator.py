"""
The study run in recoverable phases, src/simulation/study_orchestrator.py.

A small stand-in study run (tests/study_run_stand_in.py) in a directory of its own holding a copy of src/ and stand-in
profiles: a rung phase of 6 searches on 8 processes (type_blind and type_blind-ll for two members, and each member's
rung 2 search after its type_blind search), two study matrices on --processes 8 (6 configurations x 2 seed pairs
each, 4 sequence cells each, three configurations reading a searched schedule), and one analysis call over the
race-day files and the schedules. Each orchestrator is a real process (python -m src.simulation.study_orchestrator).

The outputs compared byte for byte: every schedule, every file under data/replicates (the matrix's own records
excepted; timing.json by its keys), every race-day file, and the analysis table. An uninterrupted run is compared
with another uninterrupted run and with runs killed mid-rung, mid-cell, mid-ledger-write and between phases, then
resumed with the same command (each run its own processes; the file is run in two pytest processes).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from src.simulation import study_orchestrator as J
from tests import study_run_stand_in as SI

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
M1, M2 = "C300-turnover", "C300-monotone"
CONFIGS = ["logreg", "sasrec", "transformer", "TFN", "type_blind", "ceiling-open"]
SEEDS = [42, 1042]
SEQUENCE = ("sasrec", "transformer")
SCHED = "data/study_run/schedules"
EXCLUDED_TOP = ("progress.log", "failures.jsonl", "matrix.lock", "cells", "cell_work", "training_rows_disclose.jsonl")
TIMEOUT_S = 900


# ---------------------------------------------------------------------------
# The stand-in study run
# ---------------------------------------------------------------------------

def _search(search: str, member: str, after=(), floor=None) -> dict:
    sub = {"type_blind": "type_blind", "type_blind-ll": "type_blind_ll", "ceiling-open": "rungs"}[search]
    unit = {"id": f"{search}:{member}", "search": search, "member": member, "out": f"{SCHED}/{sub}/{member}.json",
            "after": list(after)}
    if floor:
        unit["floor"] = floor
    return unit


def _plan() -> dict:
    rungs = []
    for m in (M1, M2):
        rungs.append(_search("type_blind", m))
    for m in (M1, M2):
        rungs.append(_search("type_blind-ll", m))
    for m in (M1, M2):
        rungs.append(_search("ceiling-open", m, after=[f"type_blind:{m}"], floor=f"{SCHED}/type_blind/{m}.json"))
    matrices = [{"name": f"study:{m}", "kind": "matrix", "after": ["rungs"], "member": m, "cohort": "study",
                 "configs": CONFIGS, "training_seeds": SEEDS,
                 "type_blind_schedules": f"{SCHED}/type_blind", "type_blind_ll_schedules": f"{SCHED}/type_blind_ll",
                 "rung_schedules": f"{SCHED}/rungs"} for m in (M1, M2)]
    analysis = {"name": "analysis", "kind": "commands", "after": [f"study:{M1}", f"study:{M2}"],
                "units": [{"id": "digest", "argv": ["-m", "tests.study_run_stand_in", "analyze", "--race-day-dir",
                                                    "data/race_day", "--schedules", SCHED, "--out", "{out}"],
                           "out": "results/digest.json", "after": []}]}
    return {"schema": J.PLAN_SCHEMA, "schema_version": J.PLAN_SCHEMA_VERSION, "processes": 8,
            "race_day_dir": "data/race_day",
            "phases": [{"name": "rungs", "kind": "searches", "after": [], "units": rungs}] + matrices + [analysis]}


def _make_root(path: str, plan: dict = None) -> str:
    os.makedirs(path)
    shutil.copytree(os.path.join(REPO_ROOT, "src"), os.path.join(path, "src"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    profiles = os.path.join(path, "data", "profiles")
    os.makedirs(profiles)
    for name in ("profiles.json", "profiles.csv"):
        with open(os.path.join(profiles, name), "wb") as f:
            f.write(f"stand-in {name}\n".encode("utf-8"))
    with open(os.path.join(path, "plan.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(plan or _plan(), f, indent=1, sort_keys=True)
    return path


def _env(root: str, fault: str = "", stand_in: bool = True) -> dict:
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, PYTHONDONTWRITEBYTECODE="1")
    for k in (J.STAND_IN_ENV, J.FAULT_ENV, "REPLICATE_MATRIX_STAND_IN", "REPLICATE_MATRIX_FAULT"):
        env.pop(k, None)
    if stand_in:
        env[J.STAND_IN_ENV] = "tests.study_run_stand_in"
    env[SI.EVENTS_DIR_ENV] = os.path.join(root, "events")
    env[SI.SEARCH_SLEEP_ENV] = "1.0"
    env["STAND_IN_SLEEP"] = "0.6"
    if fault:
        env[J.FAULT_ENV] = fault
    return env


def _start(root: str, fault: str = "", stand_in: bool = True, plan: str = "plan.json") -> subprocess.Popen:
    out = open(os.path.join(root, f"orchestrator_{time.time_ns()}.out"), "w", encoding="utf-8")
    return subprocess.Popen([sys.executable, "-B", "-m", "src.simulation.study_orchestrator", "--plan", plan],
                            cwd=root, env=_env(root, fault, stand_in), stdout=out, stderr=subprocess.STDOUT)


def _run(root: str, fault: str = "", stand_in: bool = True, plan: str = "plan.json") -> int:
    return _start(root, fault, stand_in, plan).wait(timeout=TIMEOUT_S)


def _kill_tree(proc: subprocess.Popen) -> float:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    proc.wait(timeout=60)
    t = time.time()
    time.sleep(1.0)   # let any process the kill reached finish dying
    return t


def _wait_for(pred, proc: subprocess.Popen, timeout: float = TIMEOUT_S) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        if proc.poll() is not None:
            raise AssertionError(f"the orchestrator exited ({proc.returncode}) before the kill point")
        time.sleep(0.05)
    raise AssertionError("the kill point was not reached")


def _outputs(root: str) -> list:
    out = [os.path.join(root, SCHED), os.path.join(root, "data", "race_day"), os.path.join(root, "results")]
    return out


def _tree(root: str) -> dict:
    """sha256 of every output file by path: schedules, run directories (the matrix's own records excepted; timing.json
    by its keys), race-day files, the analysis table."""
    tree = {}
    for base in _outputs(root) + [os.path.join(root, "data", "replicates")]:
        for d, dirs, files in os.walk(base):
            if os.path.normcase(d) == os.path.normcase(os.path.join(root, "data", "replicates")):
                dirs[:] = [x for x in dirs if x not in EXCLUDED_TOP]
                files = [x for x in files if x not in EXCLUDED_TOP]
            for name in files:
                path = os.path.join(d, name)
                key = os.path.relpath(path, root).replace("\\", "/")
                data = open(path, "rb").read()
                tree[key] = ("keys:" + ",".join(sorted(json.loads(data))) if name == "timing.json"
                             else hashlib.sha256(data).hexdigest())
    return tree


def _ledger(root: str):
    return J.read_ledger(os.path.join(root, J.LEDGER_PATH))


def _states(root: str) -> dict:
    entries, _ = _ledger(root)
    return J.unit_states(entries)


def _finished(root: str) -> set:
    return {u for u, e in _states(root).items() if e["event"] == "finished"}


def _events(root: str) -> list:
    """The run's own events. An audit re-run's cell events (tagged "audit" by the stand-in) are left out:
    they are the orchestrator's check, run into a scratch directory, not a cell of the run; _audit_events has them."""
    return [e for e in SI.read_events(os.path.join(root, "events")) if not e.get("audit")]


def _audit_events(root: str) -> list:
    return [e for e in SI.read_events(os.path.join(root, "events")) if e.get("audit")]


def _cell_of(e: dict):
    argv = e["argv"]
    i = argv.index("--cell")
    world = argv[argv.index("--world") + 1]
    member = {"turnover": M1, "monotone": M2}[world]
    return f"study:{member}/{argv[i + 1]}/t{argv[i + 2]}"


def _all_units(plan: dict) -> set:
    units = set()
    for ph in plan["phases"]:
        if ph["kind"] == "matrix":
            units |= {f"{ph['name']}/{c}/t{t}" for c in ph["configs"] for t in ph["training_seeds"]}
        else:
            units |= {f"{ph['name']}/{u['id']}" for u in ph["units"]}
    return units


def _invariant(root: str) -> list:
    """After a kill: every search's or analysis call's output at its final path is a ledgered-finished unit's, with its
    recorded size and sha256 (the rename comes after the ledger line)."""
    problems = []
    states = _states(root)
    for ph in _plan()["phases"]:
        if ph["kind"] == "matrix":
            continue
        for u in ph["units"]:
            key = f"{ph['name']}/{u['id']}"
            path = os.path.join(root, u["out"])
            if not os.path.exists(path):
                continue
            e = states.get(key)
            if e is None or e["event"] != "finished":
                problems.append(f"{u['out']} exists but {key} is not ledgered finished")
                continue
            size, sha = e["outputs"][u["out"]]
            data = open(path, "rb").read()
            if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
                problems.append(f"{u['out']} is not the bytes {key}'s ledger line records")
    return problems


def _last_output(root: str) -> str:
    names = sorted(p for p in os.listdir(root) if p.startswith("orchestrator_"))
    return open(os.path.join(root, names[-1]), encoding="utf-8").read() if names else ""


def _resume_checks(root: str, finished_at_kill: set, kill_time: float, baseline: dict) -> None:
    """The resumed run: exit 0, the baseline's bytes, every unit finished once in the ledger's state, no unit that was
    finished at the kill started again, and no search or analysis call run twice to completion."""
    rc = _run(root)
    assert rc == 0, _last_output(root)
    assert _tree(root) == baseline
    assert _finished(root) == _all_units(_plan())
    entries, _ = _ledger(root)
    opens = [i for i, e in enumerate(entries) if e["event"] == "open"]
    assert len(opens) == 2
    restarted = {e["unit"] for e in entries[opens[1]:] if e["event"] == "start"}
    assert not (restarted & finished_at_kill), f"finished units started again: {restarted & finished_at_kill}"
    events = _events(root)
    cells_after = {_cell_of(e) for e in events if e["kind"] == "cell_start" and e["time"] > kill_time}
    assert not (cells_after & finished_at_kill), f"finished cells started again: {cells_after & finished_at_kill}"
    finished_lines = {}
    for e in entries:
        if e["event"] == "finished":
            finished_lines[e["unit"]] = finished_lines.get(e["unit"], 0) + 1
    assert all(n == 1 for n in finished_lines.values()), finished_lines
    ends = {}
    for e in events:
        if e["kind"] in ("search_end", "analyze_end"):
            ends[e.get("unit", e.get("out"))] = ends.get(e.get("unit", e.get("out")), 0) + 1
    # a search or analysis process may end twice only if its first output was cleaned (not ledgered, never renamed)
    for key, n in ends.items():
        assert n <= 2, (key, n)
    assert not [e for e in events if e["kind"] == "collision"]


# ---------------------------------------------------------------------------
# The baseline: one uninterrupted run (module-scoped)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def baseline(tmp_path_factory) -> dict:
    root = _make_root(str(tmp_path_factory.mktemp("study") / "baseline"))
    rc = _run(root)
    assert rc == 0, _last_output(root)
    return {"root": root, "tree": _tree(root)}


def test_uninterrupted_run_finishes_every_unit_once(baseline):
    root = baseline["root"]
    entries, unreadable = _ledger(root)
    assert unreadable == 0
    assert entries[0]["event"] == "open" and entries[-1]["event"] == "done"
    assert _finished(root) == _all_units(_plan())
    starts = [e["unit"] for e in entries if e["event"] == "start"]
    assert len(starts) == len(set(starts)) == 7   # 6 searches and 1 analysis call, each started once
    events = _events(root)
    cells = [_cell_of(e) for e in events if e["kind"] == "cell_start"]
    assert sorted(cells) == sorted(u for u in _all_units(_plan()) if u.startswith("study:"))
    tree = baseline["tree"]
    assert len([k for k in tree if k.endswith("meta.json")]) == 24
    assert len([k for k in tree if k.startswith("data/race_day/") and k.endswith(".json")]) == 24
    assert len([k for k in tree if k.startswith(SCHED)]) == 6
    assert "results/digest.json" in tree
    assert not [e for e in events if e["kind"] == "collision"]
    assert not [p for p in tree if p.endswith(J.PARTIAL_SUFFIX)]


def test_second_uninterrupted_run_gives_the_same_bytes(baseline, tmp_path):
    root = _make_root(str(tmp_path / "again"))
    assert _run(root) == 0
    assert _tree(root) == baseline["tree"]


def test_schedules_flow_into_the_cells(baseline):
    """The schedule-reading cells' race-day files hold their member's schedule hash (rung 2 after rung 1, matrices after
    the rungs)."""
    root = baseline["root"]
    for m in (M1, M2):
        floor = hashlib.sha256(open(os.path.join(root, SCHED, "type_blind", f"{m}.json"), "rb").read()).hexdigest()
        rung = json.load(open(os.path.join(root, SCHED, "rungs", f"{m}.json"), encoding="utf-8"))
        assert rung["floor_sha256"] == floor
        files = [f for f in os.listdir(os.path.join(root, "data", "race_day"))
                 if f.startswith(f"type_blind__{m}__study__t42_") and f.endswith(".json")]
        assert len(files) == 1
        rd = json.load(open(os.path.join(root, "data", "race_day", files[0]), encoding="utf-8"))
        assert rd["schedule_sha256"] == floor


def test_kill_mid_rung_then_resume(baseline, tmp_path):
    root = _make_root(str(tmp_path / "mid_rung"))
    proc = _start(root)
    _wait_for(lambda: any(e["kind"] == "search_half" for e in _events(root)), proc)
    kill_time = _kill_tree(proc)
    assert not _invariant(root), _invariant(root)
    finished = _finished(root)
    assert not any(u.startswith("study:") for u in finished)   # killed inside the rung phase
    _resume_checks(root, finished, kill_time, baseline["tree"])


def test_kill_mid_cell_then_resume(baseline, tmp_path):
    root = _make_root(str(tmp_path / "mid_cell"))
    proc = _start(root)
    _wait_for(lambda: len([e for e in _events(root) if e["kind"] == "run_final"]) >= 3
              and any(u.startswith(f"study:{M1}/") for u in _finished(root)), proc)
    kill_time = _kill_tree(proc)
    assert not _invariant(root), _invariant(root)
    finished = _finished(root)
    assert any(u.startswith(f"study:{M1}/") for u in finished)
    assert not all(u in finished for u in _all_units(_plan()) if u.startswith(f"study:{M1}/"))
    _resume_checks(root, finished, kill_time, baseline["tree"])


def test_kill_mid_ledger_write_then_resume(baseline, tmp_path):
    root = _make_root(str(tmp_path / "mid_ledger"))
    rc = _run(root, fault="torn-at:finished:9")
    assert rc != 0
    raw = open(os.path.join(root, J.LEDGER_PATH), "rb").read()
    assert not raw.endswith(b"\n")   # the ninth finished line is torn
    kill_time = time.time()
    entries, unreadable = _ledger(root)
    assert unreadable == 1 and len([e for e in entries if e["event"] == "finished"]) == 8
    assert not _invariant(root), _invariant(root)
    finished = _finished(root)
    _resume_checks(root, finished, kill_time, baseline["tree"])
    entries, unreadable = _ledger(root)
    assert unreadable == 1   # the torn line stays, terminated, and is not counted


def test_kill_between_phases_then_resume(baseline, tmp_path):
    root = _make_root(str(tmp_path / "between"))
    rc = _run(root, fault="kill-after:phase_finished:2")
    assert rc != 0
    kill_time = time.time()
    entries, _ = _ledger(root)
    assert [e["phase"] for e in entries if e["event"] == "phase_finished"] == ["rungs", f"study:{M1}"]
    assert entries[-1]["event"] == "phase_finished"
    finished = _finished(root)
    assert {u for u in finished if u.startswith(f"study:{M2}/")} == set()
    _resume_checks(root, finished, kill_time, baseline["tree"])


def test_damaged_outputs_are_detected_and_redone(baseline, tmp_path):
    root = str(tmp_path / "damaged")
    shutil.copytree(baseline["root"], root)
    shutil.rmtree(os.path.join(root, "events"))
    sched = os.path.join(root, SCHED, "type_blind_ll", f"{M2}.json")
    data = open(sched, "rb").read()
    open(sched, "wb").write(data[: len(data) // 2])                       # truncated
    runs = sorted(d for d, _, f in os.walk(os.path.join(root, "data", "replicates"))
                  if "meta.json" in f and os.sep + "logreg" + os.sep in d)
    spss = os.path.join(runs[0], "spss_export.csv")
    open(spss, "wb").write(b"\0" * os.path.getsize(spss))                # zero-filled
    rd = sorted(f for f in os.listdir(os.path.join(root, "data", "race_day")) if f.startswith("TFN__"))
    manifest = [f for f in rd if f.endswith(".manifest")][0]
    os.remove(os.path.join(root, "data", "race_day", manifest))           # a race-day manifest gone
    table = os.path.join(root, "results", "digest.json")
    open(table, "wb").write(b"\0" * os.path.getsize(table))              # zero-filled
    before = len(_ledger(root)[0])
    assert _run(root) == 0
    entries, _ = _ledger(root)
    new = entries[before:]
    damaged = sorted(e["unit"] for e in new if e["event"] == "damaged")
    assert len(damaged) == 4, damaged
    assert f"rungs/type_blind-ll:{M2}" in damaged and "analysis/digest" in damaged
    assert len([u for u in damaged if u.split("/")[1] == "logreg"]) == 1
    assert len([u for u in damaged if u.split("/")[1] == "TFN"]) == 1
    redone = sorted(e["unit"] for e in new if e["event"] == "finished")
    assert redone == damaged
    events = _events(root)
    cells = sorted(_cell_of(e) for e in events if e["kind"] == "cell_start")
    assert cells == sorted(u for u in damaged if u.startswith("study:"))
    assert _tree(root) == baseline["tree"]


def test_cap_holds_in_the_matrix_launcher(baseline):
    """From the baseline's events: in each study matrix at most 8 cells and at most 2 sequence cells at once; and the
    matrix did run cells together and did reach the cap."""
    events = _events(baseline["root"])
    starts = {e["pid"]: e for e in events if e["kind"] == "cell_start"}
    ends = {e["pid"]: e["time"] for e in events if e["kind"] == "cell_end"}
    for m in (M1, M2):
        cells = [(_cell_of(e), e["time"], ends[pid]) for pid, e in starts.items() if _cell_of(e).startswith(f"study:{m}/")]
        assert len(cells) == 12
        assert 3 <= _max_overlap([(s, t) for _, s, t in cells]) <= 8
        seq = [(s, t) for c, s, t in cells if c.split("/")[1] in SEQUENCE]
        assert _max_overlap(seq) == 2


def _max_overlap(intervals) -> int:
    points = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals], key=lambda p: (p[0], p[1]))
    best = now = 0
    for _, step in points:
        now += step
        best = max(best, now)
    return best


def test_cap_holds_in_the_rung_launcher(tmp_path):
    """The rung launcher chooses through sequence_cap.first_startable: with stand-in searches labeled by arm (4
    sequence, 3 lighter) on 8 processes, at most 2 sequence searches run at once, and the launcher reaches it."""
    arms = ["sasrec", "sasrec", "transformer", "sasrec", "logreg", "xgb", "logreg"]
    units = [{"id": f"{a}:{i}", "search": a, "member": M1, "out": f"data/study_run/cap/{a}_{i}.json", "after": []}
             for i, a in enumerate(arms)]
    plan = {"schema": J.PLAN_SCHEMA, "schema_version": J.PLAN_SCHEMA_VERSION, "processes": 8,
            "race_day_dir": "data/race_day", "phases": [{"name": "cap", "kind": "searches", "after": [], "units": units}]}
    root = _make_root(str(tmp_path / "cap"), plan)
    assert _run(root) == 0
    events = _events(root)
    starts = {e["unit"]: e["time"] for e in events if e["kind"] == "search_start"}
    ends = {e["unit"]: e["time"] for e in events if e["kind"] == "search_end"}
    assert sorted(starts) == sorted(u["id"] for u in units)
    assert 3 <= _max_overlap([(starts[u], ends[u]) for u in starts]) <= 8
    assert _max_overlap([(starts[u], ends[u]) for u in starts if u.split(":")[0] in SEQUENCE]) == 2
    cwds = {e["cwd"] for e in events if e["kind"] == "search_start"}
    assert len(cwds) == len(units) and all(os.path.normcase(root) in c for c in cwds)


def test_refused_before_the_code_marker(tmp_path):
    root = _make_root(str(tmp_path / "unfrozen"))
    rc = _run(root, stand_in=False)
    assert rc == 2
    out = open(os.path.join(root, [p for p in os.listdir(root) if p.startswith("orchestrator_")][0]),
               encoding="utf-8").read()
    assert "code marker" in out
    assert not os.path.exists(os.path.join(root, J.STUDY_RUN_DIR))


def test_stand_in_only_from_tests(tmp_path):
    root = _make_root(str(tmp_path / "not_tests"))
    env = _env(root)
    env[J.STAND_IN_ENV] = "src.simulation.study_orchestrator"
    rc = subprocess.run([sys.executable, "-B", "-m", "src.simulation.study_orchestrator", "--plan", "plan.json"],
                        cwd=root, env=env, capture_output=True, timeout=120).returncode
    assert rc == 2
    assert not os.path.exists(os.path.join(root, J.STUDY_RUN_DIR))


def test_another_plan_is_refused_on_resume(baseline, tmp_path):
    root = str(tmp_path / "replan")
    shutil.copytree(baseline["root"], root)
    plan = _plan()
    plan["phases"][1]["configs"] = CONFIGS[:-1]
    with open(os.path.join(root, "plan2.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f)
    before = open(os.path.join(root, J.LEDGER_PATH), "rb").read()
    assert _run(root, plan="plan2.json") == 2
    assert open(os.path.join(root, J.LEDGER_PATH), "rb").read() == before


def test_a_second_orchestrator_is_refused(tmp_path):
    root = _make_root(str(tmp_path / "two"))
    first = _start(root)
    _wait_for(lambda: os.path.exists(os.path.join(root, J.LOCK_PATH)) and os.path.exists(
        os.path.join(root, J.LEDGER_PATH)), first)
    assert _run(root) == 2
    assert first.wait(timeout=TIMEOUT_S) == 0


# ---------------------------------------------------------------------------
# The orchestrator killed alone, stale matrix locks, a
# zero-filled ledger tail
# ---------------------------------------------------------------------------

def test_orchestrator_killed_alone_mid_cell_then_resume(baseline, tmp_path):
    """Only the orchestrator dies (its matrix and cells keep running): the resume stops the leftover children it
    recorded (same boot, same pid and creation time), cleans what is not ledgered, and gives the baseline's bytes."""
    root = _make_root(str(tmp_path / "alone"))
    proc = _start(root)
    _wait_for(lambda: len([e for e in _events(root) if e["kind"] == "run_final"]) >= 2
              and any(u.startswith(f"study:{M1}/") for u in _finished(root)), proc)
    subprocess.run(["taskkill", "/F", "/PID", str(proc.pid)], capture_output=True)   # not /T
    proc.wait(timeout=60)
    lock = json.load(open(os.path.join(root, J.LOCK_PATH), encoding="utf-8"))
    matrix = [c for c in lock["children"] if c["what"] == f"study:{M1}"]
    assert matrix and J._alive(matrix[0]["pid"], matrix[0]["create_time"])   # the matrix outlived it
    finished = _finished(root)
    kill_time = time.time()
    _resume_checks(root, finished, kill_time, baseline["tree"])
    entries, _ = _ledger(root)
    notes = [e for e in entries if e["event"] == "open"][1]["notes"]
    assert any(f"stopped child {matrix[0]['pid']}" in n for n in notes), notes


@pytest.mark.parametrize("case", ["written-before-restart", "pid-reused"])
def test_a_stale_matrix_lock_does_not_block_the_matrix(tmp_path, case):
    """A matrix.lock naming a live process that is no matrix (this test's own): written before the last restart, or
    after it with its pid reused. Left in place, replicate_matrix refuses ("Another replicate matrix ... is running
    here"); the orchestrator removes it and the run finishes."""
    root = _make_root(str(tmp_path / case))
    lock = os.path.join(root, J.MATRIX_LOCK_PATH)
    os.makedirs(os.path.dirname(lock))
    with open(lock, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "started": "2009-12-15 17:00:00", "cell_pid": None, "cell": None,
                   "cell_pids": [os.getpid()], "cells": [["logreg", 42]]}, f)
    if case == "written-before-restart":
        import psutil
        old = psutil.boot_time() - 3600
        os.utime(lock, (old, old))
    assert _run(root) == 0, _last_output(root)
    entries, _ = _ledger(root)
    notes = entries[0]["notes"]
    assert any("matrix.lock" in n for n in notes), notes
    assert not any("stopped orphaned cell" in n for n in notes)   # this test's process is no cell


def test_a_zero_filled_ledger_tail_is_not_counted(baseline, tmp_path):
    """A power loss can leave NUL bytes at a file's end: they are not counted, nothing finished is redone."""
    root = str(tmp_path / "zeros")
    shutil.copytree(baseline["root"], root)
    shutil.rmtree(os.path.join(root, "events"))
    with open(os.path.join(root, J.LEDGER_PATH), "ab") as f:
        f.write(b"\0" * 4096)
    before = len(_ledger(root)[0])
    assert _run(root) == 0
    entries, unreadable = _ledger(root)
    assert unreadable == 1
    assert [e["event"] for e in entries[before:]] == ["open", "done"]
    assert _tree(root) == baseline["tree"]
    assert not _events(root)
