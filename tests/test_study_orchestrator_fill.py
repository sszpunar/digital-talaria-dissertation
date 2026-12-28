"""
The orchestrator fills the rung phase's idle process slots with the study matrices' configurations that read no rung
schedule, and on resume adopts a cell whose meta.json exists and whose outputs verify.

On a stand-in study run (tests/study_run_stand_in.py and the helpers of tests/test_study_orchestrator.py): two
members, a rung phase of 6 searches on 8 processes, study matrices of 6 configurations x 2 seed pairs (4 sequence
cells each, two configurations reading a searched schedule), one analysis call.

  - The filled plan splits each study matrix by configuration: a "fill" matrix phase
    of the four configurations that read no schedule, run beside the rung searches ("beside": "rungs"), and the rest
    (type_blind, ceiling-open) after the searches, as before. Its outputs must be the unfilled plan's, byte for byte,
    each tree written by its own orchestrator processes (the file is run in two pytest processes).
  - During the overlap: at most 8 processes (searches and cells) and at most 2 sequence processes at once, across
    both; and the fill did run beside the searches.
  - Kill and resume at several points of the filled plan, among them a kill just after a cell's run directory is
    renamed into place with meta.json (before the orchestrator's ledger line): byte-identical outputs, and no run
    made twice (no second run_final event for any run).
  - Adoption: a cell whose meta.json exists and whose outputs verify is ledgered finished (adopted), not re-run; one
    whose results file or race-day file no longer matches, or that has no meta.json, is cleaned and re-run.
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
from tests import test_study_orchestrator as T7

M1, M2 = T7.M1, T7.M2
SEEDS = T7.SEEDS
SCHED = T7.SCHED
SEQUENCE = T7.SEQUENCE
FILL = ["logreg", "sasrec", "transformer", "TFN"]      # read no rung schedule
REST = ["type_blind", "ceiling-open"]                  # read one
SEARCH_SLEEP = "3.0"
TIMEOUT_S = 900


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------

def _unfilled() -> dict:
    return T7._plan()


def _filled() -> dict:
    plan = T7._plan()
    rungs, matrices, analysis = plan["phases"][0], plan["phases"][1:3], plan["phases"][3]
    fills, rests = [], []
    for ph in matrices:
        assert ph["configs"] == FILL + REST or sorted(ph["configs"]) == sorted(FILL + REST)
        fill = {k: v for k, v in ph.items() if k not in ("type_blind_schedules", "type_blind_ll_schedules",
                                                          "rung_schedules")}
        fill.update(name=f"fill:{ph['name']}", beside="rungs", after=[], configs=list(FILL))
        rest = dict(ph, configs=list(REST), after=["rungs"])
        fills.append(fill)
        rests.append(rest)
    analysis = dict(analysis, after=[p["name"] for p in fills + rests])
    plan["phases"] = [rungs] + fills + rests + [analysis]
    return plan


def _sequence_beside_plan() -> dict:
    """Searches labeled by arm (3 sequence, 3 lighter) and a fill matrix with sequence cells beside them."""
    arms = ["sasrec", "sasrec", "transformer", "logreg", "xgb", "logreg"]
    units = [{"id": f"{a}:{i}", "search": a, "member": M1, "out": f"data/study_run/cap/{a}_{i}.json", "after": []}
             for i, a in enumerate(arms)]
    fill = {"name": f"fill:study:{M1}", "kind": "matrix", "beside": "cap", "after": [], "member": M1,
            "cohort": "study", "configs": list(FILL), "training_seeds": SEEDS}
    return {"schema": J.PLAN_SCHEMA, "schema_version": J.PLAN_SCHEMA_VERSION, "processes": 8,
            "race_day_dir": "data/race_day",
            "phases": [{"name": "cap", "kind": "searches", "after": [], "units": units}, fill]}


def _all_units(plan: dict) -> set:
    return T7._all_units(plan)


def _cell_identity(unit: str) -> tuple:
    """A cell's (member, config, t) from its ledger key, whichever phase holds it."""
    phase, config, t = unit.split("/")
    return phase.split("study:", 1)[1], config, int(t[1:])


def _cell_of(e: dict) -> tuple:
    argv = e["argv"]
    i = argv.index("--cell")
    member = {"turnover": M1, "monotone": M2}[argv[argv.index("--world") + 1]]
    return member, argv[i + 1], int(argv[i + 2])


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def _env(root: str, fault: str = "") -> dict:
    env = T7._env(root, fault)
    env[SI.SEARCH_SLEEP_ENV] = SEARCH_SLEEP
    return env


def _start(root: str, fault: str = "") -> subprocess.Popen:
    out = open(os.path.join(root, f"orchestrator_{time.time_ns()}.out"), "w", encoding="utf-8")
    return subprocess.Popen([sys.executable, "-B", "-m", "src.simulation.study_orchestrator", "--plan", "plan.json"],
                            cwd=root, env=_env(root, fault), stdout=out, stderr=subprocess.STDOUT)


def _run(root: str, fault: str = "") -> int:
    return _start(root, fault).wait(timeout=TIMEOUT_S)


def _run_final_counts(root: str) -> dict:
    counts: dict = {}
    for e in T7._events(root):
        if e["kind"] == "run_final":
            key = (e["config"], e["t"], e["r"], e["world"], e["c"])
            counts[key] = counts.get(key, 0) + 1
    return counts


def _intervals(root: str):
    """(kind, label, start, end) of every search and every cell, from the events."""
    events = T7._events(root)
    out = []
    s_start = {e["unit"]: e["time"] for e in events if e["kind"] == "search_start"}
    s_end = {e["unit"]: e["time"] for e in events if e["kind"] == "search_end"}
    for u in s_start:
        if u in s_end:
            out.append(("search", u.split(":")[0], s_start[u], s_end[u]))
    # Windows reuses process ids within a run: each cell_start is paired with the next cell_end of its pid, in time
    open_by_pid: dict = {}
    for e in events:   # read_events sorts by time
        if e["kind"] == "cell_start":
            open_by_pid[e["pid"]] = e
        elif e["kind"] == "cell_end" and e["pid"] in open_by_pid:
            s = open_by_pid.pop(e["pid"])
            out.append(("cell", _cell_of(s)[1], s["time"], e["time"]))
    return out


def _resume_checks(root: str, plan: dict, finished_at_kill: set, kill_time: float, baseline: dict) -> list:
    """The resumed run: exit 0, the unfilled plan's bytes, every unit finished exactly once in the ledger, no unit
    finished at the kill started again, no run made twice. Returns the resumed run's ledger entries."""
    rc = _run(root)
    assert rc == 0, T7._last_output(root)
    assert T7._tree(root) == baseline
    assert T7._finished(root) == _all_units(plan)
    entries, _ = T7._ledger(root)
    opens = [i for i, e in enumerate(entries) if e["event"] == "open"]
    assert len(opens) == 2
    restarted = {e["unit"] for e in entries[opens[1]:] if e["event"] == "start"}
    assert not (restarted & finished_at_kill), restarted & finished_at_kill
    cells_after = {_cell_of(e) for e in T7._events(root) if e["kind"] == "cell_start" and e["time"] > kill_time}
    finished_cells = {_cell_identity(u) for u in finished_at_kill if u.count("/") == 2}
    assert not (cells_after & finished_cells), cells_after & finished_cells
    lines: dict = {}
    for e in entries:
        if e["event"] == "finished":
            lines[e["unit"]] = lines.get(e["unit"], 0) + 1
    assert all(n == 1 for n in lines.values()), lines
    twice = {k: n for k, n in _run_final_counts(root).items() if n > 1}
    assert not twice, f"runs made twice to completion: {twice}"
    assert not [e for e in T7._events(root) if e["kind"] == "collision"]
    if any(p.get("beside") for p in plan["phases"]):   # the fill did run beside the searches (a matrix on tokens)
        assert any(e["event"] == "matrix_start" and e.get("beside") for e in entries)
    return entries[opens[1]:]


# ---------------------------------------------------------------------------
# Baselines (module-scoped): the unfilled plan, and the filled plan, each uninterrupted, each its own processes
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def unfilled(tmp_path_factory) -> dict:
    root = T7._make_root(str(tmp_path_factory.mktemp("fill") / "unfilled"), _unfilled())
    assert _run(root) == 0, T7._last_output(root)
    return {"root": root, "tree": T7._tree(root)}


@pytest.fixture(scope="module")
def filled(tmp_path_factory) -> dict:
    root = T7._make_root(str(tmp_path_factory.mktemp("fill") / "filled"), _filled())
    assert _run(root) == 0, T7._last_output(root)
    return {"root": root, "tree": T7._tree(root)}


# ---------------------------------------------------------------------------
# The filled plan
# ---------------------------------------------------------------------------

def test_filled_plan_gives_the_unfilled_bytes(unfilled, filled):
    assert len([k for k in unfilled["tree"] if k.endswith("meta.json")]) == 24
    assert filled["tree"] == unfilled["tree"]
    entries, unreadable = T7._ledger(filled["root"])
    assert unreadable == 0 and entries[-1]["event"] == "done"
    beside = [e["phase"] for e in entries if e["event"] == "matrix_start" and e.get("beside") == "rungs"]
    assert beside and all(p.startswith("fill:") for p in beside)
    assert T7._finished(filled["root"]) == _all_units(_filled())
    lines: dict = {}
    for e in entries:
        if e["event"] == "finished":
            lines[e["unit"]] = lines.get(e["unit"], 0) + 1
    assert all(n == 1 for n in lines.values()), lines


def test_fill_cells_are_their_own_ledgered_units_and_run_beside_the_searches(filled):
    entries, _ = T7._ledger(filled["root"])
    rungs_done = next(i for i, e in enumerate(entries) if e["event"] == "phase_finished" and e["phase"] == "rungs")
    fill_before = [e["unit"] for e in entries[:rungs_done] if e["event"] == "finished" and e["unit"].startswith("fill:")]
    assert fill_before, "no fill cell finished while the rung searches ran"
    rest_before = [e["unit"] for e in entries[:rungs_done] if e["event"] == "finished"
                   and e["unit"].split("/")[0] in (f"study:{M1}", f"study:{M2}")]
    assert not rest_before   # the configurations that read a schedule run after the searches
    for e in entries:
        if e["event"] == "finished" and e["unit"].startswith("fill:"):
            assert e["unit"].split("/")[1] in FILL


def test_cap_and_process_limit_hold_across_the_overlap(filled):
    iv = _intervals(filled["root"])
    searches = [(s, t) for k, _, s, t in iv if k == "search"]
    cells = [(s, t) for k, _, s, t in iv if k == "cell"]
    assert len(searches) == 6 and len(cells) == 24
    both = searches + cells
    assert T7._max_overlap(both) <= 8
    assert T7._max_overlap([(s, t) for k, a, s, t in iv if a in SEQUENCE]) <= 2
    # the fill ran beside the searches, and filled more than the searches alone used
    overlap = [c for c in cells if any(c[0] < t and s < c[1] for s, t in searches)]
    assert overlap
    assert T7._max_overlap(both) > T7._max_overlap(searches)


def test_cap_holds_with_sequence_searches_beside_the_fill(tmp_path):
    root = T7._make_root(str(tmp_path / "seq"), _sequence_beside_plan())
    assert _run(root) == 0, T7._last_output(root)
    iv = _intervals(root)
    assert len([x for x in iv if x[0] == "search"]) == 6 and len([x for x in iv if x[0] == "cell"]) == 8
    assert T7._max_overlap([(s, t) for _, _, s, t in iv]) <= 8
    assert T7._max_overlap([(s, t) for _, a, s, t in iv if a in SEQUENCE]) <= 2
    searches = [(s, t) for k, _, s, t in iv if k == "search"]
    assert any(k == "cell" and any(s0 < t and s < t0 for s0, t0 in searches) for k, _, s, t in iv)


# ---------------------------------------------------------------------------
# Kill and resume on the filled plan
# ---------------------------------------------------------------------------

def test_kill_mid_rung_with_the_fill_running_then_resume(unfilled, tmp_path):
    root = T7._make_root(str(tmp_path / "mid_rung"), _filled())
    proc = _start(root)
    T7._wait_for(lambda: any(e["kind"] == "search_half" for e in T7._events(root))
                 and any(u.startswith("fill:") for u in T7._finished(root)), proc)
    kill_time = T7._kill_tree(proc)
    finished = T7._finished(root)
    assert not any(u.split("/")[0] in (f"study:{M1}", f"study:{M2}") for u in finished)
    assert not all(u in finished for u in _all_units(_filled()) if u.startswith("rungs/"))
    _resume_checks(root, _filled(), finished, kill_time, unfilled["tree"])


def test_kill_just_after_a_cell_is_renamed_into_place_then_resume(unfilled, tmp_path):
    """The one-poll window: the cell's run is whole (meta.json renamed into place) and its ledger line is not
    yet written. On resume the cell is adopted, not run again."""
    root = T7._make_root(str(tmp_path / "window"), _filled())
    rc = _run(root, fault="kill-at:cell_complete:3")
    assert rc == J.CRASH_EXIT, T7._last_output(root)
    kill_time = time.time()
    finished = T7._finished(root)
    new = _resume_checks(root, _filled(), finished, kill_time, unfilled["tree"])
    adopted = [e["unit"] for e in new if e["event"] == "finished" and e.get("adopted")]
    assert adopted, "the cell in the window was not adopted"
    cells_after = {_cell_of(e) for e in T7._events(root) if e["kind"] == "cell_start" and e["time"] > kill_time}
    assert not ({_cell_identity(u) for u in adopted} & cells_after)


def test_kill_between_phases_then_resume(unfilled, tmp_path):
    root = T7._make_root(str(tmp_path / "between"), _filled())
    rc = _run(root, fault="kill-after:phase_finished:2")
    assert rc == J.CRASH_EXIT, T7._last_output(root)
    kill_time = time.time()
    _resume_checks(root, _filled(), T7._finished(root), kill_time, unfilled["tree"])


def test_kill_mid_ledger_write_then_resume(unfilled, tmp_path):
    root = T7._make_root(str(tmp_path / "torn"), _filled())
    rc = _run(root, fault="torn-at:finished:9")
    assert rc == J.CRASH_EXIT, T7._last_output(root)
    kill_time = time.time()
    entries, unreadable = T7._ledger(root)
    assert unreadable == 1
    _resume_checks(root, _filled(), T7._finished(root), kill_time, unfilled["tree"])


# ---------------------------------------------------------------------------
# Adoption, with verification
# ---------------------------------------------------------------------------

def _cut_ledger_after_matrix_start(root: str, phase: str) -> None:
    """The ledger as a crash just after a matrix phase's start line would leave it (a prefix: each line was fsynced
    only after the ones before it): that matrix's cells, and every later phase's, have no line."""
    path = os.path.join(root, J.LEDGER_PATH)
    raw = open(path, "rb").read()
    lines = raw.split(b"\n")
    keep = []
    for line in lines:
        keep.append(line)
        if line and json.loads(line).get("event") == "matrix_start" and json.loads(line).get("phase") == phase:
            break
    with open(path, "wb") as f:
        f.write(b"\n".join(keep) + b"\n")


def _run_dir_of(root: str, config: str, member: str, t: int) -> str:
    world = {M1: "turnover", M2: "monotone"}[member]
    found = []
    for d, _, files in os.walk(os.path.join(root, "data", "replicates")):
        if "meta.json" in files:
            meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
            if meta["config"] == config and meta["training_seed"] == t and meta["world"] == world:
                found.append(d)
    assert len(found) == 1, found
    return found[0]


def test_finished_cells_are_adopted_and_unverified_ones_redone(unfilled, tmp_path):
    """study:M1's matrix was started (its matrix_start line is kept) and every one of its cells finished, unledgered:
    those whose outputs verify are adopted, the three that do not are cleaned and re-run. study:M2's matrix was never
    started in this ledger: its cells' files on disk are not adopted (they are not this run's), but cleaned and re-run."""
    root = str(tmp_path / "adopt")
    shutil.copytree(unfilled["root"], root, ignore=shutil.ignore_patterns("events"))
    _cut_ledger_after_matrix_start(root, f"study:{M1}")
    # A: a results file zero-filled (meta.json's files sha256 no longer holds)
    a = _run_dir_of(root, "logreg", M1, 42)
    spss = os.path.join(a, "spss_export.csv")
    open(spss, "wb").write(b"\0" * os.path.getsize(spss))
    # B: a race-day file changed (its manifest's file_sha256 no longer holds)
    rd_dir = os.path.join(root, "data", "race_day")
    b = [n for n in os.listdir(rd_dir) if n.startswith(f"TFN__{M1}__study__t1042_") and n.endswith(".json")]
    assert len(b) == 1
    path = os.path.join(rd_dir, b[0])
    data = bytearray(open(path, "rb").read())
    data[-2] = ord("0") if data[-2] != ord("0") else ord("1")
    open(path, "wb").write(bytes(data))
    # C: a run whose rename never happened (no meta.json at its final path)
    c = _run_dir_of(root, "transformer", M1, 42)
    os.replace(c, c + ".tmp")
    damaged = {f"study:{M1}/logreg/t42", f"study:{M1}/TFN/t1042", f"study:{M1}/transformer/t42"}
    m2 = {u for u in _all_units(_unfilled()) if u.startswith(f"study:{M2}/")}
    expected_redone = damaged | m2
    before = len(T7._ledger(root)[0])
    assert _run(root) == 0, T7._last_output(root)
    entries, _ = T7._ledger(root)
    new = entries[before:]
    cells = {u for u in _all_units(_unfilled()) if u.startswith("study:")}
    adopted = {e["unit"] for e in new if e["event"] == "finished" and e.get("adopted")}
    assert adopted == cells - expected_redone
    assert len(adopted) == 9
    cleaned = {e["unit"] for e in new if e["event"] == "cleaned"}
    assert m2 <= cleaned
    redone = {e["unit"] for e in new if e["event"] == "finished" and not e.get("adopted")
              and e["unit"].startswith("study:")}
    assert redone == expected_redone
    started = {("study:" + m) + f"/{cfg}/t{t}" for m, cfg, t in
               (_cell_of(e) for e in T7._events(root) if e["kind"] == "cell_start")}
    assert started == expected_redone
    assert T7._tree(root) == unfilled["tree"]


def test_an_adopted_cell_is_verified_like_a_finished_one_on_the_next_start(unfilled, tmp_path):
    """Adoption ledgers the files it verified; a later start checks them as it checks any finished unit."""
    root = str(tmp_path / "adopt_then_damage")
    shutil.copytree(unfilled["root"], root, ignore=shutil.ignore_patterns("events"))
    _cut_ledger_after_matrix_start(root, f"study:{M1}")
    assert _run(root) == 0, T7._last_output(root)
    entries, _ = T7._ledger(root)
    adopted = [e for e in entries if e["event"] == "finished" and e.get("adopted")]
    assert len(adopted) == 12 and all(e["unit"].startswith(f"study:{M1}/") for e in adopted)
    assert all(any(p.endswith("meta.json") for p in e["outputs"]) for e in adopted)
    assert all(any(p.startswith("data/race_day/") for p in e["outputs"]) for e in adopted)
    # the next start: one adopted cell's timing.json zero-filled (adoption's check reads it; its sha256 is ledgered)
    unit = sorted(e["unit"] for e in adopted)[0]
    timing = next(p for p in next(e for e in adopted if e["unit"] == unit)["outputs"] if p.endswith("timing.json"))
    path = os.path.join(root, timing)
    open(path, "wb").write(b"\0" * os.path.getsize(path))
    before = len(T7._ledger(root)[0])
    assert _run(root) == 0, T7._last_output(root)
    new = T7._ledger(root)[0][before:]
    assert [e["unit"] for e in new if e["event"] == "damaged"] == [unit]
    assert [e["unit"] for e in new if e["event"] == "finished"] == [unit]
    assert not [e for e in new if e["event"] == "finished" and e.get("adopted")]
    assert T7._tree(root) == unfilled["tree"]


# ---------------------------------------------------------------------------
# The plan's refusals and default_plan's shape
# ---------------------------------------------------------------------------

def test_schedule_configs_are_the_matrix_s():
    from src.simulation import replicate_matrix as RM
    assert set(J.SCHEDULE_CONFIGS) == set(RM.TYPE_BLIND_CONFIGS) | set(RM.RUNG_CONFIGS)


@pytest.mark.parametrize("case", ["reads-a-schedule", "beside-a-matrix", "cell-twice", "confirmatory",
                                  "after-not-the-searches"])
def test_a_fill_the_plan_cannot_hold_is_refused(case):
    plan = _filled()
    fill = plan["phases"][1]
    if case == "reads-a-schedule":
        fill["configs"] = FILL + ["type_blind"]
    elif case == "beside-a-matrix":
        fill["beside"] = f"fill:study:{M2}"
        plan["phases"][1], plan["phases"][2] = plan["phases"][2], plan["phases"][1]
    elif case == "cell-twice":
        plan["phases"][3]["configs"] = REST + ["logreg"]
    elif case == "confirmatory":
        fill.update(cohort="confirmatory", store="data/stores/x")
    elif case == "after-not-the-searches":
        fill["after"] = ["rungs"]
    with pytest.raises(J.Refused):
        J.validate_plan(plan, stand_in=True)
    J.validate_plan(_filled(), stand_in=True)


def test_default_plan_with_the_fill():
    configs = ["logreg", "xgb", "sasrec", "type_blind", "type_blind-ll", "heuristic", "ceiling-open",
               "ceiling-closed"]
    plan = J.default_plan(study_configs=configs, confirmatory_configs=configs[:6],
                          stores={m: f"data/stores/{m}" for m in J._members()}, analysis_dir="results/confirmatory",
                          fill=True)
    names = [p["name"] for p in plan["phases"]]
    for m in J._members():
        fill = next(p for p in plan["phases"] if p["name"] == f"fill:study:{m}")
        rest = next(p for p in plan["phases"] if p["name"] == f"study:{m}")
        conf = next(p for p in plan["phases"] if p["name"] == f"confirmatory:{m}")
        assert fill["beside"] == "rungs" and fill["after"] == []
        assert fill["configs"] == ["logreg", "xgb", "sasrec", "heuristic"]
        assert rest["configs"] == ["type_blind", "type_blind-ll", "ceiling-open", "ceiling-closed"]
        assert rest["after"] == ["rungs"]
        assert set(conf["after"]) == {f"study:{m}", f"fill:study:{m}"}
        assert names.index(f"fill:study:{m}") < names.index(f"study:{m}")
    analysis = plan["phases"][-1]
    assert set(analysis["after"]) == {p["name"] for p in plan["phases"] if p["kind"] == "matrix"}
    unfilled = J.default_plan(study_configs=configs, confirmatory_configs=configs[:6],
                              stores={m: f"data/stores/{m}" for m in J._members()}, analysis_dir="results/confirmatory")
    assert not any(p.get("beside") for p in unfilled["phases"])


# ---------------------------------------------------------------------------
# The token pool (src/simulation/slot_pool.py)
# ---------------------------------------------------------------------------

def test_a_token_is_held_by_one_claimer_and_counted_once_or_more(tmp_path):
    from src.simulation import slot_pool as SP
    pool = SP.SlotPool(str(tmp_path / "slots"))
    pool.reset()
    assert pool.claim("slot", "a") is None
    pool.offer("slot", 2)
    pool.offer("seq", 1)
    assert pool.counts() == ({"slot": 2, "seq": 1}, {"slot": 0, "seq": 0})
    a, b = pool.claim("slot", "a"), pool.claim("slot", "b")
    assert a and b and a != b and pool.claim("slot", "c") is None
    s = pool.claim("seq", "a")
    assert s and pool.claim("seq", "b") is None
    assert pool.counts() == ({"slot": 0, "seq": 0}, {"slot": 2, "seq": 1})
    pool.give_back(s)
    assert pool.counts() == ({"slot": 0, "seq": 1}, {"slot": 2, "seq": 0})
    pool.release(a)
    pool.release(a)   # twice: no error
    assert pool.counts() == ({"slot": 0, "seq": 1}, {"slot": 1, "seq": 0})
    with pytest.raises(ValueError):
        pool.offer("gpu", 1)
    os.environ.pop(SP.SLOT_POOL_ENV, None)
    assert SP.from_env() is None


def test_a_serial_matrix_refuses_the_tokens(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as RM
    from src.simulation import slot_pool as SP
    monkeypatch.chdir(tmp_path)   # nothing of the matrix's is written in the repository
    monkeypatch.setenv(SP.SLOT_POOL_ENV, str(tmp_path / "slots"))
    with pytest.raises(ValueError, match="refused"):
        RM.run_matrix(["logreg"], [42], processes=1)
