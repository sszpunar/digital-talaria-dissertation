"""
study_orchestrator.py
--------------------
Digital Talaria - the study run in recoverable phases.

One command starts the study run and, after any crash or reboot, resumes it:

    python -m src.simulation.study_orchestrator --plan <plan.json>

The plan
    A JSON file (PLAN_SCHEMA) naming every phase in order: a "searches" phase (the rung searches: type_blind's and
    type_blind-ll's per member, and rung 2's per member after that member's type_blind search), "matrix" phases (one
    replicate_matrix call each: a member's study or confirmatory cohort, or an f matrix, with its configurations,
    seeds and input directories) and a "commands" phase (the analysis calls, each writing one output file). Each phase
    names the phases it comes after. Which configurations each matrix runs is the plan's to say, not this module's;
    default_plan builds the plan's shape from arguments.

The ledger (LEDGER_PATH)
    Append-only, one writer (this process). Each line is JSON carrying its own sha256 ("check") and is written,
    flushed and fsynced before anything that depends on it happens. A line that does not parse or whose check fails
    (torn by a crash, or zero-filled by the file system after a power loss) is not counted. A unit is finished when
    its last state line ("finished", "damaged", "cleaned", "failed", "mismatch") is "finished".

Units, and what finished means
    - A search or an analysis call: its process writes its output to <out>.partial (PARTIAL_SUFFIX). This process
      checks it (present, not empty), appends "finished" with the output's size and sha256, and only then renames it
      to <out>. So no output is at its final path unless its unit is ledgered finished.
    - A matrix cell (one configuration and training seed of one matrix phase): replicate_matrix runs the cells (its
      parallel driver); a run is whole when its directory is renamed into place with meta.json
      (replicate_matrix._write_run). This process watches the run directories every POLL_S; when every run of a cell
      has meta.json and the cell's race-day files are present, it hashes the run directories and the race-day files
      (named by their canonical prefix <config>__<member>__<cohort>__t<t>_r<r>.) and appends "finished". The window
      between the matrix's rename and the ledger line is one poll; "Adoption" closes it.

On every start (a resume is a start)
    Every unit marked finished is verified: each file its ledger line records exists, with the recorded size and
    sha256. A search's output found only at <out>.partial with the recorded bytes (a crash between the ledger line
    and the rename) is renamed into place. A unit that fails is ledgered "damaged". Every unit not finished in a
    phase not finished is cleaned: its run directories (and their .tmp), its race-day files, its partial and final
    outputs, its working directory, each removal ledgered "cleaned". Then the phases run in order, each when the
    phases it comes after are finished, and every unfinished unit runs from its start. A unit redone after damage
    must give the bytes its first finish recorded (timing.json excepted); otherwise "mismatch" is ledgered and the run
    stops (EXIT_MISMATCH): determinism is broken and dependants may disagree.

The rung launcher
    Up to the plan's processes (at most PROCESSES_MAX) unit processes at once; a unit may start once every unit it
    comes after is finished; the next is chosen by sequence_cap.first_startable (at most SEQUENCE_CAP sasrec or
    transformer processes at once). Each search runs in a working directory of its own (WORK_DIR/<unit>, with
    data/profiles copied in, as the matrix's cells), its stores inside it.

The lock (LOCK_PATH)
    Names this process and every child it starts, by pid and creation time, and the boot time. A second live
    orchestrator is refused. A dead orchestrator's children still alive (same boot, same pid and creation time) are
    stopped. A replicate_matrix lock written before the last boot names no live process and is removed; one whose
    matrix process is alive and not this orchestrator's is refused; otherwise its live orphaned cells are stopped and
    it is removed (a process id reused by another program cannot block the matrix).

Refusals, before anything is written
    No valid code marker (acceptance.check_code_marker), unless STAND_IN_ENV names a module under tests. (the test
    mode: its rung searches stand in, and every matrix cell gets the same module through REPLICATE_MATRIX_STAND_IN). A
    plan that is not valid. A ledger opened with another plan or another mode. A ledger whose run is under another
    code marker, unless the marker change is accepted (below, "Marker change").

Exit codes: EXIT_DONE (every phase finished), EXIT_INCOMPLETE (a unit failed or a phase could not run; run the same
command again to retry), EXIT_REFUSED, EXIT_MISMATCH. FAULT_ENV is a test hook (as replicate_matrix.FAULT_ENV):
"kill-after:<event>:<k>" stops this process and its children hard after its k-th ledger line of that event;
"torn-at:<event>:<k>" writes half of that line, then stops; "kill-at:cell_complete:<k>" stops them when the k-th
cell is seen whole, before its ledger line.

The fill
    A matrix phase may name a searches phase it runs "beside": a study matrix (not f, not confirmatory) of
    configurations that read no rung schedule (none of SCHEDULE_CONFIGS), coming after only what that searches
    phase comes after. It is one part of a study matrix split by configuration (the rest is a phase after the
    searches): replicate_matrix writes a cell's runs and race-day files by its configuration, seed, member and cohort
    only, so the split's outputs are where the unsplit matrix puts them. A cell is in one matrix phase only.
    While the searches run, the fill phases run one matrix at a time (replicate_matrix's lock holds one per working
    directory; the searches take no matrix lock and work in WORK_DIR), in the idle slots: the matrix starts a cell
    only on a token this process offers through a slot_pool.SlotPool at POOL_DIR. Tokens are offered only while the
    running searches, the searches not yet started (their slots are kept for them), and every token offered or
    held stay within the plan's processes; sequence tokens likewise within sequence_cap.SEQUENCE_CAP, counting the
    sasrec and transformer searches. So the 8-process limit and the cap hold across both. When the searches are
    done, the fill matrix running is offered every slot until it ends; a fill phase not started by then runs as any
    matrix phase, in plan order. Each fill cell is a unit of its own (<fill phase>/<config>/t<t>).

Adoption
    On a start, a matrix cell with no finished line (never ledgered finished) whose phase's matrix this ledger
    started with it pending (a matrix_start line), and whose runs are whole and verify, is ledgered finished
    ("adopted": true) instead of cleaned and re-run. Verify: each run's meta.json and timing.json parse; meta.json
    names the cell's configuration, training seed and replicate seed; the run directory holds exactly meta.json,
    timing.json and the files meta.json lists, each with the sha256 it records; the cell's race-day files are
    present, each data file with its manifest and each manifest's file_sha256 its data file's; no other file under
    the cell's prefix. This closes the window of a cell whole up to one poll before its ledger line.
    A cell that fails any of it, a cell once ledgered finished (damaged since: redone as before, its bytes checked
    against its first finish), and a cell whose matrix this ledger never started (files not this run's), are
    cleaned and re-run.

Resilience
    - Checkpoints: a search unit's process passes CHECKPOINT_DIR inside its working directory to the search
      (type_blind and reference_rungs_simulation: saved as the search runs, resumed on a start). A search unit that
      fails or is interrupted keeps that directory: every other file of its working directory is cleaned
      (ledger line "checkpoint_kept"); a finished unit's working directory is removed whole.
    - Retry within a start: a search unit, an analysis call or a matrix that fails is started again, up to
      MAX_ATTEMPTS attempts in all ("failed" lines carry "attempt"; then a "retry" line), each search resuming from its
      checkpoint; a failed matrix's cells are cleaned first, as on a start. A unit that exits EXIT_MISMATCH or
      EXIT_CORRUPTION is never retried. After the last attempt the unit is failed and what comes after it waits.
    - Possible corruption: a search whose checkpoint disagrees with what it finds again exits EXIT_CORRUPTION, and a
      finished search's schedule record whose schedule does not hash to its recorded sha256 (read again here, in this
      process) is treated so too: ledgered "failed" with "corruption": true, not retried; the run goes on with what
      does not depend on it and ends EXIT_CORRUPTION.
    - Crash forensics: every child runs with PYTHONFAULTHANDLER=1 (the matrix's cells inherit it), so a native crash
      writes every thread's Python traceback into the unit's log; this process enables faulthandler too.
    - Audit re-runs: after a matrix phase's cells are all finished (before "phase_finished"), one cell, chosen by
      AUDIT_SEED and the phase name, is run again by replicate_matrix's own cell entry into AUDIT_DIR/<phase> (with a
      byte copy of src/ there, which _code_sha256 hashes, and the cell's profiles and store copied as the matrix copies
      them), and every file it writes but timing.json is compared byte for byte with the finished cell's files and
      its ledger record: "audit_ok", or "audit_mismatch" naming both digests and EXIT_MISMATCH. A failed audit run is
      retried as a unit is; then the phase is not finished in this start.
    - Memory guard: nothing is started (unit, matrix, retry or audit) while available physical memory is under
      MEMORY_GUARD_GB; each wait is written to the unit's log and ledgered "memory_wait". Nothing is killed.
      MEMORY_STUB_ENV is a test hook (a file holding the reading in GB), never given to a child.

Marker change
    The marker a ledger's run is under is its first "open" line's, then each "marker_change" line's new one, in order
    (ledger_marker). A start whose code marker is another is a resume under a new marker. It is accepted only when
    (a) every file that differs between the two markers (their "files" tables; the old marker is found among
    data/study_inputs/code_marker*.json by its sha256) lies outside the import closure of every unit the ledger
    records as finished, and of every rung search whose working directory holds a kept checkpoint; and (b) every
    finished unit's recorded outputs are on disk with their recorded size and sha256 (marker_change_check). A unit's
    import closure is computed from the code (unit_closure): for a rung search, the source closure
    (log_provenance.source_closure) of the module its process runs the search in (SEARCH_MODULES, run_unit's
    dispatch), which is the closure the schedule record's sources_sha256 and the checkpoint header hash (the
    orchestrator's own files, which start the unit and ledger it, are not in it); for a matrix cell or an analysis
    call, every .py file under src/ (a run's meta.json records _code_sha256 over all of them). A closure that cannot
    be established refuses. When both hold, a "marker_change" line (both marker sha256s, the differing files, the
    finished units kept and the checkpoints kept) is appended before the "open" line and the start goes on as any
    resume: finished units are kept, searches resume from their checkpoints, and everything not finished (matrix
    phases among them) runs on the new code: a matrix started before the marker_change line launched its pending
    cells under the old marker, so none of them is adopted ("Adoption"); each is cleaned and re-run. Otherwise the
    start is refused before anything is written.
    A stand-in run (STAND_IN_ENV) has no marker and is refused.
    Finished matrix cells: under (a), any change under src/ refuses once a matrix cell is finished. A differing file
    in a finished matrix cell's closure is excused only when an equivalence record
    (data/study_inputs/marker_change_equivalence*.json, equivalence_record) names both markers, that file's exact old
    and new sha256, and the cell's configuration among those it covers. The record is made on evidence that the
    change alters nothing a covered cell runs or writes but the code_sha256 its meta.json records. It excuses no rung
    search, no kept checkpoint and no analysis call, and (b) holds as before. Its path and sha256 are written in the
    "marker_change" line ("equivalence"). A malformed record, or two for one pair of markers, refuses.
"""

from __future__ import annotations

import argparse
import faulthandler   # crash forensics
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.simulation import sequence_cap
from src.simulation import slot_pool

PLAN_SCHEMA = "talaria-study-plan"
PLAN_SCHEMA_VERSION = 1
STUDY_RUN_DIR = os.path.join("data", "study_run")
LEDGER_PATH = os.path.join(STUDY_RUN_DIR, "ledger.jsonl")
LOCK_PATH = os.path.join(STUDY_RUN_DIR, "orchestrator.lock")
WORK_DIR = os.path.join(STUDY_RUN_DIR, "work")
LOGS_DIR = os.path.join(STUDY_RUN_DIR, "logs")
MATRIX_LOCK_PATH = os.path.join("data", "replicates", "matrix.lock")   # replicate_matrix.LOCK_PATH
PROFILES_DIR = os.path.join("data", "profiles")
POOL_DIR = os.path.join(STUDY_RUN_DIR, "slots")   # the fill matrix's tokens
PARTIAL_SUFFIX = ".partial"
PROCESSES_MAX = 8
POLL_S = 0.5
STAND_IN_ENV = "STUDY_ORCHESTRATOR_STAND_IN"
FAULT_ENV = "STUDY_ORCHESTRATOR_FAULT"
MATRIX_STAND_IN_ENV = "REPLICATE_MATRIX_STAND_IN"   # replicate_matrix.STAND_IN_ENV
MATRIX_FAULT_ENV = "REPLICATE_MATRIX_FAULT"         # replicate_matrix.FAULT_ENV
# what a shell could hand a cell besides the plan; never inherited (_child_env).
INHERITED_RUN_ENVS = ("TALARIA_TUNING_SELECTION_DIR",            # tuning_harness.SELECTION_ENV
                      "TALARIA_TYPE_BLIND_SCHEDULES_DIR",     # replicate_matrix.TYPE_BLIND_SCHEDULES_ENV
                      "TALARIA_TYPE_BLIND_LL_SCHEDULES_DIR",  # replicate_matrix.TYPE_BLIND_LL_SCHEDULES_ENV
                      "TALARIA_RUNG_SCHEDULES_DIR",           # replicate_matrix.RUNG_SCHEDULES_ENV
                      "TALARIA_SLOT_POOL")                    # slot_pool.SLOT_POOL_ENV
# The rung searches: label -> where type_blind_simulation / reference_rungs_simulation run it
SEARCHES = ("type_blind", "type_blind-ll", "ceiling-open")
# the matrix configurations that read a rung schedule (replicate_matrix.TYPE_BLIND_CONFIGS and
# RUNG_CONFIGS: type_blind_schedule, rung_schedule); a fill phase names none of them
SCHEDULE_CONFIGS = ("type_blind", "type_blind-ll", "ceiling-open", "ceiling-closed")
PHASE_KINDS = ("searches", "matrix", "commands")
STATE_EVENTS = ("finished", "damaged", "cleaned", "failed", "mismatch")
MATRIX_INPUTS = (("tuning_selection", "--tuning-selection"), ("type_blind_schedules", "--type-blind-schedules"),
                 ("type_blind_ll_schedules", "--type-blind-ll-schedules"), ("rung_schedules", "--rung-schedules"))
EXIT_DONE, EXIT_INCOMPLETE, EXIT_REFUSED, EXIT_MISMATCH = 0, 1, 2, 3
CRASH_EXIT = 77
# resilience (module docstring, "Resilience")
EXIT_CORRUPTION = 4                  # a search's checkpoint or record disagrees with itself: possible corruption
MAX_ATTEMPTS = 3                     # attempts within one start of a unit, a matrix or an audit run
CHECKPOINT_DIR = "checkpoint"        # inside a search unit's working directory
AUDIT_DIR = os.path.join(STUDY_RUN_DIR, "audit")
AUDIT_SEED = 1159622028              # drawn once, secrets.randbelow(2**32), before any run
AUDIT_ENV = "STUDY_ORCHESTRATOR_AUDIT_RUN"   # set in an audit cell's environment (its scratch root)
MEMORY_GUARD_GB = 6.0                # nothing starts while less physical memory than this is available
MEMORY_POLL_S = 5.0
MEMORY_STUB_ENV = "STUDY_ORCHESTRATOR_MEMORY_STUB"   # test hook: a file holding the available memory in GB
FAULTHANDLER_ENV = "PYTHONFAULTHANDLER"


class Refused(Exception):
    """The orchestrator will not start (or resume) as asked; nothing has been written."""


class MismatchStop(Exception):
    """A unit redone after damage gave other bytes than its first finish recorded (or an audit re-run gave
    other bytes than the cell it re-ran)."""


def _available_gb() -> float:
    """Available physical memory, GB (MEMORY_STUB_ENV's file instead, in the tests)."""
    stub = os.environ.get(MEMORY_STUB_ENV)
    if stub:
        try:
            with open(stub, encoding="utf-8") as f:
                return float(f.read().strip())
        except (OSError, ValueError):
            return 0.0
    import psutil
    return psutil.virtual_memory().available / float(1 << 30)


def _clean_workdir(workdir: str, keep: Sequence[str] = (CHECKPOINT_DIR,)) -> List[str]:
    """Remove everything in a search unit's working directory but `keep` (its checkpoint); the paths removed."""
    removed: List[str] = []
    if os.path.isdir(workdir):
        for name in sorted(os.listdir(workdir)):
            if name in keep:
                continue
            if _remove(os.path.join(workdir, name)):
                removed.append(os.path.join(workdir, name))
        if not os.listdir(workdir):
            os.rmdir(workdir)
            removed.append(workdir)
    elif os.path.exists(workdir):
        _remove(workdir)
        removed.append(workdir)
    return removed


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def _rel(path: str) -> str:
    return os.path.relpath(path, ".").replace(os.sep, "/")


def _sha256_file(path: str) -> Tuple[int, str]:
    h, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            size += len(block)
    return size, h.hexdigest()


def _fsync_file(path: str) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _replace(src: str, dst: str) -> None:
    """os.replace, retried while a scanner holds a file for a moment (as replicate_matrix._write_run)."""
    for attempt in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.5)


def _remove(path: str) -> bool:
    if os.path.isdir(path):
        shutil.rmtree(path)
        return True
    if os.path.exists(path):
        os.remove(path)
        return True
    return False


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_.@" else "_" for ch in name)


def _python() -> List[str]:
    return [sys.executable] + (["-B"] if sys.flags.dont_write_bytecode else [])


def _crash() -> None:
    """FAULT_ENV: stop every child and this process at once, writing nothing more (a stand-in for a hard reboot)."""
    import psutil
    me = psutil.Process()
    for child in me.children(recursive=True):
        try:
            child.kill()
        except psutil.Error:
            pass
    os._exit(CRASH_EXIT)


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------

def _line_check(fields: dict) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_ledger(path: str) -> Tuple[List[dict], int]:
    """The ledger's counted entries, in order, and how many lines were not counted (torn, zero-filled, or failing
    their check)."""
    if not os.path.exists(path):
        return [], 0
    with open(path, "rb") as f:
        data = f.read()
    entries: List[dict] = []
    unreadable = 0
    for raw in data.split(b"\n"):
        if not raw.strip(b"\0 \r\t"):
            unreadable += bool(raw)
            continue
        try:
            entry = json.loads(raw.decode("utf-8"))
            check = entry.pop("check")
            ok = isinstance(entry, dict) and check == _line_check(entry)
        except (ValueError, KeyError, AttributeError, UnicodeDecodeError):
            ok = False
        if ok:
            entries.append(entry)
        else:
            unreadable += 1
    return entries, unreadable


def unit_states(entries: Sequence[dict]) -> Dict[str, dict]:
    """Each unit's last state line (STATE_EVENTS)."""
    states: Dict[str, dict] = {}
    for e in entries:
        if e.get("event") in STATE_EVENTS and "unit" in e:
            states[e["unit"]] = e
    return states


def _parse_fault(spec: Optional[str]) -> Optional[Tuple[str, str, int]]:
    if not spec:
        return None
    kind, event, k = spec.split(":")
    if kind not in ("kill-after", "torn-at", "kill-at"):   # kill-at
        raise ValueError(f"{FAULT_ENV}: {spec!r}")
    return kind, event, int(k)


class Ledger:
    """The append-only ledger: one open handle, each line flushed and fsynced before append returns."""

    def __init__(self, path: str):
        self.path = path
        self.entries, self.unreadable = read_ledger(path)
        self.seq = max((int(e.get("seq", 0)) for e in self.entries), default=0)
        self._needs_newline = os.path.exists(path) and os.path.getsize(path) > 0 and not self._ends_with_newline()
        self._fh = None
        self._counts: Dict[str, int] = {}
        self._fault = _parse_fault(os.environ.get(FAULT_ENV))

    def _ends_with_newline(self) -> bool:
        with open(self.path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            return f.read(1) == b"\n"

    def append(self, event: str, **fields) -> dict:
        if self._fh is None:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self._fh = open(self.path, "ab")
            if self._needs_newline:   # a torn last line is ended, never extended or rewritten
                self._fh.write(b"\n")
                self._fh.flush()
                os.fsync(self._fh.fileno())
                self._needs_newline = False
        self.seq += 1
        entry = {"seq": self.seq, "event": event, "time": _now(), **fields}
        line = (json.dumps({**entry, "check": _line_check(entry)}, sort_keys=True, separators=(",", ":"))
                .encode("utf-8") + b"\n")
        n = self._counts[event] = self._counts.get(event, 0) + 1
        if self._fault == ("torn-at", event, n):
            self._fh.write(line[: len(line) // 2])
            self._fh.flush()
            os.fsync(self._fh.fileno())
            _crash()
        self._fh.write(line)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.entries.append(entry)
        if self._fault == ("kill-after", event, n):
            _crash()
        return entry

    def fault_point(self, name: str) -> None:
        """FAULT_ENV "kill-at:<name>:<k>" stops here at the k-th call (no ledger line written)."""
        n = self._counts[name] = self._counts.get(name, 0) + 1
        if self._fault == ("kill-at", name, n):
            _crash()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

def _members() -> Tuple[str, ...]:
    from src.evaluation import estimand as E
    return E.MEMBERS


def validate_plan(plan: dict, stand_in: bool = False) -> None:
    """Refuse a plan that is not PLAN_SCHEMA's shape (module docstring)."""
    def need(ok: bool, why: str) -> None:
        if not ok:
            raise Refused(f"refused: the plan is not valid: {why}")

    need(isinstance(plan, dict), "not a JSON object")
    need((plan.get("schema"), plan.get("schema_version")) == (PLAN_SCHEMA, PLAN_SCHEMA_VERSION),
         f"schema is not {PLAN_SCHEMA} {PLAN_SCHEMA_VERSION}")
    procs = plan.get("processes")
    need(isinstance(procs, int) and not isinstance(procs, bool) and 1 <= procs <= PROCESSES_MAX,
         f"processes is 1 to {PROCESSES_MAX}")
    need(isinstance(plan.get("race_day_dir"), str) and plan["race_day_dir"], "race_day_dir is a path")
    phases = plan.get("phases")
    need(isinstance(phases, list) and phases, "phases is a non-empty list")
    members = _members()
    seen_phases: List[str] = []
    outs: set = set()
    kinds: Dict[str, str] = {}
    cells: Dict[tuple, str] = {}   # (member, cohort, f, config, t) -> its phase; a cell in one phase only
    for ph in phases:
        need(isinstance(ph, dict) and isinstance(ph.get("name"), str) and ph["name"], "a phase without a name")
        name = ph["name"]
        need(name not in seen_phases, f"phase {name!r} twice")
        need(ph.get("kind") in PHASE_KINDS, f"phase {name!r}: kind is one of {PHASE_KINDS}")
        after = ph.get("after", [])
        need(isinstance(after, list) and all(a in seen_phases for a in after),
             f"phase {name!r}: 'after' names earlier phases only")
        if "processes" in ph:
            p = ph["processes"]
            need(isinstance(p, int) and not isinstance(p, bool) and 1 <= p <= PROCESSES_MAX,
                 f"phase {name!r}: processes is 1 to {PROCESSES_MAX}")
        if ph["kind"] == "matrix":
            need(ph.get("member") in members, f"phase {name!r}: member is one of {members}")
            need(ph.get("cohort") in ("study", "confirmatory"), f"phase {name!r}: cohort is study or confirmatory")
            if ph["cohort"] == "confirmatory":
                need(isinstance(ph.get("store"), str) and ph["store"], f"phase {name!r}: a confirmatory store")
                need(ph.get("f") is None, f"phase {name!r}: an f matrix is study only")
            configs, seeds = ph.get("configs"), ph.get("training_seeds")
            need(isinstance(configs, list) and configs and len(set(configs)) == len(configs)
                 and all(isinstance(c, str) for c in configs), f"phase {name!r}: configs")
            need(isinstance(seeds, list) and seeds and len(set(seeds)) == len(seeds)
                 and all(isinstance(t, int) and not isinstance(t, bool) for t in seeds),
                 f"phase {name!r}: training_seeds")
            need(ph.get("f") is None or isinstance(ph["f"], (int, float)), f"phase {name!r}: f is a number")
            for c in configs:
                for t in seeds:
                    cell = (ph["member"], ph["cohort"], ph.get("f"), c, t)
                    need(cell not in cells, f"phase {name!r}: cell {c} t{t} is also phase {cells.get(cell)!r}'s")
                    cells[cell] = name
            if "beside" in ph:   # the fill
                beside = ph["beside"]
                need(kinds.get(beside) == "searches", f"phase {name!r}: beside names an earlier searches phase")
                need(ph["cohort"] == "study" and ph.get("f") is None,
                     f"phase {name!r}: a fill is a study matrix (not f, not confirmatory)")
                need(not set(configs) & set(SCHEDULE_CONFIGS),
                     f"phase {name!r}: a fill names no configuration that reads a rung schedule {SCHEDULE_CONFIGS}")
                searches = next(p for p in phases if p.get("name") == beside)
                need(set(after) <= set(searches.get("after", [])),
                     f"phase {name!r}: a fill comes after only what {beside!r} comes after")
                need(procs >= 2, f"phase {name!r}: a fill shares the plan's processes, so processes is 2 or more")
        else:
            units = ph.get("units")
            need(isinstance(units, list) and units, f"phase {name!r}: units is a non-empty list")
            ids: List[str] = []
            for u in units:
                need(isinstance(u, dict) and isinstance(u.get("id"), str) and u["id"] and "/" not in u["id"],
                     f"phase {name!r}: a unit without an id (or with '/')")
                need(u["id"] not in ids, f"phase {name!r}: unit {u['id']!r} twice")
                deps = u.get("after", [])
                need(isinstance(deps, list) and all(d in ids for d in deps),
                     f"phase {name!r}: unit {u['id']!r}: 'after' names earlier units of the phase only")
                out = u.get("out")
                need(isinstance(out, str) and out and not out.endswith(PARTIAL_SUFFIX),
                     f"phase {name!r}: unit {u['id']!r}: out is a path")
                need(os.path.normcase(os.path.normpath(out)) not in outs, f"output {out!r} twice")
                outs.add(os.path.normcase(os.path.normpath(out)))
                if ph["kind"] == "searches":
                    need(stand_in or u.get("search") in SEARCHES,
                         f"phase {name!r}: unit {u['id']!r}: search is one of {SEARCHES}")
                    need(isinstance(u.get("search"), str), f"phase {name!r}: unit {u['id']!r}: search")
                    need(u.get("member") in members, f"phase {name!r}: unit {u['id']!r}: member")
                    if u.get("search") == "ceiling-open":
                        need(isinstance(u.get("floor"), str) and u["floor"],
                             f"phase {name!r}: unit {u['id']!r}: rung 2 starts from its member's floor schedule")
                else:
                    argv = u.get("argv")
                    need(isinstance(argv, list) and all(isinstance(a, str) for a in argv)
                         and sum(a.count("{out}") for a in argv) == 1,
                         f"phase {name!r}: unit {u['id']!r}: argv names {{out}} once")
                ids.append(u["id"])
        seen_phases.append(name)
        kinds[name] = ph["kind"]


def load_plan(path: str, stand_in: bool = False) -> Tuple[dict, str]:
    """The plan and the sha256 of its bytes."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
        plan = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"refused: the plan {path} cannot be read ({exc})") from exc
    validate_plan(plan, stand_in)
    return plan, hashlib.sha256(raw).hexdigest()


def phase_unit_keys(phase: dict) -> List[str]:
    """Every unit of a phase, by its ledger key."""
    if phase["kind"] == "matrix":
        return [f"{phase['name']}/{c}/t{t}" for c in phase["configs"] for t in phase["training_seeds"]]
    return [f"{phase['name']}/{u['id']}" for u in phase["units"]]


def default_plan(*, study_configs: Sequence[str], confirmatory_configs: Sequence[str], stores: Dict[str, str],
                 analysis_dir: str, members: Optional[Sequence[str]] = None, tuning_selection: Optional[str] = None,
                 f_matrices: Sequence[Tuple[float, str]] = (), f_configs: Optional[Sequence[str]] = None,
                 training_seeds: Optional[Sequence[int]] = None, schedules: str = "data/study_run/schedules",
                 race_day_dir: str = "data/race_day", processes: int = PROCESSES_MAX, fill: bool = False) -> dict:
    """The study run's plan shape: the rung searches (type_blind and type_blind-ll per member;
    rung 2 per member after its type_blind search); per member a study matrix after the searches and a confirmatory
    matrix after its study matrix; the f matrices (f, world), study cohort at C = 350, after the searches; the
    analysis calls (headline, descriptive) after every matrix, written under analysis_dir (not under data/: the
    callers refuse it). The configuration lists, stores and directories are the caller's.
    fill True splits each member's study matrix by configuration: a phase "fill:study:<m>" of
    the configurations that read no rung schedule, run beside the rung searches, and "study:<m>" of the rest, after
    them (omitted if none); the member's confirmatory matrix comes after both."""
    from src.simulation import replicate_matrix as RM
    members = list(members if members is not None else _members())
    seeds = list(training_seeds if training_seeds is not None else RM.TRAINING_SEEDS)
    sub = {"type_blind": "type_blind", "type_blind-ll": "type_blind_ll", "ceiling-open": "rungs"}
    rungs: List[dict] = []
    for search in ("type_blind", "type_blind-ll"):
        rungs += [{"id": f"{search}:{m}", "search": search, "member": m, "after": [],
                   "out": f"{schedules}/{sub[search]}/{m}.json"} for m in members]
    rungs += [{"id": f"ceiling-open:{m}", "search": "ceiling-open", "member": m, "after": [f"type_blind:{m}"],
               "floor": f"{schedules}/type_blind/{m}.json", "out": f"{schedules}/rungs/{m}.json"} for m in members]
    inputs = {"tuning_selection": tuning_selection, "type_blind_schedules": f"{schedules}/type_blind",
              "type_blind_ll_schedules": f"{schedules}/type_blind_ll", "rung_schedules": f"{schedules}/rungs"}
    phases: List[dict] = [{"name": "rungs", "kind": "searches", "after": [], "units": rungs}]
    matrices: List[str] = []
    fill_configs = [c for c in study_configs if c not in SCHEDULE_CONFIGS] if fill else []
    rest_configs = [c for c in study_configs if c not in fill_configs]
    if fill_configs:
        for m in members:
            phases.append({"name": f"fill:study:{m}", "kind": "matrix", "beside": "rungs", "after": [], "member": m,
                           "cohort": "study", "configs": fill_configs, "training_seeds": seeds,
                           "tuning_selection": tuning_selection})
            matrices.append(f"fill:study:{m}")
    for m in members:
        study = [f"study:{m}"] if rest_configs else []
        if rest_configs:
            phases.append({"name": f"study:{m}", "kind": "matrix", "after": ["rungs"], "member": m, "cohort": "study",
                           "configs": list(rest_configs), "training_seeds": seeds, **inputs})
        phases.append({"name": f"confirmatory:{m}", "kind": "matrix",
                       "after": study + ([f"fill:study:{m}"] if fill_configs else []), "member": m,
                       "cohort": "confirmatory", "store": stores[m], "configs": list(confirmatory_configs),
                       "training_seeds": seeds, **inputs})
        matrices += study + [f"confirmatory:{m}"]
    for f, world in f_matrices:
        name = f"f{float(f)!r}:C350-{world}"
        phases.append({"name": name, "kind": "matrix", "after": ["rungs"], "member": f"C350-{world}",
                       "cohort": "study", "f": float(f), "configs": list(f_configs or study_configs),
                       "training_seeds": seeds, **inputs})
        matrices.append(name)
    if os.path.normcase(os.path.abspath(analysis_dir)).startswith(os.path.normcase(os.path.abspath("data"))):
        raise ValueError("refused: the analysis tables are not written under data/ (headline.check_out)")
    phases.append({"name": "analysis", "kind": "commands", "after": matrices, "units": [
        {"id": "headline", "after": [], "out": f"{analysis_dir}/headline.json",
         "argv": ["-m", "src.evaluation.headline", "--race-day-dir", race_day_dir, "--out", "{out}"]},
        {"id": "descriptive", "after": [], "out": f"{analysis_dir}/descriptive.json",
         "argv": ["-m", "src.evaluation.descriptive", "--race-day-dir", race_day_dir, "--out", "{out}"]}]})
    plan = {"schema": PLAN_SCHEMA, "schema_version": PLAN_SCHEMA_VERSION, "processes": processes,
            "race_day_dir": race_day_dir, "phases": phases}
    validate_plan(plan)
    return plan


# ---------------------------------------------------------------------------
# Process bookkeeping and the lock
# ---------------------------------------------------------------------------

def _alive(pid: int, create_time: float) -> bool:
    import psutil
    try:
        return abs(psutil.Process(pid).create_time() - float(create_time)) < 1e-3
    except (psutil.Error, ValueError, TypeError):
        return False


def _kill_tree(pid: int) -> None:
    import psutil
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.Error:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=30)


class _Lock:
    """LOCK_PATH (module docstring): this process, every child it started, the boot time."""

    def __init__(self) -> None:
        self.children: List[dict] = []
        self.notes: List[str] = []
        self.held = False

    def acquire(self) -> None:
        import psutil
        boot = psutil.boot_time()
        me = psutil.Process()
        same_boot = True
        if os.path.exists(LOCK_PATH):
            try:
                with open(LOCK_PATH, encoding="utf-8") as f:
                    old = json.load(f)
            except (OSError, ValueError):
                old = None
            if isinstance(old, dict):
                same_boot = abs(float(old.get("boot_time", 0)) - boot) < 2.0
                if same_boot and old.get("pid") != me.pid and _alive(old.get("pid", 0), old.get("create_time", 0)):
                    raise Refused(f"refused: another orchestrator (process {old['pid']}) is running here")
                if same_boot:
                    for ch in old.get("children", []):
                        if _alive(ch.get("pid", 0), ch.get("create_time", 0)):
                            _kill_tree(ch["pid"])
                            self.notes.append(f"stopped child {ch['pid']} ({ch.get('what')}) of a stopped orchestrator")
                else:
                    self.notes.append("the machine has restarted since the last start: every recorded process is gone")
        if os.path.exists(MATRIX_LOCK_PATH):
            self._matrix_lock(boot)
        self._me = {"pid": me.pid, "create_time": me.create_time(), "boot_time": boot, "started": _now()}
        self.held = True
        self._write()

    def _matrix_lock(self, boot: float) -> None:
        """A replicate_matrix lock left by a stopped matrix. Written before the last
        restart: every process it names is gone; removed. Otherwise: refused if its matrix process is alive (one this
        orchestrator did not start, since a stopped orchestrator's children were stopped above); else its live orphaned
        cells are stopped and it is removed, so a reused process id cannot make the matrix refuse or wait."""
        import psutil
        if os.path.getmtime(MATRIX_LOCK_PATH) < boot:
            os.remove(MATRIX_LOCK_PATH)
            self.notes.append(f"removed {MATRIX_LOCK_PATH}, written before the last restart")
            return
        try:
            with open(MATRIX_LOCK_PATH, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError):
            doc = {}
        doc = doc if isinstance(doc, dict) else {}

        def cmdline(pid) -> str:
            try:
                return " ".join(psutil.Process(int(pid)).cmdline())
            except (psutil.Error, ValueError, TypeError):
                return ""

        mpid = doc.get("pid")
        if mpid and "replicate_matrix" in cmdline(mpid) and "--cell" not in cmdline(mpid):
            raise Refused(f"refused: a replicate matrix (process {mpid}) that this orchestrator did not start is "
                          f"running here")
        for pid in [doc.get("cell_pid")] + list(doc.get("cell_pids") or []):
            cmd = cmdline(pid) if pid else ""
            if "replicate_matrix" in cmd and "--cell" in cmd:
                _kill_tree(int(pid))
                self.notes.append(f"stopped orphaned cell process {pid}")
        os.remove(MATRIX_LOCK_PATH)
        self.notes.append(f"removed {MATRIX_LOCK_PATH}: no live matrix process holds it")

    def _write(self) -> None:
        os.makedirs(STUDY_RUN_DIR, exist_ok=True)
        tmp = LOCK_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({**self._me, "children": self.children}, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, LOCK_PATH)

    def add(self, proc: subprocess.Popen, what: str) -> None:
        import psutil
        try:
            ctime = psutil.Process(proc.pid).create_time()
        except psutil.Error:
            ctime = 0.0
        self.children.append({"pid": proc.pid, "create_time": ctime, "what": what})
        self._write()

    def remove(self, proc: subprocess.Popen) -> None:
        self.children = [c for c in self.children if c["pid"] != proc.pid]
        self._write()

    def release(self) -> None:
        if self.held and os.path.exists(LOCK_PATH):
            os.remove(LOCK_PATH)
        self.held = False


def _stand_in_module():
    name = os.environ.get(STAND_IN_ENV)
    if not name:
        return None
    if not name.startswith("tests."):
        raise Refused(f"refused: {STAND_IN_ENV} names {name!r}; only a test module under tests/ stands in")
    return importlib.import_module(name)


def _check_marker() -> str:
    from src.evaluation import acceptance
    try:
        return acceptance.check_code_marker()
    except Exception as exc:   # every refusal of the marker check
        raise Refused(f"refused: the study run starts after the freeze, and the code marker does not pass ({exc})") from exc


# ---------------------------------------------------------------------------
# a resume under another code marker (module docstring, "Marker change")
# ---------------------------------------------------------------------------

MARKER_CHANGE_EVENT = "marker_change"
EQUIVALENCE_SCHEMA = "talaria-marker-change-equivalence"   # the record's "schema"
EQUIVALENCE_PREFIX = "marker_change_equivalence"
# The module a rung search's unit process runs its search in (run_unit's dispatch); its source closure is the unit's
SEARCH_MODULES: Dict[str, str] = {"type_blind": "src/simulation/type_blind_simulation.py",
                                  "type_blind-ll": "src/simulation/type_blind_simulation.py",
                                  "ceiling-open": "src/simulation/reference_rungs_simulation.py"}
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def ledger_marker(entries: Sequence[dict]) -> Optional[str]:
    """The code marker the ledger's run is under: its first "open" line's, then each "marker_change" line's new
    one, in order. None if the ledger was never opened. Refused if a marker_change line's old marker is not the one
    then in force (the ledger does not hold one chain of markers)."""
    marker, opened = None, False
    for e in entries:
        if e.get("event") == "open" and not opened:
            marker, opened = e.get("marker_sha256"), True
        elif e.get("event") == MARKER_CHANGE_EVENT:
            if not opened or e.get("old_marker_sha256") != marker:
                raise Refused(f"refused: the ledger's marker_change line (seq {e.get('seq')}) changes from "
                              f"{e.get('old_marker_sha256')!r}, and the marker then in force is {marker!r}")
            marker = e.get("new_marker_sha256")
    return marker


def marker_document(sha256: str, folder: Optional[str] = None) -> Optional[dict]:
    """The code marker whose bytes hash to sha256, among <folder>/code_marker*.json (folder: the live marker's,
    data/study_inputs, which keeps earlier markers as code_marker_<first 8>.json); None if none does."""
    if folder is None:
        from src.evaluation import acceptance
        folder = os.path.dirname(str(acceptance.CODE_MARKER))
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        if not (name.startswith("code_marker") and name.endswith(".json")):
            continue
        with open(os.path.join(folder, name), "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() == sha256:
            doc = json.loads(raw.decode("utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("files"), dict):
                return doc
    return None


def equivalence_record(old: str, new: str, folder: Optional[str] = None) -> Optional[Tuple[str, str, dict]]:
    """(path, sha256, record) of the equivalence record for the change from marker old to marker
    new, among <folder>/marker_change_equivalence*.json (folder: the live marker's); None if none names the pair.
    Refused if a record cannot be read or is malformed, or if two name the pair."""
    if folder is None:
        from src.evaluation import acceptance
        folder = os.path.dirname(str(acceptance.CODE_MARKER))
    found = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not (name.startswith(EQUIVALENCE_PREFIX) and name.endswith(".json")):
            continue
        path = os.path.join(folder, name)
        with open(path, "rb") as f:
            raw = f.read()
        try:
            doc = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise Refused(f"refused: the equivalence record {name} cannot be read ({exc})") from exc
        files = doc.get("files") if isinstance(doc, dict) else None
        configs = doc.get("covers_configs") if isinstance(doc, dict) else None
        if not (isinstance(files, dict) and files and isinstance(configs, list) and configs
                and doc.get("schema") == EQUIVALENCE_SCHEMA and doc.get("schema_version") == 1
                and all(isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) for x in v)
                        for v in files.values()) and all(isinstance(c, str) for c in configs)):
            raise Refused(f"refused: {name} is not an equivalence record")
        if (doc.get("old_marker_sha256"), doc.get("new_marker_sha256")) == (old, new):
            found.append((path, hashlib.sha256(raw).hexdigest(), doc))
    if len(found) > 1:
        raise Refused(f"refused: {len(found)} equivalence records name the change from {old} to {new}")
    return found[0] if found else None


def _src_tree(repo_root: str) -> Set[str]:
    """Every .py file under src/, repo-relative (the files replicate_matrix._code_sha256 hashes)."""
    out: Set[str] = set()
    for root, dirs, files in os.walk(os.path.join(repo_root, "src")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        out.update(os.path.relpath(os.path.join(root, f), repo_root).replace(os.sep, "/")
                   for f in files if f.endswith(".py"))
    return out


def unit_closure(phase: dict, key: str, repo_root: Optional[str] = None) -> Optional[Set[str]]:
    """The repo-relative src files a unit's output depends on, computed from the code (module docstring, "Marker
    change"): a rung search's, the source closure of its SEARCH_MODULES module; a matrix cell's or an analysis call's,
    every .py file under src/. None if it cannot be established (a search not in SEARCH_MODULES, or a closure
    log_provenance cannot resolve)."""
    repo_root = repo_root or _REPO_ROOT
    if phase["kind"] != "searches":
        return _src_tree(repo_root)
    uid = key.split("/", 1)[1]
    unit = next(u for u in phase["units"] if u["id"] == uid)
    module = SEARCH_MODULES.get(unit.get("search"))
    if module is None:
        return None
    from src.data_gen import log_provenance
    closure = log_provenance.source_closure(os.path.join(repo_root, module), repo_root)
    return None if closure is None else set(closure)


def unit_workdir(key: str) -> str:
    """A search unit's working directory (where its kept checkpoint lives)."""
    return os.path.abspath(os.path.join(WORK_DIR, _safe(key.replace("/", "__"))))


def finished_output_problems(entry: dict) -> List[str]:
    """Read-only: what is wrong with a finished line's recorded outputs on disk (each at its path with the recorded
    size and sha256; a search's output at <out>.partial with them counts, as _Run._verify accepts it). Empty if
    nothing is."""
    outputs = entry.get("outputs") or {}
    if not outputs:
        return ["no outputs recorded"]
    problems = []
    for path, (size, sha) in sorted(outputs.items()):
        at = path
        if not os.path.isfile(path) and path == entry.get("out") and os.path.isfile(path + PARTIAL_SUFFIX):
            at = path + PARTIAL_SUFFIX
        if not os.path.isfile(at):
            problems.append(f"{path}: missing")
            continue
        got = _sha256_file(at)
        if got[0] == 0 or got != (size, sha):
            problems.append(f"{path}: {got[0]} bytes, sha256 {got[1]}; recorded {size}, {sha}")
    return problems


def marker_change_check(plan: dict, entries: Sequence[dict], old_files: Dict[str, str], new_files: Dict[str, str],
                        repo_root: Optional[str] = None, equivalence: Optional[dict] = None
                        ) -> Tuple[List[str], List[str], Dict[str, List[str]]]:
    """(the files that differ between the two markers' tables, what refuses the change, the units carried over:
    {"finished": [...], "checkpoint": [...]}). The change is accepted only if the second is empty (module docstring,
    "Marker change"). `equivalence` is the record for this pair of markers
    (equivalence_record), which excuses its files in the closures of the finished matrix cells it covers."""
    differing = sorted(f for f in set(old_files) | set(new_files) if old_files.get(f) != new_files.get(f))
    excused = {f for f in differing if equivalence is not None
               and equivalence["files"].get(f) == [old_files.get(f), new_files.get(f)]}
    states = unit_states(entries)
    problems: List[str] = []
    carried: Dict[str, List[str]] = {"finished": [], "checkpoint": []}
    for phase in plan["phases"]:
        for key in phase_unit_keys(phase):
            e = states.get(key)
            finished = e is not None and e["event"] == "finished"
            kept = (not finished and phase["kind"] == "searches"
                    and os.path.isdir(os.path.join(unit_workdir(key), CHECKPOINT_DIR)))
            if not (finished or kept):
                continue
            what = "finished" if finished else "kept checkpoint"
            closure = unit_closure(phase, key, repo_root)
            if closure is None:
                problems.append(f"{key} ({what}): its import closure cannot be established from the code")
                continue
            inside = set(differing) & closure
            if (excused and finished and phase["kind"] == "matrix"
                    and key.split("/")[1] in equivalence["covers_configs"]):
                inside -= excused
            inside = sorted(inside)
            if inside:
                problems.append(f"{key} ({what}): {', '.join(inside)} in its import closure")
            if finished:
                problems += [f"{key} (finished): {p}" for p in finished_output_problems(e)]
                carried["finished"].append(key)
            else:
                carried["checkpoint"].append(key)
    return differing, problems, carried


def _accept_marker_change(plan: dict, ledger: "Ledger", old: Optional[str], new: str,
                          stand_in: Optional[str]) -> Optional[str]:
    """None, with the "marker_change" line appended, if the resume under the new marker is accepted; else
    the refusal's text (nothing written)."""
    why = f"refused: this ledger's run is under marker_sha256 {old!r}, and this start has {new!r}"
    if stand_in or old is None or old == "stand-in":
        return why + "; a resume runs the plan it started"
    old_doc, new_doc = marker_document(old), marker_document(new)
    if old_doc is None or new_doc is None:
        return why + (f"; no code marker in data/study_inputs hashes to {old if old_doc is None else new}, so what "
                      f"changed cannot be shown")
    try:
        filed = equivalence_record(old, new)
    except Refused as exc:
        return f"{why}; {exc}"
    differing, problems, carried = marker_change_check(plan, ledger.entries, old_doc["files"], new_doc["files"],
                                                       equivalence=None if filed is None else filed[2])
    if problems:
        return why + ("; a resume under a new marker needs every differing file outside the closure of every "
                      "finished unit and kept checkpoint, and every finished output as recorded: "
                      + "; ".join(problems))
    ledger.append(MARKER_CHANGE_EVENT, old_marker_sha256=old, new_marker_sha256=new, differing=differing,
                  finished_kept=carried["finished"], checkpoints_kept=carried["checkpoint"],
                  **({} if filed is None else {"equivalence": {"path": _rel(filed[0]), "sha256": filed[1]}}))
    print(f"marker change accepted: {old} to {new}; differing {differing}; "
          f"{len(carried['finished'])} finished units kept, {len(carried['checkpoint'])} checkpoints kept"
          + ("" if filed is None else f"; equivalence record {_rel(filed[0])}, sha256 {filed[1]}"), flush=True)
    return None


def _child_env(stand_in: Optional[str]) -> dict:
    env = dict(os.environ)
    for k in (FAULT_ENV, MATRIX_FAULT_ENV, MATRIX_STAND_IN_ENV) + INHERITED_RUN_ENVS:
        env.pop(k, None)
    env.pop(MEMORY_STUB_ENV, None)    # the test hook is this process's only
    env.pop(AUDIT_ENV, None)
    env[FAULTHANDLER_ENV] = "1"       # a native crash writes every thread's traceback into the unit's log
    if stand_in:
        env[MATRIX_STAND_IN_ENV] = stand_in
    else:
        env.pop(STAND_IN_ENV, None)
    return env


# ---------------------------------------------------------------------------
# A run (one start or resume)
# ---------------------------------------------------------------------------

class _Run:

    def __init__(self, plan: dict, plan_path: str, ledger: Ledger, lock: _Lock, stand_in: Optional[str]):
        self.plan, self.plan_path, self.ledger, self.lock = plan, plan_path, ledger, lock
        self.stand_in = stand_in
        self.env = _child_env(stand_in)
        self.first_finish: Dict[str, dict] = {}
        for e in ledger.entries:
            if e.get("event") == "finished":
                self.first_finish.setdefault(e["unit"], e)
        self._matrix_ctx: Dict[str, dict] = {}
        self._ran_beside: set = set()   # fill phases whose matrix ran beside the searches in this start
        self._launched: set = set()     # cells a matrix this ledger started had pending
        for e in ledger.entries:
            if e.get("event") == "matrix_start":
                self._launched.update(e.get("pending", []))
            elif e.get("event") == MARKER_CHANGE_EVENT:   # a cell the old code ran is not adopted
                self._launched.clear()
        self.corruption = False          # a unit ended EXIT_CORRUPTION in this start
        self._mem_waiting: set = set()   # what waits on the memory guard now
        self._matrix_attempts: Dict[str, int] = {}   # a matrix phase's attempts in this start

    # -- the memory guard -------------------------------------------------------------------------------
    def _unit_log(self, key: str) -> str:
        return os.path.join(LOGS_DIR, _safe(key.replace("/", "__")) + ".out")

    def _memory_ok(self, what: str, log_path: str) -> bool:
        """True if `what` may start now (MEMORY_GUARD_GB); a wait's start and end are written to its log, and its
        start ledgered. Never blocks, never kills."""
        gb = _available_gb()
        if gb >= MEMORY_GUARD_GB:
            if what in self._mem_waiting:
                self._mem_waiting.discard(what)
                self._log_line(log_path, f"memory guard: {gb:.2f} GB available, at least {MEMORY_GUARD_GB} GB; "
                                         f"starting {what}")
            return True
        if what not in self._mem_waiting:
            self._mem_waiting.add(what)
            self._log_line(log_path, f"memory guard: {gb:.2f} GB available, under {MEMORY_GUARD_GB} GB; {what} "
                                     f"waits (nothing is stopped)")
            self.ledger.append("memory_wait", unit=what, available_gb=round(gb, 3), guard_gb=MEMORY_GUARD_GB)
        return False

    def _wait_memory(self, what: str, log_path: str) -> None:
        while not self._memory_ok(what, log_path):
            time.sleep(MEMORY_POLL_S)

    @staticmethod
    def _log_line(path: str, line: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"[orchestrator {_now()}] {line}\n")

    # -- state -------------------------------------------------------------------------------------------------
    def finished(self, key: str) -> bool:
        e = unit_states(self.ledger.entries).get(key)
        return e is not None and e["event"] == "finished"

    def _finish(self, key: str, outputs: Dict[str, list], **extra) -> None:
        first = self.first_finish.get(key)
        if first is not None:
            def strip(o):
                return {k: v for k, v in o.items() if not k.endswith("/timing.json")}
            if strip(first["outputs"]) != strip(outputs):
                self.ledger.append("mismatch", unit=key, recorded=first["outputs"], now=outputs)
                raise MismatchStop(f"{key} was redone and gave other bytes than its first finish recorded")
        self.ledger.append("finished", unit=key, outputs=outputs, **extra)
        self.first_finish.setdefault(key, self.ledger.entries[-1])

    # -- the matrix's cells ------------------------------------------------------------------------------------
    def _ctx(self, phase: dict) -> dict:
        if phase["name"] not in self._matrix_ctx:
            from src.evaluation import estimand as E
            from src.simulation import replicate_matrix as RM
            world, c = E.member_world_and_c(phase["member"])
            f = phase.get("f")
            race_day = self.plan["race_day_dir"] if f is None else os.path.join(self.plan["race_day_dir"],
                                                                                RM._f_dir(float(f)))
            self._matrix_ctx[phase["name"]] = {
                "RM": RM, "world": world, "c": c, "f": None if f is None else float(f),
                "member_arg": phase["member"] if phase["cohort"] == "confirmatory" else None, "race_day": race_day}
        return self._matrix_ctx[phase["name"]]

    def _matrix_root(self, phase: dict) -> Optional[str]:
        """The directory a matrix phase's replicate_matrix runs in: None, this one (a fill's too, so the
        split's outputs are the unsplit matrix's)."""
        return None

    def _cell_paths(self, phase: dict, config: str, t: int) -> Tuple[List[str], List[str], str]:
        ctx = self._ctx(phase)
        RM = ctx["RM"]
        runs = RM.replicates_for(t)
        root = self._matrix_root(phase)
        dirs = [RM._run_dir(config, t, r, ctx["world"], ctx["c"], ctx["member_arg"], ctx["f"]) for r in runs]
        prefixes = [f"{config}__{phase['member']}__{phase['cohort']}__t{t}_r{r}." for r in runs]
        if root:
            return [os.path.join(root, d) for d in dirs], prefixes, os.path.join(root, ctx["race_day"])
        return dirs, prefixes, ctx["race_day"]

    @staticmethod
    def _race_day_files(race_day: str, prefixes: List[str], listing: Optional[List[str]] = None) -> List[str]:
        names = listing if listing is not None else (sorted(os.listdir(race_day)) if os.path.isdir(race_day) else [])
        return [os.path.join(race_day, n) for n in names if any(n.startswith(p) for p in prefixes)]

    def _cell_outputs(self, phase: dict, config: str, t: int, listing: Optional[List[str]]) -> Optional[dict]:
        """The cell's files and their [size, sha256], or None if it is not complete."""
        dirs, prefixes, race_day = self._cell_paths(phase, config, t)
        if not all(os.path.isfile(os.path.join(d, "meta.json")) for d in dirs):
            return None
        files: List[str] = []
        for d in dirs:
            for base, _, names in os.walk(d):
                files += [os.path.join(base, n) for n in sorted(names)]
        rd = self._race_day_files(race_day, prefixes, listing)
        for p in prefixes:
            if not {p + "json", p + "manifest"} <= {os.path.basename(x) for x in rd}:
                return None
        outputs = {}
        for path in sorted(files + rd):
            size, sha = _sha256_file(path)
            if size == 0:
                return None
            outputs[_rel(path)] = [size, sha]
        return outputs

    def _adoption_problems(self, phase: dict, config: str, t: int) -> List[str]:
        """Why the cell's files on disk cannot be adopted as finished (module docstring,
        "Adoption"); empty if they can."""
        RM = self._ctx(phase)["RM"]
        dirs, prefixes, race_day = self._cell_paths(phase, config, t)
        problems: List[str] = []
        for d, r in zip(dirs, RM.replicates_for(t)):
            try:
                with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
                    meta = json.load(f)
                with open(os.path.join(d, "timing.json"), encoding="utf-8") as f:
                    timing = json.load(f)
            except (OSError, ValueError) as exc:
                return [f"{_rel(d)}: meta.json or timing.json unreadable ({type(exc).__name__})"]
            if not isinstance(meta, dict) or not isinstance(timing, dict) or not isinstance(meta.get("files"), dict) \
                    or not meta["files"]:
                return [f"{_rel(d)}: meta.json or timing.json is not the run's record"]
            if (meta.get("config"), meta.get("training_seed"), meta.get("replicate_seed")) != (config, t, r):
                problems.append(f"{_rel(d)}: meta.json is {meta.get('config')} t{meta.get('training_seed')} "
                                f"r{meta.get('replicate_seed')}")
            expected = set(meta["files"]) | {"meta.json", "timing.json"}
            present = set(os.listdir(d))
            if present != expected:
                problems.append(f"{_rel(d)}: holds {sorted(present - expected)}, lacks {sorted(expected - present)}")
            for name, sha in sorted(meta["files"].items()):
                path = os.path.join(d, name)
                if os.path.isfile(path) and _sha256_file(path)[1] != sha:
                    problems.append(f"{_rel(path)}: not the sha256 meta.json records")
        rd = self._race_day_files(race_day, prefixes)
        names = {os.path.basename(p) for p in rd}
        for p in prefixes:
            if not {p + "json", p + "manifest"} <= names:
                problems.append(f"{p}json or its manifest is missing")
        for path in rd:
            if path.endswith(".manifest"):
                data = path[: -len(".manifest")] + ".json"
                try:
                    with open(path, encoding="utf-8") as f:
                        recorded = json.load(f).get("file_sha256")
                except (OSError, ValueError, AttributeError):
                    recorded = None
                if not os.path.isfile(data) or recorded != _sha256_file(data)[1]:
                    problems.append(f"{_rel(path)}: its data file is missing or not the sha256 it records")
            elif path.endswith(".json"):
                if not os.path.isfile(path[: -len(".json")] + ".manifest"):
                    problems.append(f"{_rel(path)}: no manifest")
            else:
                problems.append(f"{_rel(path)}: not a race-day data file or manifest")
        return problems

    def _clean_cell(self, phase: dict, config: str, t: int) -> List[str]:
        dirs, prefixes, race_day = self._cell_paths(phase, config, t)
        removed = []
        rd = self._race_day_files(race_day, prefixes)
        for path in sorted(rd, key=lambda p: not p.endswith("manifest")):   # manifests first
            if _remove(path):
                removed.append(_rel(path))
        for d in dirs:
            for path in (d + ".tmp", d):
                if _remove(path):
                    removed.append(_rel(path))
        return removed

    # -- units with one output -----------------------------------------------------------------------------------
    def _unit(self, phase: dict, key: str) -> dict:
        uid = key.split("/", 1)[1]
        return next(u for u in phase["units"] if u["id"] == uid)

    def _workdir(self, key: str) -> str:
        return os.path.abspath(os.path.join(WORK_DIR, _safe(key.replace("/", "__"))))

    def _clean_output_unit(self, phase: dict, key: str) -> List[str]:
        out = self._unit(phase, key)["out"]
        removed = []
        for path in (out + PARTIAL_SUFFIX, out):
            if _remove(path):
                removed.append(_rel(path))
        if phase["kind"] == "searches":   # the checkpoint is kept
            removed += [_rel(p) for p in _clean_workdir(self._workdir(key))]
        elif _remove(self._workdir(key)):
            removed.append(_rel(self._workdir(key)))
        return removed

    # -- verification and cleaning on start ------------------------------------------------------------------------
    def _verify(self, key: str, entry: dict) -> List[str]:
        out = entry.get("out")
        if out and not os.path.exists(out) and os.path.exists(out + PARTIAL_SUFFIX):
            size, sha = _sha256_file(out + PARTIAL_SUFFIX)
            if [size, sha] == entry["outputs"][out]:   # the crash fell between the ledger line and the rename
                _replace(out + PARTIAL_SUFFIX, out)
                self.ledger.append("renamed", unit=key, out=out)
        problems = []
        for path, (size, sha) in sorted(entry["outputs"].items()):
            if not os.path.isfile(path):
                problems.append(f"{path}: missing")
                continue
            got = _sha256_file(path)
            if got[0] == 0 or got != (size, sha):
                problems.append(f"{path}: {got[0]} bytes, sha256 {got[1][:12]}; recorded {size}, {sha[:12]}")
        return problems

    def _clean(self, phase: dict, key: str) -> List[str]:
        if phase["kind"] == "matrix":
            config, t = key.split("/")[1], int(key.split("/")[2][1:])
            return self._clean_cell(phase, config, t)
        return self._clean_output_unit(phase, key)

    def verify_and_clean(self) -> None:
        states = unit_states(self.ledger.entries)
        for phase in self.plan["phases"]:
            for key in phase_unit_keys(phase):
                e = states.get(key)
                if e is not None and e["event"] == "finished":
                    problems = self._verify(key, e)
                    if problems:
                        self.ledger.append("damaged", unit=key, problems=problems)
        states = unit_states(self.ledger.entries)
        for phase in self.plan["phases"]:
            for key in phase_unit_keys(phase):
                e = states.get(key)
                if e is None or e["event"] != "finished":
                    if phase["kind"] == "matrix" and key not in self.first_finish and key in self._launched:
                        config, t = key.split("/")[1], int(key.split("/")[2][1:])
                        if not self._adoption_problems(phase, config, t):
                            outputs = self._cell_outputs(phase, config, t, None)
                            if outputs is not None:
                                self._finish(key, outputs, adopted=True)
                                continue
                    removed = self._clean(phase, key)
                    if removed:
                        self.ledger.append("cleaned", unit=key, removed=removed)
                    if phase["kind"] == "searches":
                        self._note_checkpoint(key)

    def _note_checkpoint(self, key: str) -> None:
        """Ledger a kept checkpoint (its files and sizes), so a resume's starting point is on record."""
        ckpt = os.path.join(self._workdir(key), CHECKPOINT_DIR)
        if os.path.isdir(ckpt):
            files = {n: os.path.getsize(os.path.join(ckpt, n)) for n in sorted(os.listdir(ckpt))}
            self.ledger.append("checkpoint_kept", unit=key, path=_rel(ckpt), files=files)

    # -- the launcher (rung searches and analysis calls) -------------------------------------------------------
    def _start_unit(self, phase: dict, key: str, unit: dict, attempt: int = 1) -> subprocess.Popen:
        out = unit["out"]
        partial = os.path.abspath(out + PARTIAL_SUFFIX)
        os.makedirs(os.path.dirname(partial), exist_ok=True)
        _remove(partial)
        os.makedirs(LOGS_DIR, exist_ok=True)
        log = open(self._unit_log(key), "a", encoding="utf-8")
        if phase["kind"] == "searches":
            workdir = self._workdir(key)
            _clean_workdir(workdir)   # all but its checkpoint
            os.makedirs(workdir, exist_ok=True)
            if os.path.isdir(PROFILES_DIR):   # the study store is read by relative path (as the matrix's cells)
                shutil.copytree(PROFILES_DIR, os.path.join(workdir, PROFILES_DIR))
            cmd = _python() + ["-m", "src.simulation.study_orchestrator", "--plan", os.path.abspath(self.plan_path),
                               "--run-unit", key, "--workdir", workdir, "--partial", partial]
        else:
            cmd = _python() + [a.replace("{out}", partial) for a in unit["argv"]]
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=self.env)
        proc._study_run_log = log   # closed when the unit ends
        self.lock.add(proc, key)
        self.ledger.append("start", unit=key, pid=proc.pid, **({"attempt": attempt} if attempt > 1 else {}))
        return proc

    def _check_schedule_record(self, unit: dict, path: str) -> Optional[str]:
        """A finished search's record read again in this process: its schedule must hash to its recorded
        schedule_sha256 and be its unit's member's. Why not, or None. (The stand-in's records are not schedules.)"""
        if self.stand_in or unit.get("search") not in SEARCHES:
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                record = json.load(f)
            if unit["search"] in ("type_blind", "type_blind-ll"):
                from src.simulation import type_blind as TB
                got = TB.Schedule(tuple(tuple(r) for r in record["schedule"])).sha256
            else:
                from src.simulation import reference_rungs as RR
                got = RR.RungSchedule.of(str(record["member"]), dict(record["picks"])).sha256
        except Exception as exc:   # every way the record can fail to be one
            return f"the record cannot be read as a schedule ({type(exc).__name__}: {exc})"
        if got != record.get("schedule_sha256"):
            return f"its schedule hashes to {got}, and the record says {record.get('schedule_sha256')}"
        if record.get("member") != unit.get("member"):
            return f"it is {record.get('member')}'s record, not {unit.get('member')}'s"
        return None

    def _end_unit(self, phase: dict, key: str, unit: dict, proc: subprocess.Popen, attempt: int = 1) -> str:
        """The unit's end, ledgered: "finished", "retry" (failed, and to be started again), "failed" or "corruption"."""
        proc._study_run_log.close()
        self.lock.remove(proc)
        out = unit["out"]
        partial = out + PARTIAL_SUFFIX
        rc = proc.returncode
        corrupt = rc == EXIT_CORRUPTION
        reason = "exit 0 without its output" if rc == 0 else f"exit {rc}"
        if rc == 0 and os.path.isfile(partial) and os.path.getsize(partial) > 0:
            _fsync_file(partial)
            problem = self._check_schedule_record(unit, partial)   # the record read again, here
            if problem is None:
                size, sha = _sha256_file(partial)
                self._finish(key, {_rel(out): [size, sha]}, out=_rel(out))
                _replace(partial, out)   # after the ledger line: an output in place is a finished unit's
                if phase["kind"] == "searches":
                    _remove(self._workdir(key))
                return "finished"
            corrupt, reason = True, f"its schedule record read again: {problem}"
        if corrupt:
            reason = f"possible corruption: {reason}" if rc != EXIT_CORRUPTION else \
                f"exit {rc}: possible corruption (the search's checkpoint disagrees with what it finds again)"
        retry = not corrupt and rc != EXIT_MISMATCH and attempt < MAX_ATTEMPTS
        self.ledger.append("failed", unit=key, exit_code=rc, reason=reason, attempt=attempt,
                           **({"corruption": True} if corrupt else {}))
        _remove(partial)
        if retry:
            self.ledger.append("retry", unit=key, attempt=attempt + 1)
            return "retry"
        if corrupt:
            self.corruption = True
            return "corruption"
        return "failed"

    def run_launcher(self, phase: dict, fill: Sequence[dict] = ()) -> None:
        """The phase's units, up to its processes at once; and beside them the fill phases'
        matrices, one at a time, on the slots the units leave idle (module docstring, "The fill")."""
        units = phase["units"]
        keys = [f"{phase['name']}/{u['id']}" for u in units]
        default = self.plan["processes"] if phase["kind"] == "searches" else 1
        processes = phase.get("processes", default)
        arm = lambda k: units[k].get("search", units[k].get("arm", "command"))  # noqa: E731
        pending = [k for k in range(len(units)) if not self.finished(keys[k])]
        failed: set = set()
        attempts: Dict[int, int] = {}   # each unit's attempt in this start
        running: Dict[int, subprocess.Popen] = {}
        index = {u["id"]: k for k, u in enumerate(units)}
        fills = [f for f in fill if not all(self.finished(k) for k in phase_unit_keys(f))]
        pool = slot_pool.SlotPool(POOL_DIR) if fills else None
        if pool is not None:
            pool.reset()
        matrix: Optional[dict] = None   # the fill matrix running
        none = {k: 0 for k in slot_pool.KINDS}
        while True:
            startable = [k for k in pending
                         if all(self.finished(keys[index[d]]) for d in units[k].get("after", []))]
            offered, held = pool.counts() if pool is not None else (none, none)
            memory_low = False   # the memory guard held a start back in this pass
            while len(running) < processes - offered["slot"] - held["slot"]:
                seq = sum(sequence_cap.is_sequence_arm(arm(k)) for k in running) + offered["seq"] + held["seq"]
                k = sequence_cap.first_startable(startable, arm, seq)
                if k is None:
                    break
                if not self._memory_ok(keys[k], self._unit_log(keys[k])):
                    memory_low = True
                    break
                startable.remove(k)
                pending.remove(k)
                attempts[k] = attempts.get(k, 0) + 1
                running[k] = self._start_unit(phase, keys[k], units[k], attempts[k])
            if pool is not None:
                waiting = [k for k in pending if not self._blocked(k, units, index, keys, failed)]
                idle = processes - len(running) - len(waiting) - offered["slot"] - held["slot"]
                if matrix is None and fills and (running or waiting) and idle > 0 \
                        and self._memory_ok(fills[0]["name"], self._unit_log(fills[0]["name"])):
                    matrix = self._start_matrix(fills.pop(0), processes, pool)
                if matrix is not None:
                    self._offer(pool, processes, [arm(k) for k in running] + [arm(k) for k in waiting])
            if not running and matrix is None and not memory_low:
                break   # what is left waits on a failed unit
            time.sleep(POLL_S)
            for k in sorted(running):
                if running[k].poll() is None:
                    continue
                proc = running.pop(k)
                outcome = self._end_unit(phase, keys[k], units[k], proc, attempts[k])
                if outcome == "retry":   # started again, first, from its checkpoint
                    pending.insert(0, k)
                elif outcome != "finished":
                    failed.add(k)
            if matrix is not None:
                self._sweep(matrix["phase"], matrix["pending"])
                if matrix["proc"].poll() is not None:
                    self._end_matrix(matrix)   # its tokens: returned by it; any left held stay counted (fail-safe)
                    if self._retry_matrix(matrix):   # again, beside the searches or after them
                        fills.insert(0, matrix["phase"])
                    matrix = None

    def _blocked(self, k: int, units: List[dict], index: Dict[str, int], keys: List[str], failed: set) -> bool:
        """Unit k waits on a unit that failed in this start (directly or through another), so it will not
        start in it and keeps no slot."""
        todo, seen = [k], set()
        while todo:
            j = todo.pop()
            for d in units[j].get("after", []):
                i = index[d]
                if i in failed:
                    return True
                if i not in seen and not self.finished(keys[i]):
                    seen.add(i)
                    todo.append(i)
        return False

    @staticmethod
    def _offer(pool: "slot_pool.SlotPool", processes: int, kept: List[str]) -> None:
        """Offer the fill matrix the slots the searches leave: `kept` are the arms of the
        searches running and of those still to start (each keeps its slot), and every token offered or held counts.
        Offered first, then held, are counted (slot_pool), so a token claimed meanwhile is counted twice, never
        missed."""
        offered, held = pool.counts()
        pool.offer("slot", processes - len(kept) - offered["slot"] - held["slot"])
        kept_seq = sum(sequence_cap.is_sequence_arm(a) for a in kept)
        pool.offer("seq", sequence_cap.SEQUENCE_CAP - kept_seq - offered["seq"] - held["seq"])

    # -- a matrix phase ----------------------------------------------------------------------------------------
    def run_matrix(self, phase: dict) -> None:
        cells = [(c, t) for c in phase["configs"] for t in phase["training_seeds"]]
        while True:   # up to MAX_ATTEMPTS attempts in this start
            pending = [(c, t) for c, t in cells if not self.finished(f"{phase['name']}/{c}/t{t}")]
            if not pending:
                return
            self._wait_memory(phase["name"], self._unit_log(phase["name"]))
            matrix = self._start_matrix(phase, phase.get("processes", self.plan["processes"]), None)
            while matrix["proc"].poll() is None:
                self._sweep(phase, matrix["pending"])
                time.sleep(POLL_S)
            self._end_matrix(matrix)
            if not self._retry_matrix(matrix):
                return

    def _retry_matrix(self, matrix: dict) -> bool:
        """After a matrix ends with cells not finished, whether it runs again in this start (fewer than
        MAX_ATTEMPTS attempts, and an exit that is not EXIT_MISMATCH or EXIT_CORRUPTION); if so, those cells are
        cleaned as on a start and a "retry" line written. A fill matrix to run again is no longer one that ran beside
        the searches and ended (execute runs it in plan order if the searches are done)."""
        phase, rc = matrix["phase"], matrix["proc"].returncode
        name = phase["name"]
        if not matrix["pending"] or rc in (EXIT_MISMATCH, EXIT_CORRUPTION) \
                or self._matrix_attempts.get(name, 1) >= MAX_ATTEMPTS:
            return False
        for c, t in matrix["pending"]:
            key = f"{name}/{c}/t{t}"
            removed = self._clean_cell(phase, c, t)
            if removed:
                self.ledger.append("cleaned", unit=key, removed=removed)
        self._matrix_attempts[name] = self._matrix_attempts.get(name, 1) + 1
        self.ledger.append("retry", phase=name, attempt=self._matrix_attempts[name],
                           units=[f"{name}/{c}/t{t}" for c, t in matrix["pending"]])
        self._ran_beside.discard(name)
        return True

    def _start_matrix(self, phase: dict, processes: int, pool: Optional["slot_pool.SlotPool"]) -> dict:
        """Start the phase's replicate_matrix (separate from run_matrix so a fill matrix can
        start beside the searches; with a pool, on its tokens)."""
        cells = [(c, t) for c in phase["configs"] for t in phase["training_seeds"]]
        pending = [(c, t) for c, t in cells if not self.finished(f"{phase['name']}/{c}/t{t}")]
        ctx = self._ctx(phase)
        cmd = _python() + ["-m", "src.simulation.replicate_matrix", "--configs", *phase["configs"],
                           "--training-seeds", *map(str, phase["training_seeds"]), "--processes", str(processes)]
        if phase["cohort"] == "study":
            cmd += ["--world", ctx["world"], "--central-optimum", repr(ctx["c"])]
        else:
            cmd += ["--cohort", "confirmatory", "--member", phase["member"], "--store", phase["store"]]
        if ctx["f"] is not None:
            cmd += ["--strength-aerobic-fraction", repr(ctx["f"])]
        for key, flag in MATRIX_INPUTS:
            if phase.get(key):
                cmd += [flag, phase[key]]
        os.makedirs(LOGS_DIR, exist_ok=True)
        env = self.env if pool is None else dict(self.env, **{slot_pool.SLOT_POOL_ENV: pool.root})
        log = open(os.path.join(LOGS_DIR, _safe(phase["name"]) + ".out"), "a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=self._matrix_root(phase))
        self.lock.add(proc, phase["name"])
        keys = [f"{phase['name']}/{c}/t{t}" for c, t in pending]
        self.ledger.append("matrix_start", phase=phase["name"], pid=proc.pid, argv=cmd[len(_python()):],
                           pending=keys, **({"beside": phase["beside"]} if pool is not None else {}))
        self._launched.update(keys)
        if pool is not None:
            self._ran_beside.add(phase["name"])
        return {"phase": phase, "proc": proc, "pending": pending, "log": log,
                "attempt": self._matrix_attempts.setdefault(phase["name"], 1)}

    def _end_matrix(self, matrix: dict) -> None:
        phase, proc, pending = matrix["phase"], matrix["proc"], matrix["pending"]
        self._sweep(phase, pending)
        self.lock.remove(proc)
        matrix["log"].close()
        for c, t in pending:
            self.ledger.append("failed", unit=f"{phase['name']}/{c}/t{t}", exit_code=proc.returncode,
                               reason=f"the matrix exited {proc.returncode} without this cell's results",
                               attempt=matrix["attempt"])

    def _sweep(self, phase: dict, pending: List[Tuple[str, int]]) -> None:
        for c, t in list(pending):
            dirs, _, _ = self._cell_paths(phase, c, t)
            if not all(os.path.isfile(os.path.join(d, "meta.json")) for d in dirs):
                continue
            # the race-day directory is listed after this cell's meta.json is seen: its race-day, panel and
            # uncertainty files were all written before its run directory was renamed into place
            outputs = self._cell_outputs(phase, c, t, None)
            if outputs is not None:
                self.ledger.fault_point("cell_complete")   # the window's test hook (FAULT_ENV)
                self._finish(f"{phase['name']}/{c}/t{t}", outputs)
                pending.remove((c, t))

    # -- the audit re-run of one cell of a finished matrix phase ------------------------------------------
    def _audited(self, name: str) -> bool:
        return any(e.get("event") == "audit_ok" and e.get("phase") == name for e in self.ledger.entries)

    @staticmethod
    def audit_cell(phase: dict) -> Tuple[str, int]:
        """The cell AUDIT_SEED names in this phase (module docstring, "Resilience")."""
        cells = [(c, t) for c in phase["configs"] for t in phase["training_seeds"]]
        digest = hashlib.sha256(f"{AUDIT_SEED}|{phase['name']}".encode("utf-8")).hexdigest()
        return cells[int(digest, 16) % len(cells)]

    def _outputs_at(self, phase: dict, config: str, t: int, root: str) -> Dict[str, list]:
        """The cell's files under `root` (run directories and race-day files, as _cell_outputs finds them) by their
        path relative to root, each [size, sha256]; timing.json left out."""
        ctx = self._ctx(phase)
        RM = ctx["RM"]
        runs = RM.replicates_for(t)
        dirs = [os.path.join(root, RM._run_dir(config, t, r, ctx["world"], ctx["c"], ctx["member_arg"], ctx["f"]))
                for r in runs]
        prefixes = [f"{config}__{phase['member']}__{phase['cohort']}__t{t}_r{r}." for r in runs]
        files: List[str] = []
        for d in dirs:
            for base, _, names in os.walk(d):
                files += [os.path.join(base, n) for n in sorted(names)]
        files += self._race_day_files(os.path.join(root, ctx["race_day"]), prefixes)
        out: Dict[str, list] = {}
        for path in sorted(files):
            if os.path.basename(path) == "timing.json":
                continue
            size, sha = _sha256_file(path)
            out[os.path.relpath(path, root).replace(os.sep, "/")] = [size, sha]
        return out

    def _audit(self, phase: dict) -> bool:
        """Re-run AUDIT_SEED's cell of a finished matrix phase into AUDIT_DIR and compare its files byte for byte with
        the finished cell's (on disk, and as its ledger line records them). True: "audit_ok". A difference: ledger
        "audit_mismatch" and MismatchStop (EXIT_MISMATCH). False: the audit run failed MAX_ATTEMPTS times."""
        name = phase["name"]
        config, t = self.audit_cell(phase)
        key = f"{name}/{config}/t{t}"
        ctx = self._ctx(phase)
        RM = ctx["RM"]
        scratch = os.path.abspath(os.path.join(AUDIT_DIR, _safe(name)))
        log_path = self._unit_log(f"audit/{name}")
        world = RM.run_world.World(ctx["world"])
        c_opt = RM.run_world.optimum(ctx["c"])
        runs = RM.replicates_for(t)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._wait_memory(f"audit/{name}", log_path)
            _remove(scratch)
            shutil.copytree("src", os.path.join(scratch, "src"),
                            ignore=shutil.ignore_patterns("__pycache__"))   # what _code_sha256 hashes, byte for byte
            workdir = os.path.join(scratch, "work")
            RM._prepare_cell_workdir(workdir, phase.get("store"))   # the cell's profiles and store, as the matrix's
            if phase["cohort"] == "confirmatory":
                # A confirmatory cell is refused unless the
                # study runs of its configuration and t are recorded under its matrix root
                # (replicate_matrix._require_study_fingerprint); the audit's root held none, so every confirmatory
                # audit was refused. Their meta.json files, byte for byte; no other file of theirs is read
                study = os.path.dirname(RM._run_dir(config, t, 0, world, c_opt))
                for run in sorted(os.listdir(study)) if os.path.isdir(study) else []:
                    if run.startswith("r") and os.path.isfile(os.path.join(study, run, "meta.json")):
                        os.makedirs(os.path.join(scratch, study, run))
                        shutil.copyfile(os.path.join(study, run, "meta.json"),
                                        os.path.join(scratch, study, run, "meta.json"))
            cmd = _python() + ["-m", "src.simulation.replicate_matrix", "--cell", config, str(t),
                               "--replicate-list", ",".join(map(str, runs)), "--parent", str(os.getpid()),
                               "--done", "0", "--total", str(len(runs)), "--attempt", "1",
                               "--world", world.value, "--central-optimum", repr(c_opt)]
            if phase["cohort"] == "confirmatory":
                cmd += ["--cohort", "confirmatory", "--member", phase["member"], "--store", phase["store"]]
            env = dict(self.env, **{AUDIT_ENV: scratch})
            if ctx["f"] is not None:   # the f cell's settings, as the f matrix derives them
                f = RM.check_f_matrix(ctx["f"], world, c_opt, None)
                cmd += ["--strength-aerobic-fraction", repr(float(f))]
                from src.simulation import settings_override as so
                env[so.ENV_NAME] = RM.f_matrix_settings(world, c_opt, f).to_json()
            for field_name, flag in MATRIX_INPUTS:
                if phase.get(field_name):
                    cmd += [flag, phase[field_name]]
            cmd += ["--workdir", workdir, "--matrix-root", scratch]
            os.makedirs(LOGS_DIR, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                self.lock.add(proc, f"audit/{name}")
                self.ledger.append("audit_start", phase=name, unit=key, pid=proc.pid, attempt=attempt)
                rc = proc.wait()
                self.lock.remove(proc)
            audit = self._outputs_at(phase, config, t, scratch)
            whole = rc == 0 and any(k.endswith("/meta.json") for k in audit) and \
                any(k.endswith(".manifest") for k in audit)
            if not whole:
                self.ledger.append("audit_failed", phase=name, unit=key, exit_code=rc, attempt=attempt,
                                   reason="the audit run did not write the cell's results")
                continue
            def strip(o):
                return {k: v for k, v in o.items() if not k.endswith("/timing.json")}
            recorded = strip(unit_states(self.ledger.entries)[key]["outputs"])
            on_disk = self._outputs_at(phase, config, t, os.path.abspath("."))

            def digest(o):
                return hashlib.sha256(json.dumps(o, sort_keys=True).encode("utf-8")).hexdigest()
            if audit == recorded == on_disk:
                self.ledger.append("audit_ok", phase=name, unit=key, files=len(audit), outputs_sha256=digest(audit))
                _remove(scratch)
                return True
            differ = sorted(k for k in set(audit) | set(recorded) | set(on_disk)
                            if not (audit.get(k) == recorded.get(k) == on_disk.get(k)))
            self.ledger.append("audit_mismatch", phase=name, unit=key, finished_sha256=digest(recorded),
                               on_disk_sha256=digest(on_disk), audit_sha256=digest(audit), differ=differ,
                               scratch=_rel(scratch))
            raise MismatchStop(f"the audit re-run of {key} gave other bytes than the finished cell "
                               f"({len(differ)} files differ; kept at {_rel(scratch)})")
        return False

    # -- the run -----------------------------------------------------------------------------------------------
    def execute(self) -> int:
        self.verify_and_clean()
        done: set = set()
        incomplete: List[str] = []
        for phase in self.plan["phases"]:
            name = phase["name"]
            if any(a not in done for a in phase.get("after", [])):
                incomplete.append(name)
                continue
            keys = phase_unit_keys(phase)
            ran = False
            if not all(self.finished(k) for k in keys):
                if name in self._ran_beside:   # its matrix ran beside the searches in this start, and ended
                    incomplete.append(name)
                    continue
                if phase["kind"] == "matrix":
                    self.run_matrix(phase)
                else:
                    self.run_launcher(phase, [p for p in self.plan["phases"] if p.get("beside") == name])
                if not all(self.finished(k) for k in keys):
                    incomplete.append(name)
                    continue
                ran = True
            if phase["kind"] == "matrix" and not self._audited(name):   # the audit re-run
                if not self._audit(phase):
                    incomplete.append(name)
                    continue
            if ran:
                self.ledger.append("phase_finished", phase=name)
            done.add(name)
        if incomplete:
            self.ledger.append("stopped", incomplete=incomplete, **({"corruption": True} if self.corruption else {}))
            return EXIT_CORRUPTION if self.corruption else EXIT_INCOMPLETE
        self.ledger.append("done")
        return EXIT_DONE


def run(plan_path: str) -> int:
    """Start the study run, or resume it: the one command (module docstring). Returns the exit code."""
    try:
        module = _stand_in_module()
        stand_in = module.__name__ if module is not None else None
        marker = "stand-in" if stand_in else _check_marker()
        plan, plan_sha = load_plan(plan_path, stand_in is not None)
        lock = _Lock()
        lock.acquire()
    except Refused as exc:
        print(exc, flush=True)
        return EXIT_REFUSED
    ledger = Ledger(LEDGER_PATH)
    try:
        opens = [e for e in ledger.entries if e.get("event") == "open"]
        if opens:
            first = opens[0]
            # The marker is checked against the one the run is under, and another is accepted
            # only by _accept_marker_change (module docstring, "Marker change").
            for field, now in (("plan_sha256", plan_sha), ("stand_in", stand_in)):
                if first.get(field) != now:
                    print(f"refused: this ledger was opened with {field} {first.get(field)!r}, and this start has "
                          f"{now!r}; a resume runs the plan it started", flush=True)
                    return EXIT_REFUSED
            try:
                in_force = ledger_marker(ledger.entries)
            except Refused as exc:
                print(exc, flush=True)
                return EXIT_REFUSED
            if in_force != marker:
                refusal = _accept_marker_change(plan, ledger, in_force, marker, stand_in)
                if refusal is not None:
                    print(refusal, flush=True)
                    return EXIT_REFUSED
        import psutil
        if not faulthandler.is_enabled():   # this process's own native crash, to its console
            faulthandler.enable(all_threads=True)
        ledger.append("open", plan=_rel(plan_path), plan_sha256=plan_sha, stand_in=stand_in, marker_sha256=marker,
                      pid=os.getpid(), boot_time=psutil.boot_time(), unreadable=ledger.unreadable, notes=lock.notes)
        try:
            return _Run(plan, plan_path, ledger, lock, stand_in).execute()
        except MismatchStop as exc:
            print(f"stopped: {exc}", flush=True)
            return EXIT_MISMATCH
        except BaseException:   # an error or Ctrl+C: no child of this run outlives it unrecorded
            for child in list(lock.children):
                if _alive(child["pid"], child["create_time"]):
                    _kill_tree(child["pid"])
            lock.children = []
            raise
    finally:
        ledger.close()
        lock.release()


def run_unit(plan_path: str, key: str, workdir: str, partial: str) -> int:
    """A search unit's own process (the launcher starts it): in its working directory, the search, its record written
    to `partial` and made durable. The launcher ledgers and renames it."""
    module = _stand_in_module()
    plan, _ = load_plan(plan_path, module is not None)
    name, uid = key.split("/", 1)
    phase = next(p for p in plan["phases"] if p["name"] == name)
    unit = next(u for u in phase["units"] if u["id"] == uid)
    root = os.getcwd()
    os.chdir(workdir)
    search_dir = os.path.join(workdir, "search")
    checkpoint_dir = os.path.join(workdir, CHECKPOINT_DIR)   # kept by the launcher until the unit finishes
    from src.simulation import type_blind as TB
    try:
        if module is not None:
            module.search(unit, workdir, partial, root)
        elif unit["search"] in ("type_blind", "type_blind-ll"):
            from src.simulation import type_blind_simulation as TBS
            record = TBS.search_member(unit["search"], unit["member"], workdir=search_dir,
                                       checkpoint_dir=checkpoint_dir)
            TBS.write_schedule(partial, record)
            TBS.read_schedule(partial)
        elif unit["search"] == "ceiling-open":
            from src.simulation import reference_rungs_simulation as RRS
            record = RRS.search_member(unit["member"], os.path.join(root, unit["floor"]), workdir=search_dir,
                                       checkpoint_dir=checkpoint_dir)
            RRS.write_schedule(partial, record)
            RRS.read_schedule(partial)
        else:
            raise ValueError(f"{unit['search']!r} is not a rung search {SEARCHES}")
    except TB.CheckpointCorrupt as exc:   # not resumed, not retried; reported
        print(f"possible corruption: {exc}", flush=True)
        return EXIT_CORRUPTION
    _fsync_file(partial)
    return 0


def status(plan_path: str) -> int:
    """Each phase's finished units, from the ledger (reads only)."""
    module = _stand_in_module()
    plan, plan_sha = load_plan(plan_path, module is not None)
    entries, unreadable = read_ledger(LEDGER_PATH)
    states = unit_states(entries)
    print(f"ledger {LEDGER_PATH}: {len(entries)} lines counted, {unreadable} not counted; plan sha256 {plan_sha}")
    for phase in plan["phases"]:
        keys = phase_unit_keys(phase)
        n = sum(1 for k in keys if states.get(k, {}).get("event") == "finished")
        bad = [k for k in keys if states.get(k, {}).get("event") in ("failed", "damaged", "mismatch")]
        print(f"  {phase['name']:<28} {n:>4}/{len(keys)} finished" + (f"; not finished: {bad}" if bad else ""))
    last = entries[-1]["event"] if entries else None
    print(f"last line: {last}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The study run in recoverable phases: start, or resume, from the plan")
    ap.add_argument("--plan", required=True, help="the plan (JSON); the same file on every start and resume")
    ap.add_argument("--status", action="store_true", help="print each phase's finished units and exit")
    ap.add_argument("--run-unit", help=argparse.SUPPRESS)
    ap.add_argument("--workdir", help=argparse.SUPPRESS)
    ap.add_argument("--partial", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.run_unit:
        sys.exit(run_unit(args.plan, args.run_unit, args.workdir, args.partial))
    if args.status:
        sys.exit(status(args.plan))
    sys.exit(run(args.plan))
