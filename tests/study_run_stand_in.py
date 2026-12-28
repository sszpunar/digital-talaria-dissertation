"""
The stand-in study run for tests/test_study_orchestrator.py.

Three stand-ins, each writing where the real thing writes and depending only on its unit's inputs, so an
uninterrupted run and a killed-and-resumed run must give the same bytes:

  - search(unit, workdir, partial, root): a rung search, run in the orchestrator's unit process (the orchestrator
    calls it when STUDY_ORCHESTRATOR_STAND_IN names this module). It claims its working directory (a marker holding
    its pid: a live other holder is a collision, raised), writes a state file there, waits, then writes its record to
    `partial` in two halves with a wait between (so a kill can land mid-write). A ceiling-open search reads its floor
    schedule and records the floor file's sha256 (rung 2 depends on rung 1).
  - install(M): a matrix cell (replicate_matrix installs it when REPLICATE_MATRIX_STAND_IN names this module). It is
    the stand-in arm of tests/matrix_stand_in.py, with two changes: its race-day file is written under the
    real canonical name `<arm>__<member>__<cohort>__t<t>_r<r>.json` with a `.manifest` written last through a
    temporary name (as estimand.write_runner_file does), and its bytes fold in the sha256 of the member's searched
    schedule for the configurations that read one (type_blind, type_blind-ll, ceiling-open, ceiling-closed), read
    from the directories the matrix's environment names; a missing schedule is refused, as the real cell refuses it.
  - `python -m tests.study_run_stand_in analyze --race-day-dir D --schedules S --out O`: an analysis call. It lists
    every race-day file and every schedule with its sha256 and writes them to O, created exclusively (as
    headline.write_table), in two halves with a wait between.

Events: every process writes its own file under the directory STUDY_STAND_IN_EVENTS_DIR names (one writer per file,
so no line is lost to a concurrent append), one JSON line per event: kind, pid, time.time() and
fields. read_events(directory) merges them. STUDY_STAND_IN_SEARCH_SLEEP (seconds, default 1.0) is each search and
analysis wait; the matrix cell's waits are matrix_stand_in's STAND_IN_SLEEP.

For tests/test_study_run_resilience.py, added:
  - An event written in an audit re-run's cell (study_orchestrator.AUDIT_ENV set) carries "audit": true, so a test
    can tell the orchestrator's audit runs from the run's own.
  - Planted failures, STUDY_STAND_IN_FAIL = "<target>|<times>|<how>" items joined by ";", counted per target in the
    directory STUDY_STAND_IN_FAIL_DIR names: the target's first <times> attempts fail by <how>: "die" (os._exit(9)),
    "segv" (a native access violation, ctypes.string_at(0)), "corrupt" (type_blind.CheckpointCorrupt), "exit3"
    (exit 3), "native" (faulthandler._read_null(): an access violation nothing catches), or for an audit cell "skew"
    (its race-day file gets one more field). A target is a search unit's id,
    "cell:<config>:<t>" (a matrix cell) or "audit:<config>:<t>" (an audit re-run's cell).
  - A search keeps a file in its checkpoint directory (`checkpoint/stand_in.json`, its attempts so far) and writes a
    "search_workdir" event at its start: whether that file was there, and what else its working directory held.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import List, Optional

EVENTS_DIR_ENV = "STUDY_STAND_IN_EVENTS_DIR"
SEARCH_SLEEP_ENV = "STUDY_STAND_IN_SEARCH_SLEEP"
FAIL_ENV = "STUDY_STAND_IN_FAIL"            # planted failures (module docstring)
FAIL_DIR_ENV = "STUDY_STAND_IN_FAIL_DIR"
AUDIT_ENV = "STUDY_ORCHESTRATOR_AUDIT_RUN"  # study_orchestrator.AUDIT_ENV
SCHEDULE_READERS = {"type_blind": "TYPE_BLIND_SCHEDULES_ENV", "type_blind-ll": "TYPE_BLIND_LL_SCHEDULES_ENV",
                    "ceiling-open": "RUNG_SCHEDULES_ENV", "ceiling-closed": "RUNG_SCHEDULES_ENV"}
_EVENTS_FILE: Optional[str] = None


def event(kind: str, **fields) -> None:
    """One line in this process's own events file."""
    global _EVENTS_FILE
    directory = os.environ.get(EVENTS_DIR_ENV)
    if not directory:
        return
    if _EVENTS_FILE is None:
        os.makedirs(directory, exist_ok=True)
        _EVENTS_FILE = os.path.join(directory, f"{os.getpid()}-{time.time_ns()}.jsonl")
    if os.environ.get(AUDIT_ENV):   # an audit re-run's cell
        fields = {**fields, "audit": True}
    line = json.dumps({"kind": kind, "pid": os.getpid(), "time": time.time(), **fields}, sort_keys=True)
    with open(_EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_events(directory: str) -> List[dict]:
    out: List[dict] = []
    if not os.path.isdir(directory):
        return out
    for name in sorted(os.listdir(directory)):
        with open(os.path.join(directory, name), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:   # a line cut by a kill
                        pass
    return sorted(out, key=lambda e: e["time"])


def _sleep() -> None:
    time.sleep(float(os.environ.get(SEARCH_SLEEP_ENV, "1.0")))


def _attempt(target: str) -> int:
    """This attempt's number for a planted failure's target (counted in FAIL_DIR_ENV's directory)."""
    directory = os.environ[FAIL_DIR_ENV]
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, _digest("attempts", target)[:16] + ".count")
    n = 1
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            n = int(f.read().strip() or 0) + 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(n))
        f.flush()
        os.fsync(f.fileno())
    return n


def maybe_fail(target: str) -> Optional[str]:
    """A planted failure (module docstring); returns "skew" for a skew, else None (or does not return)."""
    spec = os.environ.get(FAIL_ENV)
    if not spec:
        return None
    for item in spec.split(";"):
        tgt, times, how = item.split("|")
        if tgt != target:
            continue
        n = _attempt(target)
        if n > int(times):
            return None
        event("planted_fail", target=target, attempt=n, how=how)
        if how == "die":
            os._exit(9)
        if how == "segv":   # on Windows ctypes turns the access violation into OSError after
            import ctypes   # faulthandler has written its report (the process exits 1)
            ctypes.string_at(0)
        if how == "native":   # a NULL read in C code that nothing catches: the process dies 0xC0000005, as the study run's
            import faulthandler
            faulthandler._read_null()
        if how == "corrupt":
            from src.simulation import type_blind as TB
            raise TB.CheckpointCorrupt(f"planted: {target}, attempt {n}")
        if how == "exit3":
            sys.exit(3)
        if how == "skew":
            return "skew"
        raise ValueError(f"{FAIL_ENV}: unknown failure {how!r}")
    return None


def _digest(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write_in_halves(path: str, data: bytes, mode: str, tag: str) -> None:
    half = len(data) // 2
    with open(path, mode) as f:
        f.write(data[:half])
        f.flush()
        os.fsync(f.fileno())
        event(f"{tag}_half", path=os.path.normcase(os.path.abspath(path)))
        _sleep()
        f.write(data[half:])
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# The rung search
# ---------------------------------------------------------------------------

def search(unit: dict, workdir: str, partial: str, root: str) -> None:
    """A stand-in rung search (module docstring). Called with the working directory already the unit's own."""
    uid = unit["id"]
    event("search_start", unit=uid, cwd=os.path.normcase(os.getcwd()))
    kept = os.path.join(workdir, "checkpoint", "stand_in.json")
    attempts = 0
    if os.path.exists(kept):
        with open(kept, encoding="utf-8") as f:
            attempts = json.load(f)["attempts"]
    event("search_workdir", unit=uid, checkpoint_found=os.path.exists(kept),
          others=sorted(n for n in os.listdir(workdir) if n != "checkpoint"))
    os.makedirs(os.path.dirname(kept), exist_ok=True)
    with open(kept, "w", encoding="utf-8") as f:
        json.dump({"attempts": attempts + 1}, f)
    marker = os.path.join(workdir, "_owner.pid")
    if os.path.exists(marker):
        with open(marker, encoding="utf-8") as f:
            held = int(f.read().strip() or 0)
        if held and held != os.getpid():
            try:
                import psutil
                alive = psutil.pid_exists(held)
            except ImportError:
                alive = True
            if alive:
                event("collision", unit=uid, held_by=held)
                raise RuntimeError(f"collision: {workdir} is in use by process {held}")
    with open(marker, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    state = os.path.join(workdir, "search", "state.json")
    os.makedirs(os.path.dirname(state), exist_ok=True)
    with open(state, "w", encoding="utf-8") as f:
        json.dump({"unit": uid, "pid": os.getpid()}, f)
    _sleep()
    maybe_fail(uid)
    record = {"schema": "talaria-stand-in-schedule", "id": uid, "search": unit["search"],
              "member": unit.get("member"), "schedule": _digest("schedule", unit["search"], unit.get("member"))}
    if unit.get("floor"):
        record["floor_sha256"] = _sha256_file(os.path.join(root, unit["floor"]))
    data = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_in_halves(partial, data, "wb", "search")
    event("search_end", unit=uid)


# ---------------------------------------------------------------------------
# The matrix cell
# ---------------------------------------------------------------------------

def install(M) -> None:
    """Called in a matrix cell process with the matrix module (replicate_matrix._install_stand_in)."""
    from tests import matrix_stand_in as SI
    from src.evaluation import estimand as E

    def si_event(kind: str, **fields) -> None:   # the stand-in arm's events, into this process's own file
        event(f"cell_{kind}", **fields)

    SI._event = si_event
    original = SI.StandInArm.simulate

    def simulate(self, r: int, fault=None) -> None:
        how = maybe_fail(("audit" if os.environ.get(AUDIT_ENV) else "cell") + f":{self.config}:{self.t}")
        original(self, r, fault)
        os.remove(self.sim.race_day_file)   # matrix_stand_in's name; the canonical one below
        member = E.member_of(self.world.value, float(self.central_optimum_au_per_day))
        cohort = "study" if getattr(self, "member", None) is None else "confirmatory"
        schedule = None
        if self.config in SCHEDULE_READERS:
            directory = os.environ.get(getattr(M, SCHEDULE_READERS[self.config]))
            path = os.path.join(directory or "", f"{member}.json")
            if not directory or not os.path.isfile(path):
                raise RuntimeError(f"refused: no searched schedule for {self.config} {member} at {path}")
            schedule = _sha256_file(path)
        from src.simulation import race_day_record
        directory = race_day_record.write.__kwdefaults__["directory"]
        os.makedirs(directory, exist_ok=True)
        stem = f"{self.config}__{member}__{cohort}__t{self.t}_r{r}"
        fields = {"config": self.config, "member": member, "cohort": cohort, "t": self.t, "r": r,
                  "schedule_sha256": schedule, "rows": _digest("race_day", self.config, self.t, r, schedule)}
        if how == "skew":   # a planted difference in an audit re-run
            fields["skew"] = True
        data = json.dumps(fields, sort_keys=True).encode("utf-8")
        path = os.path.join(directory, stem + ".json")
        manifest = os.path.join(directory, stem + ".manifest")
        if os.path.exists(manifest):
            os.remove(manifest)
        with open(path, "wb") as f:
            f.write(data)
        with open(manifest + ".tmp", "wb") as f:
            f.write((json.dumps({"file_sha256": hashlib.sha256(data).hexdigest()}) + "\n").encode("utf-8"))
        os.replace(manifest + ".tmp", manifest)
        self.sim.race_day_file = path

    SI.StandInArm.simulate = simulate
    SI.install(M)
    write_run = M._write_run

    def _write_run(arm, r, cell, timing, check=None):
        meta = write_run(arm, r, cell, timing, check=check)
        event("run_final", config=arm.config, t=arm.t, r=r, world=arm.world.value,
              c=float(arm.central_optimum_au_per_day))
        return meta

    M._write_run = _write_run


# ---------------------------------------------------------------------------
# The analysis call
# ---------------------------------------------------------------------------

def analyze(race_day_dir: str, schedules: str, out: str) -> int:
    event("analyze_start", out=os.path.normcase(os.path.abspath(out)))
    table = {"race_day": {}, "schedules": {}}
    for name in sorted(os.listdir(race_day_dir)):
        path = os.path.join(race_day_dir, name)
        if os.path.isfile(path):
            table["race_day"][name] = _sha256_file(path)
    for d, _, files in sorted(os.walk(schedules)):
        for name in sorted(files):
            path = os.path.join(d, name)
            table["schedules"][os.path.relpath(path, schedules).replace("\\", "/")] = _sha256_file(path)
    data = (json.dumps(table, indent=1, sort_keys=True) + "\n").encode("utf-8")
    _write_in_halves(out, data, "xb", "analyze")
    event("analyze_end", out=os.path.normcase(os.path.abspath(out)))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--race-day-dir", required=True)
    a.add_argument("--schedules", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.exit(analyze(args.race_day_dir, args.schedules, args.out))
