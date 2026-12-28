"""
The study run's resilience build: checkpoints, retry, forensics, audit and the memory guard.

1. Kill and resume, byte-identical: type_blind's search (the real search and record code, a stand-in objective) crashed
   at random points (fixed seeds) in process and killed hard in a process of its own, then resumed: the same result and
   the same record bytes as the uninterrupted search. Rung 2 (ceiling-open) crashed between runners and resumed: the
   same record. Slow: the real objectives, on two runners (type_blind's value does not depend on what the process
   valued before; rung 2 resumed on the real search gives the same record).
2. Stale and corrupt checkpoints: a changed header and a flipped body byte are refused and moved aside (the search
   starts over and gives the uninterrupted result); a stored value or challenger that the search does not find again
   stops it as possible corruption.
3. Retry (the orchestrator, on a stand-in study run): a search or a matrix cell that fails once finishes with the
   uninterrupted bytes and the ledger lines; a search that fails three times is failed and blocks what comes after it;
   exit 3 and the corruption exit are not retried.
4. Faulthandler: a planted native crash leaves a Python traceback in the unit's log and in the cell's log.
5. Audit: the uninterrupted run writes audit_ok for each matrix phase; a planted difference in the audit run stops the
   orchestrator with exit 3 and an audit_mismatch line.
6. Memory guard: a stubbed low reading makes the start wait and log, starting nothing, until it rises.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time

import pytest

from src.simulation import study_orchestrator as J
from src.simulation import type_blind as TB
from src.simulation import type_blind_simulation as TBS
from tests import study_run_stand_in as SI
from tests import search_checkpoint_helper as H
from tests import test_study_orchestrator as T7

REPO_ROOT = T7.REPO_ROOT
M1, M2 = T7.M1, T7.M2
MEMBER = H.MEMBER


# ---------------------------------------------------------------------------
# 1, 2: type_blind's checkpoints
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def runners():
    return H.practice()


def _record(result: TB.SearchResult) -> bytes:
    """A search result as bytes: everything the record writes from it."""
    return json.dumps({"schedule": result.schedule.as_lists(), "value": result.value, "evaluations":
                       result.evaluations, "steps": [TB._step_record(s) for s in result.steps]},
                      sort_keys=True).encode("utf-8")


class _Crash(Exception):
    pass


class _CrashingObjective(H.StandInObjective):
    """Raises at its `at`-th value (a crash at that point: nothing after it is saved)."""

    def __init__(self, at: int):
        super().__init__("type_blind", MEMBER)
        self.at = at

    def value(self, schedule) -> float:
        if self.calls + 1 == self.at:
            raise _Crash(f"crash at value {self.at}")
        return super().value(schedule)


def _header(member: str = MEMBER) -> dict:
    return {"test": "resilience", "member": member}


def _search(runners, objective, ckpt=None):
    return TB.search(runners, objective, pool_types_of=TB.pool_types, checkpoint=ckpt)


def test_a_checkpointed_search_is_the_uninterrupted_one(runners, tmp_path):
    straight = _search(runners, H.StandInObjective("type_blind", MEMBER))
    ckpt = TB.Checkpoint(str(tmp_path / "c"), _header(), log=lambda m: None)
    again = _search(runners, H.StandInObjective("type_blind", MEMBER), ckpt)
    assert _record(again) == _record(straight)
    assert ckpt.saves == straight.evaluations + 2 * TB.WEEKS   # every value, every step
    assert sum(1 for s in straight.steps if s.accepted) >= 2   # the stand-in's search moves


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_type_blind_crash_at_random_points_then_resume(runners, tmp_path, seed):
    straight = _search(runners, H.StandInObjective("type_blind", MEMBER))
    rng = random.Random(seed)
    points = sorted(rng.sample(range(2, straight.evaluations), 2 if seed % 2 else 1))
    ckpt_dir = str(tmp_path / "c")
    logs = []
    done_before = 0
    for at in points:   # each crash resumes from the checkpoint the one before left
        objective = _CrashingObjective(at - done_before)
        with pytest.raises(_Crash):
            _search(runners, objective, TB.Checkpoint(ckpt_dir, _header(), log=logs.append))
        body = json.load(open(os.path.join(ckpt_dir, TB.CHECKPOINT_FILE), encoding="utf-8"))["body"]
        done_before = body["evaluations"] + len((body["partial"] or {}).get("values", []))
    resumed = _search(runners, H.StandInObjective("type_blind", MEMBER), TB.Checkpoint(ckpt_dir, _header(),
                                                                                       log=logs.append))
    assert _record(resumed) == _record(straight)
    assert any("resumed" in m for m in logs), logs


def _helper(out: str, ckpt: str, sleep: float, work: str) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, PYTHONDONTWRITEBYTECODE="1")
    log = open(out + ".log", "a", encoding="utf-8")
    return subprocess.Popen([sys.executable, "-B", "-m", "tests.search_checkpoint_helper", out, ckpt, str(sleep),
                             work], cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def _progress(ckpt: str) -> int:
    try:
        body = json.load(open(os.path.join(ckpt, TB.CHECKPOINT_FILE), encoding="utf-8"))["body"]
    except (OSError, ValueError):
        return 0
    return body["evaluations"] + len((body["partial"] or {}).get("values", []))


def test_type_blind_hard_kill_in_a_process_then_resume(tmp_path):
    """The search in a process of its own, killed hard (taskkill /F) when its checkpoint reaches random points (fixed
    seed), then started again: the record's bytes are the uninterrupted process's; and with no checkpoint at all, the
    same bytes (checkpointing changes nothing in the record)."""
    straight = str(tmp_path / "straight.json")
    assert _helper(straight, str(tmp_path / "c0"), 0.0, str(tmp_path / "w0")).wait(timeout=600) == 0
    bare = str(tmp_path / "bare.json")
    assert _helper(bare, "-", 0.0, str(tmp_path / "w1")).wait(timeout=600) == 0
    want = open(straight, "rb").read()
    assert open(bare, "rb").read() == want
    rng = random.Random(7)
    for case in range(3):
        out, ckpt = str(tmp_path / f"k{case}.json"), str(tmp_path / f"k{case}")
        for target in sorted(rng.sample(range(5, 300), 2)):
            proc = _helper(out, ckpt, 0.01, str(tmp_path / f"wk{case}"))
            end = time.time() + 600
            while _progress(ckpt) < target and proc.poll() is None and time.time() < end:
                time.sleep(0.01)
            assert proc.poll() is None, open(out + ".log", encoding="utf-8").read()
            subprocess.run(["taskkill", "/F", "/PID", str(proc.pid)], capture_output=True)
            proc.wait(timeout=60)
            assert not os.path.exists(out)
        assert _helper(out, ckpt, 0.0, str(tmp_path / f"wk{case}")).wait(timeout=600) == 0
        assert open(out, "rb").read() == want
        assert "resumed" in open(out + ".log", encoding="utf-8").read()


def _write_ckpt_doc(path: str, doc: dict, body_hash: bool) -> None:
    if body_hash:
        doc["body_sha256"] = TB.hashlib.sha256(TB._canonical(doc["body"])).hexdigest()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, sort_keys=True, indent=1)


def _partial_checkpoint(runners, ckpt_dir: str, at: int = 60) -> str:
    with pytest.raises(_Crash):
        _search(runners, _CrashingObjective(at), TB.Checkpoint(ckpt_dir, _header(), log=lambda m: None))
    return os.path.join(ckpt_dir, TB.CHECKPOINT_FILE)


def test_a_changed_header_is_refused_and_moved_aside(runners, tmp_path):
    straight = _search(runners, H.StandInObjective("type_blind", MEMBER))
    ckpt_dir = str(tmp_path / "c")
    path = _partial_checkpoint(runners, ckpt_dir)
    logs = []
    other = _search(runners, H.StandInObjective("type_blind", MEMBER),
                    TB.Checkpoint(ckpt_dir, _header("C350-turnover"), log=logs.append))
    assert _record(other) == _record(straight)   # started from the beginning
    aside = [n for n in os.listdir(ckpt_dir) if ".refused-" in n]
    assert len(aside) == 1, os.listdir(ckpt_dir)
    assert any("refused" in m and "header" in m for m in logs), logs
    assert os.path.exists(path)   # the new search's own checkpoint


def test_a_flipped_body_byte_is_refused_and_moved_aside(runners, tmp_path):
    straight = _search(runners, H.StandInObjective("type_blind", MEMBER))
    ckpt_dir = str(tmp_path / "c")
    path = _partial_checkpoint(runners, ckpt_dir)
    raw = open(path, "rb").read()
    i = raw.index(b'"evaluations": ') + len(b'"evaluations": ')
    flipped = raw[:i] + bytes([raw[i] ^ 0x01]) + raw[i + 1:]   # one digit's low bit
    assert flipped != raw
    open(path, "wb").write(flipped)
    logs = []
    again = _search(runners, H.StandInObjective("type_blind", MEMBER), TB.Checkpoint(ckpt_dir, _header(),
                                                                                     log=logs.append))
    assert _record(again) == _record(straight)
    assert [n for n in os.listdir(ckpt_dir) if ".refused-" in n]
    assert any("does not match its sha256" in m or "cannot be read" in m for m in logs), logs


def test_a_value_the_search_does_not_find_again_is_corruption(runners, tmp_path):
    ckpt_dir = str(tmp_path / "c")
    path = _partial_checkpoint(runners, ckpt_dir)
    doc = json.load(open(path, encoding="utf-8"))
    doc["body"]["value"] = doc["body"]["value"] + 1.0   # a consistent file (its hash re-made) with another value
    _write_ckpt_doc(path, doc, body_hash=True)
    with pytest.raises(TB.CheckpointCorrupt, match="possible corruption"):
        _search(runners, H.StandInObjective("type_blind", MEMBER), TB.Checkpoint(ckpt_dir, _header(),
                                                                                 log=lambda m: None))
    assert os.path.exists(path) and not [n for n in os.listdir(ckpt_dir) if ".refused-" in n]   # kept to inspect


def test_a_challenger_that_is_not_the_steps_is_corruption(runners, tmp_path):
    ckpt_dir = str(tmp_path / "c")
    path = _partial_checkpoint(runners, ckpt_dir, at=5)   # inside the first step: challenger values held
    doc = json.load(open(path, encoding="utf-8"))
    values = doc["body"]["partial"]["values"]
    assert values
    values[0][0] = list(reversed(values[0][0]))
    _write_ckpt_doc(path, doc, body_hash=True)
    with pytest.raises(TB.CheckpointCorrupt):
        _search(runners, H.StandInObjective("type_blind", MEMBER), TB.Checkpoint(ckpt_dir, _header(),
                                                                                 log=lambda m: None))


# ---------------------------------------------------------------------------
# 1, 2: rung 2's checkpoints (ceiling-open), a stand-in per-runner search
# ---------------------------------------------------------------------------

def _fake_search_runner(calls: list, crash_at=None):
    from src.simulation import reference_rungs as RR

    def search_runner(profile, member, start, draws, *, workdir=None):
        calls.append(profile.runner_id)
        if crash_at is not None and len(calls) == crash_at:
            raise _Crash(f"crash in runner {len(calls)}")
        v = (int(TB.hashlib.sha256((profile.runner_id + member).encode()).hexdigest()[:6], 16) % 1000) / 3.0
        picks = tuple(start)
        step = RR.OpenLoopStep(sweep=1, week=1, alternatives=tuple(t for t in RR.TYPES[:2]), accepted=None,
                               resolved_by=None, value=v)
        return RR.OpenLoopResult(picks=picks, value=v, start=tuple(start), steps=(step,), evaluations=3)
    return search_runner


def _fake_recheck(profile, member, picks, draws, *, workdir=None):
    return (int(TB.hashlib.sha256((profile.runner_id + member).encode()).hexdigest()[:6], 16) % 1000) / 3.0


def _floor():
    return TBS.ScheduleRecord(arm="type_blind", member=MEMBER, schedule=TB.Schedule.start())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ceiling_open_crash_between_runners_then_resume(runners, tmp_path, monkeypatch, seed):
    from src.simulation import reference_rungs_simulation as RRS
    profiles = H.practice(6)
    monkeypatch.setattr(RRS, "recheck_runner", _fake_recheck)
    monkeypatch.setattr(RRS, "search_runner", _fake_search_runner([]))
    straight = RRS._search_runners(MEMBER, _floor(), profiles, workdir=str(tmp_path / "w"))
    ckpt = str(tmp_path / "c")
    at = random.Random(seed).randint(2, len(profiles))
    calls = []
    monkeypatch.setattr(RRS, "search_runner", _fake_search_runner(calls, crash_at=at))
    with pytest.raises(_Crash):
        RRS._search_runners(MEMBER, _floor(), profiles, workdir=str(tmp_path / "w"), checkpoint_dir=ckpt)
    calls2 = []
    monkeypatch.setattr(RRS, "search_runner", _fake_search_runner(calls2))
    resumed = RRS._search_runners(MEMBER, _floor(), profiles, workdir=str(tmp_path / "w"), checkpoint_dir=ckpt)
    assert TB._canonical(resumed) == TB._canonical(straight)
    assert len(calls2) == len(profiles) - (at - 1)   # the runners done before the crash are not searched again


def test_ceiling_open_stale_and_corrupt_checkpoints(tmp_path, monkeypatch):
    from src.simulation import reference_rungs_simulation as RRS
    profiles = H.practice(4)
    monkeypatch.setattr(RRS, "recheck_runner", _fake_recheck)
    monkeypatch.setattr(RRS, "search_runner", _fake_search_runner([]))
    straight = RRS._search_runners(MEMBER, _floor(), profiles)
    ckpt = str(tmp_path / "c")
    monkeypatch.setattr(RRS, "search_runner", _fake_search_runner([], crash_at=3))
    with pytest.raises(_Crash):
        RRS._search_runners(MEMBER, _floor(), profiles, checkpoint_dir=ckpt)
    path = os.path.join(ckpt, TB.CHECKPOINT_FILE)
    saved = open(path, "rb").read()
    # another floor: another header, refused and moved aside; the search starts over
    other = TBS.ScheduleRecord(arm="type_blind", member=MEMBER,
                               schedule=TB.Schedule.start().with_week(1, tuple(reversed(TB.TYPES))))
    monkeypatch.setattr(RRS, "search_runner", _fake_search_runner([]))
    RRS._search_runners(MEMBER, other, profiles, checkpoint_dir=ckpt)
    assert [n for n in os.listdir(ckpt) if ".refused-" in n]
    # a last runner whose value is not found again: corruption
    open(path, "wb").write(saved)
    monkeypatch.setattr(RRS, "recheck_runner", lambda *a, **k: -1.0)
    with pytest.raises(TB.CheckpointCorrupt, match="possible corruption"):
        RRS._search_runners(MEMBER, _floor(), profiles, checkpoint_dir=ckpt)
    monkeypatch.setattr(RRS, "recheck_runner", _fake_recheck)
    assert TB._canonical(RRS._search_runners(MEMBER, _floor(), profiles, checkpoint_dir=ckpt)) == \
        TB._canonical(straight)


# ---------------------------------------------------------------------------
# 3 to 6: the orchestrator, on a stand-in study run
# ---------------------------------------------------------------------------

def _rungs_plan() -> dict:
    plan = T7._plan()
    plan["phases"] = plan["phases"][:1]
    return plan


def _one_matrix_plan() -> dict:
    plan = T7._plan()
    plan["phases"] = plan["phases"][:2]
    return plan


def _env(root: str, fail: str = "", memory: str = "") -> dict:
    env = T7._env(root)
    env[SI.FAIL_DIR_ENV] = os.path.join(root, "fail_counts")
    if fail:
        env[SI.FAIL_ENV] = fail
    if memory:
        env[J.MEMORY_STUB_ENV] = memory
    return env


def _start(root: str, fail: str = "", memory: str = "") -> subprocess.Popen:
    out = open(os.path.join(root, f"orchestrator_{time.time_ns()}.out"), "w", encoding="utf-8")
    return subprocess.Popen([sys.executable, "-B", "-m", "src.simulation.study_orchestrator", "--plan", "plan.json"],
                            cwd=root, env=_env(root, fail, memory), stdout=out, stderr=subprocess.STDOUT)


def _run(root: str, fail: str = "") -> int:
    return _start(root, fail).wait(timeout=T7.TIMEOUT_S)


def _lines(root: str, event: str) -> list:
    return [e for e in T7._ledger(root)[0] if e["event"] == event]


@pytest.fixture(scope="module")
def rungs_baseline(tmp_path_factory) -> dict:
    root = T7._make_root(str(tmp_path_factory.mktemp("resilience") / "rungs"), _rungs_plan())
    assert _run(root) == 0, T7._last_output(root)
    return {"root": root, "tree": T7._tree(root)}


@pytest.fixture(scope="module")
def matrix_baseline(tmp_path_factory) -> dict:
    root = T7._make_root(str(tmp_path_factory.mktemp("resilience") / "matrix"), _one_matrix_plan())
    assert _run(root) == 0, T7._last_output(root)
    return {"root": root, "tree": T7._tree(root)}


def test_a_search_that_fails_once_is_retried_from_its_checkpoint(rungs_baseline, tmp_path):
    root = T7._make_root(str(tmp_path / "retry"), _rungs_plan())
    unit = f"type_blind:{M1}"
    assert _run(root, fail=f"{unit}|1|die") == 0, T7._last_output(root)
    assert T7._tree(root) == rungs_baseline["tree"]
    key = f"rungs/{unit}"
    entries = [e for e in T7._ledger(root)[0] if e.get("unit") == key]
    assert [e["event"] for e in entries] == ["start", "failed", "retry", "start", "finished"], entries
    assert entries[1]["attempt"] == 1 and entries[2]["attempt"] == 2 and entries[3]["attempt"] == 2
    seen = [e for e in T7._events(root) if e["kind"] == "search_workdir" and e["unit"] == unit]
    assert [e["checkpoint_found"] for e in seen] == [False, True]   # the retry found its checkpoint
    assert seen[1]["others"] == ["data"]   # everything else in its working directory was cleaned
    assert not os.path.exists(os.path.join(root, J.WORK_DIR, J._safe(key.replace("/", "__"))))   # removed when done


def test_a_search_that_fails_three_times_is_failed_and_blocks_what_comes_after(tmp_path):
    root = T7._make_root(str(tmp_path / "three"), _rungs_plan())
    unit = f"type_blind:{M1}"
    assert _run(root, fail=f"{unit}|3|die") == J.EXIT_INCOMPLETE, T7._last_output(root)
    key = f"rungs/{unit}"
    entries = [e for e in T7._ledger(root)[0] if e.get("unit") == key]
    assert [e["event"] for e in entries] == ["start", "failed", "retry", "start", "failed", "retry", "start",
                                             "failed"], entries
    assert [e["attempt"] for e in entries if e["event"] == "failed"] == [1, 2, 3]
    starts = {e["unit"] for e in _lines(root, "start")}
    assert f"rungs/ceiling-open:{M1}" not in starts   # it comes after the failed unit
    finished = T7._finished(root)
    assert f"rungs/ceiling-open:{M2}" in finished and f"rungs/type_blind-ll:{M1}" in finished
    kept = os.path.join(root, J.WORK_DIR, J._safe(key.replace("/", "__")), J.CHECKPOINT_DIR)
    assert os.path.isdir(kept)   # a failed unit keeps its checkpoint for the next start


@pytest.mark.parametrize("how,rc", [("corrupt", 4), ("exit3", 1)])   # EXIT_CORRUPTION, EXIT_INCOMPLETE
def test_corruption_and_mismatch_exits_are_not_retried(tmp_path, how, rc):
    assert (J.EXIT_CORRUPTION, J.EXIT_INCOMPLETE) == (4, 1)
    root = T7._make_root(str(tmp_path / how), _rungs_plan())
    unit = f"type_blind:{M1}"
    assert _run(root, fail=f"{unit}|1|{how}") == rc, T7._last_output(root)
    entries = [e for e in T7._ledger(root)[0] if e.get("unit") == f"rungs/{unit}"]
    assert [e["event"] for e in entries] == ["start", "failed"], entries
    assert entries[1]["exit_code"] == (4 if how == "corrupt" else 3)
    assert bool(entries[1].get("corruption")) == (how == "corrupt")
    assert f"rungs/ceiling-open:{M1}" not in {e["unit"] for e in _lines(root, "start")}


def test_a_matrix_whose_cell_dies_once_is_retried(matrix_baseline, tmp_path):
    root = T7._make_root(str(tmp_path / "cell"), _one_matrix_plan())
    assert _run(root, fail="cell:logreg:42|1|die") == 0, T7._last_output(root)
    assert T7._tree(root) == matrix_baseline["tree"]
    key = f"study:{M1}/logreg/t42"
    failed = [e for e in _lines(root, "failed") if e["unit"] == key]
    assert len(failed) == 1 and failed[0]["attempt"] == 1
    retry = [e for e in _lines(root, "retry") if e.get("phase") == f"study:{M1}"]
    assert len(retry) == 1 and retry[0]["attempt"] == 2 and retry[0]["units"] == [key]
    assert len(_lines(root, "matrix_start")) == 2


def test_faulthandler_writes_a_native_crash_traceback(tmp_path):
    """Planted access violations: ctypes.string_at(0) in one search (ctypes turns it into OSError on
    Windows, after faulthandler's report), an uncaught one (faulthandler._read_null, exit 0xC0000005)
    in another search and in a matrix cell: each log holds faulthandler's report and the Python frames; each is
    retried and finishes."""
    root = T7._make_root(str(tmp_path / "segv"), _one_matrix_plan())
    a, b = f"type_blind:{M1}", f"type_blind-ll:{M1}"
    assert _run(root, fail=f"{a}|1|segv;{b}|1|native;cell:TFN:1042|1|native") == 0, T7._last_output(root)
    for unit in (a, b):
        log = open(os.path.join(root, J.LOGS_DIR, J._safe(f"rungs/{unit}".replace("/", "__")) + ".out"),
                   encoding="utf-8").read()
        assert "Windows fatal exception: access violation" in log, log
        assert "study_run_stand_in.py" in log and "maybe_fail" in log, log   # the Python frames
        assert f"rungs/{unit}" in T7._finished(root)
    failed = {e["unit"]: e for e in _lines(root, "failed")}
    assert failed[f"rungs/{b}"]["exit_code"] == 3221225477   # 0xC0000005
    assert failed[f"rungs/{a}"]["exit_code"] in (1, 3221225477)
    cells = os.path.join(root, "data", "replicates", "cells")
    text = "".join(open(os.path.join(cells, n), encoding="utf-8", errors="replace").read()
                   for n in os.listdir(cells) if n.endswith(".log"))
    assert "Windows fatal exception: access violation" in text and "maybe_fail" in text
    assert f"study:{M1}/TFN/t1042" in T7._finished(root)


def test_the_uninterrupted_run_audits_each_matrix_phase(matrix_baseline):
    root = matrix_baseline["root"]
    ok = _lines(root, "audit_ok")
    phase = _one_matrix_plan()["phases"][1]
    config, t = J._Run.audit_cell(phase)
    assert [(e["phase"], e["unit"]) for e in ok] == [(phase["name"], f"{phase['name']}/{config}/t{t}")]
    assert ok[0]["files"] >= 3
    audit_cells = [e for e in T7._audit_events(root) if e["kind"] == "cell_start"]
    assert len(audit_cells) == 1
    assert not os.path.exists(os.path.join(root, J.AUDIT_DIR, J._safe(phase["name"])))   # removed when equal
    names = [e["event"] for e in T7._ledger(root)[0]]
    assert names.index("audit_ok") < names.index("phase_finished", names.index("audit_start"))


def test_a_planted_audit_difference_stops_with_exit_3(tmp_path):
    root = T7._make_root(str(tmp_path / "skew"), _one_matrix_plan())
    phase = _one_matrix_plan()["phases"][1]
    config, t = J._Run.audit_cell(phase)
    assert _run(root, fail=f"audit:{config}:{t}|1|skew") == J.EXIT_MISMATCH, T7._last_output(root)
    bad = _lines(root, "audit_mismatch")
    assert len(bad) == 1 and bad[0]["unit"] == f"{phase['name']}/{config}/t{t}"
    assert bad[0]["audit_sha256"] != bad[0]["finished_sha256"] == bad[0]["on_disk_sha256"]
    assert bad[0]["differ"] and all(".json" in p or ".manifest" in p for p in bad[0]["differ"])
    assert not _lines(root, "audit_ok")
    assert os.path.isdir(os.path.join(root, bad[0]["scratch"]))   # kept to inspect
    assert not [e for e in _lines(root, "phase_finished") if e["phase"] == phase["name"]]


def test_the_memory_guard_waits_and_logs_and_starts_nothing(rungs_baseline, tmp_path):
    root = T7._make_root(str(tmp_path / "memory"), _rungs_plan())
    stub = os.path.join(root, "memory_gb.txt")
    with open(stub, "w", encoding="utf-8") as f:
        f.write("1.5")
    proc = _start(root, memory=stub)
    T7._wait_for(lambda: os.path.exists(os.path.join(root, J.LEDGER_PATH)) and _lines(root, "memory_wait"), proc,
                 timeout=120)
    time.sleep(3.0)
    assert proc.poll() is None
    assert not _lines(root, "start")   # nothing started while the reading is low
    waits = _lines(root, "memory_wait")
    assert waits[0]["available_gb"] == 1.5 and waits[0]["guard_gb"] == J.MEMORY_GUARD_GB
    log = open(os.path.join(root, J.LOGS_DIR, J._safe(waits[0]["unit"].replace("/", "__")) + ".out"),
               encoding="utf-8").read()
    assert "memory guard" in log and "waits" in log
    with open(stub, "w", encoding="utf-8") as f:
        f.write("64")
    assert proc.wait(timeout=T7.TIMEOUT_S) == 0, T7._last_output(root)
    assert T7._tree(root) == rungs_baseline["tree"]


# ---------------------------------------------------------------------------
# Slow: the real objectives, on two runners
# ---------------------------------------------------------------------------

_VALUE_SCRIPT = r'''
import sys, tempfile
from src.data_gen import profile_generator as pg
from src.simulation import type_blind as TB, type_blind_simulation as TBS
profiles = list(pg.build_practice_profiles())[:2]
obj = TBS.objective_for("type_blind", "C300-turnover", profiles, TBS.TUNING_SEEDS, tempfile.mkdtemp())
x = TB.Schedule.start().with_week(3, tuple(reversed(TB.TYPES)))
if sys.argv[1] == "after":
    obj.value(TB.Schedule.start())
print(repr(obj.value(x)))
'''


@pytest.mark.slow
def test_real_type_blind_value_does_not_depend_on_what_the_process_valued_before():
    """The premise of the resume check, on the real objective: a schedule's value in a fresh process equals its value
    in a process that valued another schedule first."""
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, PYTHONDONTWRITEBYTECODE="1")
    run = lambda mode: subprocess.run([sys.executable, "-B", "-c", _VALUE_SCRIPT, mode], cwd=REPO_ROOT, env=env,
                                      capture_output=True, text=True, timeout=1200)
    a, b = run("after"), run("fresh")
    assert a.returncode == 0 and b.returncode == 0, a.stdout + a.stderr + b.stdout + b.stderr
    assert a.stdout.strip().splitlines()[-1] == b.stdout.strip().splitlines()[-1]


@pytest.mark.slow
def test_real_ceiling_open_resume_is_byte_identical(tmp_path, monkeypatch):
    """Rung 2's real per-runner search on two study-subsample runners: crashed after the first runner and resumed
    (the real recheck), the record is the uninterrupted one's."""
    from src.simulation import reference_rungs as RR
    from src.simulation import reference_rungs_simulation as RRS
    from src.simulation import run_stores
    stores = run_stores.RunStores.study()
    ids = set(RR.subsample_ids([p.runner_id for p in stores.simulation]))
    profiles = [p for p in sorted(stores.simulation, key=lambda q: q.runner_id) if p.runner_id in ids][:2]
    straight = RRS._search_runners(MEMBER, _floor(), profiles, workdir=str(tmp_path / "w"))
    real = RRS.search_runner
    calls = []

    def crashing(profile, member, start, draws, *, workdir=None):
        calls.append(profile.runner_id)
        if len(calls) == 2:
            raise _Crash("after the first runner")
        return real(profile, member, start, draws, workdir=workdir)

    monkeypatch.setattr(RRS, "search_runner", crashing)
    ckpt = str(tmp_path / "c")
    with pytest.raises(_Crash):
        RRS._search_runners(MEMBER, _floor(), profiles, workdir=str(tmp_path / "w"), checkpoint_dir=ckpt)
    monkeypatch.setattr(RRS, "search_runner", real)
    resumed = RRS._search_runners(MEMBER, _floor(), profiles, workdir=str(tmp_path / "w"), checkpoint_dir=ckpt)
    assert TB._canonical(resumed) == TB._canonical(straight)
