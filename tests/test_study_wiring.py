"""The study run's wiring checks.

- A child process of the orchestrator never inherits the tuning selection, the schedule directories or the token
  pool from the shell that started the study run; only the plan's flags set them.
- The matrix refuses a searched schedule whose provenance (world, C, the declared seeds, the cohort, the source hash
  now) is not the cell's.
- headline and descriptive refuse to read a race-day directory holding a file that the run's ledger does not
  record as an output of a finished unit, at the size and sha256 it recorded.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from src.data_gen import log_provenance
from src.evaluation import estimand as E
from src.evaluation import headline as H
from src.simulation import study_orchestrator as J
from src.simulation import reference_rungs as RR
from src.simulation import reference_rungs_simulation as rrs
from src.simulation import replicate_matrix as RM
from src.simulation import slot_pool as SP
from src.simulation import type_blind as TB
from src.simulation import type_blind_simulation as tbs
from src.tuning import tuning_harness

MEMBER = "C350-monotone"
WORLD, C = E.member_world_and_c(MEMBER)
OTHER_WORLD = "turnover" if WORLD == "monotone" else "monotone"


# ---------------------------------------------------------------------------------------------------------------
# The child environment
# ---------------------------------------------------------------------------------------------------------------

INHERITABLE = (tuning_harness.SELECTION_ENV, RM.TYPE_BLIND_SCHEDULES_ENV, RM.TYPE_BLIND_LL_SCHEDULES_ENV,
               RM.RUNG_SCHEDULES_ENV, SP.SLOT_POOL_ENV)


@pytest.mark.parametrize("stand_in", [None, "tests.matrix_stand_in"])
def test_a_child_does_not_inherit_the_shells_selection_schedules_or_tokens(stand_in, monkeypatch, tmp_path):
    for k in INHERITABLE:
        monkeypatch.setenv(k, str(tmp_path / k))
    env = J._child_env(stand_in)
    assert [k for k in INHERITABLE if k in env] == []
    assert env.get("PATH") == os.environ.get("PATH")          # the rest of the shell's environment is kept


# ---------------------------------------------------------------------------------------------------------------
# Schedule provenance
# ---------------------------------------------------------------------------------------------------------------

def tb_provenance(member: str) -> dict:
    """The provenance a type_blind (or type_blind-ll) search record for `member` carries; for fixtures."""
    world, c = E.member_world_and_c(member)
    return {"world": world, "central_optimum_au_per_day": c,
            "draws": {"k": tbs.K_DRAWS, "replicate_seeds": list(tbs.TUNING_SEEDS)},
            "cohort": {"name": "practice"}, "sources_sha256": log_provenance.generator_sha256(tbs.__file__)}


def rung_provenance(member: str) -> dict:
    """The provenance rung 2's search record for `member` carries; for fixtures."""
    world, c = E.member_world_and_c(member)
    return {"world": world, "central_optimum_au_per_day": c,
            "draws": {"k": RR.K_DRAWS, "replicate_seeds": list(RR.OPEN_LOOP_SEEDS)},
            "cohort": {"name": "study"}, "sources_sha256": log_provenance.generator_sha256(rrs.__file__)}


def _tb_record(arm: str = "type_blind", **over) -> dict:
    sched = TB.Schedule.start()
    rec = {"schema": tbs.SCHEDULE_SCHEMA, "schema_version": tbs.SCHEDULE_SCHEMA_VERSION, "arm": arm,
           "member": MEMBER, "objective": tbs.ARMS[arm]["objective"], "schedule": sched.as_lists(),
           "schedule_sha256": sched.sha256, **tb_provenance(MEMBER)}
    rec.update(over)
    return rec


def _rung_record(floor_sha: str, **over) -> dict:
    t0 = next(t for t in RR.TYPES if t != RR.REST)
    rec = rrs.schedule_record(
        RR.RungSchedule.of(MEMBER, {"R0": [t0] * RR.WEEKS}), rung=RR.OPEN, floor_schedule_sha256=floor_sha,
        **rung_provenance(MEMBER))
    rec.update(over)
    return rec


def _mismatches(seeds) -> list:
    other_c = next(c for c in (300.0, 350.0, 400.0) if c != C)
    changed = list(seeds[:-1]) + [int(seeds[-1]) + 1]
    return [("world", OTHER_WORLD), ("central_optimum_au_per_day", other_c),
            ("draws", {"k": len(seeds), "replicate_seeds": changed}), ("sources_sha256", "0" * 64)]


@pytest.fixture
def tb_dir(tmp_path, monkeypatch):
    d = tmp_path / "tb"
    monkeypatch.setenv(RM.TYPE_BLIND_SCHEDULES_ENV, str(d))
    return d


def test_a_type_blind_schedule_searched_for_the_cell_is_read(tb_dir):
    tbs.write_schedule(str(tb_dir / f"{MEMBER}.json"), _tb_record())
    record, meta = RM.type_blind_schedule(WORLD, C)
    assert record.member == MEMBER and meta["member"] == MEMBER


@pytest.mark.parametrize("field,value", _mismatches(tbs.TUNING_SEEDS) + [("cohort", {"name": "study"})],
                         ids=lambda v: v if isinstance(v, str) and len(v) < 30 else None)
def test_a_type_blind_schedule_of_other_provenance_is_refused(field, value, tb_dir):
    tbs.write_schedule(str(tb_dir / f"{MEMBER}.json"), _tb_record(**{field: value}))
    with pytest.raises(RM.ScheduleRefused, match="provenance"):
        RM.type_blind_schedule(WORLD, C)


@pytest.fixture
def rung_dirs(tb_dir, tmp_path, monkeypatch):
    tbs.write_schedule(str(tb_dir / f"{MEMBER}.json"), _tb_record())
    d = tmp_path / "rungs"
    monkeypatch.setenv(RM.RUNG_SCHEDULES_ENV, str(d))
    return d, TB.Schedule.start().sha256


def test_a_rung_schedule_searched_for_the_cell_is_read(rung_dirs):
    d, floor_sha = rung_dirs
    rrs.write_schedule(str(d / f"{MEMBER}.json"), _rung_record(floor_sha))
    schedule, meta = RM.rung_schedule("ceiling-open", WORLD, C)
    assert schedule.member == MEMBER and meta["rung"] == "ceiling-open"


@pytest.mark.parametrize("field,value", _mismatches(RR.OPEN_LOOP_SEEDS) + [("cohort", {"name": "practice"})],
                         ids=lambda v: v if isinstance(v, str) and len(v) < 30 else None)
def test_a_rung_schedule_of_other_provenance_is_refused(field, value, rung_dirs):
    d, floor_sha = rung_dirs
    rrs.write_schedule(str(d / f"{MEMBER}.json"), _rung_record(floor_sha, **{field: value}))
    with pytest.raises(RM.ScheduleRefused, match="provenance"):
        RM.rung_schedule("ceiling-open", WORLD, C)


# ---------------------------------------------------------------------------------------------------------------
# The ledger check
# ---------------------------------------------------------------------------------------------------------------

def _sha(path: Path) -> list:
    data = path.read_bytes()
    return [len(data), hashlib.sha256(data).hexdigest()]


def write_ledger(ledger: Path, units: dict) -> None:
    """A stand-in run ledger: for each unit, a finished line whose outputs are the given files (paths relative to
    the directory holding data/, as the orchestrator records them)."""
    root = ledger.resolve().parents[2]
    led = J.Ledger(str(ledger))
    for unit, files in units.items():
        led.append("start", unit=unit, pid=0)
        led.append("finished", unit=unit, outputs={os.path.relpath(f.resolve(), root).replace(os.sep, "/"): _sha(f)
                                                   for f in files})
    led.close()


def ledger_for(directory: Path, ledger: Path) -> Path:
    """A stand-in ledger recording every file under `directory` as one finished unit's outputs."""
    write_ledger(ledger, {"study:stand-in/all/t0": sorted(p for p in Path(directory).rglob("*") if p.is_file())})
    return ledger


@pytest.fixture
def race_day(tmp_path):
    d = tmp_path / "data" / "race_day"
    (d / "f_0.25").mkdir(parents=True)
    for name in ("a__M__study__t1_r1.json", "a__M__study__t1_r1.manifest", "b__M__study__t1_r1.json",
                 "f_0.25/a__M__study__t1_r1.json"):
        (d / name).write_text(name, encoding="utf-8")
    return d, tmp_path / "data" / "study_run" / "ledger.jsonl"


def test_outputs_without_a_ledger_are_refused(race_day):
    d, ledger = race_day
    with pytest.raises(H.HeadlineRefused, match="ledger"):
        H.check_ledgered(d, ledger)


def test_outputs_with_a_partial_ledger_are_refused(race_day):
    d, ledger = race_day
    files = sorted(p for p in d.rglob("*") if p.is_file())
    write_ledger(ledger, {"study:M/a/t1": files[:2]})
    with pytest.raises(H.HeadlineRefused, match="not ledgered"):
        H.check_ledgered(d, ledger)


def test_a_unit_last_recorded_damaged_does_not_vouch_for_its_files(race_day):
    d, ledger = race_day
    ledger_for(d, ledger)
    led = J.Ledger(str(ledger))
    led.append("damaged", unit="study:stand-in/all/t0", problems=["stand-in"])   # its last state is not finished
    led.close()
    with pytest.raises(H.HeadlineRefused, match="not ledgered"):
        H.check_ledgered(d, ledger)


def test_a_file_changed_after_its_unit_finished_is_refused(race_day):
    d, ledger = race_day
    ledger_for(d, ledger)
    (d / "b__M__study__t1_r1.json").write_text("other bytes", encoding="utf-8")
    with pytest.raises(H.HeadlineRefused, match="differ"):
        H.check_ledgered(d, ledger)


def test_outputs_with_a_complete_ledger_are_read(race_day):
    d, ledger = race_day
    ledger_for(d, ledger)
    assert H.check_ledgered(d, ledger) == 4


def test_headline_and_descriptive_refuse_before_reading_without_the_ledger(tmp_path, monkeypatch):
    """The entries call the check after the marker and the lists, before any race-day file is read."""
    from src.evaluation import descriptive as D
    d = tmp_path / "data" / "race_day"
    d.mkdir(parents=True)
    (d / "x.json").write_text("{}", encoding="utf-8")
    read = []
    monkeypatch.setattr(H, "headline", lambda *a, **k: read.append("headline"))
    monkeypatch.setattr(D, "descriptive", lambda *a, **k: read.append("descriptive"))
    for module in (H, D):
        monkeypatch.setattr(module.A, "check_code_marker", lambda marker: "0" * 64)
    monkeypatch.setattr(H, "check_marker_names_code", lambda marker, sha: None)
    monkeypatch.setattr(D, "check_code_named", lambda marker, sha: ())
    monkeypatch.setattr(H, "read_frozen_acceptance_result", lambda path, sha: ({}, "0" * 64))
    monkeypatch.setattr(H, "headline_family", lambda doc: ((), ()))
    monkeypatch.setattr(H, "class_lists_from_file", lambda filing, sha: (None, {}))
    monkeypatch.setattr(D, "full_cohort_arms", lambda classes, doc: ())
    missing = tmp_path / "data" / "study_run" / "ledger.jsonl"
    with pytest.raises(H.HeadlineRefused, match="ledger"):
        H.run(d, ledger=missing)
    with pytest.raises(D.DescriptiveRefused, match="ledger"):
        D.run(d, ledger=missing)
    assert read == []
