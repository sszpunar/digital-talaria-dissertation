"""
test_study_calendar.py: no study run reads the calendar date.

The reaches of the calendar date under src/: WearableSimulator.generate's `record_date or date.today()`
(src/data_gen/wearable_data.py), build_simulation_checkin's `checkin_date or _date.today().isoformat()` and
ContraindicationEngine._build_record's `datetime.utcnow()` (src/models/tfn/contraindication_engine.py), and the
replicate matrix's `_now()` (`datetime.now()`, its progress log, lock and timing.json, which no selection, log,
reading or digest reads). The study path passes the simulated day's date (wearable_data.simulated_date:
performance_log.SIMULATION_EPOCH, 2000-01-03, a Monday, plus the simulated day index, the calendar
PerformanceLog.created_at already uses), and a caller outside it keeps today's date.

  - The week loop of every live configuration (the leak harness, its own date pin fixed_calendar switched off)
    and every training-log generator (the study's prepare(), stopped after the logs) run with every reach raising.
  - One cell (TFN, monotone, C 350, t 3042, r 45), run by the matrix's own _Arm in two fresh processes with the
    calendar pinned to 2009-11-23 and to 2009-12-09: every file it writes, its training fingerprint and the records
    it builds (wearable records and check-ins, which hold the date) are equal.
"""
from __future__ import annotations

import contextlib
import copy
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import leak_harness as LH

ROOT = Path(__file__).resolve().parents[1]
N_RUNNERS = 12          # the harness needs a pool of more than 5 neighbors (as test_wall_clock)
PINNED_DAYS = ("2009-11-23", "2009-12-09")


class CalendarRead(AssertionError):
    """A study run read the calendar date."""


@contextlib.contextmanager
def calendar_raises():
    """Every reach of the calendar date found under src/ raises CalendarRead: the name `date` in wearable_data
    (`date.today()`), the name `date` in the datetime module (build_simulation_checkin's function-local
    `from datetime import date as _date`), the name `datetime` in contraindication_engine (`datetime.utcnow()`) and
    in replicate_matrix (`datetime.now()`)."""
    from src.data_gen import wearable_data as wd
    from src.models.tfn import contraindication_engine as ce
    from src.simulation import replicate_matrix as M
    real_date, real_datetime = datetime.date, datetime.datetime

    class NoToday(real_date):
        @classmethod
        def today(cls):
            raise CalendarRead("date.today() was read")

    class NoNow(real_datetime):
        @classmethod
        def now(cls, tz=None):
            raise CalendarRead("datetime.now() was read")

        @classmethod
        def utcnow(cls):
            raise CalendarRead("datetime.utcnow() was read")

        @classmethod
        def today(cls):
            raise CalendarRead("datetime.today() was read")

    assert wd.date is real_date and ce.datetime is real_datetime and M.datetime is real_datetime
    wd.date, datetime.date, ce.datetime, M.datetime = NoToday, NoToday, NoNow, NoNow
    try:
        yield
    finally:
        wd.date, datetime.date, ce.datetime, M.datetime = real_date, real_date, real_datetime, real_datetime


@contextlib.contextmanager
def _no_date_pin():
    yield None


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("calendar_H"))
    return P, LH.gen_logs(P, d), LH.Harness(P, P, d)


def test_simulated_date_is_the_simulation_epoch_plus_the_day_index():
    from src.data_gen.performance_log import SIMULATION_EPOCH, simulated_timestamp
    from src.data_gen.wearable_data import simulated_date
    assert simulated_date(1, 1) == datetime.date(2000, 1, 3) == SIMULATION_EPOCH.date()
    assert simulated_date(1, 1).weekday() == 0, "the epoch is a Monday"
    for w in range(1, 21):
        for d in range(1, 8):
            got = simulated_date(w, d)
            assert type(got) is datetime.date
            assert got.isoformat() == simulated_timestamp(w, d)[:10]
            assert (got - simulated_date(1, 1)).days == 7 * (w - 1) + d - 1


def test_control_the_raising_clock_is_live_and_a_caller_outside_the_study_path_keeps_todays_date(test_cohort):
    from src.data_gen.wearable_data import WearableSimulator
    from src.models.tfn import contraindication_engine as ce
    p = test_cohort[0]
    with calendar_raises():
        with pytest.raises(CalendarRead):
            WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1)
        with pytest.raises(CalendarRead):
            ce.build_simulation_checkin(p, LH.READ_WEEK, 1)
        with pytest.raises(CalendarRead):
            ce.ContraindicationEngine()._build_record(
                ce.build_simulation_checkin(p, LH.READ_WEEK, 1, checkin_date="2000-01-03"),
                ce.UNKNOWN_INPUT_RULE, "x")
    assert type(datetime.date.today()) is datetime.date, "the clock was not restored"
    with LH.moved_clock(0):
        a = LH.calendar_seen(p)
    with LH.moved_clock(1):
        b = LH.calendar_seen(p)
    assert b[0] == datetime.date.fromordinal(a[0].toordinal() + 1), "a caller passing no date no longer gets today"
    assert all(x != y for x, y in zip(a[1], b[1])), "a check-in built with no date no longer gets today"


@pytest.mark.parametrize("config", LH.live_configs())
def test_no_study_week_loop_reads_the_calendar(world, config, monkeypatch):
    P, H, A = world
    monkeypatch.setattr(LH, "fixed_calendar", _no_date_pin)   # the harness's date pin off: the drivers' own dates
    with calendar_raises(), LH.selections() as sel:
        A.run(config, P, H)
    assert len(sel) == len(P), f"{config}: the week loop did not select for every runner"


# The training-log generators, each reached by its arm's own entry as the matrix calls it: (module, class, entry).
# Every TFN_LABELS configuration and TFN-replicate share TFN's.
GENERATORS = {
    "logreg":             ("src.simulation.logreg_simulation", "LogRegSimulation", "prepare"),
    "xgb":                ("src.simulation.xgb_simulation", "XGBSimulation", "prepare"),
    "sasrec":             ("src.simulation.sasrec_simulation", "SASRecSimulation", "prepare"),
    "transformer":        ("src.simulation.transformer_simulation", "TransformerSimulation", "prepare"),
    "xgb-fixed":          ("src.simulation.xgb_fixed_simulation", "XGBFixedSimulation", "prepare"),
    "logreg-interaction": ("src.simulation.logreg_interaction_simulation", "LogRegInteractionSimulation", "prepare"),
    "TFN":                ("src.simulation.tfn_simulation", "TFNSimulation", "prepare"),
    "TFN-no-fitness":     ("src.simulation.tfn_no_fitness_simulation", "TFNNoFitnessSimulation", "prepare"),
    "TFN-no-constraint":  ("src.simulation.tfn_no_constraint_simulation", "TFNNoConstraintSimulation", "prepare"),
    "TFN-no-physio":      ("src.simulation.tfn_no_physio_simulation", "TFNNoPhysioSimulation", "prepare"),
    "two_tower":          ("src.training.two_tower_pretrain", "TwoTowerPretrain", "run"),
}


class _StopAfterLogs(Exception):
    pass


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    from tests import run_stores_harness as H
    root = tmp_path_factory.mktemp("calendar_S")
    H.build_study_store(str(root))
    return str(root)


@pytest.mark.slow
@pytest.mark.parametrize("arm", sorted(GENERATORS))
def test_no_training_log_generator_reads_the_calendar(arm, study, tmp_path, monkeypatch):
    import importlib
    import io
    import shutil
    from src.data_gen.log_store import LogStore
    from src.simulation import run_world
    os.makedirs(tmp_path / "data" / "profiles")
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(os.path.join(study, "data", "profiles", f), tmp_path / "data" / "profiles" / f)
    monkeypatch.chdir(tmp_path)
    mod_name, cls_name, entry = GENERATORS[arm]
    module = importlib.import_module(mod_name)
    caught = {}
    if arm == "two_tower":
        real = module._generate_training_logs

        def wrapped(training, *a, **k):
            real(training, *a, **k)
            caught["dir"] = module.TRAINING_DIR
            raise _StopAfterLogs
        monkeypatch.setattr(module, "_generate_training_logs", wrapped)
    else:
        cls = getattr(module, cls_name)
        real = cls._generate_training_logs

        def wrapped(self, training, *a, **k):
            real(self, training, *a, **k)
            caught["dir"] = getattr(module, "TRAINING_DIR", None) or getattr(module, "TRAINING_LOG_DIR")
            raise _StopAfterLogs
        monkeypatch.setattr(cls, "_generate_training_logs", wrapped)
    obj = getattr(module, cls_name)(seed=3042, world=run_world.World("monotone"), central_optimum_au_per_day=350.0)
    with calendar_raises(), contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(_StopAfterLogs):
            getattr(obj, entry)()
    logs = LogStore(log_dir=caught["dir"]).load_all_runners()
    assert len(logs) == 48 and all(len(v) == 140 for v in logs.values()), f"{arm}: the logs were not all written"


# The cell, in a fresh process with the calendar pinned: the matrix's own _Arm, prepare() then simulate(45) on the
# first N_SIMULATED runners of the simulated half, as a study run is cut. Digests only.
CHILD = r"""
import contextlib, datetime as _dt, hashlib, io, json, os, sys
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
Y, M_, D = (int(x) for x in sys.argv[1].split("-"))
N_SIMULATED = int(sys.argv[2])


class _PinnedDate(_dt.date):
    def __repr__(self):
        return f"datetime.date({self.year}, {self.month}, {self.day})"

    @classmethod
    def today(cls):
        return cls(Y, M_, D)


import src.data_gen.wearable_data as wd
import src.models.tfn.contraindication_engine as ce
wd.date = _PinnedDate
ce._date = _PinnedDate
_dt.date = _PinnedDate
from src.models.tfn import tfn_recommender as tr
from src.simulation import tfn_no_physio_simulation as tnp
from src.simulation import replicate_matrix as M
rec = {"wearable": hashlib.sha256(), "checkin": hashlib.sha256()}
gen = wd.WearableSimulator.__dict__["generate"]
def _gen(cls, *a, **k):
    w = gen.__func__(cls, *a, **k); rec["wearable"].update(repr(w).encode()); return w
wd.WearableSimulator.generate = classmethod(_gen)
bld = ce.build_simulation_checkin
def _bld(*a, **k):
    c = bld(*a, **k); rec["checkin"].update(repr(c).encode()); return c
for m in (ce, tr, tnp):
    m.build_simulation_checkin = _bld
with contextlib.redirect_stdout(io.StringIO()):
    arm = M._Arm("TFN", 3042, "monotone", 350.0)
    arm.prepare()
    fingerprint = arm.training_fingerprint()
    simulation, training = arm._profiles
    arm._profiles = (simulation[:N_SIMULATED], training)
    arm.simulate(45)
files = {}
for d, _, names in os.walk("."):
    for n in names:
        rel = os.path.relpath(os.path.join(d, n), ".").replace("\\", "/")
        if not rel.startswith("data/profiles/"):
            files[rel] = hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest()
print("RESULT " + json.dumps({"date_seen": _dt.date.today().isoformat(), "fingerprint": fingerprint,
                              "records": {k: v.hexdigest() for k, v in rec.items()},
                              "files": dict(sorted(files.items()))}, sort_keys=True))
"""


@pytest.mark.slow
def test_the_reference_cells_digests_do_not_depend_on_the_calendar_date(study, tmp_path):
    import shutil
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    env.pop("TALARIA_ACTION_AUDIT", None)
    procs = {}
    for day in PINNED_DAYS:
        here = tmp_path / day
        os.makedirs(here / "data" / "profiles")
        for f in ("profiles.json", "profiles.csv"):
            shutil.copyfile(os.path.join(study, "data", "profiles", f), here / "data" / "profiles" / f)
        procs[day] = subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-c", CHILD, day, "4"], cwd=here, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    got = {}
    for day, p in procs.items():
        out, err = p.communicate(timeout=1800)
        assert p.returncode == 0, f"{day}: exit {p.returncode}\n{err[-3000:]}"
        line = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
        assert len(line) == 1, out[-2000:]
        got[day] = json.loads(line[0][len("RESULT "):])
    a, b = (got[d] for d in PINNED_DAYS)
    assert (a["date_seen"], b["date_seen"]) == PINNED_DAYS, "CONTROL FAILED: the pin did not take effect"
    assert any(k.startswith("data/race_day/") for k in a["files"]), "the cell wrote no race-day file"
    moved = sorted(k for k in set(a["files"]) | set(b["files"]) if a["files"].get(k) != b["files"].get(k))
    assert not moved, f"files that moved with the calendar date: {moved}"
    assert a["fingerprint"] == b["fingerprint"], "the training fingerprint moved with the calendar date"
    assert a["records"] == b["records"], "the records the cell builds moved with the calendar date"
