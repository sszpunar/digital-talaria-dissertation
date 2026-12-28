"""
The property-check pin's captures (tests/test_property_check.py) do not read the calendar.

Two reads of the wall-clock date reach the harness's captures: WearableSimulator.generate's record_date
(src/data_gen/wearable_data.py, `record_date or date.today()`) and build_simulation_checkin's checkin_date
(src/models/tfn/contraindication_engine.py, `checkin_date or _date.today().isoformat()`). A cohort process that sees
another date than its comparand would give other L1 captures for TFN, TFN-no-fitness, TFN-no-constraint, the heuristic
and the oracle, and other L2 captures for the three TFN configurations, for every runner, while everything but the
setting is to be identical between cohorts.

The property: one cohort's captures are byte-equal whatever date the process's calendar shows. The harness is run
twice, in fresh processes, on cohort A of the main set in the monotone world: once at the real date, once with
datetime.date replaced, before any src/ import, by a subclass whose today() is the next day (every date.today() in the
process is shifted, not only the two above). Every capture cell (GEN, DRV, EVAL per arm; L1, L2, SEL per harness arm)
and the drawn parameters must be equal. The launcher also records the date the shifted process saw, so the shift is
shown to have taken effect.

About a minute (the two runs in parallel).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tests" / "property_check_harness.py"
LAUNCH = r"""
import datetime as dt, json, runpy, sys
real = dt.date
shift = int(sys.argv[1])
day = real.today() + dt.timedelta(days=shift)


class Shifted(real):
    @classmethod
    def today(cls):
        return real(day.year, day.month, day.day)

    def __repr__(self):
        return real.__repr__(real(self.year, self.month, self.day))


if shift:
    dt.date = Shifted
seen = dt.date.today().isoformat()
harness, rest = sys.argv[2], sys.argv[3:]
sys.argv = [harness] + rest
runpy.run_path(harness, run_name="__main__")
with open(rest[3] + ".seen", "w", encoding="utf-8") as f:
    json.dump({"shift": shift, "seen": seen, "real": real.today().isoformat()}, f)
"""


def _cells(x: dict) -> dict:
    out = {}
    for cap in ("GEN", "DRV", "EVAL"):
        for arm, v in x[cap].items():
            out[(arm, cap)] = v
    for arm, v in x["HARNESS"].items():
        for lv in ("L1", "L2", "SEL"):
            out[(arm, lv)] = v[lv]
    return out


def test_one_cohorts_captures_do_not_depend_on_the_calendar_date(tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("TALARIA_ACTION_AUDIT", None)
    procs = {}
    for shift in (0, 1):
        out = tmp_path / f"shift{shift}.json"
        log = open(tmp_path / f"shift{shift}.log", "w", encoding="utf-8")
        procs[shift] = (subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-c", LAUNCH, str(shift), str(HARNESS),
                                          "monotone", "A", "main", str(out), str(tmp_path)],
                                         cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT), log, out)
    runs = {}
    for shift, (proc, log, out) in procs.items():
        proc.wait()
        log.close()
        assert proc.returncode == 0, (shift, (tmp_path / f"shift{shift}.log").read_text(encoding="utf-8")[-3000:])
        runs[shift] = json.loads(out.read_text(encoding="utf-8"))
        runs[shift]["_seen"] = json.loads(Path(str(out) + ".seen").read_text(encoding="utf-8"))
    # the shift took effect in the shifted process, and not in the other
    assert runs[0]["_seen"]["seen"] == runs[0]["_seen"]["real"]
    assert runs[1]["_seen"]["seen"] != runs[1]["_seen"]["real"]
    a, b = _cells(runs[0]), _cells(runs[1])
    assert a.keys() == b.keys() and len(a) == 73, len(a)
    moved = sorted(k for k in a if a[k] != b[k])
    assert not moved, moved
    assert runs[0]["params"] == runs[1]["params"]
