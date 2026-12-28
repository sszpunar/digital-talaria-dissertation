"""
test_wall_clock.py: the calendar date in the compared captures beyond the property-check pin.

Two reads of the wall clock reach the records the leak harness digests: WearableSimulator.generate's
record_date (src/data_gen/wearable_data.py, `record_date or date.today()`) and build_simulation_checkin's checkin_date
(src/models/tfn/contraindication_engine.py, `checkin_date or _date.today().isoformat()`). No selection, log or outcome
reads either. But a test that compares two harness runs made at different times (a module
fixture's base run and a test's later run) compares two dates whenever a local midnight falls between them, and would
read the difference as a leak ("the device ACWR reaches a model input") or a failed control. The convention
(tests/property_check_harness.py, CALENDAR_DATE and fixed_calendar) holds the date in leak_harness.Harness.run; three
modules that compare records outside the harness hold it with a module fixture, each with its own check.

The clock is moved where it is read (leak_harness.moved_clock). Both runs of a comparison are made under a moved clock
(by 0 days and by 1), so whatever else the shim touches is the same on both sides.
"""
from __future__ import annotations

import copy
import datetime

import pytest

from tests import leak_harness as LH
from tests.property_check_harness import CALENDAR_DATE

N_RUNNERS = 12          # the harness needs a pool of more than 5 neighbors (as test_device_record_reach)


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("wall_clock_H"))
    return P, LH.gen_logs(P, d), LH.Harness(P, P, d)


def test_controls_the_moved_clock_reaches_both_reads_and_the_digest_sees_the_date(test_cohort):
    p = test_cohort[0]
    with LH.moved_clock(0):
        a = LH.calendar_seen(p)
    with LH.moved_clock(1):
        b = LH.calendar_seen(p)
    assert b[0] == datetime.date.fromordinal(a[0].toordinal() + 1), "CONTROL FAILED: the record's date did not move"
    assert all(x != y for x, y in zip(a[1], b[1])), "CONTROL FAILED: a check-in's date did not move"
    assert type(a[0]) is datetime.date and datetime.date.__name__ == "date", "the shim leaked out of its block"
    from src.data_gen.wearable_data import WearableSimulator
    w0, w1 = (WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1, record_date=d)
              for d in (CALENDAR_DATE, CALENDAR_DATE + datetime.timedelta(days=1)))
    assert LH.digest(w0) != LH.digest(w1), "CONTROL FAILED: the harness digest does not see the record's date"


@pytest.mark.parametrize("config", LH.live_configs())
def test_a_harness_run_is_the_same_across_a_local_midnight(world, config):
    P, H, A = world
    runs = []
    for days in (0, 1):
        with LH.moved_clock(days), LH.selections() as sel:
            runs.append((A.run(config, P, H), dict(sel)))
    (a, sa), (b, sb) = runs
    d = LH.diff_runs(a, b)
    assert (d["L1"][0], d["L2"][0]) == (0, 0), f"{config}: the captures differ across a midnight: {d}"
    assert len(sa) == len(P) and sa == sb, f"{config}: the selections differ across a midnight"


def test_the_harness_gives_its_records_the_calendar_date_and_restores_the_clock(world):
    # The drivers pass the simulated date themselves (wearable_data.simulated_date, the
    # simulation's epoch plus the day index), so the harness's records carry that, not fixed_calendar's CALENDAR_DATE,
    # which reaches only a caller passing no date.
    P, H, A = world
    from src.data_gen.wearable_data import WearableSimulator, simulated_date
    real = WearableSimulator.__dict__["generate"]
    seen = []

    def spy(cls, profile, week_number, day_number, record_date=None):
        seen.append((week_number, day_number, record_date))
        return real.__func__(cls, profile, week_number, day_number, record_date)
    WearableSimulator.generate = classmethod(spy)
    try:
        with LH.moved_clock(1):
            A.run("TFN", P, H)
    finally:
        WearableSimulator.generate = real
    wrong = sorted({(w, d, str(r)) for w, d, r in seen if r != simulated_date(w, d)})
    assert seen and not wrong, f"the harness's records carry dates other than the simulated day's: {wrong[:5]}"
    assert CALENDAR_DATE not in {r for _, _, r in seen}
    with LH.moved_clock(1):
        assert LH.calendar_seen(P[0])[0] != CALENDAR_DATE, "fixed_calendar was not restored after the run"
