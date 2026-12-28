"""
Wiring of the rungs: the rungs join the per-driver tests (tests/test_race_day_file.py's DRIVERS, which the panel
and dose tests import). A confirmatory run refuses a rung, permanently (run_stores.RunStores.confirmatory).
The panels' P10 is read from headroom.py and leaves NOT_BUILT. Header: tests/test_reference_rungs.py.
"""
from __future__ import annotations

import pytest

from src.evaluation import estimand as E
from src.simulation import race_day_record
from src.simulation import run_stores

from src.simulation import reference_rungs as RR
from src.evaluation import headroom as HR
from tests.test_reference_rungs import MEMBER


def test_the_rungs_take_no_training_seed_and_join_the_per_driver_tests():
    from tests.test_race_day_file import DRIVERS

    assert DRIVERS["ceiling-open"] == ("reference_rungs_simulation", "OpenLoopSimulation")
    assert DRIVERS["ceiling-closed"] == ("reference_rungs_simulation", "ClosedLoopSimulation")
    assert race_day_record.seed_pair_of(None, 46) == (4042, 46)


def test_a_confirmatory_run_refuses_a_rung_permanently():
    world, c = E.member_world_and_c(MEMBER)
    for rung in ("ceiling-open", "ceiling-closed", "R1"):
        with pytest.raises(run_stores.RunStoresRefused, match="rung") as info:
            run_stores.RunStores.confirmatory(MEMBER, "no_such_store", world=world, central_optimum_au_per_day=c,
                                              rung=rung)
        assert "permanently" in str(info.value) and "until" not in str(info.value)


def test_is_read_from_headroom():
    from src.evaluation import panels as P

    assert "P10" not in P.NOT_BUILT
    assert P.p10_figures is HR.headroom_member
