"""
conftest.py
-----------
Makes the repository root importable so test modules can import src, and
supplies the test cohort every suite uses instead of an on-disk profiles file.

DECLARED TEST COHORT
    Profile indices 1,100,000-1,102,999: 3,000 runners, each built exactly as
    profile_generator.build_profiles builds a runner (_generate_profile with
    the index's own _runner_rng). The range is clear of every reserved one:
        study cohort             0 .. 2,999
        sufficiency harness      1,000,000 - 1,000,999
        scratch                  1,001,000 - 1,002,999
        CONFIRMATORY             2,000,000 - 2,002,999   NEVER READ
    Size 3,000 = the production cohort size. build_training_split needs every
    profile type to fill all 10 age-division x gender cells, which a small
    contiguous cohort does not. The suites then split 48 / 2,952 as
    production does.
    The suites are correctness tests: no figure from this cohort is a
    result, and no expectation may be tuned to it.
    ONE DECLARED EXCEPTION: this cohort's plan catalog is the source of a
    generator constant, adherence_model.RPE_DRIFT_REFERENCE_MIN, the median
    planned duration per activity type. It is a catalog statistic, not a
    result: it reads profile and week only, no log, arm or world, and the
    test that re-derives it (test_rpe_drift_beyond_plan.py, T7) is the only
    place it is computed.

load_profiles() is the production path and is not used by the tests. The
arm suites must not depend on data/profiles/profiles.json being present,
which would silently disable them.
"""

import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# The TensorFlow arms' declared start-up
# (src/models/keras_startup.py), once, before any test module loads TensorFlow, so every test runs in it whatever
# order collection loads TensorFlow in. Several test modules set TF_ENABLE_ONEDNN_OPTS to "0" and import
# TensorFlow when they load; after this, those lines change nothing.
from src.models import keras_startup  # noqa: E402
keras_startup.require()

# Archived tests live under tests/archive/<date>/ beside their archived subjects
# and are never collected: a live suite asserting things about retired code
# would be a category error.
collect_ignore = ["archive"]

TEST_COHORT_START = 1_100_000
TEST_COHORT_SIZE = 3_000

_RESERVED = ((0, 3_000), (1_000_000, 1_003_000), (2_000_000, 2_003_000))
assert all(TEST_COHORT_START + TEST_COHORT_SIZE <= lo or TEST_COHORT_START >= hi
           for lo, hi in _RESERVED), "the test cohort overlaps a reserved index range"

_COHORT_CACHE = []


def build_test_cohort():
    """The declared test cohort, generated once per session."""
    if not _COHORT_CACHE:
        from src.data_gen import profile_generator as pg
        _COHORT_CACHE.extend(
            pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0],
                                 gender=pg.GENDERS[0], rng=pg._runner_rng(i),
                                 non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in range(TEST_COHORT_START, TEST_COHORT_START + TEST_COHORT_SIZE))
    return _COHORT_CACHE


@pytest.fixture(scope="module")
def test_cohort():
    """A module's own deep copy of the declared test cohort."""
    return copy.deepcopy(build_test_cohort())


@pytest.fixture(scope="module")
def xgb_training_log_dir(test_cohort, tmp_path_factory):
    """
    XGBoost training logs for the test cohort, written by the PRODUCTION
    generator (XGBSimulation._generate_training_logs) on the cohort's
    training split into a temporary directory. This replaces a read of
    data/xgb/training_logs.
    """
    from src.constraints.constraint_layer import ConstraintLayer
    from src.simulation import xgb_simulation
    from src.simulation.training_split import build_training_split

    training, _ = build_training_split(test_cohort)
    log_dir = str(tmp_path_factory.mktemp("xgb_training_logs"))
    gen = object.__new__(xgb_simulation.XGBSimulation)
    gen.constraint = ConstraintLayer()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(xgb_simulation, "TRAINING_DIR", log_dir)
        gen._generate_training_logs(training)
    return log_dir
