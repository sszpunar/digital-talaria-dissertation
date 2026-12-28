"""
The practice cohort, type_blind's tuning cohort.

What is declared, and typed here independently of the code:
    the range: 300 runners at indices 3,000,000 to 3,000,299;
    the size: a separate tuning cohort of 300, generated from a new index range;
    the seeds: every cohort-level stream seed keeps its study-cohort value for the practice cohort; its runners
        differ from the study runners by index alone. Those are GENERATION_SEED's six streams, PHYSIOLOGY_SEED and
        PACE_SEED (tests/test_confirmatory_generation.py, its module docstring).

(a) the study cohort's output at the default is byte-identical to the pinned digests, after the practice cohort is built;
(b) the entry point builds exactly the filed range under the study seeds, and refuses any other range or any other
    cohort seed before anything is drawn;
(c) the practice runners differ from every study runner: by id, by every profile field, and by physiology draw;
(d) the filed range is disjoint from every other declared range.

The confirmatory range is never read here.
"""
from __future__ import annotations

import dataclasses
import os

import pytest

from src.data_gen import profile_generator as pg
from src.simulation import runner_physiology as rp

from tests.test_confirmatory_generation import START, STUDY_SEEDS, _study_digests

PRACTICE_FIRST = 3_000_000
PRACTICE_SIZE = 300

# Every other declared range.
OTHER_RANGES = [(0, 2_999), (1_000_000, 1_002_999), (1_100_000, 1_102_999), (1_200_000, 1_202_999),
                (1_300_000, 1_300_299), (1_600_000, 1_600_047), (1_610_000, 1_610_023), (1_620_000, 1_620_011),
                (1_700_000, 1_700_047), (2_000_000, 2_002_999), (3_100_000, 3_100_011), (4_700_000, 4_702_999),
                (5_000_000, 5_002_999), (6_000_000, 6_002_999), (7_700_000, 7_700_999), (7_800_000, 7_800_999),
                (7_900_000, 7_902_999), (7_960_000, 7_962_999), (7_980_000, 7_980_003), (7_990_000, 7_990_299)]


def _no_draw(*_a, **_k):
    raise AssertionError("a draw was attempted: a refusal check is missing")


@pytest.fixture(scope="module")
def practice():
    return pg.build_practice_profiles()


# ---------------------------------------------------------------------------
# (a) the study cohort at the default
# ---------------------------------------------------------------------------

def test_a_the_study_cohort_is_byte_identical_to_start_after_the_practice_cohort_is_built(practice):
    assert len(practice) == PRACTICE_SIZE
    assert (pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED) == STUDY_SEEDS
    assert _study_digests() == START


# ---------------------------------------------------------------------------
# (b) the entry point
# ---------------------------------------------------------------------------

def test_b_the_filed_range_and_nothing_else(practice):
    assert (pg.PRACTICE_FIRST_INDEX, pg.PRACTICE_SIZE) == (PRACTICE_FIRST, PRACTICE_SIZE)
    assert [p.runner_id for p in practice] == [f"r{i:05d}" for i in range(PRACTICE_FIRST, PRACTICE_FIRST + 300)]
    assert all(pg.in_practice_range(pg.runner_index(p.runner_id)) for p in practice)
    for i in (PRACTICE_FIRST - 1, PRACTICE_FIRST + PRACTICE_SIZE, 0, 2_999, 1_100_000, 2_000_000):
        assert not pg.in_practice_range(i)


def test_b_each_runner_is_built_as_the_generator_builds_a_runner_at_the_study_seeds(practice):
    # The study cohort's seeds, distinct by index: the same per-runner builder, at the module's seed.
    for p in practice[:5] + practice[-3:]:
        i = pg.runner_index(p.runner_id)
        want = pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                    rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
        assert dataclasses.asdict(p) == dataclasses.asdict(want)
    assert [dataclasses.asdict(p) for p in pg.build_practice_profiles()] == [dataclasses.asdict(p) for p in practice]


@pytest.mark.parametrize("kw", [{"first_index": 0}, {"first_index": 2_000_000}, {"first_index": 1_100_000},
                                {"first_index": PRACTICE_FIRST + 1}, {"size": 299}, {"size": 301},
                                {"first_index": 2_000_000, "size": 3_000}])
def test_b_the_entry_point_refuses_any_other_range(kw, monkeypatch):
    monkeypatch.setattr(pg, "_generate_profile", _no_draw)
    monkeypatch.setattr(pg, "_runner_rng", _no_draw)
    with pytest.raises(ValueError, match="practice"):
        pg.build_practice_profiles(**kw)


def test_b_the_entry_point_refuses_any_seed_but_the_study_cohorts(monkeypatch):
    # GENERATION_SEED keeps its study value. Inside another cohort-seed block nothing is drawn.
    monkeypatch.setattr(pg, "_generate_profile", _no_draw)
    monkeypatch.setattr(pg, "_runner_rng", _no_draw)
    for other in (42, 20261028, pg.CONFIRMATORY_SEED):
        with pg.generation_seed(other):
            with pytest.raises(ValueError, match="at the study cohort's seeds"):
                pg.build_practice_profiles()
    with rp.cohort_streams(6_100_000_000_000_000_001):
        with pytest.raises(ValueError, match="at the study cohort's seeds"):
            pg.build_practice_profiles()
    assert (pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED) == STUDY_SEEDS


# ---------------------------------------------------------------------------
# (c) the practice runners differ from every study runner
# ---------------------------------------------------------------------------

def test_c_the_practice_runners_differ_from_every_study_runner(practice):
    study = pg.build_profiles(pg.COHORT_SIZE)
    assert not {p.runner_id for p in practice} & {p.runner_id for p in study}

    def content(p):
        d = dataclasses.asdict(p)
        d.pop("runner_id")
        return repr(sorted(d.items()))

    assert not {content(p) for p in practice} & {content(p) for p in study}
    cohort = rp.PhysiologyCohort()
    params = lambda p: repr(dataclasses.astuple(cohort.of(p).params))   # noqa: E731
    assert not {params(p) for p in practice} & {params(p) for p in study}
    # the pace stream at the study seed, distinct by runner
    assert {rp.pace_rng(p.runner_id, 1, 1).random() for p in practice[:50]}.isdisjoint(
        {rp.pace_rng(p.runner_id, 1, 1).random() for p in study[:50]})


# ---------------------------------------------------------------------------
# (d) disjoint from every declared range
# ---------------------------------------------------------------------------

def test_d_the_range_is_disjoint_from_every_declared_range():
    lo, hi = pg.PRACTICE_FIRST_INDEX, pg.PRACTICE_FIRST_INDEX + pg.PRACTICE_SIZE - 1
    for a, b in OTHER_RANGES:
        assert hi < a or lo > b, (a, b)
    assert not pg.in_confirmatory_range(lo) and not pg.in_confirmatory_range(hi)
    from tests.conftest import TEST_COHORT_SIZE, TEST_COHORT_START, _RESERVED
    for a, b in list(_RESERVED) + [(TEST_COHORT_START, TEST_COHORT_START + TEST_COHORT_SIZE)]:
        assert hi < a or lo >= b
