"""
Every learned plan-maker's
training logs are generated under the evaluation mechanism. Each training runner-week takes one arm-blind behavior
pick, uniform over the week's distinct (activity, RPE target) actions in pool order with rest withheld, stamped by
stamp_day. The draw is seeded by BEHAVIOR_PICK_SEED, the runner and the week.

The tests:
  - each generator's runner-week holds the pick on the days of its own class and the catalog's days of the other
      class: test_every_generator_logs_the_stamped_behavior_pick, test_a_week_holds_one_type_of_the_picks_class
  - the 11 generators write identical logs in a world, and the pick is independent of the
      driver: test_the_eleven_generators_write_identical_logs. A guard, not a bite.
  - support: every distinct action of every week is the pick in a positive share of draws, and the helper's
      probability is 1/k: test_every_action_is_reachable, test_the_pick_is_uniform
  - the same draw for every plan-maker and replicate, not reset by seeding.py:
test_the_draw_is_not_reset_by_seeding; the seed, as drawn: test_the_seed_is_the_one_drawn.

The generators run in temporary directories on 6 generated profiles; no file is read.
"""

from __future__ import annotations

import collections
import random

import numpy as np
import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.training_load import is_running
from src.simulation import harness_action_space as has
from src.simulation import seeding
from tests import test_proposal_fields as PROPOSAL_TESTS

WEEKS = range(1, 21)


def _actions(pool):
    seen = {}
    for c in pool:
        if c["prescribed_activity_type"] != "rest":
            seen.setdefault((c["prescribed_activity_type"], c["prescribed_rpe_target"]), c)
    return list(seen)


@pytest.fixture(scope="module")
def cohort():
    return [PROPOSAL_TESTS.pg._generate_profile(index=i, age_division=PROPOSAL_TESTS.pg.AGE_DIVISIONS[0], gender=PROPOSAL_TESTS.pg.GENDERS[0],
                                      rng=PROPOSAL_TESTS.pg._runner_rng(i), non_vo2_sd=PROPOSAL_TESTS.pg.NON_VO2_PERFORMANCE_SD)
            for i in PROPOSAL_TESTS.COHORT]   # indices 1,100,000 to 1,100,005


@pytest.fixture(scope="module")
def generated(cohort, tmp_path_factory):
    out = {}
    for name in PROPOSAL_TESTS.GENERATORS:
        base = str(tmp_path_factory.mktemp(f"f2_{name}"))
        out[name] = PROPOSAL_TESTS._generate(name, cohort, base, forced=False)[1]
    return out


def test_the_seed_is_the_one_drawn():
    # python -c "import secrets; print(secrets.randbits(63))"
    assert has.BEHAVIOR_PICK_SEED == 3235111968089495728
    assert 0 <= has.BEHAVIOR_PICK_SEED < 2 ** 63


@pytest.mark.parametrize("name", list(PROPOSAL_TESTS.GENERATORS))
def test_every_generator_logs_the_stamped_behavior_pick(name, generated, cohort):
    logs = generated[name]
    by_id = {p.runner_id: p for p in cohort}
    n = 0
    for rid, entries in logs.items():
        p = by_id[rid]
        for w in WEEKS:
            pool = build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
            pick = has.behavior_pick(pool, rid, w)
            want = {c["day_number"]: has.stamp_day(c, pick) for c in pool}
            for e in (e for e in entries if e.week_number == w):
                d = want[e.day_number]
                assert (e.proposed_activity_type, e.proposed_rpe_target) == \
                    (d["prescribed_activity_type"], d["prescribed_rpe_target"]), (name, rid, w, e.day_number)
                n += 1
    assert n == len(cohort) * 20 * 7


def test_a_week_holds_one_type_of_the_picks_class(generated, cohort):
    logs = generated["xgb"]
    multi = 0
    for rid, entries in logs.items():
        for w in WEEKS:
            week = [e for e in entries if e.week_number == w and e.proposed_activity_type != "rest"]
            pick_class = is_running(has.behavior_pick(
                build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], next(p for p in cohort if p.runner_id == rid)),
                rid, w)["prescribed_activity_type"])
            own = {(e.proposed_activity_type, e.proposed_rpe_target) for e in week
                   if is_running(e.proposed_activity_type) == pick_class}
            assert len(own) == 1, (rid, w, own)
            multi += len({e.proposed_activity_type for e in week}) > 1
    assert multi > 0   # the other class's catalog days are kept, so some weeks still hold two types


def test_the_eleven_generators_write_identical_logs(generated):
    first = PROPOSAL_TESTS._projection(generated["logreg"])
    for name in PROPOSAL_TESTS.GENERATORS:
        assert PROPOSAL_TESTS._projection(generated[name]) == first, name


def test_every_action_is_reachable(cohort, monkeypatch):
    hits = collections.defaultdict(set)
    for s in range(300):
        monkeypatch.setattr(has, "BEHAVIOR_PICK_SEED", s)
        for p in cohort:
            for w in WEEKS:
                pool = build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                pk = has.behavior_pick(pool, p.runner_id, w)
                hits[(p.runner_id, w)].add((pk["prescribed_activity_type"], pk["prescribed_rpe_target"]))
    for p in cohort:
        for w in WEEKS:
            assert hits[(p.runner_id, w)] == set(_actions(build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)))


def test_the_pick_is_uniform(cohort, monkeypatch):
    p, w = cohort[0], 9
    pool = build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
    acts = _actions(pool)
    k, n = len(acts), 6000
    assert k >= 3
    count = collections.Counter()
    for s in range(n):
        monkeypatch.setattr(has, "BEHAVIOR_PICK_SEED", s)
        pk = has.behavior_pick(pool, p.runner_id, w)
        count[(pk["prescribed_activity_type"], pk["prescribed_rpe_target"])] += 1
    sd = (n * (1 / k) * (1 - 1 / k)) ** 0.5
    for a in acts:
        assert abs(count[a] - n / k) < 5 * sd, (a, count[a], n / k)
    # the pick is the drawn index of the actions in pool order
    seed = int.from_bytes(has.hashlib.sha256(f"{has.BEHAVIOR_PICK_SEED}:{p.runner_id}:{w}".encode()).digest()[:8],
                          "big") >> 1
    pk = has.behavior_pick(pool, p.runner_id, w)
    assert (pk["prescribed_activity_type"], pk["prescribed_rpe_target"]) == \
        acts[int(np.random.default_rng(seed).integers(k))]


def test_the_draw_is_not_reset_by_seeding(cohort):
    def picks():
        return [has.behavior_pick(build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p), p.runner_id, w)
                for p in cohort for w in WEEKS]
    ref = picks()
    for s in (0, 1, 42, 2 ** 31 - 1):
        with seeding.replicate_seed(s):
            assert picks() == ref, s
            np.random.seed(s + 1)
            random.seed(s + 1)
            assert picks() == ref, s
    assert has.BEHAVIOR_PICK_SEED == 3235111968089495728


def test_a_week_with_no_action_is_refused():
    with pytest.raises(ValueError, match="no non-rest action"):
        has.behavior_pick([{"prescribed_activity_type": "rest", "prescribed_rpe_target": 1}], "r", 1)


def test_no_catalog_week_of_the_test_cohort_has_no_action(test_cohort):
    for p in test_cohort[:300]:
        for w in WEEKS:
            assert _actions(build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)), (p.runner_id, w)
