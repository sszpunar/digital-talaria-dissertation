"""
test_harness_fidelity.py
------------------------
Production (TFNNoFitnessSimulation._train) fits TFN-no-fitness's fitted tables -- the graph
encoder and the profile-feature table -- on fitness-zeroed profiles, and tests/leak_harness.Harness must too.
The runner context reads the profile only through runner_id lookups, so a
harness that built them from unzeroed profiles would give that arm TFN's scorer input, and every harness-based property
test listing it would exercise TFN's tables. A docstring does not hold this; these
tests do.

(1) an arm built from a transformed profile set has fitted tables that differ
    from the untransformed arm's: TFN-no-fitness against TFN;
(2) CONTROL: an arm production builds untransformed has TFN's tables exactly:
    TFN-no-constraint (TFNNoConstraintSimulation._train zeroes nothing);
(3) TFN-no-fitness's tables equal the ones TFNRecommender.train fits from the
    zeroed lists, which is what production does.
"""

import copy

import numpy as np
import pytest

from tests import leak_harness as LH

N_RUNNERS = 12


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("fidelity_H"))
    LH.gen_logs(P, d)
    with LH.quiet():
        A = LH.Harness(P, P, d)
    return P, A


def _differ(a, b, P):
    pf = sum(not np.array_equal(a._profile_features[p.runner_id], b._profile_features[p.runner_id]) for p in P)
    ge = sum(not np.array_equal(a.graph_encoder.encode(p.runner_id), b.graph_encoder.encode(p.runner_id))
             for p in P)
    return pf, ge


def test_no_fitness_tables_are_not_tfns(world):
    P, A = world
    pf, ge = _differ(A.rec["TFN"], A.rec["TFN-no-fitness"], P)
    assert pf >= 1 and ge >= 1, (
        f"TFN-no-fitness's fitted tables equal TFN's (profile features differ for {pf}/{len(P)}, graph "
        f"embeddings for {ge}/{len(P)}): the harness is fitting it on unzeroed profiles")


def test_control_no_constraint_tables_are_tfns(world):
    P, A = world
    assert _differ(A.rec["TFN"], A.rec["TFN-no-constraint"], P) == (0, 0)


def test_no_fitness_tables_are_productions(world):
    from src.models.tfn import tfn_recommender as tfr
    from src.simulation.tfn_no_fitness_simulation import _zero_fitness_features
    P, A = world
    from src.data_gen.validation_runners import validation_runners
    zeroed = [_zero_fitness_features(p) for p in P]
    ref = tfr.TFNRecommender(config=tfr.TFNConfig.tfn(), random_seed=42)
    # production fits both tables on the pool without the held-out runners
    pool = tfr.pool_without(zeroed, [_zero_fitness_features(p) for p in P],
                            validation_runners(p.runner_id for p in P))
    # the block is built as the harness builds it, with production's tables
    LH.stub_graph(ref.graph_encoder, zeroed, pool, A.corpus_logs)
    ref._profile_features = tfr.profile_features_by_runner(zeroed, pool)
    assert _differ(ref, A.rec["TFN-no-fitness"], P) == (0, 0)
