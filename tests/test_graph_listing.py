"""
The in-degree and kernel-share listing of the graph, on a constructed graph.

The study run reports it from the saved
study model of each graph configuration, read from `graph.npz`, for each family member. For each pool runner: its
in-degree (how many of the evaluation runners have it among their five neighbors) and its mean kernel share where it
is a neighbor (exp(-d^2/sigma^2) normalized over the five, before attention), as `GraphEncoder.attachment()` computes them.
It reads no outcome, and it is disclosed, not gated.

The graph here is built by the encoder's own fit on the declared test cohort's profiles (tests/tfn/graph_fixture.py),
saved to graph.npz, and read back by the listing. The expected values are recomputed here from the saved pool features
and each evaluation runner's features, independently of `attachment()`.
"""

import numpy as np
import pytest

from src.evaluation import estimand as E
from src.evaluation import graph_listing as GL
from src.models.tfn.graph_encoder import GRAPH_FILE, K_NEIGHBORS, GraphEncoder, response_rows
from tests.tfn import graph_fixture as gf

MEMBER = "C350-turnover"


@pytest.fixture(scope="module")
def saved(test_cohort, tmp_path_factory):
    s = gf.split(test_cohort)
    enc = GraphEncoder(random_seed=11)
    gf.quiet(enc.fit, s["all"], s["pool"])
    enc.fit_responses({p.runner_id: response_rows(gf.runner_logs(i, p.runner_id, effects=True))
                       for i, p in enumerate(s["pool"])})
    world, c = E.member_world_and_c(MEMBER)
    enc.world = {"world": world, "central_optimum_au_per_day": c}
    enc.mark_trained()
    path = tmp_path_factory.mktemp("graph_listing") / GRAPH_FILE
    gf.quiet(enc.save, str(path))
    return {**s, "path": path, "enc": enc}


def _expected(saved):
    """In-degree and mean kernel share per pool runner, recomputed from the saved arrays: for each evaluation
    runner, its five nearest pool runners by squared Euclidean distance on the normalized features (stable order),
    and exp(-d2 / sigma2) normalized over those five."""
    data = np.load(saved["path"])
    pool = [str(r) for r in data["pool_ids"]]
    X = data["features"].astype(np.float64)
    sigma2 = float(data["sigma2"])
    enc = saved["enc"]
    shares = {r: [] for r in pool}
    for p in saved["eval"]:
        x = enc._features[enc._runner_index[p.runner_id]].astype(np.float64)
        d2 = ((X - x[None, :]) ** 2).sum(axis=1)
        nbrs = np.argsort(d2, kind="stable")[:K_NEIGHBORS]
        w = np.exp(-d2[nbrs] / sigma2)
        for j, s in zip(nbrs, w / w.sum()):
            shares[pool[j]].append(float(s))
    return {r: (len(v), float(np.mean(v)) if v else 0.0) for r, v in shares.items()}


def test_the_listing_from_graph_npz(saved):
    ids = [p.runner_id for p in saved["eval"]]
    got = gf.quiet(GL.graph_listing, saved["path"], saved["all"], member=MEMBER, evaluation_runner_ids=ids)
    exp = _expected(saved)
    assert set(got) == set(exp) == {p.runner_id for p in saved["pool"]}
    for rid, (deg, share) in exp.items():
        assert got[rid][0] == deg
        assert got[rid][1] == pytest.approx(share, rel=1e-12, abs=1e-15)
    assert sum(d for d, _ in got.values()) == K_NEIGHBORS * len(ids)
    assert got == saved["enc"].attachment(ids)                    # as GraphEncoder.attachment() computes them


def test_the_listing_reads_no_outcome(saved, tmp_path):
    """The saved response table (R, its leave-one-out rows, sigma2_w, tau2) is the only part of graph.npz built from
    outcomes; replaced by other values, the listing does not move."""
    data = dict(np.load(saved["path"]))
    rng = np.random.default_rng(3)
    for name in ("R", "R_loo"):
        data[name] = rng.normal(size=data[name].shape)
    data["sigma2_w"], data["tau2"] = np.float64(9.0), np.float64(0.5)
    other = tmp_path / GRAPH_FILE
    np.savez(other, **data)
    ids = [p.runner_id for p in saved["eval"]]
    a = gf.quiet(GL.graph_listing, saved["path"], saved["all"], member=MEMBER, evaluation_runner_ids=ids)
    b = gf.quiet(GL.graph_listing, other, saved["all"], member=MEMBER, evaluation_runner_ids=ids)
    assert a == b


def test_per_member_and_per_configuration(saved):
    """A graph saved in one member's world and C is refused for another member (GraphEncoder.load); the
    listing is keyed by configuration, one saved model each."""
    ids = [p.runner_id for p in saved["eval"]]
    with pytest.raises(ValueError, match="trained in"):
        gf.quiet(GL.graph_listing, saved["path"], saved["all"], member="C350-monotone", evaluation_runner_ids=ids)
    with pytest.raises(E.RecordRefused):
        gf.quiet(GL.graph_listing, saved["path"], saved["all"], member="C325-turnover", evaluation_runner_ids=ids)
    out = gf.quiet(GL.graph_listings, {"TFN": saved["path"], "TFN-noB": saved["path"]}, saved["all"], member=MEMBER,
                   evaluation_runner_ids=ids)
    assert set(out) == {"TFN", "TFN-noB"} and out["TFN"] == out["TFN-noB"]


def test_evaluation_runners_must_not_be_pool_runners(saved):
    pool_id = saved["pool"][0].runner_id
    with pytest.raises(E.RecordRefused, match="pool"):
        gf.quiet(GL.graph_listing, saved["path"], saved["all"], member=MEMBER, evaluation_runner_ids=[pool_id])
