"""
test_xgb_fixed.py
-----------------
xgb-fixed, the history-free boosted-tree twin of xgb
(src/models/xgb/xgb_fixed_recommender.py, src/simulation/xgb_fixed_simulation.py).

What is asserted:
  inputs     the training rows are xgb's rows, its first 28 columns and its target, in its order;
  fixed      two histories that differ give the same selection input, and the same pick; the control: xgb's own
             input differs between them, so the histories differ in what xgb reads;
  learner    untuned, the model is xgb's, at XGB_PARAMS with the arm's seed, on every row: the booster equals
             one fitted directly on xgb's first 28 columns, clipped;
  clip       all 28 columns are bounded at selection to the training rows' range, the boundary read from the
             rows; on a tree the clip changes no prediction; the range persists and a model without it is refused;
  tuning     malformed settings are refused; each setting is scored on the shared held-out runners
             (validation_runners) by mean squared error, recomputed here independently; the best is refitted
             on every training runner;
  domain     the cut-off is xgb's pseudo-z over the 23 runner columns, live columns only; a runner is outside only
             strictly beyond it; this arm's cut-off is at most xgb's, whose context also holds the history-built
             columns, so on the same rows its set contains xgb's;
  driver     it takes the world and defaults to turnover; its training logs are xgb's generator's, under its
             own manifest; with the same selections its 20 weeks give the logs xgb's driver gives, in each world.

No policy run: the driver tests select with a hash stub, as tests/test_run_world.py does. The runners are
the declared test cohort's. No outcome figure is asserted or kept.
"""

import contextlib
import copy
import io
import json
import os
import types
import zlib

import numpy as np
import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen.log_store import LogStore
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE as SCHED
from src.data_gen.validation_runners import validation_runners
from src.models import input_range as ir
from src.models.xgb import xgb_fixed_recommender as xf
from src.models.xgb import xgb_recommender as xr
from src.simulation import ground_truth_physiology as gt
from tests import leak_harness as LH

N_RUNNERS = 13
# At 10 to 12 runners, runner column 20 is constant over the slice, which
# test_the_domain_cutoff_is_xgbs_pseudo_z_over_the_runner_columns reads as live.
SEED = 42
TURNOVER = gt.DoseResponseWorld.TURNOVER
MONOTONE = gt.DoseResponseWorld.MONOTONE
worlds = pytest.mark.parametrize("world", (TURNOVER, MONOTONE), ids=lambda w: w.value)


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    from src.simulation.training_split import build_training_split
    training, evaluation = build_training_split(test_cohort)
    P = copy.deepcopy(list(training[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("xgb_fixed_logs"))
    H = LH.gen_logs(P, d)
    return {"P": P, "d": d, "H": H, "E": copy.deepcopy(list(evaluation[:12]))}


@pytest.fixture(scope="module")
def fitted(world):
    r = xf.XGBFixedRecommender(random_state=SEED)
    with LH.quiet():
        r.train(world["P"], world["d"])
    return r


def _pool(profile, week=3):
    return [c for c in pc.build_plan_catalog(week, SCHED[week], profile) if c["prescribed_activity_type"] != "rest"]


def _eight(**fixed):
    """Eight small settings over TUNING_TUNABLE, for the hook's tests (the tuning search supplies the real ones)."""
    return [dict(max_depth=d, learning_rate=lr, n_estimators=n, min_child_weight=w, **fixed)
            for d, lr, n, w in ((2, 0.3, 20, 1), (3, 0.3, 20, 1), (4, 0.1, 30, 3), (6, 0.05, 40, 3),
                                (2, 0.1, 40, 5), (3, 0.05, 30, 1), (5, 0.2, 20, 3), (1, 0.3, 30, 1))]


# ---------------------------------------------------------------------------------------------- inputs

def test_the_rows_are_xgbs_first_28_columns_and_its_target(world):
    X, y, ids = xf.training_rows(world["P"], world["d"])
    Xx, yx = xr.build_training_data(world["P"], world["d"])
    assert X.shape[1] == xf.N_FIXED_FEATURES == 29 == Xx.shape[1] - xr.pf.N_PARITY_FEATURES
    assert X.dtype == Xx.dtype == np.float32
    assert np.array_equal(X, Xx[:, :29]), "the rows or their order differ from xgb's"
    assert np.array_equal(y, yx), "the target differs from xgb's"
    assert len(ids) == len(X) and set(ids) == {p.runner_id for p in world["P"]}
    assert np.array_equal(xf.build_training_data(world["P"], world["d"])[0], X)


# ---------------------------------------------------------------------------------------------- fixed class

def test_the_arm_reads_no_history_at_selection(world, fitted, monkeypatch):
    assert xf.READS_HISTORY_AT_SELECTION is False
    p = world["E"][0]
    pool = _pool(p, week=12)
    long_history = world["H"][world["P"][0].runner_id]      # a full 20 weeks of someone's log
    seen = []
    r = copy.copy(fitted)
    r.model = types.SimpleNamespace(predict=lambda X, *a, **k: (seen.append(np.array(X, copy=True)),
                                                                np.arange(len(X), dtype=float))[1])
    a = r.select_plan(p, pool, [])
    b = r.select_plan(p, pool, long_history)
    assert a is b
    assert len(seen) == 2 and np.array_equal(seen[0], seen[1]), "a history reached xgb-fixed's selection input"
    # the control: the two histories differ in what xgb reads at selection
    px = xr.pf.parity_vector([], *xr.pf.pool_read_day(pool))
    py = xr.pf.parity_vector(long_history, *xr.pf.pool_read_day(pool))
    assert not np.array_equal(px, py), "the histories do not differ in xgb's inputs: the test would not bite"


# ---------------------------------------------------------------------------------------------- learner

def test_until_tuning_the_learner_is_xgbs_at_its_current_settings(world, fitted):
    assert xf.TUNING_SETTINGS is None and fitted.tuning is None
    params = fitted.model.get_params()
    for k, v in {**xr.XGB_PARAMS, "random_state": SEED}.items():
        assert params[k] == v, f"{k}: {params[k]!r} is not xgb's {v!r}"
    X, y = xr.build_training_data(world["P"], world["d"])
    X = X[:, :29]
    direct = xr.xgb.XGBRegressor(**{**xr.XGB_PARAMS, "random_state": SEED})
    direct.fit(ir.clip(X, ir.fit_range(X, range(29))), y)
    assert bytes(direct.get_booster().save_raw("json")) == bytes(fitted.model.get_booster().save_raw("json"))


def test_the_seed_is_the_training_seed():
    assert xf.XGBFixedRecommender(random_state=1042)._params["random_state"] == 1042
    assert xf.XGBFixedRecommender()._params["random_state"] == xr.XGB_PARAMS["random_state"]


# ---------------------------------------------------------------------------------------------- input range

def test_the_range_bounds_all_28_columns(fitted):
    assert fitted.input_range["columns"].tolist() == list(range(29))


def test_the_selection_clip_is_pinned_at_the_training_boundary(world, fitted, monkeypatch):
    """The X select_plan passes to predict has each of the 28 columns at the training boundary where the input is
    outside it: an evaluation runner outside the range, then every input below, then above. The boundary is read
    from the training rows, not from the saved range."""
    train = xf.build_training_data(world["P"], world["d"])[0]
    lo, hi = train.min(axis=0).astype(np.float64), train.max(axis=0).astype(np.float64)

    def outside(x):
        return (x < lo[:24]) | (x > hi[:24])
    runner = next((p for p in world["E"] if outside(xr._runner_features(p)).any()), None)
    assert runner is not None, "no evaluation runner is outside the range: the test would not bite"
    pool = _pool(runner)
    seen = []
    r = copy.copy(fitted)
    r.model = types.SimpleNamespace(predict=lambda X, *a, **k: (seen.append(np.array(X, copy=True)),
                                                                np.zeros(len(X)))[1])
    for case, far in (("evaluation runner", None), ("below", lo - 1e3), ("above", hi + 1e3)):
        with monkeypatch.context() as m:
            if far is not None:
                m.setattr(xr, "_runner_features", lambda *a, **k: far[:24].astype(np.float32))
                m.setattr(xr, "_plan_features", lambda *a, **k: far[24:29].astype(np.float32))
            raw = np.stack([np.concatenate([xr._runner_features(runner), xr._plan_features(c)])
                            for c in pool]).astype(np.float32)
            seen.clear()
            r.select_plan(runner, pool, [])
        assert len(seen) == 1, f"{case}: the model was not called once"
        want = np.clip(raw, lo, hi).astype(np.float32)
        assert (want != raw).any(), f"{case}: nothing is outside the range"
        wrong = np.flatnonzero((seen[0] != want).any(axis=0)).tolist()
        assert not wrong, f"{case}: columns {wrong} are not at the training boundary"


class _NoClip:
    @staticmethod
    def clip(x, rng):
        return np.array(x, copy=True)


def test_the_clip_changes_no_prediction(world, fitted, monkeypatch):
    """A tree's splits lie inside the training range, so the clip changes no prediction (as for xgb)."""
    outside = 0
    for p in world["E"]:
        x = np.asarray(xr._runner_features(p), dtype=np.float64)
        outside += bool(((x < fitted.input_range["lo"][:24]) | (x > fitted.input_range["hi"][:24])).any())
        for week in (1, 7, 14, 20):
            pool = _pool(p, week)
            raw = xf._selection_rows(p, pool)
            a = fitted.model.predict(ir.clip(raw, fitted.input_range))
            b = fitted.model.predict(raw)
            assert np.array_equal(a, b), f"{p.runner_id} week {week}: the clip changed a prediction"
    assert outside > 0, "no evaluation runner is outside the range: the test would not bite"


def test_the_range_and_tuning_record_persist_and_a_model_without_a_range_is_refused(fitted, tmp_path):
    path = str(tmp_path / "m.json")
    with LH.quiet():
        fitted.save(path)
        t = xf.XGBFixedRecommender()
        t.load(path)
    assert all(np.array_equal(t.input_range[k], fitted.input_range[k]) for k in ("columns", "lo", "hi"))
    assert t.tuning is None
    os.remove(xf._range_path(path))
    with pytest.raises(FileNotFoundError, match="No training range"), LH.quiet():
        xf.XGBFixedRecommender().load(path)


def test_an_untrained_model_selects_nothing(world):
    with pytest.raises(RuntimeError, match="trained"):
        xf.XGBFixedRecommender().select_plan(world["E"][0], _pool(world["E"][0]), [])


# ---------------------------------------------------------------------------------------------- tuning hook

def test_the_tuning_hook_refuses_malformed_settings(world):
    X, y, ids = xf.training_rows(world["P"], world["d"])
    base = {**xr.XGB_PARAMS, "random_state": SEED}
    with pytest.raises(ValueError, match="8 settings"):
        xf.select_setting(X, y, ids, _eight()[:7], base)
    with pytest.raises(ValueError, match="names only"):
        xf.select_setting(X, y, ids, _eight()[:7] + [dict(subsample=0.5)], base)
    with pytest.raises(ValueError, match="names only"):
        xf.select_setting(X, y, ids, _eight()[:7] + [{}], base)
    assert xf.TUNING_TUNABLE == ("max_depth", "learning_rate", "n_estimators", "min_child_weight")


def test_the_tuning_hook_selects_on_the_shared_held_out_runners_and_refits_on_all(world):
    settings = _eight()
    r = xf.XGBFixedRecommender(random_state=SEED)
    with LH.quiet():
        r.train(world["P"], world["d"], settings=settings)
    X, y, ids = xf.training_rows(world["P"], world["d"])
    held = validation_runners(p.runner_id for p in world["P"])
    assert r.tuning["held_out_runners"] == sorted(held) and len(held) == 2      # int(10 x 0.20)
    assert r.tuning["refit_runners"] == N_RUNNERS
    is_held = np.isin(ids, sorted(held))
    rng = ir.fit_range(X[~is_held], range(29))
    want = []
    for s in settings:   # recomputed here: fit on the other runners, mean squared error over the held-out rows
        m = xr.xgb.XGBRegressor(**{**xr.XGB_PARAMS, "random_state": SEED, **s})
        m.fit(ir.clip(X[~is_held], rng), y[~is_held])
        e = m.predict(ir.clip(X[is_held], rng)).astype(np.float64) - y[is_held].astype(np.float64)
        want.append(float(np.mean(e ** 2)))
    assert r.tuning["mse"] == want
    assert r.tuning["chosen"] == int(np.argmin(want))
    assert len(set(want)) > 1, "every setting scored the same: the test would not bite"
    chosen = settings[r.tuning["chosen"]]
    refit = xr.xgb.XGBRegressor(**{**xr.XGB_PARAMS, "random_state": SEED, **chosen})
    refit.fit(ir.clip(X, ir.fit_range(X, range(29))), y)                       # every training runner's rows
    assert bytes(refit.get_booster().save_raw("json")) == bytes(r.model.get_booster().save_raw("json"))


def test_the_module_level_tuning_settings_are_read_by_train(world, monkeypatch):
    monkeypatch.setattr(xf, "TUNING_SETTINGS", _eight())
    r = xf.XGBFixedRecommender(random_state=SEED)
    with LH.quiet():
        r.train(world["P"], world["d"])
    assert r.tuning is not None and r.tuning["settings"] == _eight()


# ---------------------------------------------------------------------------------------------- out-of-domain cut-off

def test_the_domain_cutoff_is_xgbs_pseudo_z_over_the_runner_columns(world):
    X = xf.build_training_data(world["P"], world["d"])[0]
    c = xf.out_of_domain_cutoff(X)
    R = X[:, :24]
    m, sd = R.mean(0), R.std(0)   # population SD (ddof 0)
    live = sd > 0
    assert np.array_equal(c["live"], live)
    assert np.isclose(c["cutoff"], np.abs((R[:, live] - m[live]) / sd[live]).max(), rtol=1e-6)
    assert xf.out_of_domain_cutoff(X[:, :29])["cutoff"] == c["cutoff"], "the plan columns reached the cut-off"
    # every training runner is inside, by construction
    assert xf.out_of_domain_runners(world["P"], c) == []
    # a column constant over the rows is not live, and a runner off it is not outside for that
    Xc = X.copy()
    Xc[:, 0] = 30.0
    cc = xf.out_of_domain_cutoff(Xc)
    assert not cc["live"][0] and cc["live"][1:].all() and cc["scale"][0] == 0
    p = copy.copy(world["P"][0])
    p.age = p.age + 1_000                                          # off the constant column only
    assert xf.out_of_domain_runners([p], cc) == []


def test_a_runner_is_outside_only_strictly_beyond_the_cutoff(world):
    X = xf.build_training_data(world["P"], world["d"])[0]
    c = xf.out_of_domain_cutoff(X)
    base = world["P"][0]
    far = copy.copy(base)
    far.runner_id, far.weekly_mileage_baseline_mi = "FAR", base.weekly_mileage_baseline_mi + 1_000
    assert xf.out_of_domain_runners([base, far], c) == ["FAR"]
    # at the cut-off is inside: the training runner that sets it has max pseudo-|z| equal to it
    R = X[:, :24]
    z = np.abs((R - c["mean"]) * c["scale"])[:, c["live"]].max(1)
    assert (z == c["cutoff"]).any() and xf.out_of_domain_runners(world["P"], c) == []
    assert xf.out_of_domain_runners([], c) == []


def test_xgb_fixed_cutoff_is_at_most_xgbs_so_its_set_contains_xgbs(world):
    """xgb's context cut-off also covers its 7 history-built columns; xgb-fixed's covers the 23 runner columns only,
    on the same rows. Its cut-off is therefore at
    most xgb's, and on the same evaluation runners its set contains xgb's."""
    Xx = xr.build_training_data(world["P"], world["d"])[0]
    fixed = xf.out_of_domain_cutoff(Xx[:, :29])
    m, sd = Xx.mean(0), Xx.std(0)
    sc = np.where(sd > 0, 1 / np.where(sd > 0, sd, 1), 0.0)
    dyn = slice(29, None)
    zd = np.abs((Xx[:, dyn] - m[dyn]) * sc[dyn])[:, sc[dyn] != 0]
    xgb_ctx = max(fixed["cutoff"], zd.max() if zd.size else 0)
    assert fixed["cutoff"] <= xgb_ctx
    E = world["E"]
    zE = np.abs((np.stack([xr._runner_features(p) for p in E]) - fixed["mean"]) * fixed["scale"])[:, fixed["live"]]
    xgb_set = sorted(p.runner_id for p, z in zip(E, zE.max(1)) if z > xgb_ctx)
    assert set(xgb_set) <= set(xf.out_of_domain_runners(E, fixed))


# ---------------------------------------------------------------------------------------------- driver

def _stub_select(profile, candidates, *a, **k):
    return candidates[zlib.crc32(f"{profile.runner_id}|{candidates[0]['week_number']}".encode()) % len(candidates)]


def _driver(module_name, cls_name, world_arg, runners, mp):
    import importlib
    module = importlib.import_module(f"src.simulation.{module_name}")
    sim = getattr(module, cls_name)(world=world_arg)
    sim.recommender = types.SimpleNamespace(select_plan=_stub_select)
    sim._simulation = list(runners)
    sim.evaluator = types.SimpleNamespace(evaluate=lambda **k: {}, export_spss_csv=lambda **k: None)
    for writer in ("_write_by_type_csv", "_write_by_phase_csv", "_write_full_report"):
        mp.setattr(module, writer, lambda *a, **k: None)
    return sim


def test_the_driver_takes_the_world_and_defaults_to_turnover(tmp_path, monkeypatch):
    from src.simulation import xgb_fixed_simulation as xfs
    monkeypatch.chdir(tmp_path)
    assert xfs.XGBFixedSimulation().world is TURNOVER
    assert xfs.XGBFixedSimulation(world="monotone").world is MONOTONE
    with pytest.raises(ValueError):
        xfs.XGBFixedSimulation(world="descending")
    sim = xfs.XGBFixedSimulation(seed=1042)
    assert isinstance(sim.recommender, xf.XGBFixedRecommender) and sim.recommender._params["random_state"] == 1042
    assert xfs.TRAINING_DIR == os.path.join("data", "xgb_fixed", "training_logs")


@worlds
def test_the_training_logs_are_xgbs_under_their_own_manifest(world, test_cohort, tmp_path, monkeypatch):
    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen import log_provenance as lp
    from src.simulation import xgb_simulation as xs
    from src.simulation import xgb_fixed_simulation as xfs
    from src.simulation.training_split import build_training_split
    training = build_training_split(test_cohort)[0][:2]
    logs, manifests = {}, {}
    for name, module, cls in (("xgb", xs, xs.XGBSimulation), ("xgb-fixed", xfs, xfs.XGBFixedSimulation)):
        d = str(tmp_path / name)
        monkeypatch.setattr(module, "TRAINING_DIR", d)
        gen = object.__new__(cls)
        gen.constraint, gen.seed, gen.world = ConstraintLayer(), SEED, world
        with contextlib.redirect_stdout(io.StringIO()):
            gen._generate_training_logs(training)
        logs[name] = LogStore(log_dir=d).load_all_runners()
        manifests[name] = lp.read_manifest(os.path.join(d, lp.MANIFEST_NAME))
    assert set(logs["xgb"]) == set(logs["xgb-fixed"]) == {p.runner_id for p in training}
    differ, n = LH.log_diff(logs["xgb"], logs["xgb-fixed"])
    assert n == 2 * 20 * 7 and differ == 0, f"{differ} of {n} training entries differ from xgb's"
    assert manifests["xgb-fixed"]["world"] == world.value
    assert manifests["xgb-fixed"]["generator_sha256"] != manifests["xgb"]["generator_sha256"]
    sources = manifests["xgb-fixed"]["generator_sources"]
    assert any(k.endswith("xgb_fixed_simulation.py") for k in sources) and any(
        k.endswith("xgb_simulation.py") for k in sources)


@worlds
def test_the_twenty_weeks_are_xgbs_drivers_for_the_same_selections(world, test_cohort, tmp_path, monkeypatch):
    from src.simulation import run_world
    from src.simulation.training_split import build_training_split
    runners = build_training_split(test_cohort)[1][:2]
    monkeypatch.delenv("TALARIA_ACTION_AUDIT", raising=False)
    out = {}
    for name, mod, cls in (("xgb", "xgb_simulation", "XGBSimulation"),
                           ("xgb-fixed", "xgb_fixed_simulation", "XGBFixedSimulation")):
        with monkeypatch.context() as mp:
            mp.chdir(tmp_path)
            sim = _driver(mod, cls, world, runners, mp)
            with contextlib.redirect_stdout(io.StringIO()):
                sim.simulate(seed=SEED)
            out[name] = sim.store.load_all_runners()
            assert run_world.store_world(sim.store.log_dir) == world.value
            assert sim.store.log_dir.replace("\\", "/").endswith(
                "data/xgb_fixed/logs" if name == "xgb-fixed" else "data/xgb/logs")
    differ, n = LH.log_diff(out["xgb"], out["xgb-fixed"])
    assert n == 2 * 20 * 7 and differ == 0, f"{differ} of {n} evaluation entries differ from xgb's driver"
