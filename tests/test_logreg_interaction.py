"""
test_logreg_interaction.py
--------------------------
The narrow logistic
interaction arm, src/models/logreg/logreg_interaction_recommender.py, and its driver,
src/simulation/logreg_interaction_simulation.py.

What is asserted:
  the design   the five basis members are logreg's encodings of the named fields; 39 main
               effects and 60 basis-by-activity products; the binary member unstandardized; the products not
               standardized again; every statistic fitted on the fitting rows only.
  the target   logreg's rows and logreg's binarized label, without logreg's 7 history columns; the near-zero-variance
               check.
  tuning       untuned at logreg's C until the tuning hook supplies settings; the leave-one-runner-out search
               against an independent computation; each runner held out once; the shared-split variant on
               the shared held-out runners; ties to the smaller C; the chosen C refitted on every training
               runner; whether the iteration limit ended a fit is recorded.
  selection    fixed class (two inputs identical but for the history give identical scores); ranked by the
               linear score; the input clip; rest not scored; save and load; the single-class fallback.
  the driver   the one generator surface; logreg's training logs and logreg's week, given the same picks;
               the world threading; the training-log reuse rule at this site.
Nothing here runs a policy beyond a stubbed week, and nothing is written outside pytest's tmp_path.
"""

import contextlib
import copy
import dataclasses
import io
import os
import types
import zlib

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.constraints.constraint_layer import ConstraintLayer
from src.data_gen.log_store import LogStore
from src.data_gen.parity_features import MISSED_STATUSES
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.validation_runners import validation_runners
from src.models import input_range as ir
from src.models.logreg import logreg_interaction_recommender as li
from src.models.logreg import logreg_recommender as lr
from src.simulation import logreg_interaction_simulation as lis
from src.simulation import logreg_simulation as ls
from src.simulation import run_world
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.training_split import build_training_split

TRAINING_WEEKS = 3   # the fixture's weeks of training logs, as tests/logreg/test_logreg.py uses


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _generate(module, cls, training, log_dir, monkeypatch, weeks=TRAINING_WEEKS, world=None):
    """module's own _generate_training_logs for training, writing into log_dir, over `weeks` weeks."""
    monkeypatch.setattr(module, "TRAINING_DIR", str(log_dir))
    monkeypatch.setattr(module, "SIMULATION_WEEKS", weeks)
    gen = object.__new__(cls)
    gen.constraint = ConstraintLayer()
    if world is not None:
        gen.world = run_world.World(world)
    with _quiet():
        gen._generate_training_logs(list(training))


@pytest.fixture(scope="module")
def split(test_cohort):
    return build_training_split(test_cohort)


@pytest.fixture(scope="module")
def log_dir(split, tmp_path_factory):
    """The 48 training runners' logs, by this arm's own driver's generator, TRAINING_WEEKS weeks."""
    d = tmp_path_factory.mktemp("logreg_interaction_training_logs")
    with pytest.MonkeyPatch.context() as mp:
        _generate(lis, lis.LogRegInteractionSimulation, split[0], d, mp)
    return str(d)


@pytest.fixture(scope="module")
def rows(test_cohort, log_dir):
    X, y, g = li.build_training_data(test_cohort, log_dir)
    assert 0 < y.sum() < len(y), "the fixture needs both label classes"
    return X, y, g


@pytest.fixture(scope="module")
def trained(test_cohort, log_dir):
    """The arm with no tuning settings: untuned."""
    assert li.TUNING_SETTINGS is None
    r = li.LogRegInteractionRecommender()
    with _quiet():
        r.train(test_cohort, log_dir)
    return r


@pytest.fixture(scope="module")
def pool(split):
    p = split[1][0]
    cands = build_plan_catalog(5, MARATHON_PHASE_SCHEDULE[5], p)
    return p, [c for c in cands if c["prescribed_activity_type"] != "rest"]


# ---------------------------------------------------------------------------- the design

def test_basis_members_are_logregs_encodings_of_the_named_fields(test_cohort):
    assert [name for name, _, _ in li.BASIS] == ["preferred_max_rpe", "prefers_low_impact", "stress_level_1to5",
                                                 "sleep_quality_1to5", "weekly_mileage_baseline_mi"]
    for p in test_cohort[:25]:
        v = lr._runner_features(p)
        assert v[12] == np.float32(p.preferences.preferred_max_rpe / 10.0)
        assert v[14] == np.float32(float(p.preferences.prefers_low_impact))
        assert v[6] == np.float32(p.stress_level_1to5)
        assert v[5] == np.float32(p.sleep_quality_1to5)
        assert v[10] == np.float32(p.weekly_mileage_baseline_mi)
    assert li.BASIS_BINARY.tolist() == [False, True, False, False, False]
    assert li.N_MAIN == 40 and li.N_INTERACTIONS == 60 and li.N_DESIGN == 100
    assert 48 <= li.N_INTERACTIONS <= 72
    assert len(li.ACTIVITY_COLUMNS) == len(lr.ACTIVITY_VOCAB) == 12
    # the activity one-hot is the plan block's last 12 columns
    plan = {"prescribed_activity_type": lr.ACTIVITY_VOCAB[3], "training_phase": "build"}
    x = np.concatenate([lr._runner_features(test_cohort[0]), lr._plan_features(plan)])
    assert x[list(li.ACTIVITY_COLUMNS)].tolist() == [1.0 if i == 3 else 0.0 for i in range(12)]


def test_design_is_standardized_main_effects_then_unstandardized_products():
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(7)
    X = rng.normal(3.0, 2.0, size=(200, li.N_MAIN))
    X[:, list(li.ACTIVITY_COLUMNS)] = 0.0
    X[np.arange(200), li.ACTIVITY_COLUMNS[0] + rng.integers(0, 12, 200)] = 1.0
    X[:, 14] = rng.integers(0, 2, 200)
    d = li.InteractionDesign().fit(X)
    D = d.transform(X)
    assert D.shape == (200, li.N_DESIGN)
    np.testing.assert_allclose(D[:, :li.N_MAIN], StandardScaler().fit_transform(X), rtol=0, atol=1e-12)
    z = StandardScaler().fit_transform(X)
    for k, (name, col, binary) in enumerate(li.BASIS):
        member = X[:, col] if binary else z[:, col]
        for a, acol in enumerate(li.ACTIVITY_COLUMNS):
            np.testing.assert_allclose(D[:, li.N_MAIN + k * 12 + a], member * X[:, acol], rtol=0, atol=1e-12)
    # the binary member's products are 0/1, not standardized
    assert set(np.unique(D[:, li.N_MAIN + 12:li.N_MAIN + 24])) <= {0.0, 1.0}


def test_every_statistic_is_fitted_on_the_fitting_rows_only(rows):
    X, y, g = rows
    held = g == sorted(set(g))[0]
    a, rng_a, _ = li.fit_pipeline(X[~held], y[~held], 1.0, 42, g[~held])
    X2 = X.copy()
    X2[held] += 1000.0                                                     # move only the held-out rows
    b, rng_b, _ = li.fit_pipeline(X2[~held], y[~held], 1.0, 42, g[~held])
    for k in ("lo", "hi"):
        np.testing.assert_array_equal(rng_a[k], rng_b[k])
    np.testing.assert_array_equal(a.named_steps["design"].mean_, b.named_steps["design"].mean_)
    np.testing.assert_array_equal(a.named_steps["logreg"].coef_, b.named_steps["logreg"].coef_)
    fit = X[~held].astype(np.float64)
    np.testing.assert_allclose(a.named_steps["design"].mean_, fit.mean(axis=0), rtol=0, atol=1e-9)
    sd = fit.std(axis=0)
    np.testing.assert_allclose(a.named_steps["design"].scale_, np.where(sd > 0, sd, 1.0), rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------- the rows and the target

def test_rows_and_target_are_logregs_without_its_history_columns(test_cohort, log_dir, rows):
    X, y, g = rows
    with _quiet():
        X_lr, y_lr = lr.build_training_data(test_cohort, log_dir)
    assert X.shape == (X_lr.shape[0], 40) and X_lr.shape[1] == 40 + 488
    np.testing.assert_array_equal(X, X_lr[:, :40])
    np.testing.assert_array_equal(y, y_lr)
    logs = LogStore(log_dir=log_dir).load_all_runners()
    # Missed entries are no training row.
    expected = [rid for rid, ls_ in logs.items() for e in ls_
                if e.prescribed_activity_type != "rest" and e.adherence_status not in MISSED_STATUSES]
    assert g.tolist() == expected
    assert len(set(g.tolist())) == 48


def test_check_runs_on_the_rows_the_statistics_are_fitted_on(test_cohort, log_dir, monkeypatch):
    # The rule is applied in each fit (fit_pipeline), on that fit's rows, not in
    # build_training_data.
    X, y, g = li.build_training_data(test_cohort, log_dir)
    seen = []

    def rule(X_, groups):
        seen.append((np.asarray(X_).shape, sorted(set(np.asarray(groups).tolist()))))
        m = np.zeros(np.asarray(X_).shape[1], dtype=bool)
        m[0] = True
        return m
    monkeypatch.setattr(li.nzv, "flagged_scaled_columns", rule)
    pipe, _, _ = li.fit_pipeline(X, y, 1.0, 42, g)
    assert seen == [(X.shape, sorted(set(g.tolist())))]
    assert not pipe.named_steps["design"].transform(X)[:, 0].any()


# ---------------------------------------------------------------------------- tuning

def test_untuned_at_logregs_C_until_tuning_files_its_settings(trained, rows):
    X, y, _ = rows
    assert trained.tuning_candidates() is None
    assert trained.record["status"].startswith("untuned") and trained.record["scores"] == []
    assert trained.record["chosen_C"] == li.UNTUNED_C == lr.LOGREG_PARAMS["C"] == 1.0
    est = trained.pipeline.named_steps["logreg"]
    assert est.get_params() == LogisticRegression(**lr.LOGREG_PARAMS).get_params()   # logreg's (L2: the default)
    assert trained.record["fit"]["rows"] == len(y) and trained.record["training_runners"] == 48


def test_the_tuning_hook_supplies_the_candidates(test_cohort, log_dir, monkeypatch):
    calls = []
    real = li.loro_scores

    def spy(X, y, groups, candidates, random_state):
        calls.append(tuple(candidates))
        return real(X, y, groups, candidates, random_state)
    monkeypatch.setattr(li, "loro_scores", spy)
    monkeypatch.setattr(li, "TUNING_SETTINGS", (0.01, 1.0))
    r = li.LogRegInteractionRecommender()
    assert r.tuning_candidates() == (0.01, 1.0)
    with _quiet():
        r.train(test_cohort, log_dir)
    assert calls == [(0.01, 1.0)]
    assert r.record["status"] == "tuned" and r.record["chosen_C"] in (0.01, 1.0)
    # the constructor's candidates take precedence over the module hook
    assert li.LogRegInteractionRecommender(candidates=[0.5]).tuning_candidates() == (0.5,)
    with pytest.raises(ValueError):
        li.LogRegInteractionRecommender(candidates=[0.0])


def _independent_loro(X, y, g, C):
    """Leave-one-runner-out, written without the module's helpers: clip, standardize, cross, fit, score."""
    p = np.empty(len(y))
    for r in sorted(set(g.tolist())):
        held = g == r
        F, H = X[~held].astype(np.float64), X[held].astype(np.float64)
        lo, hi = F.min(axis=0), F.max(axis=0)
        H = np.clip(H, lo, hi)
        mu, sd = F.mean(axis=0), F.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        # The near-zero-variance mask: scale 0 for a column the runner-level rule flags on the
        # fit rows (the rule itself, near_zero_variance, has its own tests).
        from src.data_gen import near_zero_variance as nzv
        mask = nzv.flagged_scaled_columns(F, np.asarray(g).astype(str)[~held])

        def design(A):
            Z = np.where(mask, 0.0, (A - mu) / sd)
            basis = np.column_stack([np.zeros(len(A)) if mask[c] else (A[:, c] if b else Z[:, c])
                                     for _, c, b in li.BASIS])
            act = np.where(mask[list(li.ACTIVITY_COLUMNS)], 0.0, A[:, list(li.ACTIVITY_COLUMNS)])
            return np.hstack([Z] + [basis[:, [k]] * act for k in range(len(li.BASIS))])
        m = LogisticRegression(solver="liblinear", C=C, max_iter=1000, random_state=42).fit(design(F), y[~held])
        p[held] = m.predict_proba(design(H))[:, list(m.classes_).index(1)]
    eps = np.finfo(np.float64).eps
    q = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def test_leave_one_runner_out_matches_an_independent_computation(rows):
    X, y, g = rows
    scores = li.loro_scores(X, y, g, (0.01, 1.0), 42)
    assert [s["C"] for s in scores] == [0.01, 1.0] and all(s["fits"] == 48 for s in scores)
    for s in scores:
        assert s["mean_log_loss"] == pytest.approx(_independent_loro(X, y, g, s["C"]), rel=1e-9, abs=1e-12)


def test_leave_one_runner_out_holds_each_runner_out_once(rows, monkeypatch):
    X, y, g = rows
    sizes = []
    real = li.fit_pipeline
    monkeypatch.setattr(li, "fit_pipeline", lambda Xf, yf, C, rs, gf: (sizes.append(len(yf)), real(Xf, yf, C, rs, gf))[1])
    li.loro_scores(X, y, g, (1.0,), 42)
    counts = {r: int((g == r).sum()) for r in sorted(set(g.tolist()))}
    assert sizes == [len(y) - counts[r] for r in sorted(counts)]


def test_an_exact_tie_goes_to_the_smaller_C():
    assert li.select_setting([{"C": 1.0, "mean_log_loss": 0.5}, {"C": 0.1, "mean_log_loss": 0.5},
                              {"C": 10.0, "mean_log_loss": 0.6}]) == 0.1
    assert li.select_setting([{"C": 1.0, "mean_log_loss": 0.4}, {"C": 0.1, "mean_log_loss": 0.5}]) == 1.0


def test_the_shared_split_variant_fits_outside_and_scores_on_the_runners(rows, monkeypatch):
    X, y, g = rows
    held_ids = validation_runners(g.tolist())
    assert len(held_ids) == 9
    held = np.isin(g, sorted(held_ids))
    sizes = []
    real = li.fit_pipeline
    monkeypatch.setattr(li, "fit_pipeline", lambda Xf, yf, C, rs, gf: (sizes.append(len(yf)), real(Xf, yf, C, rs, gf))[1])
    scores = li.shared_split_scores(X, y, g, (0.01, 1.0), 42)
    assert sizes == [int((~held).sum())] * 2
    assert all(s["held_out_runners"] == sorted(held_ids) for s in scores)
    pipe, rng, _ = real(X[~held], y[~held], 1.0, 42, g[~held])
    q = li.positive_proba(pipe, ir.clip(X[held], rng))
    assert scores[1]["mean_log_loss"] == pytest.approx(li._mean_log_loss(y[held], q), rel=0, abs=0)


def test_the_chosen_C_is_refitted_on_every_training_runner(test_cohort, log_dir, rows):
    X, y, _ = rows
    r = li.LogRegInteractionRecommender(tuning="shared_split", candidates=(0.01, 1.0))
    with _quiet():
        r.train(test_cohort, log_dir)
    assert r.record["tuning"] == "shared_split" and r.record["fit"]["rows"] == len(y)
    assert r.pipeline.named_steps["logreg"].C == r.record["chosen_C"]
    np.testing.assert_allclose(r.pipeline.named_steps["design"].mean_, X.astype(np.float64).mean(axis=0),
                               rtol=0, atol=1e-9)


def test_whether_the_iteration_limit_ended_the_fit_is_recorded(rows, monkeypatch):
    X, y, _ = rows
    X, y, g = rows   # the groups too (fit_pipeline takes them)
    _, _, rec = li.fit_pipeline(X, y, 1.0, 42, g)
    assert rec["max_iter"] == 1000 and rec["iteration_limit_reached"] == (rec["n_iter"] >= 1000)
    monkeypatch.setitem(lr.LOGREG_PARAMS, "max_iter", 1)
    _, _, rec = li.fit_pipeline(X, y, 1.0, 42, g)
    assert rec["max_iter"] == 1 and rec["iteration_limit_reached"] is True


# ---------------------------------------------------------------------------- selection

def test_fixed_class_the_history_reaches_no_input_and_no_pick(trained, pool, log_dir):
    p, active = pool
    history = LogStore(log_dir=log_dir).load_all_runners()
    long_history = next(iter(history.values()))
    assert li.READS_HISTORY is False
    s0 = trained.scores(p, active)
    pick0 = trained.select_plan(p, active, [])
    pick1 = trained.select_plan(p, active, long_history)
    np.testing.assert_array_equal(s0, trained.scores(p, active))
    assert pick0 is pick1


def test_candidates_are_ranked_by_the_linear_score(trained, pool):
    p, active = pool
    s = trained.pipeline.decision_function(trained.candidate_rows(p, active))
    assert trained.select_plan(p, active, []) is active[int(np.argmax(s))]
    # where the probability saturates, the linear score still orders
    stub = copy.copy(trained)
    stub.pipeline = types.SimpleNamespace(named_steps={}, decision_function=lambda X: np.array([800.0, 900.0]),
                                          predict_proba=lambda X: np.array([[0.0, 1.0], [0.0, 1.0]]))
    assert stub.select_plan(p, active[:2], []) is active[1]


def test_inputs_are_clipped_to_the_training_rows_range(trained, pool):
    p, active = pool
    hi = trained.input_range["hi"][10]                                        # weekly_mileage_baseline_mi
    far, edge = copy.copy(p), copy.copy(p)
    far.weekly_mileage_baseline_mi = float(hi) * 50.0
    edge.weekly_mileage_baseline_mi = float(hi)
    assert lr._runner_features(far)[10] > hi
    np.testing.assert_array_equal(trained.candidate_rows(far, active), trained.candidate_rows(edge, active))
    np.testing.assert_array_equal(trained.scores(far, active), trained.scores(edge, active))


def test_rest_candidates_are_not_scored(trained, split):
    p = split[1][0]
    cands = build_plan_catalog(1, "base", p)
    rest = [c for c in cands if c["prescribed_activity_type"] == "rest"]
    assert rest, "the catalog offers rest days"
    assert trained.select_plan(p, rest, []) is rest[0]
    assert trained.select_plan(p, cands, [])["prescribed_activity_type"] != "rest"


def test_save_and_load_round_trip(trained, pool, tmp_path):
    p, active = pool
    path = str(tmp_path / "model" / "m.pkl")
    with _quiet():
        trained.save(path)
        r = li.LogRegInteractionRecommender()
        r.load(path)
    np.testing.assert_array_equal(r.scores(p, active), trained.scores(p, active))
    assert r.record == trained.record and r.input_range["columns"].tolist() == list(range(40))
    os.remove(os.path.splitext(path)[0] + ".input_range.json")
    with pytest.raises(FileNotFoundError):
        li.LogRegInteractionRecommender().load(path)


@pytest.mark.parametrize("label", [1, 0])
def test_single_class_labels_fit_the_constant_classifier(label, rows, pool):
    X, y, _ = rows
    pipe, rng, rec = li.fit_pipeline(X, np.full(len(y), label), 1.0, 42, rows[2])
    assert rec["constant"] is True and "constant" in pipe.named_steps
    r = li.LogRegInteractionRecommender()
    r.pipeline, r.input_range, r._trained = pipe, rng, True
    p, active = pool
    assert r.constant_class == label
    assert r.select_plan(p, active, []) is active[0]


# ---------------------------------------------------------------------------- the driver

def test_the_driver_binds_the_one_generator_surface():
    from tests.test_generator_symmetry import surface_violations
    assert surface_violations(lis) == []


def test_the_driver_writes_logregs_training_logs(split, tmp_path, monkeypatch):
    training = split[0][:4]
    _generate(lis, lis.LogRegInteractionSimulation, training, tmp_path / "a", monkeypatch, weeks=2)
    _generate(ls, ls.LogRegSimulation, training, tmp_path / "b", monkeypatch, weeks=2)

    def entries(d):
        return {r: [{k: v for k, v in dataclasses.asdict(e).items() if k != "log_id"} for e in es]
                for r, es in LogStore(log_dir=str(d)).load_all_runners().items()}
    a, b = entries(tmp_path / "a"), entries(tmp_path / "b")
    assert set(a) == {p.runner_id for p in training} and sum(len(v) for v in a.values()) == 4 * 2 * 7
    assert a == b


def _stub_select(profile, pool, log_history):
    return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def _week_logs(cls, runners, tmp, weeks=2):
    sim = object.__new__(cls)
    sim.constraint = ConstraintLayer()
    sim.store = LogStore(log_dir=str(tmp))
    sim.recommender = types.SimpleNamespace(select_plan=_stub_select)
    sim._physiology = PhysiologyCohort()
    rid = [p.runner_id for p in runners]
    sim._prev_actual = {r: p.weekly_mileage_baseline_mi for r, p in zip(rid, runners)}
    sim._prev_prescribed = dict(sim._prev_actual)
    sim._prev_adherence = {r: 1.0 for r in rid}
    sim._last_distance = {r: 0.0 for r in rid}
    sim._injury_flags = {r: False for r in rid}
    sim._log_history = {r: [] for r in rid}
    with sim.store.buffered():
        for week in range(1, weeks + 1):
            sim._run_week(list(runners), week, MARATHON_PHASE_SCHEDULE[week])
    return {r: [{k: v for k, v in dataclasses.asdict(e).items() if k != "log_id"} for e in es]
            for r, es in sim.store.load_all_runners().items()}


def test_the_drivers_week_is_logregs_week_given_the_same_picks(split, tmp_path, monkeypatch):
    monkeypatch.delenv("TALARIA_ACTION_AUDIT", raising=False)
    runners = split[1][:3]
    a = _week_logs(lis.LogRegInteractionSimulation, runners, tmp_path / "a")
    b = _week_logs(ls.LogRegSimulation, runners, tmp_path / "b")
    assert sum(len(v) for v in a.values()) == 3 * 2 * 7
    assert a == b


def test_the_driver_takes_the_world_and_the_tuning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sim = lis.LogRegInteractionSimulation()
    assert sim.world is run_world.DEFAULT and sim.recommender.tuning_mode == "loro"
    assert os.path.isdir(lis.TRAINING_DIR)                                   # made by the constructor
    sim = lis.LogRegInteractionSimulation(world="monotone", tuning="shared_split", seed=7)
    assert sim.world is run_world.World.MONOTONE
    assert sim.recommender.tuning_mode == "shared_split" and sim.recommender.random_state == 7


def test_the_training_logs_manifest_names_the_world(split, tmp_path, monkeypatch):
    from src.data_gen import log_provenance
    d = tmp_path / "logs"
    _generate(lis, lis.LogRegInteractionSimulation, split[0][:2], d, monkeypatch, weeks=1, world="monotone")
    manifest = log_provenance.read_manifest(os.path.join(str(d), log_provenance.MANIFEST_NAME))
    assert manifest["world"] == "monotone"
    assert manifest["runner_ids"] == sorted(p.runner_id for p in split[0][:2])


def test_training_logs_are_reused_only_for_the_split_under_a_matching_manifest(split, tmp_path, monkeypatch):
    """Training-log reuse at this site (as tests/test_training_log_reuse.py, with its profile store)."""
    from tests.test_training_log_reuse import write_store
    a, b, c = split[0][0], split[0][1], split[1][0]
    write_store([a, b], str(tmp_path / "store"), monkeypatch)
    d = tmp_path / "logs"
    cleared = []
    real = LogStore.clear_all
    monkeypatch.setattr(LogStore, "clear_all", lambda self: (cleared.append(self.log_dir), real(self))[1])
    _generate(lis, lis.LogRegInteractionSimulation, [a, c], d, monkeypatch, weeks=1)
    _generate(lis, lis.LogRegInteractionSimulation, [a, b], d, monkeypatch, weeks=1)
    assert set(LogStore(log_dir=str(d)).load_all_runners()) == {a.runner_id, b.runner_id}
    n = len(cleared)
    _generate(lis, lis.LogRegInteractionSimulation, [a, b], d, monkeypatch, weeks=1)
    assert len(cleared) == n, "a matching directory is reused, not regenerated"
