"""
Equal tuning: the specification's properties that need no
training. The fresh-process re-run of one trial per arm, and the no-outcome-read check, are in
tests/test_tuning_trials_slow.py.

The properties:
  equal budget        every arm has eight settings, draw 1 its default, draws 2 to 8 its family's declared draws;
  validation runners  every trial scores on the shared held-out set;
  selection rule      the lowest score; ties to the smaller C (logistic), else the lower draw;
  seed stream         every trial at training seed 42; the draws from default_rng([9311, family]);
  declared constants  the ranges and draws are declared, and the harness reads only them;
  hooks               every arm exposes TUNING_SETTING, and a setting reaches the arm's built parameters;
  isolation           each trial in a spawn process given only its arguments; TensorFlow arms in the declared start-up,
                      refused in any other;
  tuned cell          a tuned cell at seed 42 must hold the chosen trial's model;
  confirmatory        a trial refuses a cohort holding a confirmatory runner;
  completeness        a selection is complete for every arm, or refused; equal at zero is draw 1 everywhere.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from src.tuning import tuning_harness as H
from src.tuning import tuning_spec as S

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _restore():
    yield
    H.restore()


# --- declared constants ---------------------------------------------------------------------------------------------------

def test_ranges_and_seed_are_the_specs():
    assert S.TUNING_SEED == 9311 and S.TRIAL_SEED == 42 and S.N_SETTINGS == 8
    assert S.RANGES[S.TREES] == (("max_depth", "integers", (3, 9)), ("learning_rate", "log_uniform", (0.01, 0.2)),
                                 ("n_estimators", "integers_times_50", (2, 17)),
                                 ("min_child_weight", "integers", (1, 11)))
    assert S.RANGES[S.LOGISTIC] == (("C", "log_uniform", (0.001, 100.0)),)
    assert S.RANGES[S.NEURAL] == (("dropout", "uniform", (0.0, 0.3)),
                                  ("width_multiplier", "choice_index", (0.5, 1.0, 2.0)))
    assert set(S.ARMS) == {"logreg", "logreg-interaction", "xgb", "xgb-fixed", "two_tower", "sasrec",
                           "transformer", "TFN"}


def test_filed_draws_are_the_methods_output_bit_for_bit():
    for family in (S.TREES, S.LOGISTIC, S.NEURAL):
        drawn, filed = S.draw_family(family), [dict(s) for s in S.FILED_DRAWS[family]]
        assert len(filed) == S.N_SETTINGS - 1
        for d, f in zip(drawn, filed):
            assert list(d) == list(f)
            for k in d:
                assert type(d[k]) is type(f[k])
                assert (d[k].hex() == f[k].hex()) if isinstance(d[k], float) else d[k] == f[k]


def test_settings_read_only_the_filed_constants(monkeypatch):
    before = {arm: S.settings(arm) for arm in S.ARMS}

    def refuse(*a, **k):
        raise AssertionError("the harness drew settings instead of reading the filed ones")
    monkeypatch.setattr(S, "draw_family", refuse)
    monkeypatch.setattr(np.random, "default_rng", refuse)
    for arm in S.ARMS:
        assert S.settings(arm) == before[arm]
    # changing the declared literal changes what the harness reads
    monkeypatch.setitem(S.FILED_DRAWS, S.LOGISTIC, tuple({"C": 7.0} for _ in range(7)))
    assert S.setting("logreg", 2) == {"C": 7.0}


def test_draw_one_is_each_arms_own_default():
    from src.models.logreg import logreg_recommender as lr
    from src.models.xgb import xgb_recommender as xr
    from src.models.two_tower import runner_tower as rt
    from src.models.sasrec import sasrec_recommender as sr
    from src.models.transformer import transformer_recommender as tr
    from src.models.tfn import cross_attention_scorer as cas
    for arm in ("xgb", "xgb-fixed"):
        assert S.setting(arm, 1) == {k: xr.XGB_PARAMS[k] for k in S.DEFAULTS[arm]}
    for arm in ("logreg", "logreg-interaction"):
        assert S.setting(arm, 1) == {"C": lr.LOGREG_PARAMS["C"]}
    for arm, rate in (("two_tower", rt.DROPOUT_RATE), ("sasrec", sr.DROPOUT_RATE),
                      ("transformer", tr.DROPOUT_RATE), ("TFN", cas.DROPOUT_RATE)):
        assert S.setting(arm, 1) == {"dropout": rate, "width_multiplier": 1.0}
    assert (rt.DROPOUT_RATE, sr.DROPOUT_RATE) == (0.2, 0.1)


# --- equal budget, seed stream, validation runners, selection rule --------------------------------------------------

def test_equal_budget_and_seed_stream_across_arms(tmp_path):
    for arm in S.ARMS:
        settings = S.settings(arm)
        assert len(settings) == S.N_SETTINGS
        family_draws = [dict(s) for s in S.FILED_DRAWS[S.ARM_FAMILY[arm]]]
        assert settings[1:] == family_draws          # draws 2 to 8: the family's, the same for every member
        for draw in range(1, S.N_SETTINGS + 1):
            job = H.trial_job(arm, "C350-turnover", draw, str(tmp_path), str(tmp_path), str(tmp_path))
            assert job["seed"] == S.TRIAL_SEED
    for family in (S.TREES, S.LOGISTIC, S.NEURAL):
        arms = [a for a in S.ARMS if S.ARM_FAMILY[a] == family]
        assert len({json.dumps(S.settings(a)[1:], sort_keys=True) for a in arms}) == 1


def test_every_trial_scores_on_the_shared_held_out_runners():
    from src.data_gen.validation_runners import validation_runners
    runners = np.array([f"r{i:07d}" for i in range(1_200_000, 1_200_048) for _ in range(3)])
    held, ids = H._held_split(runners)
    assert ids == sorted(validation_runners(runners.tolist())) and len(ids) == 9
    assert set(runners[held]) == set(ids)


def _trial(arm, draw, score):
    return {"arm": arm, "draw": draw, "score": H.encode(float(score)), "setting": H.encode(S.setting(arm, draw))}


def test_selection_rule_lowest_then_ties():
    trials = [_trial("xgb", d, s) for d, s in zip(range(1, 9), (5, 3, 3, 4, 9, 9, 9, 9))]
    assert H.choose("xgb", trials)["draw"] == 2                        # tie: the lower draw
    trials = [_trial("logreg", d, 1.0) for d in range(1, 9)]
    smallest_c = min(range(1, 9), key=lambda d: S.setting("logreg", d)["C"])
    assert H.choose("logreg", trials)["draw"] == smallest_c            # tie: the smaller C
    trials = [_trial("sasrec", d, 10 - d) for d in range(1, 9)]
    assert H.choose("sasrec", trials)["draw"] == 8                     # lowest wins


def _write_trials(root, member, score=lambda arm, d: float(d), head="h", src="s"):
    for arm in S.ARMS:
        for d in range(1, 9):
            path = os.path.join(H.trial_dir(root, member, arm, d), "trial.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rec = {"schema": H.SCHEMA, "version": H.VERSION, "arm": arm, "member": member, "draw": d,
                   "seed": S.TRIAL_SEED, "setting": H.encode(S.setting(arm, d)),
                   "score": H.encode(score(arm, d)), "head": head,
                   "input_sha256": {"profiles.json": "p", "src": src, "training_logs": "l"},
                   "detail": {"deployed_model_sha256": f"{arm}-{d}"}}
            # logreg-interaction's trials carry the side score and the rows hash _score_interaction
            # writes; select() records the side choice from them and refuses trials without them.
            if arm == "logreg-interaction":
                rec["detail"].update(side_score=H.encode(float(d)), training_rows_sha256="rows")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rec, f)


def test_selection_reads_only_trial_files_and_refuses_gaps(tmp_path):
    root, member = str(tmp_path / "trials"), "C350-turnover"
    _write_trials(root, member, score=lambda arm, d: abs(d - 5.0))
    doc = H.select(root, member, str(tmp_path / "sel" / f"{member}.json"))
    assert {a: e["draw"] for a, e in doc["arms"].items()} == {a: 5 for a in S.ARMS}
    assert doc["arms"]["xgb"]["deployed_model_sha256"] == "xgb-5"
    assert H.read_selection(str(tmp_path / "sel"), member)["mode"] == "tuned"
    os.remove(os.path.join(H.trial_dir(root, member, "TFN", 3), "trial.json"))
    with pytest.raises(H.TuningRefused, match="missing trial"):
        H.select(root, member, str(tmp_path / "x.json"))


def test_selection_refuses_a_setting_that_is_not_the_filed_draw(tmp_path):
    root, member = str(tmp_path / "trials"), "C300-monotone"
    _write_trials(root, member)
    path = os.path.join(H.trial_dir(root, member, "logreg", 4), "trial.json")
    rec = json.load(open(path, encoding="utf-8"))
    rec["setting"] = H.encode({"C": 3.0})
    json.dump(rec, open(path, "w", encoding="utf-8"))
    with pytest.raises(H.TuningRefused, match="not the filed draw"):
        H.select(root, member, str(tmp_path / "x.json"))


def test_selection_refuses_trials_on_two_heads(tmp_path):
    root, member = str(tmp_path / "trials"), "C400-turnover"
    _write_trials(root, member)
    path = os.path.join(H.trial_dir(root, member, "xgb", 2), "trial.json")
    rec = json.load(open(path, encoding="utf-8"))
    rec["head"] = "other"
    json.dump(rec, open(path, "w", encoding="utf-8"))
    with pytest.raises(H.TuningRefused, match="HEADs"):
        H.select(root, member, str(tmp_path / "x.json"))


# --- never some arms only -------------------------------------------------------------------------------------

def test_equal_at_zero_is_draw_one_for_every_arm_and_a_partial_selection_is_refused(tmp_path):
    member = "C350-monotone"
    doc = H.equal_at_zero(member, str(tmp_path / f"{member}.json"))
    assert {a: e["draw"] for a, e in doc["arms"].items()} == {a: 1 for a in S.ARMS}
    assert H.read_selection(str(tmp_path), member)["mode"] == "equal_at_zero"
    del doc["arms"]["sasrec"]
    H.write_json(str(tmp_path / f"{member}.json"), doc)
    with pytest.raises(H.TuningRefused, match="never some arms only"):
        H.read_selection(str(tmp_path), member)


def test_a_cell_without_a_selection_directory_applies_nothing(monkeypatch):
    monkeypatch.delenv(H.SELECTION_ENV, raising=False)
    for config in ("logreg", "xgb", "sasrec", "TFN-noG", "oracle"):
        assert H.apply_for_cell(config, "turnover", 350.0) is None
    assert H._APPLIED == {}


def test_a_cell_applies_its_members_selection(monkeypatch, tmp_path):
    root, member = str(tmp_path / "trials"), "C350-turnover"
    _write_trials(root, member, score=lambda arm, d: abs(d - 3.0))
    H.select(root, member, str(tmp_path / "sel" / f"{member}.json"))
    monkeypatch.setenv(H.SELECTION_ENV, str(tmp_path / "sel"))
    rec = H.apply_for_cell("xgb", "turnover", 350.0)
    assert rec["draw"] == 3 and rec["arm"] == "xgb"
    from src.models.xgb import xgb_recommender as xr
    assert xr.XGBRecommender()._params["max_depth"] == S.setting("xgb", 3)["max_depth"]
    assert "n_jobs" not in xr.TUNING_SETTING                     # n_jobs is XGB_PARAMS's, 1
    assert xr.XGBRecommender()._params["n_jobs"] == 1
    with pytest.raises(H.TuningRefused, match="no tuning selection"):
        H.apply_for_cell("logreg", "monotone", 300.0)


# --- tuned cell ------------------------------------------------------------------------------------------------------------

def test_a_tuned_cell_at_seed_42_must_hold_the_chosen_trials_model():
    rec = {"arm": "sasrec", "member": "C350-turnover", "mode": "tuned", "draw": 4, "deployed_model_sha256": "abc"}
    H.check_cell(rec, "sasrec", 42, "abc")
    with pytest.raises(H.TuningRefused, match="is not the chosen trial's"):
        H.check_cell(rec, "sasrec", 42, "abd")
    H.check_cell(rec, "sasrec", 1042, "abd")                  # other seeds: the setting reused, no trial to match
    # one thread count everywhere, so the tree arms' cells are
    # checked too.
    for tree in ("xgb", "xgb-fixed"):
        H.check_cell({**rec, "arm": tree}, tree, 42, "abc")
        with pytest.raises(H.TuningRefused, match="is not the chosen trial's"):
            H.check_cell({**rec, "arm": tree}, tree, 42, "abd")
    H.check_cell({**rec, "arm": "TFN"}, "TFN-noG", 42, "abd")  # an ablation row has no trial of its own
    H.check_cell({**rec, "mode": "equal_at_zero"}, "sasrec", 42, "abd")


# --- the hooks ------------------------------------------------------------------------------------

def test_every_arm_exposes_the_hook():
    import importlib
    assert set(H.HOOK_MODULE) == set(S.ARMS)
    for arm, module in H.HOOK_MODULE.items():
        assert hasattr(importlib.import_module(module), "TUNING_SETTING"), arm
        assert importlib.import_module(module).TUNING_SETTING is None, arm      # unset, as by default


def test_a_setting_reaches_each_non_neural_arms_parameters():
    from src.models.logreg import logreg_recommender as lr
    from src.models.logreg import logreg_interaction_recommender as li
    from src.models.xgb import xgb_recommender as xr
    from src.models.xgb import xgb_fixed_recommender as xf
    H.apply("logreg", S.setting("logreg", 7), trial=True)
    assert lr.LogRegRecommender()._params["C"] == S.setting("logreg", 7)["C"]
    H.apply("logreg-interaction", S.setting("logreg-interaction", 2))
    assert li.TUNING_SETTING == {"C": S.setting("logreg-interaction", 2)["C"]}
    H.apply("xgb", S.setting("xgb", 8), trial=True)
    p = xr.XGBRecommender()._params
    assert {k: p[k] for k in xr.TUNING_KEYS} == S.setting("xgb", 8) and p["n_jobs"] == 1
    H.apply("xgb-fixed", S.setting("xgb-fixed", 5), trial=True)
    p = xf.XGBFixedRecommender()._params
    assert {k: p[k] for k in xr.TUNING_KEYS} == S.setting("xgb-fixed", 5) and p["n_jobs"] == 1
    H.restore()
    assert lr.LogRegRecommender()._params == lr.LOGREG_PARAMS and xr.TUNING_SETTING is None


def test_the_interaction_arm_trains_at_the_hooks_c_with_no_search_of_its_own(monkeypatch):
    from src.models.logreg import logreg_interaction_recommender as li
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, li.N_MAIN)).astype(np.float32)
    y = (rng.random(200) > 0.5).astype(int)
    groups = np.array([f"r{i % 20:07d}" for i in range(200)])
    monkeypatch.setattr(li, "build_training_data", lambda profiles, log_dir: (X, y, groups))
    monkeypatch.setattr(li, "loro_scores", lambda *a, **k: pytest.fail("searched"))
    H.apply("logreg-interaction", {"C": 0.5})
    r = li.LogRegInteractionRecommender()
    r.train([], "unused")
    assert r.pipeline.named_steps["logreg"].C == 0.5


def test_neural_settings_scale_the_width_list_and_set_dropout():
    import importlib
    for arm in ("sasrec", "transformer", "two_tower", "TFN"):
        before = {(m, n): getattr(importlib.import_module(m), n) for m, n, _ in H.WIDTH_LIST[arm]}
        H.apply(arm, {"dropout": 0.25, "width_multiplier": 2.0})
        for (m, n), v in before.items():
            assert getattr(importlib.import_module(m), n) == 2 * v, (m, n)
        for m, n in H.DROPOUT_LIST[arm]:
            assert getattr(importlib.import_module(m), n) == 0.25
        assert importlib.import_module(H.HOOK_MODULE[arm]).TUNING_SETTING == {"dropout": 0.25, "width_multiplier": 2.0}
        with pytest.raises(H.TuningRefused, match="already has"):
            H.apply(arm, {"dropout": 0.1, "width_multiplier": 1.0})
        H.restore()
        for (m, n), v in before.items():
            assert getattr(importlib.import_module(m), n) == v
    from src.models.tfn import multihead_scorer as mh
    H.apply("TFN", {"dropout": 0.1, "width_multiplier": 0.5})
    assert mh.HEAD_DIM == mh.ATTN_DIM // mh.N_HEADS == 8


def test_the_neural_hooks_reach_the_built_networks():
    from src.models.two_tower import plan_tower, runner_tower
    from src.models.tfn import tfn_recommender as tfn
    from src.models.sasrec import sasrec_recommender as sr
    H.apply("two_tower", {"dropout": 0.05, "width_multiplier": 0.5})
    rt_, pt_ = runner_tower.build_runner_tower(), plan_tower.build_plan_tower()
    assert (rt_.dense_1.units, rt_.dense_2.units, pt_.dense_1.units, pt_.dense_2.units) == (32, 16, 32, 16)
    assert rt_.dropout_1.rate == pt_.dropout_2.rate == 0.05
    H.apply("TFN", {"dropout": 0.2, "width_multiplier": 2.0})
    rec = tfn.TFNRecommender(config=tfn.ALL_CONFIGS[0], random_seed=42)
    assert rec.graph_encoder.hidden_dim == 64
    assert rec.scorer.W_h.shape == (2 * 128, 64)
    H.apply("sasrec", {"dropout": 0.15, "width_multiplier": 0.5})
    model = sr.SASRecModel(d_model=sr.D_MODEL, num_heads=sr.NUM_HEADS, d_ff=sr.D_FF, num_layers=sr.NUM_LAYERS,
                           dropout_rate=sr.DROPOUT_RATE, head_hidden=sr.HEAD_HIDDEN)
    assert (model.d_model, model.d_ff, model.head_dense.units, model.dropout_rate) == (32, 64, 16, 0.15)


# two_tower's three per-tower categorical embedding widths are hidden widths
# ("every hidden-width constant of the arm's own network"; not shared between towers, not a sequence length, input or
# output size), so they are in WIDTH_LIST["two_tower"], multiple 1, and a setting reaches the built layers.
ENTRY_14 = (("src.models.two_tower.runner_tower", "GENDER_EMBED_DIM", 1),
            ("src.models.two_tower.plan_tower", "ACTIVITY_TYPE_EMBED_DIM", 1),
            ("src.models.two_tower.plan_tower", "TRAINING_PHASE_EMBED_DIM", 1))


def test_entry_14_the_categorical_embedding_widths_are_listed_with_multiple_1():
    for entry in ENTRY_14:
        assert entry in H.WIDTH_LIST["two_tower"], entry


def test_entry_14_a_setting_reaches_the_built_embedding_layers_output_widths():
    from src.models.two_tower import plan_tower, runner_tower

    def widths():
        rt_, pt_ = runner_tower.build_runner_tower(), plan_tower.build_plan_tower()
        return (rt_.gender_embedding.output_dim, pt_.activity_type_embedding.output_dim,
                pt_.training_phase_embedding.output_dim)

    assert widths() == (2, 4, 2)                         # the arm's default (draw 1, m = 1)
    for m, expected in ((0.5, (1, 2, 1)), (1.0, (2, 4, 2)), (2.0, (4, 8, 4))):
        H.apply("two_tower", {"dropout": 0.2, "width_multiplier": m})
        assert widths() == expected, m
        H.restore()
    assert widths() == (2, 4, 2)


def test_scaled_refuses_a_width_it_would_have_to_round():
    assert H.scaled(64, 0.5, 4, "w") == 32
    with pytest.raises(H.TuningRefused):
        H.scaled(6, 0.5, 2, "w")
    with pytest.raises(H.TuningRefused):
        H.scaled(5, 0.5, 1, "w")
    for arm, widths in H.WIDTH_LIST.items():        # every declared m on every listed width is exact
        import importlib
        for m in (0.5, 1.0, 2.0):
            for module, name, mult in widths:
                H.scaled(getattr(importlib.import_module(module), name), m, mult, name)


# --- spawn, arguments only -----------------------------------------------------------------------------

def test_trials_run_in_spawn_processes_given_only_their_arguments(monkeypatch):
    seen = []

    class FakeProcess:
        def __init__(self, target, args):
            seen.append((target, args))
            self.exitcode = None

        def start(self):
            pass

        def join(self, timeout=None):
            self.exitcode = 0

    class FakeContext:
        Process = FakeProcess

    methods = []
    monkeypatch.setattr(H.multiprocessing, "get_context", lambda m: methods.append(m) or FakeContext())
    jobs = [{"arm": "xgb", "draw": d} for d in (1, 2, 3)]
    assert H.run_trials(jobs, workers=2) == [0, 0, 0]
    assert methods == ["spawn"]
    assert [t for t, _ in seen] == [H._trial_child] * 3
    assert [a for _, a in seen] == [(dict(j),) for j in jobs]


def test_a_tensorflow_trial_is_refused_outside_the_declared_start_up(tmp_path):
    script = (
        "import os, sys\n"
        f"sys.path.insert(0, {REPO!r})\n"
        "os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'\n"
        "import tensorflow\n"
        "from src.tuning import tuning_harness as H\n"
        f"job = H.trial_job('sasrec', 'C350-turnover', 1, {str(tmp_path / 'o')!r}, {str(tmp_path / 'p')!r}, "
        f"{str(tmp_path / 'w')!r})\n"
        "try:\n"
        "    H._trial_child(job)\n"
        "except RuntimeError as e:\n"
        "    print('REFUSED', 'keras_startup' in str(e))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=str(tmp_path),
                         timeout=300)
    assert "REFUSED True" in out.stdout, out.stdout + out.stderr
    assert not os.path.exists(tmp_path / "o" / "C350-turnover" / "sasrec" / "d1" / "trial.json")


# --- confirmatory runners -----------------------------------------------------------------------------------------------------------

def test_a_trial_refuses_a_cohort_holding_a_confirmatory_runner(tmp_path):
    from src.data_gen import profile_generator as pg
    from src.data_gen import evaluation_ranges as ER
    profiles = [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                     rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
                for i in range(1_200_000, 1_203_000)]   # the loader requires the cohort's size
    path = str(tmp_path / "profiles.json")
    pg.save_profiles(profiles, path, str(tmp_path / "profiles.csv"))
    assert len(H._refuse_evaluation_only(path)) == 3000    # the probe range: accepted
    doc = json.load(open(path, encoding="utf-8"))
    doc[-1]["runner_id"] = doc[-1]["runner_id"].replace("1202999", str(pg.CONFIRMATORY_FIRST_INDEX))
    assert pg.in_confirmatory_range(pg.runner_index(doc[-1]["runner_id"]))
    json.dump(doc, open(path, "w", encoding="utf-8"))
    with pytest.raises(ER.EvaluationOnlyRunner):
        H._refuse_evaluation_only(path)


# --- the near-zero-variance check on each fit's own rows ------------------------------------------------------------------

def _synthetic(n_runners=48, rows=10, cols=None):
    from src.models.logreg import logreg_interaction_recommender as li
    rng = np.random.default_rng(1)
    cols = cols or li.N_MAIN
    n = n_runners * rows
    X = rng.normal(size=(n, cols)).astype(np.float32)
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array([f"r{1_100_000 + i // rows:07d}" for i in range(n)])
    return X, y, groups


def test_the_interaction_search_checks_each_fits_own_rows(monkeypatch):
    from src.models.logreg import logreg_interaction_recommender as li
    calls = []
    monkeypatch.setattr(li.nzv, "flagged_scaled_columns",
                        lambda X, g: calls.append(len(set(np.asarray(g).tolist()))) or np.zeros(X.shape[1], bool))
    X, y, groups = _synthetic()
    li.loro_scores(X, y, groups, [1.0], 42)
    assert calls == [47] * 48                       # every fold, on its 47 runners' rows
    calls.clear()
    li.shared_split_scores(X, y, groups, [1.0], 42)
    assert calls == [39]


def test_logregs_trial_checks_its_39_runners_rows_before_the_fit(monkeypatch):
    from src.models.logreg import logreg_recommender as lr
    X, y, groups = _synthetic(cols=48)
    monkeypatch.setattr(lr, "build_training_data", lambda profiles, log_dir, return_runners=False: (X, y, groups))
    calls = []
    import src.data_gen.near_zero_variance as nzv
    monkeypatch.setattr(nzv, "flagged_scaled_columns",
                        lambda X_, g: calls.append((X_.shape[0], len(set(np.asarray(g).tolist()))))
                        or np.zeros(X_.shape[1], bool))

    class Arm:
        training_dir = "unused"

        class sim:
            class recommender:
                _params = dict(lr.LOGREG_PARAMS)
    out = H._score_logreg(Arm, [])
    assert calls == [(39 * 10, 39)]
    assert out["fit_rows"] == 390 and out["scored_rows"] == 90 and len(out["held_out_runners"]) == 9
