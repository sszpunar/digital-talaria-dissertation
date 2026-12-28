"""
The side variant's C in a tuned run.

In a tuned run `logreg-interaction-shared` trains at the shared-split choice over the same eight family-1 C values
(each fitted on the 39, scored by mean log-loss on the 9's rows; lowest wins; an exact tie to the smaller C;
refitted on all 48), chosen once per member at training seed 42 and reused at 1042 to 4042; under the fall-back,
draw 1. The selection records, for logreg-interaction, the draw with the lowest `side_score`
beside the governing choice, and the variant's cell applies it, with a check that the trials' rows (read from the
governing arm's training directory in each trial) equal the variant's own directory's rows.

The stand-in trials below are constructed records (no training). The two cell tests are the matrix's own cells
(`_Arm`, `run_cell`) on the declared test cohort (tests/conftest.py, indices 1,100,000 up), never the study cohort, at
stand-in seeds (T, R) with the trial seed patched to T for the test: the seed-42 check is
exercised at a seed that is not filed.
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import numpy as np
import pytest

from src.evaluation import estimand as E
from src.simulation import run_world
from src.tuning import tuning_harness as H
from src.tuning import tuning_spec as S

from tests.test_matrix_configs import matrix  # noqa: F401  (the fixture: test cohort, FROZEN, N cut)

ARM = "logreg-interaction"
VARIANT = "logreg-interaction-shared"
T, R = 900401, 900402          # stand-ins (test_matrix_configs.test_the_stand_in_seeds_are_not_filed)
WORLD = "turnover"
C = run_world.DEFAULT_C
GOVERNING_DRAW = 5             # the governing (loro) score's lowest draw in these trials
SIDE_DRAW = 7                  # the side score's lowest: tied with draw 1, and draw 7's C is the smaller
ROWS = "rows-48"


@pytest.fixture(autouse=True)
def _restore():
    yield
    H.restore()


def _c(draw: int) -> float:
    return S.setting(ARM, draw)["C"]


def test_the_stand_in_draws_tie_on_side_score_at_two_cs_and_differ_from_the_governing_choice():
    """The trials below rest on these filed values: draw 7's C is below draw 1's (1.0), and neither is draw 5's."""
    assert _c(SIDE_DRAW) < _c(1) == 1.0
    assert GOVERNING_DRAW not in (1, SIDE_DRAW)


def _side_score(d: int) -> float:
    return 0.25 if d in (1, SIDE_DRAW) else 0.5 + d / 100.0       # an exact tie between draws 1 and 7


def _write_trials(root, member, rows=lambda d: ROWS, side=_side_score, model=lambda arm, d: f"{arm}-{d}"):
    """Every arm's eight trial.json files, as the harness writes them; logreg-interaction's carry the side score and
    the rows hash _score_interaction writes."""
    for arm in S.ARMS:
        for d in range(1, S.N_SETTINGS + 1):
            path = os.path.join(H.trial_dir(root, member, arm, d), "trial.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            detail = {"deployed_model_sha256": model(arm, d)}
            if arm == ARM:
                if side is not None:
                    detail["side_score"] = H.encode(float(side(d)))
                if rows is not None:
                    detail["training_rows_sha256"] = rows(d)
            rec = {"schema": H.SCHEMA, "version": H.VERSION, "arm": arm, "member": member, "draw": d,
                   "seed": S.TRIAL_SEED, "setting": H.encode(S.setting(arm, d)),
                   "score": H.encode(abs(d - float(GOVERNING_DRAW))), "head": "h",
                   "input_sha256": {"profiles.json": "p", "src": "s", "training_logs": "l"},
                   "detail": detail}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rec, f)


# --- the selection: the side choice recorded beside the governing ------------------------------------------------------

def test_selection_records_the_side_variants_choice_beside_the_governing(tmp_path):
    root, member = str(tmp_path / "trials"), "C350-turnover"
    _write_trials(root, member)
    doc = H.select(root, member, str(tmp_path / "sel" / f"{member}.json"))
    entry = doc["arms"][ARM]
    assert entry["draw"] == GOVERNING_DRAW                              # the governing choice, unchanged
    side = entry["side"]
    assert side["config"] == VARIANT
    assert side["draw"] == SIDE_DRAW                                    # lowest side score; the tie to the smaller C
    assert H.decode(side["setting"]) == S.setting(ARM, SIDE_DRAW)
    assert H.decode(side["side_score"]) == 0.25
    assert [H.decode(s) for s in side["side_scores"]] == [_side_score(d) for d in range(1, 9)]
    assert side["training_rows_sha256"] == ROWS
    assert side["deployed_model_sha256"] == f"{ARM}-{SIDE_DRAW}"
    back = H.read_selection(str(tmp_path / "sel"), member)
    assert back["arms"][ARM]["side"]["draw"] == SIDE_DRAW


def test_the_side_choice_is_the_lowest_side_score_then_the_smaller_c_then_the_lower_draw():
    def trial(d, s):
        return {"arm": ARM, "draw": d, "setting": H.encode(S.setting(ARM, d)), "score": H.encode(9.0),
                "detail": {"side_score": H.encode(float(s))}}
    trials = [trial(d, _side_score(d)) for d in range(1, 9)]
    assert H.choose_side(trials)["draw"] == SIDE_DRAW                   # tie at 0.25: the smaller C (draw 7)
    trials = [trial(d, 1.0 + d) for d in range(1, 9)]
    assert H.choose_side(trials)["draw"] == 1                           # lowest wins
    trials = [trial(d, 0.1 if d == 3 else 0.9) for d in range(1, 9)]
    assert H.choose_side(trials)["draw"] == 3


def test_selection_refuses_side_scores_on_unequal_rows_or_missing(tmp_path):
    root, member = str(tmp_path / "trials"), "C300-monotone"
    _write_trials(root, member, rows=lambda d: "other" if d == 4 else ROWS)
    with pytest.raises(H.TuningRefused, match="rows"):
        H.select(root, member, str(tmp_path / "x.json"))
    _write_trials(root, member, rows=None)
    with pytest.raises(H.TuningRefused, match="rows"):
        H.select(root, member, str(tmp_path / "x.json"))
    _write_trials(root, member, side=None)
    with pytest.raises(H.TuningRefused, match="side score"):
        H.select(root, member, str(tmp_path / "x.json"))


def test_the_interaction_trial_records_the_hash_of_the_rows_it_scored(monkeypatch):
    from src.models.logreg import logreg_interaction_recommender as li
    rng = np.random.default_rng(3)
    groups = np.array([f"r{1_100_000 + i // 6:07d}" for i in range(48 * 6)])
    X = rng.normal(size=(len(groups), li.N_MAIN)).astype(np.float32)
    y = (rng.random(len(groups)) < 0.5).astype(int)
    monkeypatch.setattr(li, "build_training_data", lambda profiles, log_dir: (X, y, groups))
    H.apply(ARM, {"C": 1.0})

    class Arm:
        training_dir = "unused"
    out = H._score_interaction(Arm, [], T)
    assert out["training_rows_sha256"] == H.rows_sha256(X, y, groups)
    y2 = y.copy()
    y2[0] = 1 - y2[0]
    assert H.rows_sha256(X, y2, groups) != out["training_rows_sha256"]     # a label moves it
    assert H.rows_sha256(X, y, groups[::-1]) != out["training_rows_sha256"]


# --- the variant's cell: the side choice applied -----------------------------------------------------------------------

def test_the_variant_cell_takes_the_side_choice_and_the_governing_cell_its_own(monkeypatch, tmp_path):
    from src.models.logreg import logreg_interaction_recommender as li
    root, member = str(tmp_path / "trials"), E.member_of(WORLD, C)
    _write_trials(root, member)
    H.select(root, member, str(tmp_path / "sel" / f"{member}.json"))
    monkeypatch.setenv(H.SELECTION_ENV, str(tmp_path / "sel"))
    rec = H.apply_for_cell(VARIANT, WORLD, C)
    assert (rec["arm"], rec["draw"], rec["mode"]) == (ARM, SIDE_DRAW, "tuned")
    assert li.TUNING_SETTING == {"C": _c(SIDE_DRAW)}
    assert rec["deployed_model_sha256"] == f"{ARM}-{SIDE_DRAW}"
    assert rec["side"]["training_rows_sha256"] == ROWS
    H.restore()
    rec = H.apply_for_cell(ARM, WORLD, C)
    assert rec["draw"] == GOVERNING_DRAW and li.TUNING_SETTING == {"C": _c(GOVERNING_DRAW)}
    assert "side" not in rec


def test_the_variant_under_equal_at_zero_trains_at_draw_1(monkeypatch, tmp_path):
    from src.models.logreg import logreg_interaction_recommender as li
    member = E.member_of(WORLD, C)
    H.equal_at_zero(member, str(tmp_path / f"{member}.json"))
    monkeypatch.setenv(H.SELECTION_ENV, str(tmp_path))
    rec = H.apply_for_cell(VARIANT, WORLD, C)
    assert (rec["draw"], rec["mode"]) == (1, "equal_at_zero") and li.TUNING_SETTING == {"C": 1.0}


def test_a_tuned_selection_without_the_side_choice_refuses_the_variant(monkeypatch, tmp_path):
    root, member = str(tmp_path / "trials"), E.member_of(WORLD, C)
    _write_trials(root, member)
    doc = H.select(root, member, str(tmp_path / "sel" / f"{member}.json"))
    del doc["arms"][ARM]["side"]
    H.write_json(str(tmp_path / "sel" / f"{member}.json"), doc)
    monkeypatch.setenv(H.SELECTION_ENV, str(tmp_path / "sel"))
    with pytest.raises(H.TuningRefused, match="side"):
        H.apply_for_cell(VARIANT, WORLD, C)
    assert H.apply_for_cell(ARM, WORLD, C)["draw"] == GOVERNING_DRAW    # the governing cell is not affected


def test_the_variant_cell_check_at_the_trial_seed(monkeypatch):
    rec = {"arm": ARM, "member": "C350-turnover", "mode": "tuned", "draw": SIDE_DRAW,
           "deployed_model_sha256": "m", "side": {"chosen_by": "shared_split", "training_rows_sha256": ROWS}}
    H.check_side_cell(rec, VARIANT, S.TRIAL_SEED, "m", lambda: ROWS)
    with pytest.raises(H.TuningRefused, match="rows"):
        H.check_side_cell(rec, VARIANT, S.TRIAL_SEED, "m", lambda: "other")
    with pytest.raises(H.TuningRefused, match="model"):
        H.check_side_cell(rec, VARIANT, S.TRIAL_SEED, "n", lambda: ROWS)
    never = lambda: pytest.fail("rows read where no check applies")
    H.check_side_cell(rec, VARIANT, S.TRIAL_SEED + 1000, "n", never)   # 1042: the choice reused, no trial to match
    H.check_side_cell({**rec, "mode": "equal_at_zero"}, VARIANT, S.TRIAL_SEED, "n", never)
    H.check_side_cell(None, VARIANT, S.TRIAL_SEED, "n", never)
    H.check_side_cell(rec, ARM, S.TRIAL_SEED, "n", never)              # the governing cell: check_cell


# --- the matrix's own cells, on the test cohort at stand-in seeds ------------------------------------------------------

def _governing_at_side_c(M, profiles):
    """What a logreg-interaction trial at the side draw holds, made in this process: the governing arm trained at that
    C by the matrix's own _train (in the governing arm's own training directory, as in a trial), its model's hash, and
    the hash of the rows the trial scores (from the whole cohort's profiles, as _trial_body passes them)."""
    from src.models.logreg import logreg_interaction_recommender as li
    H.apply(ARM, S.setting(ARM, SIDE_DRAW))
    gov = M._Arm(ARM, T, WORLD, C)
    with contextlib.redirect_stdout(io.StringIO()):
        gov._train()
    model = gov.training_fingerprint()["model_sha256"]
    rows = H.rows_sha256(*li.build_training_data(profiles, gov.training_dir))
    H.restore()
    return gov.training_dir, model, rows


def _tuned_selection(tmp_path, member, rows, model):
    root = str(tmp_path / "trials")
    _write_trials(root, member, rows=lambda d: rows,
                  model=lambda arm, d: model if (arm, d) == (ARM, SIDE_DRAW) else f"{arm}-{d}")
    H.select(root, member, str(tmp_path / "sel" / f"{member}.json"))
    return str(tmp_path / "sel")


def test_a_tuned_variant_cell_trains_at_the_side_c_on_rows_equal_to_the_trials(matrix, test_cohort, tmp_path,
                                                                               monkeypatch):
    M, arms = matrix
    monkeypatch.setattr(S, "TRIAL_SEED", T)          # the seed-42 check, at a stand-in seed
    _, model, rows = _governing_at_side_c(M, list(test_cohort))
    monkeypatch.setenv(H.SELECTION_ENV, _tuned_selection(tmp_path, E.member_of(WORLD, C), rows, model))
    with contextlib.redirect_stdout(io.StringIO()):
        rc = M.run_cell(VARIANT, T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=C)
    assert rc == 0, open(M.FAILURES_LOG, encoding="utf-8").read() if os.path.exists(M.FAILURES_LOG) else rc
    arm = arms[0]
    assert arm.config == VARIANT and arm.sim.recommender.tuning_mode == "shared_split"
    assert arm.sim.recommender.pipeline.named_steps["logreg"].C == _c(SIDE_DRAW)      # not the governing draw's C
    assert arm.sim.recommender.record["chosen_C"] == _c(SIDE_DRAW)
    assert arm.training_dir == os.path.join("data", "logreg_interaction_shared", "training_logs")
    tuned = arm.sim._training_fingerprint["tuning"]                       # what the race-day manifests record
    assert (tuned["arm"], tuned["draw"], tuned["mode"], tuned["chosen_by"]) == (ARM, SIDE_DRAW, "tuned", "shared_split")
    meta = json.load(open(os.path.join(M._run_dir(VARIANT, T, R, WORLD, C), "meta.json"), encoding="utf-8"))
    assert meta["training"]["model_sha256"] == model                   # the side trial's refit, on equal rows


def test_a_tuned_variant_cell_is_refused_when_its_own_directorys_rows_differ(matrix, test_cohort, tmp_path,
                                                                            monkeypatch):
    """The trials' rows equal the governing directory's; the variant's own directory loses one runner after it trains
    (so its model, fitted before, still equals the trial's). The check must read the variant's own directory."""
    M, _ = matrix
    monkeypatch.setattr(S, "TRIAL_SEED", T)
    gov_dir, model, rows = _governing_at_side_c(M, list(test_cohort))
    monkeypatch.setenv(H.SELECTION_ENV, _tuned_selection(tmp_path, E.member_of(WORLD, C), rows, model))
    real_train = M._Arm._train

    def train_then_drop_a_runner(self):
        real_train(self)
        name = sorted(f for f in os.listdir(self.training_dir) if f.endswith(".json"))[0]
        os.remove(os.path.join(self.training_dir, name))
    monkeypatch.setattr(M._Arm, "_train", train_then_drop_a_runner)
    with pytest.raises(H.TuningRefused, match="rows"), contextlib.redirect_stdout(io.StringIO()):
        M._Arm(VARIANT, T, WORLD, C).prepare()
    from src.models.logreg import logreg_interaction_recommender as li
    assert H.rows_sha256(*li.build_training_data(list(test_cohort), gov_dir)) == rows   # the governing's still equal
