"""
The pin of the per-arm property checks' declared conditions.

It pins what was declared before the run, over the arms claimed to
see the change. It does not pin the predictions that stay reported as falsified, and it pins no measured count: every
assertion is a set membership (a set of differing runners is empty, non-empty, or the whole set).

The conditions:
  (1) for every arm claimed to see the change, at least one runner differs at L1 or L2 (GEN for TFN-no-physio)
      between the two cohorts                                                      test_pin_1_*
  (2) every driver's EVAL differs for every runner (h < 5 for rho)                 test_pin_2_*
  (3) for rho, no h >= 5 runner moves in GEN or in the five drivers' DRV and EVAL  test_pin_3_*
  (4) the heuristic's L1, L2 and SEL are byte-identical under the check and under the positive control
                                                                                   test_pin_4_*
  (5) the null control is byte-identical and the positive control moves GEN, DRV and EVAL in every arm
                                                                                   test_pin_5_*
  (6) plants (i) to (iii) fail it: shown on a copy, not here.
The rule's pre-check (under k only heritage_gain_ml, responsiveness and fatigue_gain_k3 differ, by the factor
k; under rho no drawn field differs) is declared in the same rule and is pinned too (test_pin_step2_*), because the
rule's plant (iii) is caught there and nowhere else.

The arms claimed to see the change: the 11 generator arms (GEN)
and the oracle (its played outcomes). At the selection boundary they are the harness's 10 learned configurations and
the oracle, and TFN-no-physio through GEN. The heuristic is not claimed: it reads only the pool, so (4) requires its
boundary invariant, under the check and under the positive control.

Settings (the harness, tests/property_check_harness.py): seed 42; N = 48 generator runners (10 with h < 5),
8 driver runners and 12 harness runners on the main set, 8 and 10 on the young set (all h < 5); training length
20 weeks; read week 9 (leak_harness.READ_WEEK); both worlds. Check K: k 1 (A) against k 0.5 (K05). Check R: rho 1
(R1) against the default (A). Null: A against A2. Positive: C 300 (A) against C 350 (C350).
The two limits: TFN-no-physio's selection boundary is read from GEN only (it is
not in the harness); each arm's training tensors are not rebuilt (GEN stands for them).

Each cohort runs in its own process (tests/property_check_harness.py); about two minutes each.

The harness draws its runners with its own fixed split seed, 42, independent of
the study's SPLIT_SEED. test_pin_the_harness_draws_its_runners_at_its_own_split_seed_42 pins the runner sets it
draws to the declared ones, under the study's seed and under two others.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tests" / "property_check_harness.py"
WORLDS = ("turnover", "monotone")
MAIN, YOUNG = ("A", "A2", "K05", "R1", "C350"), ("A", "A2", "R1", "C350")
K_CHECK = 0.5
SCALED = ("heritage_gain_ml", "responsiveness", "fatigue_gain_k3")
FIVE = ("logreg", "xgb", "logreg-interaction", "xgb-fixed", "heuristic")
HARNESS_CLAIMED = ("logreg", "xgb", "sasrec", "transformer", "two_tower", "TFN", "TFN-no-fitness", "TFN-no-constraint",
                   "xgb-fixed", "logreg-interaction", "oracle")
GEN_ONLY_CLAIMED = ("TFN-no-physio",)
WORKERS = max(1, min(9, (os.cpu_count() or 2) // 2))


# The declared runner sets, the harness's cohort split at seed 42: the 48 training
# ids in the order build_training_split returns them, and the 10 with h < 5, each "|"-joined, sha256.
REGISTERED_TRAINING_IDS_SHA256 = "a39048b81991de6a39f043217f7f4f8c845f10ac28a76c9b34c4191984a0e0a4"
REGISTERED_YOUNG_IDS_SHA256 = "6956fa8f7ff91a0f99e8eb8c56b2b806bba25ad6c4349cf7a662f674fd744031"


def test_pin_the_harness_draws_its_runners_at_its_own_split_seed_42():
    """The harness's runner sets are the declared ones whatever the study's SPLIT_SEED is, and
    the study's seed is left as it was. It fails if the harness reads the study's seed again."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.simulation import training_split as ts
    from tests import property_check_harness as H
    assert H.HARNESS_SPLIT_SEED == 42
    study = ts.SPLIT_SEED
    profiles = H.harness_cohort()
    for seed in (study, study + 1, 42):
        ts.SPLIT_SEED = seed
        try:
            training, _ = H.harness_split(profiles)
            assert ts.SPLIT_SEED == seed, "harness_split did not restore the study's seed"
        finally:
            ts.SPLIT_SEED = study
        young = [p for p in training if p.training_age_years < 5.0]
        got = hashlib.sha256("|".join(p.runner_id for p in training).encode()).hexdigest()
        assert got == REGISTERED_TRAINING_IDS_SHA256, (
            f"with the study's SPLIT_SEED at {seed}, the harness's training runners are not the registered ones")
        assert len(young) == 10, len(young)
        assert hashlib.sha256("|".join(p.runner_id for p in young).encode()).hexdigest() == \
            REGISTERED_YOUNG_IDS_SHA256
        assert not any(p.training_age_years < 5.0 for p in training[:12])


def _run_world(world: str, where: Path) -> dict:
    jobs = [(c, s) for s in ("main", "young") for c in (MAIN if s == "main" else YOUNG)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("TALARIA_ACTION_AUDIT", None)
    pending, running, done = list(jobs), {}, {}
    while pending or running:
        while pending and len(running) < WORKERS:
            c, s = pending.pop(0)
            out = where / f"{s}_{world}_{c}.json"
            log = open(where / f"{s}_{world}_{c}.log", "w", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(HARNESS), world, c, s, str(out),
                                     str(where)], cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
            running[(c, s)] = (proc, log, out)
        for key, (proc, log, out) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                assert proc.returncode == 0, (key, (where / f"{key[1]}_{world}_{key[0]}.log").read_text()[-3000:])
                done[key] = json.loads(out.read_text(encoding="utf-8"))
                del running[key]
        time.sleep(1.0)
    first = done[("A", "main")]
    for key, x in done.items():
        assert x["source"] == first["source"] and x["temporary_directory_deleted"], key
        assert x["seed"] == 42 and x["weeks"] == 20 and x["read_week"] == 9, key
    return done


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    cache = {}

    def get(world):
        if world not in cache:
            cache[world] = _run_world(world, tmp_path_factory.mktemp(f"pin_{world}"))
        return cache[world]
    return get


def differ(a: dict, b: dict, keep=None) -> set:
    """The runners whose digests differ between two {runner: digest} maps (the same runners in both)."""
    assert a.keys() == b.keys()
    return {r for r in a if (keep is None or keep(r)) and a[r] != b[r]}


def young_of(x):
    age = x["training_age_years"]
    return lambda r: age[r] < 5.0


def old_of(x):
    age = x["training_age_years"]
    return lambda r: age[r] >= 5.0


def _all_cells(a, b):
    cells = {}
    for cap in ("GEN", "DRV", "EVAL"):
        for arm in a[cap]:
            cells[(arm, cap)] = differ(a[cap][arm], b[cap][arm])
    for arm, v in a["HARNESS"].items():
        for lv in ("L1", "L2", "SEL"):
            cells[(arm, lv)] = differ(v[lv], b["HARNESS"][arm][lv])
    return cells


def _settings(x):
    return [list(map(float, s)) for s in x["cohort_settings_seen"]]


@pytest.mark.parametrize("world", WORLDS)
def test_pin_the_settings_reached_each_cohort(runs, world):
    r = runs(world)
    a = r[("A", "main")]
    rho = a["rho"]
    assert {tuple(s) for s in map(tuple, _settings(a))} == {(1.0, rho, 300.0)}
    assert {tuple(s) for s in map(tuple, _settings(r[("K05", "main")]))} == {(K_CHECK, rho, 300.0)}
    assert {tuple(s) for s in map(tuple, _settings(r[("R1", "main")]))} == {(1.0, 1.0, 300.0)}
    assert {tuple(s) for s in map(tuple, _settings(r[("C350", "main")]))} == {(1.0, rho, 350.0)}
    assert rho != 1.0
    y = r[("A", "young")]
    assert all(young_of(y)(rid) for rid in y["harness_runners"] + y["driver_runners"])
    assert not any(young_of(a)(rid) for rid in a["harness_runners"] + a["driver_runners"])


@pytest.mark.parametrize("world", WORLDS)
def test_pin_5_the_null_control_is_byte_identical(runs, world):
    r = runs(world)
    for s in ("main", "young"):
        moved = {k: v for k, v in _all_cells(r[("A", s)], r[("A2", s)]).items() if v}
        assert not moved, (s, sorted(moved))
        assert r[("A", s)]["params"] == r[("A2", s)]["params"], s


@pytest.mark.parametrize("world", WORLDS)
def test_pin_5_the_positive_control_moves_gen_drv_and_eval_in_every_arm(runs, world):
    r = runs(world)
    for s in ("main", "young"):
        cells = _all_cells(r[("A", s)], r[("C350", s)])
        still = sorted(k for k, v in cells.items() if k[1] in ("GEN", "DRV", "EVAL") and not v)
        assert not still, (s, still)


@pytest.mark.parametrize("world", WORLDS)
def test_pin_step2_k_scales_three_fields_by_k_and_rho_draws_nothing(runs, world):
    r = runs(world)
    a, b, r1 = r[("A", "main")], r[("K05", "main")], r[("R1", "main")]
    bad = set()
    for rid, pa in a["params"].items():
        pb = b["params"][rid]
        moved = {f for f in pa if pa[f] != pb[f]}
        ratio_ok = all(abs(float.fromhex(pb[f]) / float.fromhex(pa[f]) - K_CHECK) <= 1e-12 * K_CHECK for f in SCALED
                       if f in moved)
        if moved != set(SCALED) or not ratio_ok:
            bad.add(rid)
    assert not bad, sorted(bad)
    assert a["params"] == r1["params"]


@pytest.mark.parametrize("world", WORLDS)
def test_pin_1_check_k_reaches_every_arm_claimed_to_see_it(runs, world):
    r = runs(world)
    a, b = r[("A", "main")], r[("K05", "main")]
    unreached = [arm for arm in HARNESS_CLAIMED
                 if not (differ(a["HARNESS"][arm]["L1"], b["HARNESS"][arm]["L1"])
                         or differ(a["HARNESS"][arm]["L2"], b["HARNESS"][arm]["L2"]))]
    unreached += [arm for arm in GEN_ONLY_CLAIMED if not differ(a["GEN"][arm], b["GEN"][arm])]
    assert not unreached, unreached


@pytest.mark.parametrize("world", WORLDS)
def test_pin_1_check_rho_reaches_every_arm_claimed_to_see_it_in_runners_under_5_years(runs, world):
    r = runs(world)
    ya, yr1 = r[("A", "young")], r[("R1", "young")]
    a, r1 = r[("A", "main")], r[("R1", "main")]
    unreached = [arm for arm in HARNESS_CLAIMED
                 if not (differ(yr1["HARNESS"][arm]["L1"], ya["HARNESS"][arm]["L1"])
                         or differ(yr1["HARNESS"][arm]["L2"], ya["HARNESS"][arm]["L2"]))]
    unreached += [arm for arm in GEN_ONLY_CLAIMED if not differ(r1["GEN"][arm], a["GEN"][arm], young_of(a))]
    assert not unreached, unreached


@pytest.mark.parametrize("world", WORLDS)
def test_pin_2_check_k_moves_every_drivers_eval_for_every_runner(runs, world):
    r = runs(world)
    a, b = r[("A", "main")], r[("K05", "main")]
    short = {arm: sorted(set(a["EVAL"][arm]) - differ(a["EVAL"][arm], b["EVAL"][arm])) for arm in a["EVAL"]}
    assert not {k: v for k, v in short.items() if v}, short


@pytest.mark.parametrize("world", WORLDS)
def test_pin_2_check_rho_moves_every_drivers_eval_for_every_runner_under_5_years(runs, world):
    r = runs(world)
    ya, yr1 = r[("A", "young")], r[("R1", "young")]
    short = {arm: sorted(set(ya["EVAL"][arm]) - differ(yr1["EVAL"][arm], ya["EVAL"][arm])) for arm in ya["EVAL"]}
    assert not {k: v for k, v in short.items() if v}, short


@pytest.mark.parametrize("world", WORLDS)
def test_pin_3_check_rho_moves_no_runner_of_5_years_or_more(runs, world):
    r = runs(world)
    a, r1 = r[("A", "main")], r[("R1", "main")]
    old = old_of(a)
    moved = {("GEN", arm): differ(r1["GEN"][arm], a["GEN"][arm], old) for arm in a["GEN"]}
    for arm in FIVE:
        moved[("DRV", arm)] = differ(r1["DRV"][arm], a["DRV"][arm], old)
        moved[("EVAL", arm)] = differ(r1["EVAL"][arm], a["EVAL"][arm], old)
    assert not {k: v for k, v in moved.items() if v}, sorted(k for k, v in moved.items() if v)
    assert any(old(rid) for rid in a["GEN"]["logreg"]) and all(old(rid) for rid in a["EVAL"]["logreg"])


@pytest.mark.parametrize("world", WORLDS)
def test_pin_4_the_heuristics_boundary_is_invariant_under_the_checks_and_the_positive_control(runs, world):
    r = runs(world)
    pairs = {"check K": (r[("A", "main")], r[("K05", "main")]),
             "check R": (r[("R1", "young")], r[("A", "young")]),
             "positive, main": (r[("A", "main")], r[("C350", "main")]),
             "positive, young": (r[("A", "young")], r[("C350", "young")])}
    moved = {(name, lv): differ(x["HARNESS"]["heuristic"][lv], y["HARNESS"]["heuristic"][lv])
             for name, (x, y) in pairs.items() for lv in ("L1", "L2", "SEL")}
    assert not {k: v for k, v in moved.items() if v}, sorted(k for k, v in moved.items() if v)
