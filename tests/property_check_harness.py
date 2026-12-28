"""
Per-arm property check harness, imported by tests/test_property_check.py. Not a test module (no test_ prefix).

The runner set is an argument, "main" (drivers training[:8], harness training[:12]) or "young" (the 48's runners with
h < 5 in the training list's order: drivers the first 8, harness all 10). The harness store is the fixed relative
directory property_check_H, so log_id is the same in every process. Seed, weeks, read week and the driver runners are written
beside the captures.

    python -X utf8 -B tests/property_check_harness.py <world> <cohort> <main|young> <out.json> <tmp base>

Cohorts (k, rho, C, plant):
  A        k 1.0, rho default, C 300
  A2       as A                              (the null control's second run)
  K05      k 0.5
  R1       rho 1.0
  C350     C forced to 350 at PhysiologyCohort's construction (the positive control)
  P1       K05, with logreg's every input built at k 1.0 (plant (i), frozen inputs)
  P2       K05, with draw_runner_physiology called at k 1.0 (plant (ii), the draw ignores k)
  P3       k 1.0 with HERITAGE_GAIN_MEAN_ML = 192.0 (plant (iii), the SD-fixed construction)
Digests only; no arm value, between-arm figure, acceptance-limb value or estimand value is computed.

The harness draws its runners with its own fixed split seed, HARNESS_SPLIT_SEED = 42, independent of the study's
SPLIT_SEED (src/simulation/training_split.py). Of the 48 training runners at that seed, 10 have h < 5.
build_training_split is called unchanged; harness_split holds the module's seed at 42 for the call and restores it
after.

The calendar date is held fixed (fixed_calendar, CALENDAR_DATE), because two reads of the wall-clock date would
otherwise reach the captures: WearableSimulator.generate's record_date (src/data_gen/wearable_data.py) and
build_simulation_checkin's checkin_date (src/models/tfn/contraindication_engine.py). Nothing in src/ reads either
value.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import hashlib
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SETS = {"A": dict(), "A2": dict(), "K05": dict(k=0.5), "R1": dict(rho=1.0), "C350": dict(c=350.0),
        "P1": dict(k=0.5, frozen="logreg"), "P2": dict(k=0.5, ignore_k=True), "P3": dict(mean=192.0)}
CLASSES = {"logreg": ("logreg_simulation", "LogRegSimulation", "LogRegSimulation"),
           "xgb": ("xgb_simulation", "XGBSimulation", "XGBSimulation"),
           "sasrec": ("sasrec_simulation", "SASRecSimulation", "SASRecSimulation"),
           "transformer": ("transformer_simulation", "TransformerSimulation", "TransformerSimulation"),
           "two_tower": ("two_tower_simulation", "TwoTowerSimulation", None),
           "TFN": ("tfn_simulation", "TFNConfigSimulation", "TFNSimulation"),
           "TFN-no-physio": ("tfn_no_physio_simulation", "TFNNoPhysioSimulation", "TFNNoPhysioSimulation"),
           "TFN-no-fitness": ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation", "TFNNoFitnessSimulation"),
           "TFN-no-constraint": ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation",
                                 "TFNNoConstraintSimulation"),
           "xgb-fixed": ("xgb_fixed_simulation", "XGBFixedSimulation", "XGBFixedSimulation"),
           "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation",
                                  "LogRegInteractionSimulation"),
           "heuristic": ("oracle_simulation", "HeuristicSimulation", None),
           "oracle": ("oracle_simulation", "OracleSimulation", None)}
CONFIGS = ["logreg", "xgb", "sasrec", "transformer", "two_tower", "TFN", "TFN-no-fitness", "TFN-no-constraint",
           "xgb-fixed", "logreg-interaction", "heuristic", "oracle"]
SEED, N_COHORT, WEEKS = 42, 3000, 20
# The harness's own split seed.
HARNESS_SPLIT_SEED = 42


def harness_cohort() -> list:
    """The harness's cohort: the declared test cohort's indices 1,100,000 to 1,102,999 (named so that run()'s
    parameter `cohort` does not shadow it)."""
    from src.data_gen import profile_generator as pg
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in range(1_100_000, 1_100_000 + N_COHORT)]


def harness_split(profiles: list) -> tuple:
    """build_training_split(profiles) at HARNESS_SPLIT_SEED. The study's
    SPLIT_SEED is restored after the call, whatever it is."""
    from src.simulation import training_split as ts
    study = ts.SPLIT_SEED
    ts.SPLIT_SEED = HARNESS_SPLIT_SEED
    try:
        return ts.build_training_split(profiles)
    finally:
        ts.SPLIT_SEED = study


def stub_select(*args, **kwargs) -> dict:
    """A hash stub of the selection."""
    profile = kwargs.get("profile", args[0] if args else None)
    pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
    return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def made(cls, **attrs):
    """An instance with the named attributes and no __init__."""
    obj = object.__new__(cls)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def h(x) -> str:
    return hashlib.sha256(repr(x).encode()).hexdigest()[:20]


def entry(e):
    return sorted((k, v) for k, v in vars(e).items() if k != "log_id")


def per_runner(logs):
    return {rid: h([entry(e) for e in sorted(es, key=lambda e: (e.week_number, e.day_number))])
            for rid, es in logs.items()}


def state_digest(s):
    return h([(f.name, getattr(s, f.name).hex() if isinstance(getattr(s, f.name), float) else repr(getattr(s, f.name)))
              for f in dataclasses.fields(s)])


def params_record(p):
    return {f.name: getattr(p, f.name).hex() for f in dataclasses.fields(p)}


# The date every cohort process stamps where src/ reads the calendar. Any constant would do.
CALENDAR_DATE = datetime.date(2026, 11, 29)


@contextlib.contextmanager
def fixed_calendar(day: datetime.date = CALENDAR_DATE):
    """WearableSimulator.generate and build_simulation_checkin, when their caller passes no date, are
    given `day` instead of today's. build_simulation_checkin is replaced at each module name that calls it."""
    from src.data_gen import wearable_data as wd
    from src.models.tfn import contraindication_engine as ce
    from src.models.tfn import tfn_recommender as tr
    from src.simulation import tfn_no_physio_simulation as tnp

    generate = wd.WearableSimulator.__dict__["generate"]
    build = ce.build_simulation_checkin
    homes = (ce, tr, tnp)
    assert isinstance(generate, classmethod) and all(m.build_simulation_checkin is build for m in homes)

    def _generate(cls, profile, week_number, day_number, record_date=None):
        return generate.__func__(cls, profile, week_number, day_number, day if record_date is None else record_date)

    def _build(*a, checkin_date=None, **kw):
        return build(*a, checkin_date=day.isoformat() if checkin_date is None else checkin_date, **kw)

    wd.WearableSimulator.generate = classmethod(_generate)
    for m in homes:
        m.build_simulation_checkin = _build
    try:
        yield day
    finally:
        wd.WearableSimulator.generate = generate
        for m in homes:
            m.build_simulation_checkin = build


def run(world: str, cohort: str, runner_set: str) -> dict:
    """One cohort in the current working directory (a fresh temporary one): every capture, per runner."""
    from src.simulation import ground_truth_physiology as gt
    from src.simulation import runner_physiology as rp

    assert world in ("turnover", "monotone") and runner_set in ("main", "young")
    spec = SETS[cohort]
    k = spec.get("k", 1.0)
    rho = spec.get("rho", gt.VOLUME_ECONOMY_HISTORY_RATIO)
    frozen_arm = spec.get("frozen")
    gt.HERITAGE_GAIN_SCALE = k
    gt.VOLUME_ECONOMY_HISTORY_RATIO = rho
    if "mean" in spec:
        gt.HERITAGE_GAIN_MEAN_ML = spec["mean"]
    if spec.get("ignore_k"):
        _draw = gt.draw_runner_physiology

        def _draw_ignoring_k(*a, heritage_gain_scale=None, **kw):
            return _draw(*a, heritage_gain_scale=1.0, **kw)
        gt.draw_runner_physiology = _draw_ignoring_k
    built = []
    _init = rp.PhysiologyCohort.__init__

    def _keep(self, *a, **kw):
        if "c" in spec:
            kw["central_optimum_au_per_day"] = spec["c"]
            a = a[:2]
        _init(self, *a, **kw)
        built.append(self)

    rp.PhysiologyCohort.__init__ = _keep

    @contextlib.contextmanager
    def frozen(name):
        """Plant (i): the named arm's inputs built at k = 1."""
        if name != frozen_arm:
            yield
            return
        old = gt.HERITAGE_GAIN_SCALE
        gt.HERITAGE_GAIN_SCALE = 1.0
        try:
            yield
        finally:
            gt.HERITAGE_GAIN_SCALE = old

    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen import profile_generator as pg
    from src.data_gen.log_store import LogStore
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.simulation import run_world
    from src.simulation.seeding import replicate_seed
    from src.training import two_tower_pretrain

    profiles = harness_cohort()
    training, _ = harness_split(profiles)
    ages = {p.runner_id: p.training_age_years for p in training}
    if runner_set == "young":
        young = [p for p in training if p.training_age_years < 5.0]
        assert len(young) == 10, len(young)
        drivers_of, harness_of = young[:8], young
    else:
        drivers_of, harness_of = training[:8], training[:12]
    out = {"set_of_runners": runner_set, "world": world, "cohort": cohort, "k": k, "rho": rho, "set": spec,
           "mean_ml": gt.HERITAGE_GAIN_MEAN_ML, "training_age_years": ages, "seed": SEED, "weeks": WEEKS}
    out["params"] = {p.runner_id: params_record(rp.SimulatedPhysiology.for_profile(p, world=world).params)
                     for p in training}
    gen, drv, ev = {}, {}, {}
    for name, (mod_name, driver, generator) in CLASSES.items():
        module = importlib.import_module(f"src.simulation.{mod_name}")
        layer = module.NoConstraintLayer() if name == "TFN-no-constraint" else ConstraintLayer()
        with frozen(name):
            if generator or name == "two_tower":
                if name == "two_tower":
                    two_tower_pretrain._generate_training_logs(training, world)
                    where = two_tower_pretrain.TRAINING_DIR
                else:
                    g = made(getattr(module, generator), constraint=layer, _constraint=layer, seed=SEED, _seed=SEED,
                             world=run_world.World(world))
                    g._generate_training_logs(training)
                    where = getattr(module, "TRAINING_DIR", None) or getattr(module, "TRAINING_LOG_DIR")
                gen[name] = per_runner(LogStore(log_dir=where).load_all_runners())
                shutil.rmtree(where, ignore_errors=True)
            runners = drivers_of
            store = LogStore(log_dir=os.path.join("property_check_logs", name))
            rec = type("Stub", (), {"select_plan": staticmethod(stub_select), "config": None})()
            phys = rp.PhysiologyCohort(world=world)
            sim = made(getattr(module, driver), constraint=layer, _constraint=layer, store=store, _store=store,
                       recommender=rec, _recommender=rec, label=name, config=None, world=run_world.World(world),
                       _physiology=phys,
                       _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                       _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                       _prev_adherence={p.runner_id: 1.0 for p in runners},
                       _last_distance={p.runner_id: 0.0 for p in runners},
                       _rec_adherence={p.runner_id: 1.0 for p in runners},
                       _injury_flags={p.runner_id: False for p in runners},
                       _log_history={p.runner_id: [] for p in runners})
            if name == "two_tower":
                sim._select_plan = stub_select
            with replicate_seed(SEED), store.buffered():
                for week in range(1, WEEKS + 1):
                    if name == "TFN-no-fitness":
                        sim._run_week(runners, [module._zero_fitness_features(p) for p in runners], week,
                                      MARATHON_PHASE_SCHEDULE[week])
                    else:
                        sim._run_week(runners, week, MARATHON_PHASE_SCHEDULE[week])
            drv[name] = per_runner(store.load_all_runners())
            assert sim._physiology is phys, name
            ev[name] = {p.runner_id: state_digest(phys.of(p).race_day_state()) for p in runners}
    out["GEN"], out["DRV"], out["EVAL"] = gen, drv, ev

    # the selection boundary: the leak harness at its read week, models stubbed
    from tests import leak_harness as LH
    from src.simulation.replicate_matrix import MODULES, TFN_LABELS
    P = copy.deepcopy(harness_of)
    assert set(CONFIGS) <= set(MODULES) | set(TFN_LABELS), set(CONFIGS) - set(MODULES) - set(TFN_LABELS)
    out["read_week"] = LH.READ_WEEK

    def harness():
        d = "property_check_H"   # a fixed relative store, so log_id is the same in every process
        os.makedirs(d)
        H = LH.gen_logs(P, d, world=world)
        return LH.Harness(P, P, d), H
    A, H = harness()
    sel_out = {}
    for config in CONFIGS:
        with frozen(config):
            # the frozen plant's harness in a fresh subdirectory, under the same name
            if config == frozen_arm:
                os.makedirs("frozen_cwd")
                os.chdir("frozen_cwd")
            a, hh = harness() if config == frozen_arm else (A, H)
            phys = LH.replay_physiology(P, hh, world=world)
            with LH.selections() as sel:
                caps = a.run(config, P, hh, physiology=phys)
            if config == frozen_arm:
                os.chdir("..")
            sel_out[config] = {"L1": {r: h(v["L1"]) for r, v in caps.items()},
                               "L2": {r: h(v["L2"]) for r, v in caps.items()},
                               "L2_names": {r: [k for k, _ in v["L2"]] for r, v in caps.items()},
                               "SEL": {r: v for r, v in dict(sel).items()}}
    out["HARNESS"] = sel_out
    out["harness_runners"] = [p.runner_id for p in P]
    out["driver_runners"] = [p.runner_id for p in drivers_of]
    out["physiology_cohorts_built"] = len(built)
    out["cohort_settings_seen"] = sorted({(c.heritage_gain_scale, c.volume_economy_history_ratio,
                                           c.central_optimum_au_per_day) for c in built})
    return out


def main(world: str, cohort: str, runner_set: str, out_path: str, base: str) -> None:
    assert not os.environ.get("TALARIA_ACTION_AUDIT")
    out_path = str(Path(out_path).resolve())
    tmp = tempfile.mkdtemp(prefix="property_check_pin_", dir=base)
    back = os.getcwd()
    os.chdir(tmp)
    try:
        with contextlib.redirect_stdout(io.StringIO()), fixed_calendar():
            result = run(world, cohort, runner_set)
    finally:
        os.chdir(back)
        shutil.rmtree(tmp, ignore_errors=True)
    result["temporary_directory_deleted"] = not os.path.exists(tmp)
    result["source"] = {p: hashlib.sha256((ROOT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                        for p in ("src/simulation/ground_truth_physiology.py", "src/simulation/runner_physiology.py")}
    Path(out_path).write_text(json.dumps(result, indent=0, default=str) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
