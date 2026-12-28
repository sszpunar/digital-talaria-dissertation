"""
The per-runner race-day file every driver writes after week 20.

Every driver writes, per runner, after week 20, `runner_id`, race-day performance, `floored_raceday`, the minimum
start-of-day performance over t = 0 to 140, taken from the same state each morning's reading is computed from and as
the block runs, and `vdot0`, from `runner_vdot(profile)`; one file per (arm, member, cohort, seed pair), with a
manifest, the file and its manifest as `src.evaluation.estimand` defines them.

What is read, and where
- Mornings t = 0 to 139: `SimulatedPhysiology.reading` keeps the least performance of the state each morning's
  reading is computed from, and which mornings it read, as the block runs (runner_physiology.py).
- t = 140: `race_day_state()`, the race-day read; its performance is the race-day
  performance and enters the minimum.
- A runner whose 140 mornings were not all read is refused, not written.

What names the file (none is chosen here)
- member: the run's world and C, which must be one of the six declared members (`estimand.member_of`);
- cohort: the index ranges, the study cohort r00000 to r02999 and the confirmatory cohort r2000000 to r2002999;
- seed pair: (training seed, replicate seed), which must be one of the estimand's five. A reference (heuristic, the
  oracle) takes no training seed (replicate_matrix.py: "their cells are the same runs"), so under the one-to-one pairs
  its replicate seed names the pair.
A run outside them (another C, the test cohort, a run with no replicate seed such as a module's own CLI, or a
(t, r) that is not one of those pairs) can be named by no file: none is written, and the driver records why in
`race_day_not_written`. `race_day_file` is the path written, or None.

The manifest's provenance is the training-log manifests' (log_provenance.expected_manifest): the profiles' hash
(`profiles_sha256`, None unless the runners are the loader's file's), the driver module's source closure and its
hash, and the runtime versions.

Beside the race-day file, the panel file (`src.evaluation.panels`), named and refused as the race-day file is, with
the same provenance. Its rows are built from this run's own log store (exactly 140 entries per runner, or refused),
the world's week context at the run's replicate seed, the plan-maker's gate record where it keeps one (`gate_log`,
TFN's gate sites), and, in the turnover world, each runner's w* from its drawn parameters (true state, for reporting
only). Both files' rows are built before either is written, so a refusal writes neither. `panel_file` is the path
written, or None.

Each runner's panel row also carries, per week, the executed dose (goal RPE x executed duration, the Foster dose the
generator records): the sum of the doses its own physiology's `record` computed that week
(`SimulatedPhysiology.executed_doses`), checked against the log's executed sessions by `panels.runner_weeks`.

Both manifests record the strength aerobic fraction f when it is not 0, as k and rho are recorded
(settings_override.manifest_overrides: nothing at the defaults). The f recorded is the run's own, its
PhysiologyCohort's, fixed at the cohort's construction (the f every row was played under), under
settings_override.MANIFEST_KEY and the registry's name for it (`f_manifest`).

Beside the panel file, the uncertainty file (`src.evaluation.descriptive_measures`), written only for a plan-maker
that keeps `uq_log` (`tfn_recommender.record_uncertainty`: the MC-dropout (mean, spread) TFN already computed for
each pick), named, refused and provenanced as the panel file is. Its rows are built from the run's own log store and
`uq_log`, before any file is written, so a refusal writes none of the three. `uncertainty_file` is the path written,
or None. Nothing here, nor the file, is read by any plan-maker, training or calibration.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable, Optional, Sequence, Tuple

from src.data_gen import evaluation_ranges
from src.data_gen import log_provenance
from src.data_gen.training_load import runner_vdot
from src.evaluation import descriptive_measures as DM
from src.evaluation import estimand as E
from src.evaluation import panels as PN
from src.simulation import ground_truth_physiology as gt   # w*, read only
from src.simulation import settings_override as so   # the manifests' key for an override

RACE_DAY_DIR = os.path.join("data", "race_day")   # relative to the working directory, as every module's paths are
F_NAME = "STRENGTH_AEROBIC_FRACTION"   # the strength aerobic fraction f, as settings_override's registry names it
MORNINGS = frozenset(float(d) for d in range(140))   # t = 0 to 139: every start-of-day read before race day

# The cohorts the estimand reads, by runner index
COHORT_INDEX_RANGES = {"study": (0, 2_999), "confirmatory": (2_000_000, 2_002_999)}


def cohort_of(runner_ids: Iterable[str]) -> Optional[str]:
    """The estimand cohort every runner of the run is in; None if none is in either; refused if the run mixes them."""
    found = set()
    for rid in runner_ids:
        index = int(rid[1:]) if rid[:1] == "r" and rid[1:].isdigit() else None
        cohort = next((c for c, (lo, hi) in COHORT_INDEX_RANGES.items()
                       if index is not None and lo <= index <= hi), None)
        # A stand-in range registered through the test-only override is the confirmatory
        # cohort while it is registered (evaluation_ranges.stand_in_range); none is outside a test
        if cohort is None and evaluation_ranges.in_stand_in_range(index):
            cohort = "confirmatory"
        found.add(cohort)
    if len(found) > 1 and found & set(COHORT_INDEX_RANGES):
        raise E.RecordRefused(f"one run holds runners of more than one cohort, or of a cohort and none: {found}")
    return found.pop() if len(found) == 1 else None


def seed_pair_of(training_seed: Optional[int], replicate_seed: Optional[int]) -> Optional[Tuple[int, int]]:
    """The estimand's seed pair for this run, or None. A reference (no training seed) takes the pair its replicate seed is in."""
    if replicate_seed is None:
        return None
    if training_seed is None:
        return next((pair for pair in E.SEED_PAIRS if pair[1] == int(replicate_seed)), None)
    pair = (int(training_seed), int(replicate_seed))
    return pair if pair in E.SEED_PAIRS else None


def runner_row(physiology, profile) -> E.RunnerRow:
    """One runner's row, after week 20: refused unless every morning t = 0 to 139 was read."""
    days = getattr(physiology, "morning_days_read", set())
    if days != MORNINGS:
        missing = sorted(MORNINGS - set(days))
        raise E.RecordRefused(f"{profile.runner_id}: {len(missing)} of the 140 mornings were not read "
                              f"(first {missing[:3]}); the minimum start-of-day performance is not known")
    race = float(physiology.race_day_state().performance)
    least = min(float(physiology.morning_performance_min), race)
    return E.RunnerRow(runner_id=profile.runner_id, raceday_performance=race, floored_raceday=(race == 0.0),
                       min_start_of_day_performance=least, vdot0=float(runner_vdot(profile)))


def f_manifest(physiology) -> dict:
    """What both manifests record of the strength aerobic fraction f: the run's own (the PhysiologyCohort's, fixed at its
    construction) under settings_override.MANIFEST_KEY when it is not 0; nothing at f = 0, as k and rho are recorded."""
    f = float(physiology.strength_aerobic_fraction)
    return {so.MANIFEST_KEY: {F_NAME: f}} if f != 0.0 else {}


def _plan_maker(driver):
    """The driver's plan-maker, by either attribute name the drivers use."""
    rec = getattr(driver, "recommender", None)
    return rec if rec is not None else getattr(driver, "_recommender", None)


def _store(driver):
    store = getattr(driver, "store", None)
    return store if store is not None else getattr(driver, "_store")


def panel_row(driver, physiology, profile, replicate_seed: int) -> PN.PanelRow:
    """One runner's panel row, after week 20: its weeks from this run's own log store
    (`panels.runner_weeks`), and w* in the turnover world only, with the dose record of the runner's own
    physiology (the run's, not a counterfactual fork's)."""
    gate_log = getattr(_plan_maker(driver), "gate_log", None)
    weeks = PN.runner_weeks(_store(driver).load_runner(profile.runner_id), runner_id=profile.runner_id,
                            replicate_seed=int(replicate_seed), gate_log=gate_log,
                            executed_doses=tuple(physiology.of(profile).executed_doses))
    w_star = (float(gt.steady_state_optimum_au_per_day(physiology.of(profile).params))
              if physiology.world is gt.DoseResponseWorld.TURNOVER else None)
    return PN.PanelRow(runner_id=profile.runner_id, vdot0=float(runner_vdot(profile)),
                       weekly_mileage_baseline_mi=float(profile.weekly_mileage_baseline_mi), w_star=w_star,
                       weeks=weeks)


def uncertainty_row(driver, profile) -> DM.UncertaintyRow:
    """One runner's uncertainty row, after week 20, from this run's own log store and the
    plan-maker's `uq_log`."""
    weeks = DM.uncertainty_weeks(_store(driver).load_runner(profile.runner_id), runner_id=profile.runner_id,
                                 uq_log=getattr(_plan_maker(driver), "uq_log"))
    return DM.UncertaintyRow(runner_id=profile.runner_id, weeks=weeks)


def write(driver, arm: str, profiles: Sequence, replicate_seed: Optional[int], *,
          training_seed: Optional[int], directory: str = RACE_DAY_DIR, stores=None) -> Optional[str]:
    """After week 20: write the run's race-day file and its manifest, if the run can be named by one. Reads the
    driver's PhysiologyCohort (`driver._physiology`) and changes nothing the run reads.

    `stores` is the run's run_stores.RunStores, or None (a driver
    built without prepare). Refused if the runners' cohort is not the stores' (a study run on a store
    whose runners are in no estimand cohort, a test's, writes nothing), and on a confirmatory run unless its
    week loop ran inside the member's simulation streams. Where the stores record them
    (RunStores.records_blocks: a confirmatory run; a study run only under RECORD_STUDY_STORE_BLOCKS), the
    manifests carry both identity blocks and the training fingerprint the matrix recorded."""
    physiology = driver._physiology
    member = E.member_of(physiology.world.value, physiology.central_optimum_au_per_day)
    cohort = cohort_of(p.runner_id for p in profiles)
    if stores is not None:
        if cohort is not None or stores.cohort != "study":
            stores.require_cohort(cohort, "race_day_record.write")
        if stores.cohort == "confirmatory" and not stores.take_weeks_in_streams():
            raise E.RecordRefused("refused: a confirmatory run's week loop did not run inside the member's "
                                  "simulation streams (RunStores.simulation_streams)")
    pair = seed_pair_of(training_seed, replicate_seed)
    why = [w for w, v in (("member (world and C)", member), ("cohort", cohort), ("seed pair", pair)) if v is None]
    if why:
        driver.race_day_file = None
        driver.panel_file = None
        driver.uncertainty_file = None
        driver.race_day_not_written = (f"no {', no '.join(why)} of the filed design: world "
                                       f"{physiology.world.value}, C {physiology.central_optimum_au_per_day!r}, "
                                       f"training seed {training_seed}, replicate seed {replicate_seed}")
        return None
    rows = tuple(runner_row(physiology.of(p), p) for p in profiles)
    panel_rows = tuple(panel_row(driver, physiology, p, replicate_seed) for p in profiles)
    # The uncertainty rows, before any write, only where the plan-maker keeps the record
    uq_rows = (tuple(uncertainty_row(driver, p) for p in profiles)
               if getattr(_plan_maker(driver), "uq_log", None) is not None else None)
    gate_recorded = getattr(_plan_maker(driver), "gate_log", None) is not None
    source = sys.modules[type(driver).__module__].__file__
    provenance = {"profiles_sha256": log_provenance.profiles_sha256(profiles),
                  "generator_sha256": log_provenance.generator_sha256(source),
                  "generator_sources": log_provenance.source_closure(source),
                  **log_provenance.runtime_versions(),
                  **f_manifest(physiology)}
    if stores is not None and stores.records_blocks():
        provenance.update(stores.manifest_blocks(),
                          training_fingerprint=getattr(driver, "_training_fingerprint", None))
    path = E.write_runner_file(directory, E.RunnerFile(arm=arm, member=member, cohort=cohort, seed_pair=pair,
                                                       rows=rows), provenance=provenance)
    ppath = PN.write_panel_file(directory, PN.PanelFile(arm=arm, member=member, cohort=cohort, seed_pair=pair,
                                                        gate_recorded=gate_recorded, rows=panel_rows),
                                provenance=provenance)
    driver.race_day_file = os.path.join(directory, path.name)
    driver.panel_file = os.path.join(directory, ppath.name)
    upath = (DM.write_uncertainty_file(directory, DM.UncertaintyFile(arm=arm, member=member, cohort=cohort,
                                                                     seed_pair=pair, rows=uq_rows),
                                       provenance=provenance) if uq_rows is not None else None)
    driver.uncertainty_file = None if upath is None else os.path.join(directory, upath.name)
    driver.race_day_not_written = None
    return driver.race_day_file
