"""
The descriptive outputs: breakdown incidence, gate firings, TFN's uncertainty calibration, the panels and headroom,
per member, from the study run's frozen outputs only. It runs once, on those outputs, after the freeze. Descriptive
only: nothing here is selected, nothing enters F, A or the gap, and no figure is the estimand.

Beside `headline.py`, not inside it: the estimand's table keeps its own small import closure and its own refusals, and
a refusal here (a missing uncertainty file, say) never blocks the headline. Its guards are headline's, imported, not
copied.

What it reads, and nothing else
-------------------------------
- The class lists, as `headline.class_lists_from_file` reads them (by the declared hash). The arms: every arm the
  lists name (`ClassLists.all_arms()`) and the references outside `ClassLists` (`outside_class_lists`) but the two
  rungs, which run on the study subsample only: the configurations the study runs on both full cohorts. Headroom reads
  the rungs (and the floor, `type_blind`) as `headroom.py` defines them.
- The per-runner race-day, panel and uncertainty files `race_day_record.write` writes, through the libraries'
  readers (`estimand`, `panels`, `descriptive_measures`, `headroom`), refused as they refuse.

What it computes, each by its library's function (nothing is re-implemented here)
- Breakdown incidence: `descriptive_measures.breakdown_incidence` per cohort, every arm.
- Gate firings: `descriptive_measures.gate_firings` per cohort, every arm; "not recorded" where an arm keeps no gate
  record.
- Uncertainty calibration: `descriptive_measures.uncertainty_calibration` on every uncertainty file, in both views.
  The arms that keep the record are `UQ_ARMS`, and the files present must be exactly theirs.
- The panels: `panels.panel_figures`, with each figure's interval; the replicates are not written.
- Headroom: `headroom.headroom_member`, every arm but the floor.

Its guards (headline's, applied to this read)
- the code marker (`acceptance.check_code_marker`), first, before anything else is opened;
- non-frozen code: every `src` module this process holds must be named by the marker (so its bytes were checked),
  before the read and again after it;
- the registered cohorts, at their declared sizes (`headline.check_registered_cohorts`), on the race-day records every
  panel and breakdown figure reads; every uncertainty file holds exactly its cohort's registered runners;
- all six members, once each;
- the race-day directory's listing must not move during the read; the table is written once, never under the data
  directory (`headline.check_out`, `headline.write_table`).

usage: python -X utf8 -B -m src.evaluation.descriptive --race-day-dir data/race_day --out <table.json>
       [--data-dir data]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.evaluation import acceptance as A
from src.evaluation import acceptance_frozen as AF
from src.evaluation import descriptive_measures as DM
from src.evaluation import estimand as E
from src.evaluation import headline as H
from src.evaluation import headroom as HR
from src.evaluation import panels as PN
from src.simulation import race_day_record   # noqa: F401  reference_rungs.subsample_ids imports it at call time;
from src.simulation import reference_rungs as RR   # imported here so the code check sees the whole closure first

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_SCHEMA = "talaria-descriptive-table"
TABLE_SCHEMA_VERSION = 1

# The uncertainty arms: every plan-maker whose wrapper acts keeps the record. A pin, checked against the files: the
# uncertainty files present must be exactly these arms' (those of them the lists name).
UQ_ARMS: Tuple[str, ...] = ("TFN", "TFN-noB", "TFN-noG", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-replicate",
                            "TFN-no-fitness", "TFN-no-constraint")


class DescriptiveRefused(H.HeadlineRefused):
    """The caller refuses (headline's refusals, and: code not named by the marker, the uncertainty files not the
    registered arms', a file of another cohort's runners)."""


# ---------------------------------------------------------------------------
# The arms
# ---------------------------------------------------------------------------

def full_cohort_arms(classes: E.ClassLists, doc: Mapping[str, Any]) -> Tuple[str, ...]:
    """Every configuration the study runs on both full cohorts: the lists' arms and the references outside them, less the
    two rungs (study subsample only). Refused unless the lists name both rungs outside the lists."""
    outside = doc.get("outside_class_lists", [])
    if not isinstance(outside, list) or not all(isinstance(x, str) for x in outside):
        raise DescriptiveRefused("the class lists' outside_class_lists is not a list of labels")
    if not set(RR.RUNGS) <= set(outside):
        raise DescriptiveRefused(f"the class lists' outside_class_lists does not name the rungs {RR.RUNGS}")
    return tuple(sorted(set(classes.all_arms()) | (set(outside) - set(RR.RUNGS))))


def headroom_arms(arms: Sequence[str]) -> Tuple[str, ...]:
    """Headroom's arms: every full-cohort arm but the floor (`reference_rungs.FLOOR`), which is its zero."""
    if RR.FLOOR not in arms:
        raise DescriptiveRefused(f"the floor {RR.FLOOR!r} is not among the arms")
    return tuple(a for a in arms if a != RR.FLOOR)


# ---------------------------------------------------------------------------
# Non-frozen code
# ---------------------------------------------------------------------------

def loaded_src_files(modules: Optional[Mapping[str, Any]] = None) -> Tuple[str, ...]:
    """The repository-relative files of every `src` module this process holds (namespace packages have none)."""
    mods = sys.modules if modules is None else modules
    out = set()
    for name, mod in list(mods.items()):
        if not (name == "src" or name.startswith("src.")):
            continue
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        try:
            out.add(p.relative_to(REPO_ROOT).as_posix())
        except ValueError:
            raise DescriptiveRefused(f"module {name} is loaded from {p}, outside the repository") from None
    return tuple(sorted(out))


def check_code_named(marker: Optional[Path], marker_sha: str,
                     modules: Optional[Mapping[str, Any]] = None) -> Tuple[str, ...]:
    """Refuse unless every `src` file this process holds is named by the code marker, whose bytes must still hash
    to `marker_sha` (the sha256 `check_code_marker` returned, which also checked every named file's bytes)."""
    path = A.CODE_MARKER if marker is None else Path(marker)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != marker_sha:
        raise DescriptiveRefused("the code marker changed during the read")
    named = set(json.loads(raw.decode("utf-8"))["files"])
    held = loaded_src_files(modules)
    unnamed = [f for f in held if f not in named]
    if unnamed:
        raise DescriptiveRefused(f"code not frozen: the process holds {unnamed}, which the code marker does not name")
    return held


# ---------------------------------------------------------------------------
# One member
# ---------------------------------------------------------------------------

def _f(x: Any) -> Optional[float]:
    return None if x is None else float(x)


def _interval(iv: Optional[Sequence[float]]) -> Optional[list]:
    return None if iv is None else [float(iv[0]), float(iv[1])]


def check_uncertainty_runners(files: Mapping[Tuple[str, str, Tuple[int, int]], DM.UncertaintyFile],
                              panels: PN.PanelMember) -> None:
    """Every uncertainty file holds exactly its cohort's runners, the registered ones the race-day records hold."""
    for (cohort, arm, pair), uf in sorted(files.items()):
        ids = tuple(sorted(r.runner_id for r in uf.rows))
        if ids != getattr(panels.race, cohort).runner_ids:
            raise DescriptiveRefused(f"{panels.member}, {cohort}: {arm}'s uncertainty file at {pair} holds other "
                                     f"runners than the race-day files")


def uq_arms_present(directory: Path, member: str, arms: Sequence[str]) -> Tuple[str, ...]:
    """The arms with uncertainty files; refused where an arm has them at some (cohort, seed pair) and not others, or
    where they are not exactly `UQ_ARMS` among `arms`."""
    present = []
    for arm in arms:
        have = [(directory / DM.uncertainty_file_name(arm, member, c, p)).is_file()
                for c in E.COHORTS for p in E.SEED_PAIRS]
        if any(have) and not all(have):
            raise DescriptiveRefused(f"{member}: {arm} has uncertainty files at some cohorts or seed pairs only")
        if all(have):
            present.append(arm)
    want = sorted(a for a in arms if a in UQ_ARMS)
    if sorted(present) != want:
        raise DescriptiveRefused(f"{member}: uncertainty files for {sorted(present)}; the arms that keep the record "
                                 f"are {want}")
    return tuple(present)


def member_outputs(directory: Union[str, Path], member: str, arms: Sequence[str], *, B: int = E.BOOTSTRAP_B,
                   require_filed_sizes: bool = True,
                   subsample_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """One member's descriptive outputs, each by its library's function. The race-day and panel files are loaded and
    the cohorts checked before any figure is computed. `subsample_ids` is for constructed files only (the rungs'
    300 ids); None is the subsample rule on the floor's study runners (`reference_rungs.subsample_ids`)."""
    directory = Path(directory)
    pm = PN.load_member_panels(directory, member=member, arms=arms)
    try:
        H.check_registered_cohorts(pm.race, require_filed_sizes=require_filed_sizes)
    except H.HeadlineRefused as exc:
        raise DescriptiveRefused(str(exc)) from None
    uq = uq_arms_present(directory, member, arms)
    ufiles = DM.load_member_uncertainty(directory, member=member, arms=uq) if uq else {}
    check_uncertainty_runners(ufiles, pm)

    d1 = {cohort: {arm: {"n_records": list(bi.n_records), "floored_ever": list(bi.floored_ever),
                         "total": bi.total, "share": float(bi.share)}
                   for arm, bi in sorted(DM.breakdown_incidence(getattr(pm.race, cohort)).items())}
          for cohort in E.COHORTS}
    d2 = {cohort: {arm: {"recorded": g.recorded, "weeks": list(g.weeks),
                         "by_rule": None if g.by_rule is None else {k: list(v) for k, v in sorted(g.by_rule.items())},
                         "routed": None if g.routed is None else list(g.routed)}
                   for arm, g in sorted(DM.gate_firings(getattr(pm, cohort)).items())}
          for cohort in E.COHORTS}
    d3 = []
    for (cohort, arm, pair), uf in sorted(ufiles.items()):
        for view in DM.VIEWS:
            cf = DM.uncertainty_calibration(uf, view)
            d3.append({"arm": cf.arm, "cohort": cf.cohort, "seed_pair": list(cf.seed_pair), "view": cf.view,
                       "n_weeks": cf.n_weeks, "n_unscored": cf.n_unscored, "n_unmatched": cf.n_unmatched,
                       "n_paired": cf.n_paired, "spearman": _f(cf.spearman), "coverage": _f(cf.coverage),
                       "bins": [{"n": b.n, "s_lo": b.s_lo, "s_hi": b.s_hi, "mean_s": b.mean_s,
                                 "mean_abs_error": b.mean_abs_error} for b in cf.bins]})
    panels: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in E.COHORTS}
    for (cohort, arm, item), fig in sorted(PN.panel_figures(pm, B=B).items()):
        panels[cohort].setdefault(arm, {})[item] = {
            "numerator": float(fig.numerator), "denominator": float(fig.denominator), "value": _f(fig.value),
            "interval": _interval(fig.interval), "declared_reading_effect": fig.declared_reading_effect}
    hr = HR.headroom_member(directory, member=member, arms=headroom_arms(arms), subsample_ids=subsample_ids, B=B)
    headroom = {"labels": list(hr.labels), "means": {k: float(v) for k, v in sorted(hr.means.items())},
                "shares": [{"arm": s.arm, "ceiling": s.ceiling, "value": _f(s.value), "interval": _interval(s.interval),
                            "descriptive": s.descriptive} for (_, _), s in sorted(hr.shares.items())],
                "g_star": float(hr.g_star), "g_star_interval": _interval(hr.g_star_interval),
                "g_star_about_zero": hr.g_star_about_zero, "B": hr.B, "caveat": hr.caveat}
    world, c = E.member_world_and_c(member)
    return {"member": member, "member_index": E.member_index(member), "world": world, "C": c, "B": B,
            "arms": list(arms), "uq_arms": list(uq), "d1_breakdown_incidence": d1, "d2_gate_firings": d2,
            "d3_uncertainty_calibration": d3, "panels": panels, "panels_not_built": dict(PN.NOT_BUILT),
            "headroom": headroom}


def descriptive(directory: Union[str, Path], arms: Sequence[str], *, B: int = E.BOOTSTRAP_B,
                require_filed_sizes: bool = True, subsample_ids: Optional[Sequence[str]] = None,
                members: Sequence[str] = E.MEMBERS) -> Dict[str, Any]:
    """Every one of the six members' descriptive outputs; refused unless the six are all given, once each."""
    if sorted(members) != sorted(E.MEMBERS) or len(members) != len(E.MEMBERS):
        raise DescriptiveRefused(f"the outputs are per member, for the six filed members {list(E.MEMBERS)}; "
                                 f"given {list(members)}")
    out = [member_outputs(directory, m, arms, B=B, require_filed_sizes=require_filed_sizes,
                          subsample_ids=subsample_ids) for m in E.MEMBERS]
    return {"members": out, "descriptive_only": "nothing here is selected or enters F, A or the gap"}


# ---------------------------------------------------------------------------
# The entry: the guards, then the read, then one file
# ---------------------------------------------------------------------------

def run(race_day_dir: Union[str, Path], *, marker: Optional[Path] = None,
        lists_file: Union[str, Path] = H.CLASS_LISTS_FILE, lists_sha256: str = H.CLASS_LISTS_SHA256,
        B: int = E.BOOTSTRAP_B, ledger: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """The guarded read: the code marker first (nothing is opened before it passes), the code check, then the
    declared lists, then the six members on the registered cohorts at their declared sizes; refused if the race-day
    directory's listing moved, or the code held changed, during the read. `marker`, `lists_file` and `lists_sha256` are
    the declared ones unless a test passes stand-ins."""
    try:
        marker_sha = A.check_code_marker(marker)
    except A.RemeasurementRefused as exc:
        raise DescriptiveRefused(f"before the freeze: {exc}") from None
    held = check_code_named(marker, marker_sha)
    classes, doc = H.class_lists_from_file(lists_file, lists_sha256)
    arms = full_cohort_arms(classes, doc)
    race_day_dir = Path(race_day_dir)
    if not race_day_dir.is_dir():
        raise DescriptiveRefused(f"no race-day directory at {race_day_dir}")
    try:   # only the orchestrator's finished outputs, before any race-day file is read
        H.check_ledgered(race_day_dir, ledger)
    except H.HeadlineRefused as exc:
        raise DescriptiveRefused(str(exc)) from None
    before = AF.data_listing(str(race_day_dir))
    table = descriptive(race_day_dir, arms, B=B, require_filed_sizes=True)
    if AF.data_listing(str(race_day_dir)) != before:
        raise DescriptiveRefused(f"the race-day directory {race_day_dir} changed during the read")
    after = check_code_named(marker, marker_sha)
    table.update({
        "schema": TABLE_SCHEMA, "schema_version": TABLE_SCHEMA_VERSION,
        "code_marker_sha256": marker_sha, "class_lists_sha256": lists_sha256, "class_lists_status": doc.get("status"),
        "race_day_listing_sha256": before, "arms": list(arms), "uq_arms_registered": list(UQ_ARMS),
        "code_sha256": {f: hashlib.sha256((REPO_ROOT / f).read_bytes()).hexdigest() for f in after},
        "code_held_before_read": list(held),
    })
    return table


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The descriptive outputs: breakdown, gate firings, calibration, panels, headroom")
    ap.add_argument("--race-day-dir", default=os.path.join(str(REPO_ROOT), "data", "race_day"))
    ap.add_argument("--out", required=True, help="the descriptive table, a JSON file that must not exist")
    ap.add_argument("--data-dir", default=os.path.join(str(REPO_ROOT), "data"))
    a = ap.parse_args(argv)
    try:
        H.check_out(a.out, data_dir=a.data_dir)          # before anything is read
        table = run(a.race_day_dir)
        H.write_table(table, a.out, data_dir=a.data_dir)
    except (H.HeadlineRefused, E.RecordRefused) as exc:
        raise SystemExit(f"refused: {exc}") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
