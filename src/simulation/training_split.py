"""
training_split.py
-----------------
Digital Talaria – Pre-train / Evaluation Split

The single definition of the stratified held-out split used by every
simulation and by two-tower pre-training. Each profile type contributes
TRAINING_RUNNERS_PER_TYPE runners to the pre-training cohort, stratified
by age division and gender; everything else forms the evaluation cohort.

The draw selects cells, not runners. A type's runners form 10 cells, one
per age division x gender. One female cell and one male cell, in
different divisions, are dropped; one runner is drawn from each of the 8
surviving cells. Every division is therefore represented and the cohort
is exactly 4 F + 4 M per type. With 4 runners per cell, every runner keeps
the 1/5 chance of pre-training of an unstratified 8-of-40 draw: a cell
survives 4/5 of the time, and a runner is then drawn with probability 1/4.

Each type draws from its own stream, seeded from SPLIT_SEED and the
profile type with SHA-256, so a type's assignment depends only on that
type's runners and never on which other profile types exist.

Usage:
    from src.simulation.training_split import build_training_split

    training, simulation = build_training_split(load_profiles())
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Tuple

from src.data_gen.profile_generator import AGE_DIVISIONS, RunnerProfile
from src.data_gen import evaluation_ranges   # the evaluation-only ranges, refused here

# SPLIT_SEED is the first seed of the sequence drawn, drawn + 1, drawn + 2, ... that meets the acceptance rule, where
# the drawn seed, 4738125279081480665, was drawn once by
#     python -c "import secrets; print(secrets.randbits(63))"
# The rule: every week shape the catalog produces appears in at least one runner-week of the drawn behavior-pick support
# (behavior_pick and stamp_day, weeks 1-20) of the 48 training runners, and of the 48 less validation_runners; and there
# is at least one runner at every level the study cohort holds of every discrete intake field a learned arm's extractor
# reads (12 fields, 44 levels), in the 48 and in the 48 less validation_runners. SPLIT_SEED is drawn + 560. The rule
# reads intake fields, the catalog and the stamp only; tests/test_training_split_coverage.py holds it. If the seed is
# lost, say so; it is not redrawn silently.
SPLIT_SEED                = 4738125279081481225
TRAINING_RUNNERS_PER_TYPE = 8   # 8 per type x 6 types = 48 training runners

# Division x gender cells, and the (dropped female division, dropped male
# division) pairs, both enumerated in sorted order so the draw never depends
# on dict or set iteration order.
_DIVISIONS  = tuple(sorted(AGE_DIVISIONS))
_CELLS      = tuple((d, g) for d in _DIVISIONS for g in ("F", "M"))
_DROP_PAIRS = tuple((f, m) for f in _DIVISIONS for m in _DIVISIONS if f != m)


def _type_rng(profile_type: str) -> random.Random:
    """
    Return the random stream for one profile type's draw.

    The seed is derived from SPLIT_SEED and the profile type with SHA-256,
    so it is stable across processes, unlike the salted built-in hash().
    """
    key  = f"{SPLIT_SEED}|{profile_type}"
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")
    return random.Random(seed)


def build_training_split(
    profiles: List[RunnerProfile],
) -> Tuple[List[RunnerProfile], List[RunnerProfile]]:
    """
    Stratified held-out split: TRAINING_RUNNERS_PER_TYPE runners per
    profile type for pre-training, the remainder for evaluation.

    Within each type, one of the 20 (female division, male division) drop
    pairs is chosen, the two dropped cells are excluded, and one runner is
    drawn from each of the 8 surviving division x gender cells. The
    remaining runners form the evaluation cohort, in shuffled order.

    Raises:
        ValueError: if a type's runners do not fill exactly the 10 division
            x gender cells, each with at least 1 runner.
        evaluation_ranges.EvaluationOnlyRunner: if any runner is in an evaluation-only range (the confirmatory
            cohort's, or a registered stand-in's): a confirmatory store is never split. No study runner is in one.

    Returns:
        (training, simulation), each grouped by profile type in order of
        first appearance in profiles.
    """
    evaluation_ranges.refuse_evaluation_only((p.runner_id for p in profiles), "build_training_split")
    buckets: Dict[str, List[RunnerProfile]] = {}
    for p in profiles:
        buckets.setdefault(p.profile_type, []).append(p)

    training:   List[RunnerProfile] = []
    simulation: List[RunnerProfile] = []
    for profile_type, bucket in buckets.items():
        rng = _type_rng(profile_type)

        cells: Dict[Tuple[str, str], List[RunnerProfile]] = {c: [] for c in _CELLS}
        for p in bucket:
            cell = (p.age_division, p.gender)
            if cell not in cells:
                raise ValueError(
                    f"{profile_type}: runner {p.runner_id} is in cell "
                    f"{cell[0]}/{cell[1]}, outside the {len(_DIVISIONS)} x 2 "
                    f"age-division x gender factorial."
                )
            cells[cell].append(p)
        for cell in _CELLS:
            if not cells[cell]:
                raise ValueError(
                    f"{profile_type}: cell {cell[0]}/{cell[1]} is empty; the "
                    f"pre-training draw needs at least 1 runner in each of the "
                    f"{len(_CELLS)} age-division x gender cells."
                )

        drop_f, drop_m = rng.choice(_DROP_PAIRS)
        surviving = [c for c in _CELLS if c not in ((drop_f, "F"), (drop_m, "M"))]
        if len(surviving) != TRAINING_RUNNERS_PER_TYPE:
            raise ValueError(
                f"{profile_type}: {len(surviving)} surviving cells do not match "
                f"{TRAINING_RUNNERS_PER_TYPE} pre-training runners per type."
            )

        picked     = [rng.choice(cells[c]) for c in surviving]
        picked_ids = {p.runner_id for p in picked}
        rest       = [p for p in bucket if p.runner_id not in picked_ids]
        rng.shuffle(rest)

        training.extend(picked)
        simulation.extend(rest)

    return training, simulation
