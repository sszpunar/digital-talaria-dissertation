"""
harness_action_space.py
-----------------------
The named flag for the rest action the simulation harness withholds from every arm. It is the HARNESS that is
flagged, not the gate and not any recommender: the unreachability is caused by the harness rather than by the
component.

WHAT IS DORMANT. build_plan_catalog emits rest candidates every week. TFN's safety gate (TFNRecommender and
TFNNoPhysioRecommender select_plan) returns min(candidates, key=prescribed_rpe_target), which returns a rest
candidate whenever one is in the pool it is handed. In the study none is: so the gate's
action is "the lowest-RPE active session", and no arm can prescribe a rest week. This is deliberate and held
equal across arms; it is not the gate failing.

WHAT THIS FLAG DOCUMENTS: LAYER 1 ONLY, the harness pool filter -- the one layer in front of either gate. Ten
sites, one in each simulation's _run_week, each calling require_rest_withheld() immediately before
    active = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
    pool   = active if active else candidates
  tfn_simulation               TFN and every TFNConfig label, TFN-replicate
  logreg_simulation            LogReg
  xgb_simulation               XGB
  sasrec_simulation            SASRec
  transformer_simulation       Transformer
  two_tower_simulation         Two-tower
  oracle_simulation            Oracle, and Heuristic (HeuristicSimulation inherits _run_week)
  tfn_no_constraint_simulation TFN-no-constraint
  tfn_no_fitness_simulation    TFN-no-fitness
  tfn_no_physio_simulation     TFN-no-physio
The nine _rule_based_select functions are NOT sites: every caller hands them one candidate. The
`else candidates` branch is a separate item, not this flag.

WHAT IT DOES NOT GATE, named so that removing layer 1 is not mistaken for giving every arm one rest action
(NOT asserted by this flag's test):
  Layer 2, a rest skip in the selector's own scoring loop. On the path of: TFN (TFNRecommender.select_plan's
    scorer loop, every use_scorer configuration; its readiness loop, TFN-B), TFN-no-physio
    (TFNNoPhysioRecommender.select_plan) and LogReg (LogRegRecommender.select_plan). NOT on the path of XGB,
    SASRec, Transformer, Two-tower, Oracle or Heuristic: handed a rest candidate, they score it like any
    other. In both TFN classes layer 2 runs after the gate. Three further skips are on no arm's path
    (CrossAttentionScorer.select_plan, MultiTaskScorer.select_plan_safe, select_plan_with_uncertainty).
  Layer 3, rest rows excluded from training: LogReg, XGB, SASRec, Transformer, TFN (use_scorer configurations),
    TFN-no-physio, and two-tower pretraining. Oracle and Heuristic do not train; TFN-B trains no model.

OFF (False, the default) is the current behavior. TURNING IT ON RAISES at every site: offering the rest
candidate is an open action-space question, and done in TFN alone it is a TFN-only capability.
"""

import hashlib

import numpy as np

from src.data_gen.training_load import is_running
from src.data_gen import evaluation_ranges

HARNESS_OFFERS_REST_CANDIDATE: bool = False

_ON_MESSAGE = (
    "HARNESS_OFFERS_REST_CANDIDATE is on, and no simulation offers the rest candidate: whether any arm may "
    "select rest is an open action-space question, and layers 2 and 3 would still withhold it in the arms named in "
    "src/simulation/harness_action_space.py. Do not turn this on to make the safety gate's rest action reachable."
)


def require_rest_withheld() -> None:
    """Called at each harness pool filter. Returns if the flag is off (the study); raises if it is on."""
    if HARNESS_OFFERS_REST_CANDIDATE:
        raise NotImplementedError(_ON_MESSAGE)


def stamp_day(candidate: dict, selected: dict) -> dict:
    """The day's executed plan under the week's pick: the pick's activity and RPE target, on a
    non-rest day of the pick's own class (running / non-running) only. Rest, and a day of the
    other class, keep their own catalog session, so no running activity is prescribed 0.0 mi
    and no non-running activity carries running distance.

    `is_running` is training_load's one
    declaration of what counts as running. It is the identity on a one-candidate pool:
    stamp_day(c, c) == c for every catalog day."""
    activity = candidate["prescribed_activity_type"]
    if activity == "rest" or is_running(activity) != is_running(selected["prescribed_activity_type"]):
        return candidate
    return {**candidate,
            "prescribed_activity_type": selected["prescribed_activity_type"],
            "prescribed_rpe_target":    selected["prescribed_rpe_target"]}


# The behavior policy's seed, drawn once by
#     python -c "import secrets; print(secrets.randbits(63))"
# If it is lost, say so; it is not redrawn silently.
# It is NOT a replicate seed: seeding.replicate_seed does not set it, so every
# plan-maker and every replicate draws the same training-week picks.
BEHAVIOR_PICK_SEED: int = 3235111968089495728


def behavior_pick(pool: list, runner_id: str, week: int) -> dict:
    """The training week's behavior pick: uniform over the week's k distinct
    (activity, RPE target) actions, in pool order, rest withheld, drawn by
    numpy.random.default_rng(int.from_bytes(sha256(f"{BEHAVIOR_PICK_SEED}:{runner_id}:{week}")
    .digest()[:8], "big") >> 1).integers(k). It reads no arm, no world, no model state
    and no global random state, so it is the same draw for every plan-maker and
    replicate. Returns the first candidate of the drawn action; stamp_day reads only
    its activity and RPE target.

    The design is silent on a week with no non-rest candidate (k = 0): it raises,
    and no catalog week has one (tests/test_behavior_pick.py).

    k = 0 (no non-rest candidate): the raise is kept as a tripwire, and k = 0 is unreachable by construction.
    Every call site (eleven: ten simulations' training-log generators and
    two_tower_pretrain) hands this function build_plan_catalog(week, phase, p)
    for a RunnerProfile p. p is refused at construction unless
    3 <= available_days_per_week <= 7 (RunnerProfile._validate). Each phase
    template has six active days and one rest day, which _resolve_rest_days moves
    without adding one; _cap_active_days keeps min(6, available_days) >= 3 of them;
    and _filter_activity maps an active day to an active day. So every pool holds
    at least three non-rest candidates (tests/test_behavior_pick_k_zero.py)."""
    require_rest_withheld()   # the pool is formed as the evaluation loop forms it
    # Never drawn for a runner of an evaluation-only range
    evaluation_ranges.refuse_evaluation_only([runner_id], "behavior_pick")
    actions: dict = {}
    for c in pool:
        if c["prescribed_activity_type"] != "rest":
            actions.setdefault((c["prescribed_activity_type"], c["prescribed_rpe_target"]), c)
    if not actions:
        raise ValueError(f"behavior pick: runner {runner_id} week {week} has no non-rest action to pick")
    picks = list(actions.values())
    seed = int.from_bytes(hashlib.sha256(f"{BEHAVIOR_PICK_SEED}:{runner_id}:{week}".encode()).digest()[:8], "big") >> 1
    return picks[int(np.random.default_rng(seed).integers(len(picks)))]
