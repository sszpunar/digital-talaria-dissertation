"""
contraindication_engine.py
--------------------------
Digital Talaria – Safety Layer
Absolute Contraindication Engine

Implements a deterministic rule engine that evaluates a runner's daily
check-in and returns whether it is cleared. When a contraindication
rule fires, or a rule input is missing, the check-in is not cleared and
an audit record is built (written only when an audit directory is set).

What the engine does not do. It issues no plan, no rest day and no referral. Its result is
read by its caller, and in src/ the only callers are the two TFN gate
sites, TFNRecommender.select_plan and TFNNoPhysioRecommender.select_plan.
Each reads `cleared` and nothing else of the result. On cleared=False
each returns the member of the candidate pool it is handed with the
lowest prescribed_rpe_target, without consulting the scorer, and in
every arm that pool holds no rest candidate: the simulation harness
removes rest before the call (the per-arm layers are listed at the gate
in tfn_recommender.py; the harness filter is flagged
HARNESS_OFFERS_REST_CANDIDATE). So a rule whose declared action is rest, referral or
caution_rest routes the week to the lowest-RPE active session, and the
gate cannot tell the three actions apart. The `action` field and each
rule's `referral_text` are recorded and read by no caller in src/. The
TFN runner context is built before the gate, so the engine does not
run before every component.

Architecture position:

    Runner input → Input validation
                 → ContraindicationEngine   ← THIS MODULE (deterministic)
                 → ConstraintLayer          ← relative rules, domain knowledge
                 → TFN scorer              ← ML recommendation
                 → UQ wrapper
                 → Output

Design principles:
    - Deterministic: no probabilistic components, no ML inference
    - Auditable: every trigger writes a timestamped ContraindicationRecord
    - Fail-safe: unknown or missing inputs default to CAUTION, not clearance
      (UNKNOWN_INPUT_RULE); an input a check-in cannot have is declared
      not_applicable instead
    - Extensible: a rule appended to CONTRAINDICATION_RULES is evaluated
      with no change to the engine. Its severity sets its precedence
      (every absolute rule before any caution rule, registry order within
      a severity), and it fires when its trigger_field is True unless it
      supplies its own eval_fn. A new trigger field must exist on
      DailyCheckin. The fail-safe's required inputs (RULE_INPUT_FIELDS)
      are computed once, at import: a rule added to the registry in this
      file is covered, but a rule appended at runtime is not, so a missing
      value of its trigger field is not caught by UNKNOWN_INPUT
    - Separation of concerns: this module knows nothing about plans or models

Rule categories:
    CARDIAC     — symptoms indicating potential cardiac risk
    ACUTE_ILLNESS — fever, vomiting, systemic illness
    ACUTE_INJURY  — non-weight-bearing, joint locking, significant swelling
    MEDICAL_CLEARANCE — post-procedure, new medication, pregnancy
    OVERREACHING  — sustained physiological distress pattern

Output:
    ContraindicationResult dataclass:
        cleared:    bool   — True = safe to proceed to ML stack
        triggered:  bool   — True = contraindication fired
        rule_id:    str    — identifier of the triggered rule (or "none")
        category:   str    — rule category
        severity:   str    — "absolute" | "caution"
        action:     str    — "rest" | "referral" | "caution_rest"; recorded,
                             read by no caller in src/ (see above)
        message:    str    — user-facing explanation
        audit_log:  ContraindicationRecord — full audit trail entry

References:
    Maron & Zipes (2005)        — cardiovascular pre-participation screening
    Gabbett (2016)              — ACWR and injury risk thresholds
    American College of Sports Medicine (2022) — exercise contraindications
    NHS Exercise Guidance (2023) — illness and exercise return-to-activity
"""

from __future__ import annotations

import hashlib
import os
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Supporting dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DailyCheckin:
    """
    Runner-reported daily health check-in.

    Populated from the pre-workout check-in screen before any
    recommendation is generated. All fields are Optional — a missing
    field is treated as UNKNOWN, which triggers a caution response
    rather than clearance, unless it is listed in not_applicable: an
    input the check-in cannot have, such as ACWR before a 28-day chronic
    window exists.

    In the simulation context, this is generated synthetically from
    the runner's profile and wearable data. In production, these are
    runner-reported via the app check-in screen.
    """
    runner_id:          str
    checkin_date:       str                    # ISO date string

    # -- Cardiac symptoms ----------------------------------------------------
    chest_pain_reported:       Optional[bool] = None  # during or after exercise
    palpitations_reported:     Optional[bool] = None  # irregular heartbeat
    syncope_reported:          Optional[bool] = None  # fainting episode
    unusual_breathlessness:    Optional[bool] = None  # at low effort

    # -- Acute illness -------------------------------------------------------
    fever_reported:            Optional[bool] = None  # temperature ≥ 38°C / 100.4°F
    vomiting_reported:         Optional[bool] = None
    diarrhea_reported:         Optional[bool] = None
    systemic_illness:          Optional[bool] = None  # generalized illness

    # -- Acute injury --------------------------------------------------------
    unable_to_bear_weight:     Optional[bool] = None
    joint_locking_reported:    Optional[bool] = None
    significant_swelling:      Optional[bool] = None
    acute_sharp_pain:          Optional[bool] = None  # distinct from muscle soreness

    # -- Medical status ------------------------------------------------------
    recent_procedure:          Optional[bool] = None  # surgery / medical procedure
    new_medication:            Optional[bool] = None  # affecting exercise tolerance
    pregnancy_declared:        Optional[bool] = None
    medical_clearance_pending: Optional[bool] = None

    # -- Physiological distress (from wearable or Banister) ------------------
    acwr_value:                Optional[float] = None  # acute:chronic workload ratio
    consecutive_poor_recovery: Optional[int]   = None  # days of low device readiness
    banister_readiness:        Optional[float] = None  # from BanisterEncoder

    # -- Rule inputs this check-in cannot have (not unknown) -----------------
    not_applicable:            Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ContraindicationRecord:
    """
    Immutable audit trail entry written when any rule fires.

    Written to the audit log regardless of whether the runner
    proceeds. Records are append-only and never modified.
    """
    runner_id:      str
    timestamp:      str          # ISO datetime string
    rule_id:        str
    category:       str
    severity:       str          # "absolute" | "caution"
    action:         str          # "rest" | "referral" | "caution_rest"
    triggered_by:   str          # which field triggered the rule
    message:        str
    checkin_hash:   str          # SHA-256 of DailyCheckin for integrity


@dataclass
class ContraindicationResult:
    """
    Result returned by ContraindicationEngine.evaluate().

    cleared = True  → the caller proceeds (in src/, the TFN gate runs the
                      anomaly detector, then the scorer)
    cleared = False → the TFN gate does not consult the scorer and returns
                      the lowest-RPE active candidate. `action` records the
                      rule's declared action; no caller in src/ reads it
                      (module docstring)
    """
    cleared:   bool
    triggered: bool
    rule_id:   str          = "none"
    category:  str          = "none"
    severity:  str          = "none"
    action:    str          = "proceed"
    message:   str          = ""
    record:    Optional[ContraindicationRecord] = None


# ---------------------------------------------------------------------------
# Rule definitions
# ---------------------------------------------------------------------------

@dataclass
class ContraindicationRule:
    """
    A single deterministic contraindication rule.

    eval_fn(checkin, engine) returns True if the rule fires. It receives
    the evaluating engine so that a threshold is read from it, as
    OVERREACH_01 and OVERREACH_02 do. None (the default) means the rule
    fires when getattr(checkin, trigger_field) is True. Precedence is not
    set here: ContraindicationEngine._evaluate_rules tests every absolute
    rule before any caution rule, in registry order within a severity,
    and the first match wins.
    """
    rule_id:      str
    category:     str
    severity:     str          # "absolute" | "caution"
    action:       str          # "rest" | "referral" | "caution_rest"
    trigger_field: str         # check-in field the rule reads; returned as the trigger
    message:      str          # user-facing explanation
    referral_text: str         # additional guidance when action = "referral"
    eval_fn: Optional[Callable[[DailyCheckin, "ContraindicationEngine"], bool]] = field(
        default=None, repr=False, compare=False)

    def fires(self, checkin: DailyCheckin, engine: "ContraindicationEngine") -> bool:
        """True if this rule fires on checkin, evaluated by engine."""
        if self.eval_fn is not None:
            return self.eval_fn(checkin, engine)
        return getattr(checkin, self.trigger_field) is True


# ---------------------------------------------------------------------------
# Rule registry
# ---------------------------------------------------------------------------

CONTRAINDICATION_RULES: List[ContraindicationRule] = [

    # -----------------------------------------------------------------------
    # CARDIAC — highest priority, referral required
    # -----------------------------------------------------------------------

    ContraindicationRule(
        rule_id       = "CARDIAC_01",
        category      = "CARDIAC",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "chest_pain_reported",
        message       = (
            "You've reported chest pain during or after exercise. "
            "Training is not recommended today. Please consult a doctor "
            "or seek emergency care if symptoms are severe."
        ),
        referral_text = (
            "Chest pain during exercise may indicate a cardiac condition "
            "requiring medical evaluation before resuming training."
        ),
    ),

    ContraindicationRule(
        rule_id       = "CARDIAC_02",
        category      = "CARDIAC",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "syncope_reported",
        message       = (
            "You've reported a fainting episode. Training is not recommended "
            "until you have been medically evaluated."
        ),
        referral_text = (
            "Syncope during or after exercise requires cardiac and neurological "
            "clearance before returning to training."
        ),
    ),

    ContraindicationRule(
        rule_id       = "CARDIAC_03",
        category      = "CARDIAC",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "palpitations_reported",
        message       = (
            "You've reported irregular heartbeat or palpitations. "
            "Please rest today and consult your doctor."
        ),
        referral_text = (
            "Palpitations during exercise may indicate arrhythmia "
            "requiring ECG evaluation."
        ),
    ),

    ContraindicationRule(
        rule_id       = "CARDIAC_04",
        category      = "CARDIAC",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "unusual_breathlessness",
        message       = (
            "You've reported unusual breathlessness at low effort. "
            "Please rest today and consult your doctor if this persists."
        ),
        referral_text = (
            "Unexplained breathlessness at rest or low effort may indicate "
            "cardiac or pulmonary conditions requiring evaluation."
        ),
    ),

    # -----------------------------------------------------------------------
    # ACUTE ILLNESS — declared action rest (recorded only: module
    # docstring), no referral unless severe
    # -----------------------------------------------------------------------

    ContraindicationRule(
        rule_id       = "ILLNESS_01",
        category      = "ACUTE_ILLNESS",
        severity      = "absolute",
        action        = "rest",
        trigger_field = "fever_reported",
        message       = (
            "You've reported a fever. Training while febrile increases the risk "
            "of serious complications including myocarditis. Rest today and "
            "resume training only once fever-free for 48 hours."
        ),
        referral_text = (
            "If fever persists beyond 72 hours or is accompanied by chest pain, "
            "seek medical evaluation."
        ),
    ),

    ContraindicationRule(
        rule_id       = "ILLNESS_02",
        category      = "ACUTE_ILLNESS",
        severity      = "absolute",
        action        = "rest",
        trigger_field = "vomiting_reported",
        message       = (
            "You've reported vomiting. Rest and prioritise hydration today. "
            "Resume training only once fully recovered."
        ),
        referral_text = "",
    ),

    ContraindicationRule(
        rule_id       = "ILLNESS_03",
        category      = "ACUTE_ILLNESS",
        severity      = "absolute",
        action        = "rest",
        trigger_field = "diarrhea_reported",
        message       = (
            "You've reported gastrointestinal illness. Rest and prioritise "
            "hydration today. Resume training once fully recovered."
        ),
        referral_text = "",
    ),

    ContraindicationRule(
        rule_id       = "ILLNESS_04",
        category      = "ACUTE_ILLNESS",
        severity      = "absolute",
        action        = "rest",
        trigger_field = "systemic_illness",
        message       = (
            "You've reported feeling systemically unwell. Rest today. "
            "Training during illness increases recovery time and injury risk."
        ),
        referral_text = "",
    ),

    # -----------------------------------------------------------------------
    # ACUTE INJURY — declared actions referral and rest (recorded only:
    # module docstring)
    # -----------------------------------------------------------------------

    ContraindicationRule(
        rule_id       = "INJURY_01",
        category      = "ACUTE_INJURY",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "unable_to_bear_weight",
        message       = (
            "You've reported inability to bear weight. Training is not safe "
            "today. Please seek physiotherapy or medical evaluation."
        ),
        referral_text = (
            "Inability to bear weight suggests a significant musculoskeletal "
            "injury requiring professional assessment before any training."
        ),
    ),

    ContraindicationRule(
        rule_id       = "INJURY_02",
        category      = "ACUTE_INJURY",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "joint_locking_reported",
        message       = (
            "You've reported joint locking. This requires physiotherapy "
            "evaluation before resuming training."
        ),
        referral_text = (
            "Joint locking may indicate intra-articular pathology requiring "
            "imaging and professional assessment."
        ),
    ),

    ContraindicationRule(
        rule_id       = "INJURY_03",
        category      = "ACUTE_INJURY",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "significant_swelling",
        message       = (
            "You've reported significant joint swelling. Rest and ice today. "
            "Seek physiotherapy if swelling does not reduce within 48 hours."
        ),
        referral_text = (
            "Significant joint swelling may indicate ligament or cartilage "
            "injury requiring professional evaluation."
        ),
    ),

    ContraindicationRule(
        rule_id       = "INJURY_04",
        category      = "ACUTE_INJURY",
        severity      = "absolute",
        action        = "rest",
        trigger_field = "acute_sharp_pain",
        message       = (
            "You've reported acute sharp pain. Rest today. If pain is severe "
            "or localized to bone, seek medical evaluation."
        ),
        referral_text = (
            "Acute sharp pain, particularly in bone, may indicate stress "
            "fracture requiring imaging."
        ),
    ),

    # -----------------------------------------------------------------------
    # MEDICAL CLEARANCE — referral required, no training until cleared
    # -----------------------------------------------------------------------

    ContraindicationRule(
        rule_id       = "MEDICAL_01",
        category      = "MEDICAL_CLEARANCE",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "recent_procedure",
        message       = (
            "You've indicated a recent medical procedure or surgery. "
            "Training requires explicit medical clearance. Please consult "
            "your doctor before resuming."
        ),
        referral_text = (
            "Return-to-exercise after a medical procedure should follow "
            "your treating clinician's specific guidance."
        ),
    ),

    ContraindicationRule(
        rule_id       = "MEDICAL_02",
        category      = "MEDICAL_CLEARANCE",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "pregnancy_declared",
        message       = (
            "Exercise prescription during pregnancy requires specialist input. "
            "Please consult your obstetrician or midwife for personalized "
            "guidance before continuing with this program."
        ),
        referral_text = (
            "Prenatal exercise prescription is a specialized clinical domain "
            "requiring professional supervision."
        ),
    ),

    ContraindicationRule(
        rule_id       = "MEDICAL_03",
        category      = "MEDICAL_CLEARANCE",
        severity      = "caution",
        action        = "caution_rest",
        trigger_field = "new_medication",
        message       = (
            "You've indicated a new medication. Some medications affect "
            "exercise tolerance and heart rate response. Please confirm "
            "with your prescribing doctor that training is appropriate today."
        ),
        referral_text = (
            "Medications including beta-blockers, diuretics, and certain "
            "antidepressants may require training modification."
        ),
    ),

    ContraindicationRule(
        rule_id       = "MEDICAL_04",
        category      = "MEDICAL_CLEARANCE",
        severity      = "absolute",
        action        = "referral",
        trigger_field = "medical_clearance_pending",
        message       = (
            "Medical clearance is pending for your account. Training is "
            "paused until clearance is confirmed."
        ),
        referral_text = (
            "Please complete your medical clearance process to resume training."
        ),
    ),

    # -----------------------------------------------------------------------
    # OVERREACHING — physiological distress pattern
    # -----------------------------------------------------------------------

    ContraindicationRule(
        rule_id       = "OVERREACH_01",
        category      = "OVERREACHING",
        severity      = "absolute",
        action        = "rest",
        trigger_field = "acwr_value",
        message       = (
            "Your acute:chronic workload ratio (ACWR) on this check-in is at or "
            "above 1.5, so the check-in is not cleared."
        ),
        referral_text = (
            "This rule reads the ACWR on one check-in, not over a sustained "
            "period. Gabbett (2016), reviewing team-sport data, places ratios "
            "of 1.5 or more in a 'danger zone' where injury risk is high."
        ),
        eval_fn       = lambda checkin, engine: (
            checkin.acwr_value is not None
            and checkin.acwr_value >= engine.ACWR_DANGER_THRESHOLD
        ),
    ),

    ContraindicationRule(
        rule_id       = "OVERREACH_02",
        category      = "OVERREACHING",
        severity      = "caution",
        action        = "caution_rest",
        trigger_field = "consecutive_poor_recovery",
        message       = (
            "Your recovery metrics have been consistently low for several "
            "consecutive days, so the check-in is not cleared."
        ),
        referral_text = "",
        eval_fn       = lambda checkin, engine: (
            checkin.consecutive_poor_recovery is not None
            and checkin.consecutive_poor_recovery
                >= engine.CONSECUTIVE_POOR_RECOVERY_THRESHOLD
        ),
    ),
]

# Precedence by severity: _evaluate_rules sorts the registry by this rank
# with a stable sort, so registry order is kept within a severity. A
# severity not listed here raises KeyError at evaluation.
_SEVERITY_RANK: Dict[str, int] = {"absolute": 0, "caution": 1}

# Dormancy flag: ContraindicationEngine._find is on no
# evaluation path in src/. It gates nothing; it declares the state, and
# tests/test_contraindication_find_dormant.py asserts it.
FIND_ON_EVALUATION_PATH: bool = False


# The fail-safe (module docstring): what evaluate() returns for a check-in no
# rule flags but that lacks an input some rule reads. Not in the registry:
# it is not a contraindication, it is the absence of a clearance.
UNKNOWN_INPUT_RULE = ContraindicationRule(
    rule_id       = "UNKNOWN_INPUT",
    category      = "UNKNOWN_INPUT",
    severity      = "caution",
    action        = "caution_rest",
    trigger_field = "(a rule input)",
    message       = (
        "Part of today's check-in is missing, so it cannot be cleared."
    ),
    referral_text = "",
)

# The check-in fields the rules read, in registry order: the inputs the
# fail-safe requires. banister_readiness is read by no rule. Computed once,
# at import: a rule appended to CONTRAINDICATION_RULES at runtime is
# evaluated but is outside the fail-safe's cover.
RULE_INPUT_FIELDS: Tuple[str, ...] = tuple(
    dict.fromkeys(rule.trigger_field for rule in CONTRAINDICATION_RULES)
)

# THE LOAD-RATIO RULE, dormant in the study.
# OVERREACH_01 is the engine's one load-ratio rule. With load_ratio_rules_act
# False (a study run: tfn_recommender.STUDY_LOAD_RATIO_RULES_ACT) it is not
# evaluated, and an input only it reads (acwr_value) is not required by the
# fail-safe, so a check-in without an ACWR is not left uncleared for lacking one.
# TFN's gate also closes the device ACWR, the only load-ratio input
# the rule can read in a study run (tfn_recommender.gate_device_record). The rule
# is dormant in the study, because the only load-ratio input it can read is
# fabricated; the product's gate is unchanged: ContraindicationEngine()
# (load_ratio_rules_act=True, the default) evaluates every rule, as before.
LOAD_RATIO_RULE_IDS: Tuple[str, ...] = ("OVERREACH_01",)


# ---------------------------------------------------------------------------
# Contraindication engine
# ---------------------------------------------------------------------------

class ContraindicationEngine:
    """
    Deterministic rule engine for absolute training contraindications.

    Evaluates a DailyCheckin against the full rule registry and returns
    a ContraindicationResult indicating whether it is safe to proceed
    to the ML recommendation stack.

    Usage:
        engine = ContraindicationEngine(audit_log_dir="data/audit")
        result = engine.evaluate(checkin)

        if not result.cleared:
            # Do not call the scorer. result.action and result.message
            # describe the rule; the TFN gate reads neither (module
            # docstring)
            pass
    """

    # ACWR threshold above which OVERREACH_01 fires
    ACWR_DANGER_THRESHOLD        = 1.50

    # Consecutive days of poor device recovery before OVERREACH_02 fires
    CONSECUTIVE_POOR_RECOVERY_THRESHOLD = 5

    # Banister readiness floor — below this for multiple weeks = escalate.
    # No rule reads it: the rule was not written (a check-in carries one
    # day's readiness, not weeks of it), so banister_readiness is not a
    # rule input
    BANISTER_READINESS_FLOOR     = -8.0

    # The class default is the product's engine, for an instance built
    # without __init__
    load_ratio_rules_act: bool = True

    def __init__(self, audit_log_dir: Optional[str] = None,
                 load_ratio_rules_act: bool = True) -> None:
        """
        Args:
            audit_log_dir: Directory for audit log JSON files.
                           If None, audit records are returned but not written.
            load_ratio_rules_act: False in a study run
                           (tfn_recommender.STUDY_LOAD_RATIO_RULES_ACT): the
                           rules in LOAD_RATIO_RULE_IDS are not evaluated and
                           an input only they read is not required. True, the
                           default, is the product's engine, unchanged.
        """
        if not isinstance(load_ratio_rules_act, bool):
            raise TypeError(f"load_ratio_rules_act must be True or False, not {load_ratio_rules_act!r}")
        self._audit_dir = audit_log_dir
        self.load_ratio_rules_act = load_ratio_rules_act
        if audit_log_dir:
            os.makedirs(audit_log_dir, exist_ok=True)

    def evaluate(self, checkin: DailyCheckin) -> ContraindicationResult:
        """
        Evaluate a daily check-in against all contraindication rules.

        Absolute rules take precedence over caution rules when both
        apply: the precedence is derived from each rule's severity at
        evaluation time, every absolute rule tested before any caution
        rule and registry order kept within a severity, and the first
        match wins. This is not the registry's order, which lists the
        caution rule MEDICAL_03 before MEDICAL_04 and OVERREACH_01. If none
        fires and a rule
        input is missing, and not declared not_applicable, the check-in
        is not cleared: UNKNOWN_INPUT_RULE, naming the missing fields.

        Args:
            checkin: DailyCheckin instance for the current session.

        Returns:
            ContraindicationResult. If cleared=False, the TFN gate
            does not consult the scorer (module docstring).
        """
        triggered_rule, triggered_field = self._evaluate_rules(checkin)

        if triggered_rule is None:
            dormant = self._dormant_inputs()   # none in the product's engine
            missing = [f for f in self._missing_inputs(checkin) if f not in dormant]
            if missing:
                triggered_rule, triggered_field = UNKNOWN_INPUT_RULE, ", ".join(missing)

        if triggered_rule is None:
            return ContraindicationResult(
                cleared=True,
                triggered=False,
                action="proceed",
                message="",
            )

        record = self._build_record(checkin, triggered_rule, triggered_field)
        self._write_audit(record)

        message = triggered_rule.message
        if triggered_rule is UNKNOWN_INPUT_RULE:
            message = f"{message} Missing: {triggered_field}."

        return ContraindicationResult(
            cleared   = False,
            triggered = True,
            rule_id   = triggered_rule.rule_id,
            category  = triggered_rule.category,
            severity  = triggered_rule.severity,
            action    = triggered_rule.action,
            message   = message,
            record    = record,
        )

    @staticmethod
    def _missing_inputs(checkin: DailyCheckin) -> List[str]:
        """The rule inputs checkin lacks, other than those it declares not applicable.

        Reads RULE_INPUT_FIELDS, fixed at import, so the fields of a rule
        appended to the registry at runtime are not checked here.
        """
        return [f for f in RULE_INPUT_FIELDS
                if getattr(checkin, f) is None and f not in checkin.not_applicable]

    def _evaluate_rules(
        self,
        checkin: DailyCheckin,
    ) -> Tuple[Optional[ContraindicationRule], str]:
        """
        Evaluate the registry against checkin and return the first rule
        that fires, with its trigger_field; (None, "") if no rule fires.

        The order is derived from severity here, at evaluation time: the
        registry is sorted by _SEVERITY_RANK with sorted(), which is
        stable, so every absolute rule is tested before any caution rule
        and registry order is kept within a severity.
        The registry is read as it stands at the
        call, so a rule appended to it is evaluated with no change here.
        """
        dormant = self._dormant_rule_ids()   # none in the product's engine
        for rule in sorted(CONTRAINDICATION_RULES,
                           key=lambda r: _SEVERITY_RANK[r.severity]):
            if rule.rule_id in dormant:
                continue
            if rule.fires(checkin, self):
                return rule, rule.trigger_field
        return None, ""

    def _dormant_rule_ids(self) -> Tuple[str, ...]:
        """The rules not evaluated: LOAD_RATIO_RULE_IDS in a study run
        (load_ratio_rules_act False), none in the product's engine."""
        return () if self.load_ratio_rules_act else LOAD_RATIO_RULE_IDS

    def _dormant_inputs(self) -> Tuple[str, ...]:
        """The rule inputs the fail-safe does not require: those read by
        dormant rules alone (acwr_value, by OVERREACH_01, in a study run).
        None in the product's engine."""
        dormant = self._dormant_rule_ids()
        if not dormant:
            return ()
        live = {r.trigger_field for r in CONTRAINDICATION_RULES if r.rule_id not in dormant}
        return tuple(f for f in RULE_INPUT_FIELDS if f not in live)

    def _find(self, rule_id: str) -> ContraindicationRule:
        """Look up a rule by ID. Raises if not found — registry integrity check.

        DORMANT: no path in src/ calls it (FIND_ON_EVALUATION_PATH = False,
        asserted in tests/test_contraindication_find_dormant.py).
        _evaluate_rules returns the rule itself.
        """
        for rule in CONTRAINDICATION_RULES:
            if rule.rule_id == rule_id:
                return rule
        raise RuntimeError(f"ContraindicationEngine: rule '{rule_id}' not found.")

    def _build_record(
        self,
        checkin:  DailyCheckin,
        rule:     ContraindicationRule,
        field:    str,
    ) -> ContraindicationRecord:
        """Build an immutable audit record."""
        checkin_hash = hashlib.sha256(json.dumps(
            checkin.to_dict(), sort_keys=True, default=str
        ).encode("utf-8")).hexdigest()
        return ContraindicationRecord(
            runner_id    = checkin.runner_id,
            timestamp    = datetime.utcnow().isoformat(),
            rule_id      = rule.rule_id,
            category     = rule.category,
            severity     = rule.severity,
            action       = rule.action,
            triggered_by = field,
            message      = rule.message,
            checkin_hash = checkin_hash,
        )

    def _write_audit(self, record: ContraindicationRecord) -> None:
        """Append audit record to runner's audit log file."""
        if not self._audit_dir:
            return
        path = os.path.join(
            self._audit_dir,
            f"{record.runner_id}_contraindications.jsonl"
        )
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), default=str) + "\n")

    def load_audit_log(self, runner_id: str) -> List[ContraindicationRecord]:
        """
        Load the full audit log for a runner.

        Args:
            runner_id: Runner ID string.

        Returns:
            List of ContraindicationRecord objects, chronological.
        """
        if not self._audit_dir:
            return []
        path = os.path.join(
            self._audit_dir,
            f"{runner_id}_contraindications.jsonl"
        )
        if not os.path.exists(path):
            return []
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    records.append(ContraindicationRecord(**d))
        return records


# ---------------------------------------------------------------------------
# Simulation helper — generate synthetic checkin from profile + wearable
# ---------------------------------------------------------------------------

# Days of history an ACWR's chronic load needs. Before the plan has this
# many, a device has no ACWR to give: the input is not applicable, not
# unknown (weeks 1–3, where WearableSimulator gives none)
ACWR_CHRONIC_WINDOW_DAYS = 28

# The simulation HARNESS supplies
# no symptom data. Every symptom field of every simulated check-in is False,
# so the 16 rules that read a symptom field (CARDIAC, ILLNESS, INJURY and
# MEDICAL, 01-04 each) cannot fire in any run. The rules are correct and
# tested; it is this harness, not they, that is flagged. No symptom model
# exists, so the flag cannot be turned on: build_simulation_checkin refuses.
# Do not make the rules reachable by adding symptoms to the simulator.
# Off-state asserted in tests/test_simulation_checkin_harness.py.
SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS = False

# The simulation HARNESS supplies no
# recovery HISTORY. OVERREACH_02 needs a run of CONSECUTIVE_POOR_RECOVERY_
# THRESHOLD (5) poor-recovery days; the harness check-in carries one day, and
# the simulated check-in declares the input
# not_applicable, which is what it is. OVERREACH_02 is correct and tested
# (tests/tfn/test_tfn.py); it is this harness that is flagged. No recovery-
# history model exists, so the flag cannot be turned on. Off-state asserted in
# tests/test_simulation_checkin_harness.py.
SIMULATION_CHECKIN_SUPPLIES_RECOVERY_HISTORY = False

def build_simulation_checkin(
    profile,
    week_number:    int,
    day_number:     int,
    wearable        = None,
    banister_state  = None,
    checkin_date:   Optional[str] = None,
) -> DailyCheckin:
    """
    Generate a synthetic DailyCheckin for simulation purposes.

    In production, checkin values come from the runner's app session.
    In simulation, the 16 symptom fields are False for every runner and
    every day: nothing derives them, and the profile supplies only the
    runner_id (SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS). acwr_value comes
    from the wearable's cumulative_load and banister_readiness from the
    Banister state. consecutive_poor_recovery is declared not_applicable:
    the harness supplies no recovery history
    (SIMULATION_CHECKIN_SUPPLIES_RECOVERY_HISTORY), and nothing
    here reads the wearable's recovery block. A physiological input with no
    reading stays None, which the engine does not clear; ACWR before
    ACWR_CHRONIC_WINDOW_DAYS of the plan is declared not_applicable.

    Args:
        profile:        RunnerProfile instance.
        week_number:    Current week (1–20).
        day_number:     Current day (1–7).
        wearable:       Optional WearableData for the day.
        banister_state: Optional BanisterState from BanisterEncoder.
        checkin_date:   ISO date string. Defaults to today.

    Returns:
        DailyCheckin with all fields populated.
    """
    if SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS:
        raise NotImplementedError(
            "No symptom model exists: the simulated "
            "check-in supplies no symptom data. Do not make the symptom rules "
            "reachable by adding symptoms to the simulator.")
    if SIMULATION_CHECKIN_SUPPLIES_RECOVERY_HISTORY:
        raise NotImplementedError(
            "No recovery-history model exists: the "
            "simulated check-in carries one day, and OVERREACH_02 needs a run of "
            "days. The single-day device-readiness proxy it replaced carried the "
            "hidden profile_type. Do not restore it.")
    from datetime import date as _date

    cd   = checkin_date or _date.today().isoformat()
    acwr = None
    not_applicable: Tuple[str, ...] = ("consecutive_poor_recovery",)

    if wearable and wearable.cumulative_load:
        acwr = wearable.cumulative_load.acwr
    days_before = (week_number - 1) * 7 + (day_number - 1)
    if wearable is not None and acwr is None and days_before < ACWR_CHRONIC_WINDOW_DAYS:
        not_applicable = not_applicable + ("acwr_value",)

    banister_readiness = None
    if banister_state is not None:
        banister_readiness = float(banister_state.readiness)

    # Consecutive poor recovery: not applicable in simulation (the flag above)
    consec_poor = None

    return DailyCheckin(
        runner_id                  = profile.runner_id,
        checkin_date               = cd,
        # All symptom fields default to False in simulation
        # (healthy population, symptoms not simulated at session level)
        chest_pain_reported        = False,
        palpitations_reported      = False,
        syncope_reported           = False,
        unusual_breathlessness     = False,
        fever_reported             = False,
        vomiting_reported          = False,
        diarrhea_reported          = False,
        systemic_illness           = False,
        unable_to_bear_weight      = False,
        joint_locking_reported     = False,
        significant_swelling       = False,
        acute_sharp_pain           = False,
        recent_procedure           = False,
        new_medication             = False,
        pregnancy_declared         = False,
        medical_clearance_pending  = False,
        # Physiological distress from wearable / Banister
        acwr_value                 = acwr,
        consecutive_poor_recovery  = consec_poor,
        banister_readiness         = banister_readiness,
        not_applicable             = not_applicable,
    )