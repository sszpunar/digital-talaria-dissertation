"""
What the gate scores, and what the hazard may read.

The measuring instrument's error used to write back into the biology: the
hazard multiplied the misreported prior-injury flag, and capacity scaled on
the noised baseline mileage. Separately the gate scored continuous intake
while the arms receive stored, rounded values. These tests pin both
corrections, and pin that the two error-free quantities reach the hazard
and nothing else.
"""

from __future__ import annotations

import dataclasses
import io
import re
import token
import tokenize
from pathlib import Path

import numpy as np
import pytest

from src.data_gen import latent_population as lp
from src.data_gen import profile_generator as pg
from src.data_gen.plan_catalog import VOLUME_MULTIPLIERS
from src.evaluation import gate_sweep as gs
from src.simulation import injury_hazard, week_context

N = 2000
ROOT = Path(__file__).resolve().parent.parent

# A non-study seed: cohort B (GENERATION_SEED) is not generated here.
PROFILE_SEED = 777001


def test_van_poppel_rung_is_the_unrounded_value_at_three_decimals() -> None:
    """The derivation: OR 4.30, prevalence 0.45, event rate 0.089."""
    odds, p, r = 4.30, 0.45, 0.089
    a, b = odds - 1, -(1 + (odds - 1) * (p + r))
    joint = (-b - np.sqrt(b * b - 4 * a * odds * p * r)) / (2 * a)
    value = (joint / r + 1 - (p - joint) / (1 - r)) / 2
    assert value == pytest.approx(0.668456, abs=5e-7)
    rungs = {text: bound for bound, text in gs.A2_LADDER}
    van_poppel = next(k for k in rungs if "van Poppel" in k)
    assert rungs[van_poppel] == round(value, 3)


def test_pass_fail_line_is_not_the_ladder() -> None:
    assert gs.A2_MAX_SINGLE_AUROC == 0.682


@pytest.fixture(scope="module")
def cohort() -> gs.Cohort:
    return gs.build_cohort(N, seed=3)


# ---------------------------------------------------------------------------
# The true flag exists, and the hazard reads it
# ---------------------------------------------------------------------------

def test_true_flag_survives_and_differs_only_by_misreport(cohort) -> None:
    true = gs.draw_true_prior_injury(cohort)
    reported = gs.draw_prior_injury(cohort)
    assert 0 < (true != reported).sum() < N * 0.08


def test_flip_rate_is_half_the_frozen_fraction(cohort) -> None:
    """The fraction is frozen; only its mapping onto a binary changed."""
    assert lp.PRIOR_INJURY_ERROR_FRACTION == 0.06
    big = gs.build_cohort(20_000, seed=4)
    rate = (gs.draw_true_prior_injury(big) != gs.draw_prior_injury(big)).mean()
    assert rate == pytest.approx(0.03, abs=0.005)


def test_flip_rate_never_changes_the_true_flag(cohort) -> None:
    """Why the arms are paired: only the misreports differ between them."""
    d = cohort.draws[0]
    for i in range(200):
        flags = {lp.prior_injury_flags(d, i, seed=3, flip_per_fraction=f)[0]
                 for f in (0.0, 0.5, 1.0)}
        assert len(flags) == 1


def test_smaller_flip_misreports_a_subset_of_the_same_runners(cohort) -> None:
    true = gs.draw_true_prior_injury(cohort)
    legacy = gs.draw_prior_injury(cohort, lp.PRIOR_INJURY_FLIP_PER_FRACTION_LEGACY)
    current = gs.draw_prior_injury(cohort)
    assert not np.any((current != true) & (legacy == true))


def test_no_error_means_the_flags_agree() -> None:
    d = lp.draw(5, seed=3)
    for i in range(200):
        true, reported = lp.prior_injury_flags(d, i, seed=3, error_scale=0.0)
        assert true == reported


def test_delta_rises_when_the_hazard_reads_the_true_flag(cohort) -> None:
    """
    The odds-ratio target stays on the reported field, so attenuation is
    absorbed by delta. If the target moved to the true field, or the hazard
    went back to the reported one, these two would coincide.
    """
    coded = gs.run_cell(cohort, 0.60, 0.50, 0.50, diagnostics=False,
                        prior_or_target=3.5, spec=gs.ARMS["as-coded"])
    fixed = gs.run_cell(cohort, 0.60, 0.50, 0.50, diagnostics=False,
                        prior_or_target=3.5, spec=gs.ARMS["causal-corrected"])
    assert fixed.delta > coded.delta
    assert fixed.prior_or == pytest.approx(3.5, abs=1e-3)
    assert coded.prior_or == pytest.approx(3.5, abs=1e-3)


# ---------------------------------------------------------------------------
# Capacity scales on the error-free baseline
# ---------------------------------------------------------------------------

def test_true_baseline_is_the_pre_error_value() -> None:
    for i in range(50):
        noised = lp.draw(i, seed=3)
        clean = lp.draw(i, seed=3, error_scale=0.0)
        assert noised.true_baseline_mi == pytest.approx(
            clean.observables["weekly_mileage_baseline_mi"], abs=1e-12)
        assert clean.true_baseline_mi == pytest.approx(
            clean.observables["weekly_mileage_baseline_mi"], abs=1e-12)


def test_true_baseline_stays_on_the_marginal() -> None:
    lo, hi = lp.MARGINALS["weekly_mileage_baseline_mi"]
    assert all(lo <= lp.draw(i, seed=3).true_baseline_mi <= hi for i in range(300))


def test_capacity_defaults_to_the_true_baseline() -> None:
    d = lp.draw(9, seed=3)
    assert d.true_baseline_mi != d.observables["weekly_mileage_baseline_mi"]
    p = injury_hazard.params_for(d, 9, seed=3, capacity_scale=0.0)
    assert p.capacity_mi == pytest.approx(d.true_baseline_mi, abs=1e-12)


def test_measurement_error_no_longer_moves_capacity() -> None:
    """The docstring's own rule: capacity must not read the instrument."""
    d = lp.draw(9, seed=3)
    tampered = dataclasses.replace(
        d, observables={**d.observables, "weekly_mileage_baseline_mi": 99.0})
    a = injury_hazard.params_for(d, 9, seed=3, capacity_scale=0.5)
    b = injury_hazard.params_for(tampered, 9, seed=3, capacity_scale=0.5)
    assert a.capacity_mi == b.capacity_mi


# ---------------------------------------------------------------------------
# Non-exposure: the two error-free quantities reach the hazard and nothing else
# ---------------------------------------------------------------------------

def _literal_spans(raw: str):
    """Character spans of every string literal and comment in `raw`."""
    spans = []
    starts = [0]
    for line in raw.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))

    def off(row, col):
        return starts[row - 1] + col

    for tok in tokenize.generate_tokens(io.StringIO(raw).readline):
        if tok.type in (token.STRING, tokenize.COMMENT):
            spans.append((off(*tok.start), off(*tok.end)))
    return spans


def _inside(pos: int, spans) -> bool:
    return any(a <= pos < b for a, b in spans)


def _scan(pattern: str):
    """Files under src/ and tools/ that mention this name, split by where.

    Returns (code, text): `code` is the files with a match in a NAME token,
    `text` is the files whose only matches are inside string literals or
    comments.

    `_sites` must not string-match: a symbol named inside a string literal is not a read.

    Splitting by token STRENGTHENS the guard: a real code read is a NAME token, so
    tokenizing cannot hide one. The string/comment mentions are still
    collected and printed, because a dynamic `getattr(mod, "name")` read
    would appear only there -- it is reported, not asserted, so prose cannot
    turn the suite red while a dynamic read stays visible to a reader.
    """
    code, text = set(), set()
    for root in ("src", "tools"):
        for path in (ROOT / root).rglob("*.py"):
            raw = path.read_text(encoding="utf-8")
            if not re.search(pattern, raw):
                continue
            rel = path.relative_to(ROOT).as_posix()
            try:
                spans = _literal_spans(raw)
            except (tokenize.TokenError, IndentationError, SyntaxError):
                code.add(rel)          # unparseable: fail closed
                continue
            # Classify each MATCH POSITION, not each name: the live patterns
            # carry call syntax, so matching them against bare NAME tokens
            # would never fire.
            if any(not _inside(m.start(), spans)
                   for m in re.finditer(pattern, raw)):
                code.add(rel)
            else:
                text.add(rel)
    return code, text


def _sites(pattern: str) -> set:
    """The files that READ this name. See _scan."""
    code, text = _scan(pattern)
    if text:
        print(f"[gate spec] {pattern!r} also appears in string literals or "
              f"comments only, reported not asserted: {sorted(text)}")
    return code


def _string_mentions(pattern: str) -> set:
    """Files whose only mentions are in strings or comments."""
    return _scan(pattern)[1]


def test_true_baseline_is_read_only_on_the_path_to_capacity() -> None:
    assert _sites(r"\btrue_baseline_mi\b") == {
        "src/data_gen/latent_population.py",
        "src/simulation/injury_hazard.py",
        "src/evaluation/gate_sweep.py",
    }
    text = (ROOT / "src/evaluation/gate_sweep.py").read_text(encoding="utf-8")
    uses = [m.start() for m in re.finditer(r"\btrue_baseline_mi\b", text)]
    start = text.index("def capacity_baseline_mi")
    end = text.index("def load(self")
    assert uses and all(start < u < end for u in uses), (
        "gate_sweep reads the error-free baseline outside capacity_baseline_mi")


def test_true_flag_is_read_only_on_the_path_to_the_hazard() -> None:
    assert _sites(r"\b(prior_injury_true|prior_injury_flags)\(") == {
        "src/data_gen/latent_population.py",
        "src/evaluation/gate_sweep.py",
    }
    assert _sites(r"\bdraw_true_prior_injury\b") == {"src/evaluation/gate_sweep.py"}


def test_true_baseline_is_not_an_observable() -> None:
    d = lp.draw(1, seed=3)
    assert not any(k.startswith("true") for k in d.observables)
    fields = {f.name for f in dataclasses.fields(pg.RunnerProfile)}
    assert "true_baseline_mi" not in fields


def test_changing_the_error_free_values_changes_no_intake(cohort, monkeypatch) -> None:
    """Behavioral: the intake and the generated profile cannot see them."""
    real_draw = lp.draw
    monkeypatch.setattr(pg, "GENERATION_SEED", PROFILE_SEED)
    before = dataclasses.asdict(pg.build_profiles(40)[17])

    def tampered(index, seed=0, **kw):
        return dataclasses.replace(real_draw(index, seed=seed, **kw),
                                   true_baseline_mi=999.0)

    monkeypatch.setattr(lp, "draw", tampered)
    after = dataclasses.asdict(pg.build_profiles(40)[17])
    assert before == after

    held = gs.Cohort(draws=[dataclasses.replace(d, true_baseline_mi=999.0)
                            for d in cohort.draws[:50]],
                     loads=cohort.loads[:50], seed=cohort.seed)
    plain = gs.Cohort(draws=cohort.draws[:50], loads=cohort.loads[:50],
                      seed=cohort.seed)
    assert held.stored == plain.stored and held.cont == plain.cont


# ---------------------------------------------------------------------------
# The gate scores what the arms receive
# ---------------------------------------------------------------------------

def test_stored_intake_covers_exactly_the_margins() -> None:
    d = lp.draw(0, seed=3)
    assert list(pg.stored_intake(d.observables)) == list(lp.MARGINALS)


def test_gate_rows_equal_real_profiles(monkeypatch) -> None:
    """Against real RunnerProfile fields, not against a second rounding."""
    monkeypatch.setattr(pg, "GENERATION_SEED", PROFILE_SEED)
    profiles = pg.build_profiles(200)
    cohort = gs.build_cohort(200, seed=PROFILE_SEED)
    names = list(lp.MARGINALS)
    rename = {"preferred_max_rpe", "available_days_per_week",
              "preferred_rest_days_per_week"}
    for p, row in zip(profiles, cohort.stored):
        got = dict(zip(names + ["age_years", "is_female"], row))
        for name in names:
            source = p.preferences if name in rename else p
            assert got[name] == float(getattr(source, name)), name
        assert got["age_years"] == p.age
        assert got["is_female"] == (1.0 if p.gender == "F" else 0.0)


def test_columns_match_between_representations(cohort) -> None:
    cont = np.array(cohort.cont)
    stored = np.array(cohort.stored)
    assert cont.shape == stored.shape
    assert np.abs(cont[:, 0] - stored[:, 0]).max() <= 0.0501   # bmi to 0.1
    assert np.array_equal(cont[:, -2:], stored[:, -2:])


def test_vo2_floor_reaches_the_gate() -> None:
    """The vo2 floor reaches the gate."""
    obs = {k: (lo + hi) / 2.0 for k, (lo, hi) in lp.MARGINALS.items()}
    obs["vo2_proxy"] = 1.0
    assert pg.stored_intake(obs)["vo2_proxy"] > 1.0


def test_stored_load_follows_the_stored_baseline(cohort) -> None:
    load = cohort.load(gs.ARMS["both"])
    for i in (0, 7, 40):
        base = pg.stored_intake(cohort.draws[i].observables)[
            "weekly_mileage_baseline_mi"]
        for w, mult in enumerate(VOLUME_MULTIPLIERS, start=1):
            ctx = week_context.week_context(f"gate-{cohort.seed}-{i}", w)
            assert load[i, w - 1] == pytest.approx(
                base * mult * ctx.executed_load_multiplier, rel=1e-12)


def test_load_stays_on_the_reported_baseline_under_the_causal_arm(cohort) -> None:
    """Plans are written from the report, so the causal arm must not move load."""
    assert cohort.load(gs.ARMS["causal-corrected"]) is cohort.w


def test_representation_changes_every_gate_figure(cohort) -> None:
    """Applied to the whole measurement, not to the increment alone.

    Three figures are not compared (`h0`, `delta`, `a2_auroc`), because they can be equal
    while the representation reaches every input:
    - `h0` and `delta` are bisection outputs. Each stops once its target is
      met to tolerance (`calibrate_h0_fast`, `calibrate_delta`), so two cells
      whose targets cross at nearly the same point solve to the same value.
    - `a2_auroc` is the best single covariate's AUROC. It is
      `prior_injury_12mo`, a column identical under both representations,
      scored on realized labels; the labels are Bernoulli draws on a fixed
      stream, and they can coincide while the block risks differ.
    In their place the test checks that each of their inputs differs: the
    load, the hazard base, the block risks at each cell's solved (delta, h0),
    and the per-covariate AUROCs of the columns the representation changes.
    The continuous figures are still compared directly.
    """
    kw = dict(diagnostics=False, prior_or_target=3.5)
    causal, both = gs.ARMS["causal-corrected"], gs.ARMS["both"]
    cont = gs.run_cell(cohort, 0.60, 0.50, 0.50, spec=causal, **kw)
    held = gs.run_cell(cohort, 0.60, 0.50, 0.50, spec=both, **kw)
    for name in ("auroc", "auroc_no_prior", "block_incidence", "incidence",
                 "peak_share", "prior_or", "lam_r2"):
        assert getattr(cont, name) != getattr(held, name), name

    # The load.
    assert np.any(cohort.load(both) != cohort.load(causal))

    # The hazard base. Both specs are causal-corrected, so both read the true flag.
    assert causal.causal_corrected and both.causal_corrected
    cause = gs.draw_true_prior_injury(cohort)
    base_c = gs._hazard_base(cohort, cause, 0.60, 0.50, 0.50, causal)
    base_b = gs._hazard_base(cohort, cause, 0.60, 0.50, 0.50, both)
    assert np.any(base_c != base_b)

    # The block risks at each cell's own solved (delta, h0).
    risk_c = gs._block_risks(base_c * np.exp(cont.delta * cause)[:, None], cont.h0)
    risk_b = gs._block_risks(base_b * np.exp(held.delta * cause)[:, None], held.h0)
    assert risk_c.mean() == pytest.approx(cont.block_incidence, rel=1e-12)
    assert risk_b.mean() == pytest.approx(held.block_incidence, rel=1e-12)
    assert int(np.sum(risk_c != risk_b)) > 0

    # The per-covariate AUROCs, on the columns the representation changes.
    differ = np.any(np.array(cohort.intake(causal)) != np.array(cohort.intake(both)), axis=0)
    affected = [n for n, d in zip(gs.FEATURES_NO_PRIOR, differ) if d]
    assert affected
    assert any(cont.a2_per[n] != held.a2_per[n] for n in affected), affected


# ---------------------------------------------------------------------------
# The arms
# ---------------------------------------------------------------------------

def test_the_four_arms_are_the_two_by_two() -> None:
    assert {(s.causal_corrected, s.stored_intake) for s in gs.ARMS.values()} == {
        (False, False), (True, False), (False, True), (True, True)}


def test_certifying_spec_is_both_and_is_the_default() -> None:
    import inspect
    assert gs.CERTIFYING_SPEC == gs.ARMS["both"]
    assert inspect.signature(gs.run_cell).parameters["spec"].default == gs.ARMS["both"]


def test_as_coded_arm_reads_the_observable(cohort) -> None:
    spec = gs.ARMS["as-coded"]
    assert spec.flip_per_fraction == lp.PRIOR_INJURY_FLIP_PER_FRACTION_LEGACY
    expected = [d.observables["weekly_mileage_baseline_mi"] for d in cohort.draws]
    assert np.array_equal(cohort.capacity_baseline_mi(spec), expected)
