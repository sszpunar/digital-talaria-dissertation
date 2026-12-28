"""
A cohort's seed must reach every seed-dependent draw.

`build_cohort(size, seed)` varied the latent draws and the availability
stream, but `Cohort.eps`, `Cohort.features`, `draw_prior_injury` and
`run_cell`'s diagnostic params all read the module constant
`COHORT_SEED` instead. A multi-seed run therefore shared one
susceptibility residual and one prior-injury assignment across every
"replicate", so between-seed spread was understated — which matters
precisely because at least ten seeds are required before a
result is reported as settled, and the binding increment statistic is
being adjudicated at a margin smaller than its own sampling error.

These tests pin the fix: the seed is recorded on the
cohort, it reaches each draw, and seed 0 still reproduces the module
default so no previously recorded figure moves.
"""

from __future__ import annotations

import numpy as np

from src.evaluation import gate_sweep


N = 300


def test_cohort_records_its_seed() -> None:
    assert gate_sweep.build_cohort(N, seed=0).seed == 0
    assert gate_sweep.build_cohort(N, seed=7).seed == 7


def test_default_seed_is_the_module_constant() -> None:
    """Seed 0 must reproduce the default, or recorded figures move."""
    explicit = gate_sweep.build_cohort(N, seed=gate_sweep.COHORT_SEED)
    default = gate_sweep.build_cohort(N)
    assert default.seed == gate_sweep.COHORT_SEED
    assert np.allclose(explicit.eps, default.eps)
    assert np.array_equal(
        gate_sweep.draw_prior_injury(explicit),
        gate_sweep.draw_prior_injury(default),
    )


def test_epsilon_varies_with_seed() -> None:
    """The susceptibility residual is a seed-dependent draw."""
    a = gate_sweep.build_cohort(N, seed=0)
    b = gate_sweep.build_cohort(N, seed=7)
    assert not np.allclose(a.eps, b.eps), (
        "eps is identical across seeds -- it is reading the module "
        "constant again, and multi-seed spread will be understated"
    )


def test_prior_injury_varies_with_seed() -> None:
    """The prior-injury assignment is a seed-dependent draw."""
    a = gate_sweep.build_cohort(N, seed=0)
    b = gate_sweep.build_cohort(N, seed=7)
    assert not np.array_equal(
        gate_sweep.draw_prior_injury(a), gate_sweep.draw_prior_injury(b)
    ), "prior injury is identical across seeds -- see eps test"


def test_intake_features_vary_with_seed() -> None:
    """`features()` draws prior injury too, and must use the cohort seed."""
    a = gate_sweep.build_cohort(N, seed=0)
    b = gate_sweep.build_cohort(N, seed=7)
    fa = a.features(a=gate_sweep.latent_population.PRIOR_INJURY_A,
                    b=gate_sweep.PRIOR_INJURY_B)
    fb = b.features(a=gate_sweep.latent_population.PRIOR_INJURY_A,
                    b=gate_sweep.PRIOR_INJURY_B)
    col = -1  # prior injury is appended last
    assert [r[col] for r in fa] != [r[col] for r in fb]


def test_outcome_realization_varies_with_seed() -> None:
    """
    The label draw must be seeded too.

    `_realize` turned block risks into labels on a stream keyed by runner
    index alone -- the only stream in the codebase missing the house
    `{STREAM}|{seed}|{index}` form. A multi-seed run therefore varied the
    cohort but reused one outcome coin-flip stream, so the between-seed
    SD omitted the realization component entirely.
    """
    risks = [0.1] * 2000
    assert (gate_sweep._realize(risks, 0)
            != gate_sweep._realize(risks, 7)), (
        "labels are identical across seeds -- the realization stream is "
        "unseeded again, and between-seed spread will omit it"
    )
    # Same seed must still be deterministic: cells stay comparable.
    assert gate_sweep._realize(risks, 3) == gate_sweep._realize(risks, 3)


def test_every_hash_stream_folds_in_a_seed() -> None:
    """
    Structural guard against the *other* failure mode.

    The guard below catches a draw reading the wrong seed. It could not
    catch `_realize`, which read no seed at all. This one checks the
    source directly: every `_uniforms` key built in this module must
    contain a `{seed}` segment.
    """
    import inspect
    import re

    src = inspect.getsource(gate_sweep)
    keys = re.findall(r'_uniforms\(\s*f"([^"]+)"', src)
    assert keys, "no _uniforms call found -- has the call shape changed?"
    unseeded = [k for k in keys if "{seed}" not in k]
    assert not unseeded, (
        "these hash streams do not fold in a seed, so they are shared "
        f"across every replicate: {unseeded}"
    )


def test_no_seed_dependent_draw_reads_the_module_constant() -> None:
    """
    Structural guard. Only three references to `COHORT_SEED` may remain
    in code: its definition, the `Cohort.seed` field default, and
    `build_cohort`'s parameter default. Any fourth is a draw that has
    been re-pinned to the module constant.
    """
    import inspect

    src = inspect.getsource(gate_sweep)
    code_lines = [
        line for line in src.splitlines()
        if "COHORT_SEED" in line and not line.strip().startswith("#")
    ]
    assert len(code_lines) == 3, (
        "unexpected COHORT_SEED references in code:\n  "
        + "\n  ".join(line.strip() for line in code_lines)
    )
