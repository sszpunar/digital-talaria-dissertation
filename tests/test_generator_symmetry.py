"""
test_generator_symmetry.py
--------------------------
The generator surface's symmetry, asserted as a PROPERTY.

All ten arms import one identical generator surface. A repair to any of
these lands in every arm at once, which is what keeps the
generator side symmetric. A future arm that shadows one of
them would silently de-symmetrize the comparison. These tests fail if that
happens:
  T1  each arm module binds each shared name to THE SAME object, and that
      object is defined in its canonical module, not in the arm;
  T3  negative control: the checker T1 uses does report a shadowing arm;
  T4  a latent trap: no module under
      src/simulation/ imports profile_generator.load_profiles, a second,
      different function of that name (it migrates pre-marathon field
      names; profile_loader's does not).
T1, T3 and T4a are checks on imported objects. T4b parses import statements,
because its claim is about import statements: it is the only way to see a
function-local import.

Uniqueness of definition across src is not tested: it is neither necessary nor sufficient for same-object
binding (two unrelated functions may share a name harmlessly). profile_loader.py and profile_generator.py
both define load_profiles, and T4 guards that pair directly.
"""

import ast
import importlib
import os
import pkgutil
import sys
import types

import pytest

ARMS = ("logreg", "xgb", "two_tower", "sasrec", "transformer",
        "tfn", "tfn_no_constraint", "tfn_no_fitness", "tfn_no_physio", "oracle",
        "xgb_fixed", "logreg_interaction")
SURFACE = {
    "run_day":              "src.simulation.adherence_model",
    "PhysiologyCohort":     "src.simulation.runner_physiology",
    "build_plan_catalog": "src.data_gen.plan_catalog",
    "WearableSimulator":    "src.data_gen.wearable_data",
    "load_profiles":        "src.data_gen.profile_loader",
    "PerformanceLog":       "src.data_gen.performance_log",
    "LogStore":             "src.data_gen.log_store",
    "build_training_split": "src.simulation.training_split",
    "audit_for_sim":        "src.simulation.action_audit",
}


def surface_violations(arm_module) -> list:
    """Every way arm_module's binding of a shared name differs from the canonical object."""
    bad = []
    for name, home in SURFACE.items():
        canonical = getattr(importlib.import_module(home), name)
        bound = getattr(arm_module, name, None)
        if bound is None:
            bad.append(f"{arm_module.__name__}: does not import {name}")
        elif bound is not canonical:
            bad.append(f"{arm_module.__name__}: {name} is {getattr(bound, '__module__', '?')}."
                       f"{getattr(bound, '__qualname__', '?')}, not {home}.{name}")
        elif getattr(bound, "__module__", None) != home:
            bad.append(f"{name}: canonical object claims module {bound.__module__}, expected {home}")
    return bad


def test_every_arm_binds_the_one_generator_surface():
    """T1: identity, not name: an arm's own run_day (or a wrapper) is a different object."""
    bad = []
    for arm in ARMS:
        bad += surface_violations(importlib.import_module(f"src.simulation.{arm}_simulation"))
    assert not bad, "\n".join(bad)
    print(f"[symmetry] {len(ARMS)} arms x {len(SURFACE)} names: every binding is the canonical object")


def test_a_shadowing_arm_is_caught():
    """T3: the property test must fail on an arm that defines its own run_day."""
    real = importlib.import_module("src.simulation.logreg_simulation")
    fake = types.ModuleType("src.simulation.fake_arm_simulation")
    for name in SURFACE:
        setattr(fake, name, getattr(real, name))
    assert surface_violations(fake) == []

    exec("def run_day(*args, **kwargs):\n    raise AssertionError('never called')\n", fake.__dict__)
    found = surface_violations(fake)
    assert len(found) == 1 and "run_day" in found[0] and "src.simulation.fake_arm_simulation" in found[0], found

    delattr(fake, "LogStore")
    assert any("does not import LogStore" in v for v in surface_violations(fake))
    assert "src.simulation.fake_arm_simulation" not in sys.modules


PG = "src.data_gen.profile_generator"


def pg_load_profiles_imports(source: str, module: str, package: str) -> list:
    """
    T4b's scanner: every way one module's source imports or reaches
    profile_generator.load_profiles, at any depth (a function-local import
    included). package is the package relative imports resolve against.
    """
    tree = ast.parse(source)
    pg_names, found = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                mod = ".".join(parts[: len(parts) - (node.level - 1)] + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            for a in node.names:
                if mod == PG and a.name in ("load_profiles", "*"):
                    found.append(f"{module}:{node.lineno}: from {mod} import {a.name}")
                elif f"{mod}.{a.name}" == PG:
                    pg_names.add(a.asname or a.name)
        elif isinstance(node, ast.Import):
            pg_names |= {a.asname for a in node.names if a.name == PG and a.asname}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "load_profiles":
            base = ast.unparse(node.value)
            if base in pg_names or base == PG:
                found.append(f"{module}:{node.lineno}: {base}.load_profiles")
    return found


def _simulation_sources() -> list:
    """(module, package, source) for every .py file in src/simulation/."""
    import src.simulation as sim
    root = sim.__path__[0]
    out = []
    for f in sorted(os.listdir(root)):
        if f.endswith(".py"):
            with open(os.path.join(root, f), encoding="utf-8") as fh:
                text = fh.read()
            name = "src.simulation" if f == "__init__.py" else f"src.simulation.{f[:-3]}"
            out.append((name, "src.simulation", text))
    return out


def test_no_simulation_module_imports_the_generator_load_profiles():
    """T4: the latent trap. profile_generator.load_profiles is not the arms' loader."""
    import src.simulation as sim
    from src.data_gen import profile_generator as pg
    from src.data_gen import profile_loader

    assert pg.load_profiles is not profile_loader.load_profiles

    # T4a, objects: no module under src.simulation binds it, under any name.
    mods = [sim] + [importlib.import_module(m.name)
                    for m in pkgutil.walk_packages(sim.__path__, "src.simulation.")]
    bound = [f"{m.__name__}.{k}" for m in mods for k, v in vars(m).items() if v is pg.load_profiles]
    assert not bound, f"bound to profile_generator.load_profiles: {bound}"

    # T4b's control: the scanner flags each bad form and passes the canonical import.
    for bad in ("from src.data_gen.profile_generator import load_profiles\n",
                "def f():\n    from src.data_gen.profile_generator import load_profiles as lp\n",
                "from ..data_gen.profile_generator import load_profiles\n",
                "from src.data_gen.profile_generator import *\n",
                "from src.data_gen import profile_generator as g\ng.load_profiles()\n",
                "from ..data_gen import profile_generator\nprofile_generator.load_profiles()\n",
                "import src.data_gen.profile_generator as g\ng.load_profiles()\n",
                "import src.data_gen.profile_generator\nsrc.data_gen.profile_generator.load_profiles()\n"):
        assert pg_load_profiles_imports(bad, "src.simulation.x", "src.simulation"), bad
    for good in ("from src.data_gen.profile_loader import load_profiles\n",
                 "from src.data_gen.profile_generator import RunnerProfile, load_profiles_v2\n",
                 "def f():\n    from src.data_gen.profile_loader import load_profiles\n"):
        assert pg_load_profiles_imports(good, "src.simulation.x", "src.simulation") == [], good

    # T4b, import statements: none in src/simulation/, at any depth.
    sources = _simulation_sources()
    found = [hit for name, package, text in sources for hit in pg_load_profiles_imports(text, name, package)]
    assert not found, f"imports of profile_generator.load_profiles: {found}"
    assert len(mods) == len(sources), (len(mods), len(sources))
    print(f"[symmetry] {len(sources)} src/simulation modules: none binds or imports "
          f"profile_generator.load_profiles")
