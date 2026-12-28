"""The study run's static src import closure: every import statement, module-level or inside a function, found by ast from
the entry points. Reads source text only. Not a test module (no test_ prefix)."""
import ast
import os

import src.simulation.replicate_matrix as RM

ROOTS = [
    "src/simulation/study_orchestrator.py", "src/simulation/replicate_matrix.py",
    "src/evaluation/headline.py", "src/evaluation/descriptive.py", "src/evaluation/acceptance_frozen.py",
    "src/evaluation/estimand.py",
]
ROOTS += sorted({f"src/simulation/{m}.py" for m, _ in RM.MODULES.values()} | {"src/simulation/tfn_simulation.py"})


def resolve(mod: str):
    p = mod.replace(".", "/")
    for cand in (p + ".py", p + "/__init__.py"):
        if os.path.isfile(cand):
            return cand
    return None


def imports_of(path: str):
    tree = ast.parse(open(path, encoding="utf-8").read())
    pkg = os.path.dirname(path).replace("/", ".")
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = pkg.split(".")
                parts = parts[: len(parts) - node.level + 1]
                base = ".".join(parts + ([base] if base else []))
            out.add(base)
            for a in node.names:
                out.add(f"{base}.{a.name}")
    res = set()
    for m in out:
        if m == "src" or m.startswith("src."):
            r = resolve(m)
            if r:
                res.add(r)
            # parent packages' __init__ run on import
            parts = m.split(".")
            for i in range(1, len(parts)):
                r2 = resolve(".".join(parts[:i]))
                if r2:
                    res.add(r2)
    return res


def closure() -> set:
    """Every src file reached from ROOTS, repository-relative; run from the repository root."""
    seen, stack = set(), list(ROOTS)
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        stack.extend(imports_of(f) - seen)
    return seen
