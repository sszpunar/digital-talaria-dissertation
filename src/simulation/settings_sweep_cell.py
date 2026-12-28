"""
settings_sweep_cell.py
----------------------
Digital Talaria - one sweep cell in a fresh process.
settings_sweep.FreshProcessCellRunner starts it with the draw's settings in the environment (settings_override's
TALARIA_SETTINGS). It installs them, calls the request's target, "module:function", as
function(settings, member, arm, payload), and writes the rows it returns, or why there are none: an
EconomyFactorNotPositiveError, in training or in the run, is a void (the whole-point rule); any other error is
a failure. No value is read from either.

The target is imported by name at run time, so log_provenance.source_closure reads this module's closure as None (it
refuses a dynamic import). That is why this is its own module: settings_sweep.py, and whatever imports it, keeps a
resolvable closure. The target's own modules carry the cell's provenance.

Usage: python -X utf8 -B -m src.simulation.settings_sweep_cell <request.json> <result.json>
"""

from __future__ import annotations

import importlib
import json
import sys
import traceback

from src.simulation import settings_override as so


def main(request_path: str, result_path: str) -> int:
    """Install the environment's settings, run the target, write the rows or the error."""
    from src.simulation import ground_truth_physiology as gt
    with open(request_path, encoding="utf-8") as f:
        req = json.load(f)
    out: dict = {}
    try:
        settings = so.install_from_environment()
        if settings is None:
            raise RuntimeError(f"{so.ENV_NAME} is not set: a sweep cell runs only under installed settings")
        module, func = req["target"].split(":", 1)
        rows = getattr(importlib.import_module(module), func)(settings, req["member"], req["arm"], req["payload"])
        out["rows"] = [[str(a), float(b), float(c)] for a, b, c in rows]
    except gt.EconomyFactorNotPositiveError:
        out = {"rows": None, "void": True, "error": traceback.format_exc()}
    except Exception:
        out = {"rows": None, "failed": True, "error": traceback.format_exc()}
    with open(result_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
