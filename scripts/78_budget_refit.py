"""
TM implementation audit, Task 11 (retrospective, labelled as such): outer
refit of the Phase 6 picks that change when rejection-budget-violating
candidates are excluded from selection (77_budget_reselect.py).

Runs 55_outer_refit.py (as its own process) with its working folder
redirected via P6_ROOT to ~/tm_scratch/phase6_budgetfix/<ds>/, which holds 77's selection.json.
Phase 6's outer cache, encoder record and continuous-input cache are copied
or linked in, so every (fold, configuration, seed) model already evaluated
in Phase 6 is reused and only the new picks are trained and evaluated. The
folds whose picks change are refitted from scratch for every system (55
sizes every pick before evaluating it); the other folds' outcomes are copied
from Phase 6. Nothing under ~/tm_scratch/phase6/ is written.

Revision 2: R2_FIX_DIR selects the retrospective selection to refit
(phase6_budgetfix_rows for 77's exact row-count criterion). Run with
TM_LEGACY_DECISIONS=1 so that, as in Phase 6, the ONLY change is which
candidate is selected (scores and calibrators as Phase 6 computed them).

Usage: [R2_FIX_DIR=...] TM_LEGACY_DECISIONS=1 78_budget_refit.py <ds> <fold> [fold ...]
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ds, folds = sys.argv[1], sys.argv[2:]
    src = Path.home() / "tm_scratch" / "phase6" / ds
    # revision 2: R2_FIX_DIR=phase6_budgetfix_rows (77's exact row-count criterion); default revision 1
    dst = Path.home() / "tm_scratch" / os.environ.get("R2_FIX_DIR", "phase6_budgetfix") / ds
    assert (dst / "selection.json").exists(), "run 77_budget_reselect.py first"
    assert src != dst
    for f in ("outer_encoders.json", "outer_cache_v2.json"):
        if not (dst / f).exists():
            shutil.copy2(src / f, dst / f)
    if (src / "cont_cache").exists() and not (dst / "cont_cache").exists():
        (dst / "cont_cache").symlink_to(src / "cont_cache")
    out = dst / "outer_budget_enforcement.json"
    if not out.exists():
        orig = json.load(open(src / "outer_budget_enforcement.json"))
        json.dump({u: v for u, v in orig.items() if u not in folds}, open(out, "w"), indent=1)
    env = dict(os.environ, P6_ROOT=str(dst))
    sys.exit(subprocess.call([sys.executable, "-u", str(HERE / "55_outer_refit.py"), ds] + folds, env=env))


if __name__ == "__main__":
    main()
