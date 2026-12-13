"""
TM implementation audit, Task 6.1: how much does OpenSATM's Normal gate cost
on the Phase 6 (revision 1) outer test results?

Re-analysis of results that already exist (55's outer_cache_v2.json, the
row counts stored for every selected pipeline, fold, seed and budget); no
model is retrained and no new test-set evaluation is run. Under the two-
stage rules Phase 6 used (global, classcond, margin), a row is labelled
Normal exactly when the gate accepts it, so:

  accepted as Normal by the gate        unk_to_normal
  reaching the second stage             n_unknown - unk_to_normal
  classified as a known attack family   unk_to_family
  rejected as Unknown                   tp_unknown
  recall among rows reaching stage 2    tp_unknown / reached
  maximum achievable recall             reached / n_unknown
                                        (perfect rejection in stage 2)

For context the same "unknown called Normal" share is listed for the
single-stage systems (TM as selected, RF, XGBoost), where no gate exists
and Normal is simply the arg-max class.

Writes ~/tm_scratch/audit/task6_gate_outer.json
Usage: 74_gate_outer.py <unsw|cic>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path.home() / "tm_scratch" / "audit"
SEEDS = [7, 42, 99, 1234, 2024]
BUDGETS = ["0.01", "0.05", "0.10"]


def main():
    ds = sys.argv[1]
    saved, sys.argv = sys.argv, ["55", ds]
    spec = importlib.util.spec_from_file_location("o55", HERE / "55_outer_refit.py")
    o55 = importlib.util.module_from_spec(spec)
    sys.modules["o55"] = o55
    spec.loader.exec_module(o55)
    sys.argv = saved
    root = o55.ROOT
    outer = json.load(open(root / "outer_v2.json"))
    cache = json.load(open(root / "outer_cache_v2.json"))
    res = {}
    for system in ("OpenSATM", "TM", "RF", "XGBoost"):
        for bud in ("unrestricted", "128KB"):
            sel = outer[system][bud]["selected"]
            fams = {}
            for u, s in sel.items():
                per_b = {}
                for b in BUDGETS:
                    rows = []
                    for seed in SEEDS:
                        k = o55.ckey(u, s, seed)
                        if k not in cache:
                            continue
                        ev = cache[k]["eval"].get(f"{s['rule']}|{b}")
                        if ev is None:
                            continue
                        c = ev["counts"]
                        n = c["n_unknown"]
                        reached = n - c["unk_to_normal"]
                        rows.append({"n_unknown": n, "to_normal": c["unk_to_normal"] / n,
                                     "reached": reached / n, "to_known": c["unk_to_family"] / n,
                                     "rejected": c["tp_unknown"] / n,
                                     "recall_among_reached": c["tp_unknown"] / reached if reached else float("nan"),
                                     "max_achievable": reached / n})
                    if rows:
                        per_b[b] = {"seeds": len(rows), "n_unknown": rows[0]["n_unknown"],
                                    **{k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))]
                                       for k in ("to_normal", "reached", "to_known", "rejected",
                                                 "recall_among_reached", "max_achievable")}}
                fams[u] = {"arch": s.get("arch", s.get("model")), "rule": s["rule"], "mech": s.get("mech"),
                           "budgets": per_b}
            res[f"{system}|{bud}"] = fams
    p = OUT / "task6_gate_outer.json"
    allr = json.load(open(p)) if p.exists() else {}
    allr[ds] = res
    json.dump(allr, open(p, "w"), indent=1)
    for u, f in res["OpenSATM|unrestricted"].items():
        b = f["budgets"].get("0.05")
        if b:
            print(f"{ds} {u:15s} n={b['n_unknown']:6d} gate->Normal {b['to_normal'][0]:.3f} reached {b['reached'][0]:.3f}"
                  f" ->known {b['to_known'][0]:.3f} rejected {b['rejected'][0]:.3f} "
                  f"recall|reached {b['recall_among_reached'][0]:.3f} max {b['max_achievable'][0]:.3f}")
    print("wrote", p)


if __name__ == "__main__":
    main()
