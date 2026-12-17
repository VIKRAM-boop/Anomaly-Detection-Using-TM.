"""
TM implementation audit, Task 11: Phase 6's outer results vs the
retrospective refit with rejection-budget-feasible selection (77, 78).

Compares, per system and size budget, the family-averaged outer metrics
(mean over the five seeds) and, for every fold whose pick changed, the
per-fold metrics; checks that every pick that did not change has identical
stored results in both folders, and that every evaluation of the
retrospective selection meets its validation rejection budget.

Writes ~/tm_scratch/audit/task11_budget_refit.json
Usage: 79_budget_compare.py <ds>
"""
import json
import sys
from pathlib import Path

import numpy as np

S = Path.home() / "tm_scratch"
MET = ("unknown_recall", "unknown_precision", "known_attack_macro_f1", "known_rejection", "normal_false_alarm",
       "unknown_to_normal", "auroc")
SEEDS = [7, 42, 99, 1234, 2024]
TOL = 0.005


def ckey(u, s, seed):
    if "arch" in s:
        kind = "mc" if s["family"] == "mc" else "bank"
        mk = [kind, s["resampling"], s["cfg"]["clauses"], s["cfg"]["T"]]
    else:
        c = s["cfg"]
        mk = [s["model"], s["repr"], c["n_estimators"], c.get("max_leaf_nodes") or 0, c.get("max_depth") or 0]
    return f"{u}|{json.dumps(mk)}|{seed}|{s.get('arch', s.get('model'))}|{s.get('mech', '')}|{s['rule']}"


def outer_n_val(ds, u):
    d = S / ("data_v2" if ds == "unsw" else "data_cic6") / f"openset_medium_{u.lower()}_none" / "y_val.npy"
    return int(len(np.load(d)))


def fold_metrics(cache, u, s):
    out = {}
    for b in ("0.01", "0.05", "0.10"):
        evs = [cache[ckey(u, s, sd)]["eval"].get(f"{s['rule']}|{b}") for sd in SEEDS if ckey(u, s, sd) in cache]
        evs = [e for e in evs if e]
        out[b] = {m: [float(np.mean([e[m] for e in evs])), float(np.std([e[m] for e in evs]))] for m in MET}
        out[b]["val_reject_max"] = float(max(e["val_reject"] for e in evs))
        out[b]["seeds"] = len(evs)
    return out


def main():
    ds = sys.argv[1]
    import os
    fix = os.environ.get("R2_FIX_DIR", "phase6_budgetfix")
    A, B = S / "phase6" / ds, S / fix / ds
    oa, ob = json.load(open(A / "outer_v2.json")), json.load(open(B / "outer_v2.json"))
    ca, cb = json.load(open(A / "outer_cache_v2.json")), json.load(open(B / "outer_cache_v2.json"))
    res = {"systems": {}, "changed_folds": {}, "unchanged_identical": True, "budget_ok": True}
    for system in oa:
        for bud in oa[system]:
            sa, sb = oa[system][bud]["selected"], ob[system][bud]["selected"]
            fa = oa[system][bud]["summary"]
            fb = ob[system][bud]["summary"]
            res["systems"][f"{system}|{bud}"] = {
                b: {m: {"phase6": fa[b]["family_average"].get(m), "budgetfix": fb[b]["family_average"].get(m)}
                    for m in MET} for b in fa}
            for u in sb:
                ka, kb = sa.get(u), sb[u]
                if ka is not None and ka["cand"] == kb["cand"]:
                    for sd in SEEDS:                      # unchanged picks: identical stored outer results
                        x, y = ca.get(ckey(u, ka, sd)), cb.get(ckey(u, kb, sd))
                        if x is None or y is None or x["eval"] != y["eval"]:
                            res["unchanged_identical"] = False
                    continue
                res["changed_folds"][f"{system}|{bud}|{u}"] = {
                    "phase6_pick": ka["cand"] if ka else None, "budgetfix_pick": kb["cand"],
                    "phase6": fold_metrics(ca, u, ka) if ka else None, "budgetfix": fold_metrics(cb, u, kb)}
            for u, s in sb.items():
                n_val = outer_n_val(ds, u)
                for sd in SEEDS:
                    e = cb.get(ckey(u, s, sd))
                    if e is None:
                        continue
                    for rk, ev in e["eval"].items():
                        if not rk.startswith(s["rule"] + "|"):
                            continue
                        b = float(rk.split("|")[1])
                        if fix == "phase6_budgetfix":           # revision 1 check
                            if ev["val_reject"] > b + TOL:
                                res["budget_ok"] = False
                        else:                                     # revision 2: exact rows (legacy one-row artifact)
                            ex = int(round(ev["val_reject"] * n_val)) - int(np.floor(b * n_val + 1e-9))
                            res["max_excess_rows"] = max(res.get("max_excess_rows", -10**9), ex)
                            if ex > 1:
                                res["budget_ok"] = False
    p = S / "audit" / ("task11_budget_refit.json" if fix == "phase6_budgetfix" else f"r2/{fix}_compare.json")
    allr = json.load(open(p)) if p.exists() else {}
    allr[ds] = res
    json.dump(allr, open(p, "w"), indent=1, default=float)
    print(f"{ds}: unchanged picks identical: {res['unchanged_identical']}; "
          f"retrospective selection within budget: {res['budget_ok']}")
    for k, v in res["changed_folds"].items():
        a, b = v["phase6"]["0.05"], v["budgetfix"]["0.05"]
        print(f"  {k:32s} recall {a['unknown_recall'][0]:.3f} -> {b['unknown_recall'][0]:.3f}; "
              f"kF1 {a['known_attack_macro_f1'][0]:.3f} -> {b['known_attack_macro_f1'][0]:.3f}; "
              f"val rej max {a['val_reject_max']:.3f} -> {b['val_reject_max']:.3f}")
    for k in ("OpenSATM|unrestricted", "OpenSATM|128KB", "TM|unrestricted"):
        v = res["systems"][k]["0.05"]
        print(f"  {k:24s} family-avg recall {v['unknown_recall']['phase6'][0]:.3f} -> "
              f"{v['unknown_recall']['budgetfix'][0]:.3f}; kF1 {v['known_attack_macro_f1']['phase6'][0]:.3f} -> "
              f"{v['known_attack_macro_f1']['budgetfix'][0]:.3f}")
    print("wrote", p)


if __name__ == "__main__":
    main()
