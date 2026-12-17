"""
TM implementation audit, Task 7 / Task 11 (retrospective): rejection-budget
feasibility of Phase 6's class-conditional rule, and the selection that
results when budget-violating candidates are excluded.

Finding: the class-conditional calibration (18_openset_eval.Calibrated and
24_single_stage.SingleStage) bisects a common quantile q in [0, 1]; when even
q = 0 rejects more than the budget beta on validation, the bisection returns
that over-budget threshold without flagging it. The global and margin rules
(k-th largest validation novelty) cannot overshoot in this way.

This script, using only stored inner-loop results (no model is trained and
no test data are read):
  1. counts every inner evaluation whose validation known-row rejection
     exceeds its budget by more than TOL, per architecture and rule;
  2. re-runs 54_nested_select's selection exactly (same table, ranking, tie
     rule and size budgets) and checks it reproduces selection.json;
  3. re-runs it with one change: a candidate is eligible only if its
     validation rejection is within SEL_BUDGET + TOL in every inner run at
     the selection budget; reports every outer fold / system / size budget
     whose pick changes.

Writes ~/tm_scratch/audit/task7_budget_reselect.json and, for the
retrospective outer refit (78), ~/tm_scratch/phase6_budgetfix/<ds>/
selection.json (a separate folder; Phase 6's selection.json is not touched).
Usage: 77_budget_reselect.py <unsw|cic> [rows|tol]
  rows (revision 2, default): exact row counts, see CRITERION
  tol  (revision 1): known_rej > budget + 0.005
"""
import collections
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("n54", HERE / "54_nested_select.py")
n54 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n54)
n51 = n54.n51
AUD = Path.home() / "tm_scratch" / "audit"
TOL = 0.005          # revision 1 criterion (fraction of validation rows); kept for comparison only
# Revision 2 criterion (default): exact row counts. A legacy row is over budget
# when it rejects more than floor(beta * n_val) + 1 validation rows. The one
# row is not a tolerance on the corrected pipeline (which has none): every
# legacy rule rejected round(beta * n) rows (up to one more than floor), and the
# legacy class-conditional bisection stopped at the first count >= beta * n,
# so one extra row is what a FEASIBLE legacy calibration produces. Rows with
# exactly one extra row are reported separately ("boundary"), since an
# infeasible class-conditional calibration exceeding by exactly one row cannot
# be told apart from them in stored results.
CRITERION = sys.argv[2] if len(sys.argv) > 2 else "rows"


def excess_rows(r, n_val):
    return int(round(r.get("known_rej", 0.0) * n_val)) - int(np.floor(r["budget"] * n_val + 1e-9))


def over_budget(r, n_val, criterion=None):
    criterion = criterion or CRITERION
    if criterion == "tol":
        return r.get("known_rej", 0.0) > r["budget"] + TOL
    return excess_rows(r, n_val) > 1


def build(ds, require_feasible, criterion=None):
    root = n51.OUT / ds
    fams = n54.FAMS[ds]
    pairs = [json.load(open(p)) for p in sorted(root.glob("pair_*/results.json"))]
    n_cls = len(fams)
    table, bad = {}, set()
    for P in pairs:
        eb, ec = P["sizes"]["enc_bool"], P["sizes"]["enc_cont"]
        for kind, rows in (("tm", P["tm"]), ("trees", P["trees"])):
            for r in rows:
                # over budget at ANY budget excludes the candidate (revision 2;
                # the "tol" criterion of revision 1 looked at the 5% rows only)
                if (criterion or CRITERION) != "tol" and r["n_pu"] >= n54.MIN_PU and over_budget(r, P["n_val"], criterion):
                    for s_ in (["TM"] + (["OpenSATM"] if r.get("arch") == "two_stage" else [])
                               if kind == "tm" else [r["model"].upper() if r["model"] == "rf" else "XGBoost"]):
                        bad.add((s_, r["outer"], n54.cid(r, kind)))
                if abs(r["budget"] - n54.SEL_BUDGET) > 1e-9 or r["n_pu"] < n54.MIN_PU:
                    continue
                if kind == "tm":
                    systems = ["TM"] + (["OpenSATM"] if r["arch"] == "two_stage" else [])
                    rej = n54.rejection_bytes("tm", r["arch"], r["mech"], r["rule"], n_cls)
                    size = eb + r["size"]["compact"] + rej
                else:
                    systems = [r["model"].upper() if r["model"] == "rf" else "XGBoost"]
                    enc = eb if r["repr"] == "boolean" else ec
                    size = enc + r["size"]["compact"] + n54.rejection_bytes("tree", None, None, r["rule"], n_cls)
                over = (criterion or CRITERION) == "tol" and over_budget(r, P["n_val"], criterion)
                for s in systems:
                    c = n54.cid(r, kind)
                    e = table.setdefault((s, r["outer"]), {}).setdefault(c, {"J": {}, "size": [], "row": r,
                                                                             "kr": {}, "pu": {}, "kf": {}})
                    e["J"][r["inner"]] = r["J"]
                    e["kr"][r["inner"]] = r.get("known_rej", 0.0)
                    e["pu"][r["inner"]] = r["pu_recall"]
                    e["kf"][r["inner"]] = r["katk_f1"]
                    e["size"].append(size)
                    if over:
                        bad.add((s, r["outer"], c))
    selection = {}
    for (system, u), cands in sorted(table.items()):
        need = set.union(*[set(e["J"]) for e in cands.values()])
        full = {c: e for c, e in cands.items() if set(e["J"]) == need}
        if require_feasible:
            full = {c: e for c, e in full.items() if (system, u, c) not in bad}
        scored = []
        for c, e in full.items():
            row = e["row"]
            scored.append({"cand": list(c), "J": float(np.mean(list(e["J"].values()))),
                           "pu_recall": float(np.mean(list(e["pu"].values()))),
                           "katk_f1": float(np.mean(list(e["kf"].values()))),
                           "size_compact": float(np.mean(e["size"])), "size_max": float(np.max(e["size"])),
                           "cfg": row["cfg"],
                           **({k: row[k] for k in ("family", "resampling", "arch", "mech", "rule")}
                              if "arch" in row else {k: row[k] for k in ("model", "repr", "rule")}),
                           "max_known_rej_inner": float(max(e["kr"].values()))})
        for bname, cap in n54.BUDGETS.items():
            ok = [s for s in scored if cap is None or s["size_max"] <= cap]
            if not ok:
                selection.setdefault(system, {}).setdefault(bname, {})[u] = {"infeasible": True,
                                                                             "budget_bytes": cap}
                continue
            ranked = n54.rank(ok)
            selection.setdefault(system, {}).setdefault(bname, {})[u] = {
                **ranked[0], "best_J": ranked[0]["J"], "n_candidates": len(ok), "inner": sorted(need),
                "fallback": ranked[1:]}
    return selection, table, bad


def main():
    ds = sys.argv[1]
    root = n51.OUT / ds
    # 1. violation counts over every budget
    viol = collections.Counter()
    tot = collections.Counter()
    boundary = collections.Counter()
    worst = collections.defaultdict(float)
    for p in sorted(root.glob("pair_*/results.json")):
        P = json.load(open(p))
        for kind, rows in (("tm", P["tm"]), ("trees", P["trees"])):
            for r in rows:
                k = f"{r['arch']}|{r['rule']}" if kind == "tm" else f"tree|{r['rule']}"
                kb = f"{k}|{r['budget']:.2f}"
                tot[kb] += 1
                if excess_rows(r, P["n_val"]) == 1:
                    boundary[kb] += 1
                if over_budget(r, P["n_val"]):
                    viol[kb] += 1
                    worst[kb] = max(worst[kb], r["known_rej"])
    # 2. reproduction of 54
    orig = json.load(open(root / "selection.json"))["selection"]
    sel0, table, bad = build(ds, False)
    def same(a, o):
        return (a["cand"] == o["cand"] and abs(a["J"] - o["J"]) < 1e-12 and a["size_max"] == o["size_max"]
                and [f["cand"] for f in a["fallback"]] == [f["cand"] for f in o["fallback"]])
    mism = [(s, b, u) for s in sel0 for b in sel0[s] for u in sel0[s][b]
            if sel0[s][b][u].get("infeasible") != orig[s][b][u].get("infeasible")
            or (not sel0[s][b][u].get("infeasible") and not same(sel0[s][b][u], orig[s][b][u]))]
    assert not mism, f"selection not reproduced: {mism[:5]}"
    # 3. selection with budget-feasible candidates only
    sel1, _, _ = build(ds, True)
    changes = []
    for s in sel0:
        for b in sel0[s]:
            for u in sel0[s][b]:
                a, c = sel0[s][b][u], sel1[s][b][u]
                if a.get("infeasible") or a["cand"] == c.get("cand"):
                    continue
                changes.append({"system": s, "size_budget": b, "fold": u, "phase6_pick": a["cand"],
                                "phase6_inner_J": a["J"], "phase6_max_inner_known_rej": a["max_known_rej_inner"],
                                "new_pick": c.get("cand"), "new_inner_J": c.get("J"),
                                "new_max_inner_known_rej": c.get("max_known_rej_inner")})
    picks_bad = sorted({(s, b, u) for s in sel0 for b in sel0[s] for u in sel0[s][b]
                        if not sel0[s][b][u].get("infeasible")
                        and (s, u, tuple(sel0[s][b][u]["cand"])) in bad})
    out = {"criterion": CRITERION, "tol": TOL if CRITERION == "tol" else None, "selection_budget": n54.SEL_BUDGET,
           "violations": {k: {"over": viol[k], "of": tot[k], "boundary_one_row": boundary[k],
                              "max_known_rej": worst.get(k, 0.0)} for k in sorted(tot)},
           "selection_reproduced": True,
           "phase6_picks_over_budget_inner": [list(x) for x in picks_bad],
           "changes": changes,
           "n_bad_candidates": len(bad)}
    p = AUD / ("task7_budget_reselect.json" if CRITERION == "tol" else "task7_budget_reselect_rows.json")
    allr = json.load(open(p)) if p.exists() else {}
    allr[ds] = out
    json.dump(allr, open(p, "w"), indent=1, default=float)
    print(f"{ds}: selection.json reproduced; {len(bad)} (system, fold, candidate) over budget in some inner run")
    for k in sorted(tot):
        if viol[k]:
            print(f"  {k:28s} {viol[k]:5d}/{tot[k]:5d} over budget, worst {worst[k]:.3f}")
    print(f"  Phase 6 picks over budget in an inner run: {len(picks_bad)}")
    for x in picks_bad:
        print("    ", x)
    for c in changes:
        print(f"  CHANGE {c['system']:8s} {c['size_budget']:12s} {c['fold']:12s} {c['phase6_pick']} "
              f"(J {c['phase6_inner_J']:.3f}, max rej {c['phase6_max_inner_known_rej']:.3f}) -> {c['new_pick']} "
              f"(J {c['new_inner_J']:.3f})")
    fix = Path.home() / "tm_scratch" / ("phase6_budgetfix" if CRITERION == "tol" else "phase6_budgetfix_rows") / ds
    fix.mkdir(parents=True, exist_ok=True)
    json.dump({"dataset": ds, "budgets_bytes": n54.BUDGETS, "selection": sel1, "criterion": CRITERION,
               "note": "54_nested_select's selection with budget-violating candidates excluded (77)"},
              open(fix / "selection.json", "w"), indent=1, default=float)
    print("wrote", p, "and", fix / "selection.json")


if __name__ == "__main__":
    main()
