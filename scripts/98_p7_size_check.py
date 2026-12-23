"""
Phase 7, size-accounting verification for fallback decisions (review item 11).

92_p7_outer.py sized every outer pipeline with the rejection state of the
PRIMARY candidate (pipe_bytes(F, c, ...)), also for a seed and rejection
budget at which an infeasible calibration made it use a same-model fallback
decision with a different score mechanism, architecture or rule. The model
and the encoder are the same in both cases; only the rejection state can
differ (rule thresholds, gate threshold, zcal mean/sd).

This script reads the stored outer results, recomputes the pipeline size of
every evaluated (system, size budget, variant, seed, rejection budget) with
the decision that was actually used, and checks it against the size budget.
No model is retrained and no test metric is read.

Writes results/phase7/size_check.json (summary and the fallback records)
and results/phase7/size_check_records.csv (raw output: one row for every
one of the evaluated records, primary and fallback). For every record the
CSV gives the recorded pipeline size, its decomposition into the model
bytes, the rejection-state bytes of the primary decision and the remaining
(encoder) bytes, the rejection-state bytes of the decision actually used,
the actual pipeline size (encoder + model + used rejection state), the size
budget and whether the actual size is within it.
Usage: 98_p7_size_check.py
"""
import importlib.util
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s54", HERE / "54_nested_select.py")
s54 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s54)

ROOT = HERE.parent / "results" / "phase7"


def rej(kind, dec, n_cls):
    mech, arch, rule = dec
    if kind == "tm":
        return s54.rejection_bytes("tm", arch, mech, rule, n_cls)
    return s54.rejection_bytes("tree", None, None, rule, n_cls)


def main():
    out = {"datasets": {}}
    allrows = []
    for ds in ("unsw", "cic"):
        n_cls = len(s54.FAMS[ds])          # Normal + (K-1) known families
        rows, n_checked = [], 0
        for f in sorted((ROOT / ds / "outer").glob("*.json")):
            R = json.load(open(f))
            for system, byb in R["systems"].items():
                for bname, var in byb.items():
                    cap = s54.BUDGETS[bname]
                    for v, rec in var.items():
                        if rec.get("status") != "evaluated":
                            continue
                        pick = rec["pick"]
                        kind = "tm" if pick.get("track") else "tree"
                        prim = tuple(pick["decision"])
                        for seed, ps in rec["per_seed"].items():
                            for bk, r in ps["report"].items():
                                if not r.get("feasible"):
                                    continue
                                n_checked += 1
                                used = tuple(r["decision"])
                                rp, ru = rej(kind, prim, n_cls), rej(kind, used, n_cls)
                                d = ru - rp
                                actual = ps["size_pipeline"] + d
                                allrows.append({"dataset": ds, "outer": R["outer"], "system": system,
                                                "size_budget": bname, "variant": v, "seed": seed,
                                                "rejection_budget": bk, "status": r["status"],
                                                "primary_decision": "/".join(prim), "used_decision": "/".join(used),
                                                "recorded_pipeline_bytes": ps["size_pipeline"],
                                                "model_bytes": ps["size_model"],
                                                "encoder_bytes": ps["size_pipeline"] - ps["size_model"] - rp,
                                                "rejection_bytes_primary": rp, "rejection_bytes_used": ru,
                                                "actual_pipeline_bytes": actual, "difference_bytes": d,
                                                "cap_bytes": "" if cap is None else cap,
                                                "within_cap": cap is None or actual <= cap})
                                if used == prim:
                                    continue
                                rows.append({"outer": R["outer"], "system": system, "size_budget": bname,
                                             "variant": v, "seed": seed, "rejection_budget": bk,
                                             "primary_decision": list(prim), "used_decision": list(used),
                                             "recorded_bytes": ps["size_pipeline"], "actual_bytes": actual,
                                             "difference_bytes": d, "cap_bytes": cap,
                                             "within_cap": cap is None or actual <= cap})
        out["datasets"][ds] = {"n_checked": n_checked, "fallback_rows": rows,
                               "n_fallback": len(rows),
                               "n_violations": sum(not r["within_cap"] for r in rows)}
        print(f"{ds}: {n_checked} (seed, budget) evaluations checked; {len(rows)} used a fallback decision; "
              f"{out['datasets'][ds]['n_violations']} exceed their size budget")
        for r in rows:
            print(f"  {r['outer']:<12} {r['system']:<20} {r['size_budget']:<12} {r['variant']} seed {r['seed']:>4} "
                  f"b={r['rejection_budget']} {r['primary_decision']} -> {r['used_decision']}: "
                  f"{r['recorded_bytes']} -> {r['actual_bytes']} B (cap {r['cap_bytes']})")
    out["n_records"] = len(allrows)
    out["n_records_within_cap"] = sum(r["within_cap"] for r in allrows)
    json.dump(out, open(ROOT / "size_check.json", "w"), indent=1)
    with open(ROOT / "size_check_records.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(allrows[0]))
        wr.writeheader()
        wr.writerows(allrows)
    print(f"all records: {len(allrows)}; within their size budget: {out['n_records_within_cap']}; "
          f"negative encoder bytes: {sum(r['encoder_bytes'] < 0 for r in allrows)}")
    print("wrote", ROOT / "size_check_records.csv")
    print("wrote", ROOT / "size_check.json")


if __name__ == "__main__":
    main()
