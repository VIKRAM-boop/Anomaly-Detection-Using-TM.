"""
Phase 6, Tasks 1 and 3: selection from the inner-loop results only.

For outer family u, every candidate's score is the mean over eligible inner
families v (>= 30 pseudo-unknown rows) of J = harmonic mean(pseudo-unknown
recall, known-attack macro F1) at the 5% budget (PHASE6_PROTOCOL.md).
Highest wins; within 0.005 of the best, the smallest compact pipeline wins.
Under a size budget, only candidates whose compact pipeline (encoder +
model + rejection thresholds) fits are eligible. No outer test data are
read.

Systems: TM (all candidates), OpenSATM (TM, two-stage only), RF, XGBoost.

Writes ~/tm_scratch/phase6/<ds>/selection.json.

Usage: 54_nested_select.py <unsw|cic>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("n51", HERE / "51_nested_inner.py")
n51 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n51)

KB = 1024
BUDGETS = {"128KB": 128 * KB, "256KB": 256 * KB, "512KB": 512 * KB, "1MB": 1024 * KB, "unrestricted": None}
MIN_PU = 30
SEL_BUDGET = 0.05
TIE = 0.005
FAMS = {"unsw": ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance",
                 "Shellcode", "Worms"],
        "cic": ["Bot", "BruteForce", "DDoS", "DoS", "PortScan", "WebAttack"]}

def thresholds_bytes(rule, n_classes):
    """Serialised rejection state: the gate threshold and the rule's
    threshold(s), as float64 (one per class for classcond)."""
    return n51.packed_bytes(np.zeros(1 + (n_classes if rule == "classcond" else 1)))

def cid(row, kind):
    if kind == "tm":
        c = row["cfg"]
        return (row["family"], row["resampling"], c["clauses"], c["T"], row["arch"], row["mech"], row["rule"])
    c = row["cfg"]
    return (row["model"], row["repr"], c["n_estimators"], c.get("max_leaf_nodes") or c.get("max_depth") or 0,
            row["rule"])

def main():
    ds = sys.argv[1]
    root = n51.OUT / ds
    fams = FAMS[ds]
    pairs = [json.load(open(p)) for p in sorted(root.glob("pair_*/results.json"))]
    n_cls = len(fams)         # known classes per outer fold = Normal + (F - 1) families
    table = {}                # (system, outer) -> {cand: {"J": [...], "size": [...], "row": ...}}
    for P in pairs:
        eb, ec = P["sizes"]["enc_bool"], P["sizes"]["enc_cont"]
        for kind, rows in (("tm", P["tm"]), ("trees", P["trees"])):
            for r in rows:
                if abs(r["budget"] - SEL_BUDGET) > 1e-9 or r["n_pu"] < MIN_PU:
                    continue
                if kind == "tm":
                    systems = ["TM"] + (["OpenSATM"] if r["arch"] == "two_stage" else [])
                    size = eb + r["size"]["compact"] + thresholds_bytes(r["rule"], n_cls)
                    native = eb + r["size"]["native"] + thresholds_bytes(r["rule"], n_cls)
                else:
                    systems = [r["model"].upper() if r["model"] == "rf" else "XGBoost"]
                    enc = eb if r["repr"] == "boolean" else ec
                    size = enc + r["size"]["compact"] + thresholds_bytes(r["rule"], 1)
                    native = enc + r["size"]["native"] + thresholds_bytes(r["rule"], 1)
                for s in systems:
                    e = table.setdefault((s, r["outer"]), {}).setdefault(cid(r, kind), {
                        "J": {}, "size": [], "native": [], "pu_recall": {}, "katk_f1": {}, "row": r})
                    e["J"][r["inner"]] = r["J"]
                    e["pu_recall"][r["inner"]] = r["pu_recall"]
                    e["katk_f1"][r["inner"]] = r["katk_f1"]
                    e["size"].append(size)
                    e["native"].append(native)
    # eligible inner families per outer fold, from the data themselves
    selection = {}
    for (system, u), cands in sorted(table.items()):
        inner_sets = [set(e["J"]) for e in cands.values()]
        need = set.union(*inner_sets)
        full = {c: e for c, e in cands.items() if set(e["J"]) == need}
        scored = []
        for c, e in full.items():
            scored.append({"cand": list(c), "J": float(np.mean(list(e["J"].values()))),
                           "pu_recall": float(np.mean(list(e["pu_recall"].values()))),
                           "katk_f1": float(np.mean(list(e["katk_f1"].values()))),
                           "size_compact": float(np.mean(e["size"])), "size_native": float(np.mean(e["native"])),
                           "cfg": e["row"]["cfg"],
                           **({k: e["row"][k] for k in ("family", "resampling", "arch", "mech", "rule")}
                              if "arch" in e["row"] else {k: e["row"][k] for k in ("model", "repr", "rule")})})
        for bname, cap in BUDGETS.items():
            ok = [s for s in scored if cap is None or s["size_compact"] <= cap]
            if not ok:
                selection.setdefault(system, {}).setdefault(bname, {})[u] = None
                continue
            best = max(s["J"] for s in ok)
            near = [s for s in ok if s["J"] >= best - TIE]
            pick = min(near, key=lambda s: s["size_compact"])
            selection.setdefault(system, {}).setdefault(bname, {})[u] = {
                **pick, "best_J": best, "n_candidates": len(ok), "inner": sorted(need)}
    json.dump({"dataset": ds, "budgets_bytes": BUDGETS, "selection": selection,
               "n_pairs": len(pairs)}, open(root / "selection.json", "w"), indent=1, default=float)
    for system, by_b in selection.items():
        print(f"\n== {system}")
        for bname, by_u in by_b.items():
            print(f"  {bname}:")
            for u, s in by_u.items():
                if s is None:
                    print(f"    {u:15s} nothing fits")
                    continue
                desc = (f"{s['family']} {s['resampling']} C={s['cfg']['clauses']} T={s['cfg']['T']} "
                        f"{s['arch']} {s['mech']} {s['rule']}") if "arch" in s else \
                    f"{s['repr']} {s['cfg']} {s['rule']}"
                print(f"    {u:15s} J={s['J']:.3f} (pu_rec {s['pu_recall']:.2f}, katkF1 {s['katk_f1']:.3f}) "
                      f"{s['size_compact']/1024:7.0f} KB  {desc}")

if __name__ == "__main__":
    main()
