"""
Tests observations (i)-(vi) against the Phase 7 outer results with the
criteria fixed in PHASE7_PROTOCOL.md (addendum, written before any outer
result). Unit: held-out family, seed-averaged over primary/fallback runs
(failed runs are counted, never imputed). Writes <out>/OBSERVATIONS.md and
<out>/observations.json.

Usage: 97_p7_observations.py [root] [out]   (default results/phase7 for both)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results" / "phase7"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
TM = ["TM_mc_single", "TM_banks_single", "OpenSATM_two_stage"]
TREES = ["RF_boolean", "XGB_boolean", "RF_continuous", "XGB_continuous"]
SIZES = ["128KB", "256KB", "512KB", "1MB", "unrestricted"]
DSN = {"unsw": "UNSW-NB15", "cic": "CICIDS2017"}
B = "0.05"


def load():
    R = {}
    for ds in DSN:
        d = ROOT / ds / "outer"
        if d.exists():
            R[ds] = {}
            for f in sorted(d.glob("*.json")):
                j = json.load(open(f))
                R[ds][j["outer"]] = j
    return R


def fam(R, ds, s, key, size="unrestricted", var="p", b=B):
    """-> {family: seed-mean} plus counts of failed seed runs."""
    out, failed = {}, 0
    for f, d in R[ds].items():
        e = d["systems"].get(s, {}).get(size, {}).get(var)
        if not e or e.get("status") != "evaluated":
            continue
        v = []
        for ps in e["per_seed"].values():
            r = ps["report"].get(b, {})
            if r.get("status") in ("primary", "fallback") and r.get(key) is not None:
                v.append(float(r[key]))
            else:
                failed += 1
        if v:
            out[f] = float(np.mean(v))
    return out, failed


def size_of(R, ds, s, size):
    v = [ps.get("size_pipeline") for d in R[ds].values()
         for ps in (d["systems"].get(s, {}).get(size, {}).get("p") or {}).get("per_seed", {}).values()]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else np.nan


def paired(a, b, scale=1.0):
    fs = sorted(set(a) & set(b))
    d = np.array([a[f] - b[f] for f in fs]) * scale
    p = float(wilcoxon(d).pvalue) if len(d) >= 2 and np.any(d != 0) else 1.0
    return {"n": len(fs), "mean_diff": float(d.mean()) if len(d) else np.nan, "wins": int((d > 0).sum()),
            "losses": int((d < 0).sum()), "p": p, "per_family": dict(zip(fs, d.tolist()))}


def favg(x):
    return float(np.mean(list(x.values()))) if x else np.nan


R = load()
res, L = {}, ["# Observations (i)–(vi): Phase 7 test", "",
              "Criteria fixed in `PHASE7_PROTOCOL.md` (addendum) before any outer result. Unit: held-out family "
              "(seed-averaged). Wilcoxon signed-rank over families, two-sided, descriptive. β = 5%, unrestricted "
              "size unless stated. Differences in points (×100) for recall and F1 of unknowns, raw for F1/J.", ""]


def fmt(c):
    return f"n={c['n']}, mean {c['mean_diff']:+.3f}, wins/losses {c['wins']}/{c['losses']}, p={c['p']:.3f}"


for ds in R:
    r, n_fail = {}, {}
    # (i)
    ci = {}
    for t in ("RF_boolean", "XGB_boolean"):
        for k in ("pu_recall", "pu_f1"):
            a, fa = fam(R, ds, "TM_banks_single", k, var="m")
            b, fb = fam(R, ds, t, k, var="m")
            c = paired(a, b, 100)
            c["holds"] = bool(c["mean_diff"] >= -5 and not (c["p"] < 0.05 and c["mean_diff"] < 0))
            ci[f"{t}:{k}"] = c
            n_fail[f"i:{t}:{k}"] = fa + fb
    r["i"] = {"holds": all(c["holds"] for c in ci.values()), "comparisons": ci}
    # (ii)
    kf = {s: fam(R, ds, s, "katk_f1")[0] for s in TM + TREES}
    bt = max(TREES, key=lambda s: favg(kf[s]))
    bm = max(TM, key=lambda s: favg(kf[s]))
    c = paired(kf[bt], kf[bm])
    r["ii"] = {"holds": bool(c["mean_diff"] > 0 and c["wins"] >= 2 / 3 * c["n"]), "best_tree": bt, "best_tm": bm,
               "comparison": c}
    # (iii)
    ciii = {}
    for cont, boo in (("RF_continuous", "RF_boolean"), ("XGB_continuous", "XGB_boolean")):
        for k, thr, sc in (("closed_f1", 0.02, 1.0), ("pu_recall", 5, 100)):
            c = paired(fam(R, ds, cont, k)[0], fam(R, ds, boo, k)[0], sc)
            same = max(c["wins"], c["losses"])
            c["holds"] = bool(abs(c["mean_diff"]) >= thr and same >= 2 / 3 * c["n"])
            ciii[f"{cont}-{boo}:{k}"] = c
    r["iii"] = {"holds": any(c["holds"] for c in ciii.values()), "comparisons": ciii}
    # (iv) evaluated across datasets below
    r["iv_cmp"] = paired(fam(R, ds, "OpenSATM_two_stage", "pu_recall")[0], fam(R, ds, "TM_banks_single", "pu_recall")[0],
                         100)
    # (v)
    sat, rec = [], []
    for s in TM:
        a, b = fam(R, ds, s, "sat_test_unknown")[0], fam(R, ds, s, "pu_recall")[0]
        for f in set(a) & set(b):
            sat.append(a[f]); rec.append(b[f])
    rho = float(spearmanr(sat, rec).correlation) if len(sat) > 2 and np.std(sat) > 0 else np.nan
    rej = {s: favg(fam(R, ds, s, "known_rej_test")[0]) for s in TM + TREES}
    off = float(np.nanmean([abs(v - 0.05) for v in rej.values()]) * 100)
    r["v"] = {"holds": bool((not np.isnan(rho) and abs(rho) >= 0.5) or off >= 2), "spearman_sat_recall": rho,
              "n_points": len(sat), "known_rej_test": rej, "mean_abs_rej_offset_points": off}
    # (vi)
    pts = {}
    for size in SIZES:
        for s in TM + TREES:
            j = favg(fam(R, ds, s, "J", size=size)[0])
            pts[(s, size)] = (size_of(R, ds, s, size), j)
    front = []
    for k, (sz, j) in pts.items():
        if np.isnan(j) or np.isnan(sz):
            continue
        if not any((s2 <= sz and j2 >= j and (s2 < sz or j2 > j)) for k2, (s2, j2) in pts.items()
                   if k2 != k and not np.isnan(j2) and not np.isnan(s2)):
            front.append(k)
    best_at = {size: max((pts[(s, size)][1] for s in TM + TREES if not np.isnan(pts[(s, size)][1])), default=np.nan)
               for size in SIZES}
    tm_ok = [k for k in front if k[0] in TM and pts[k][1] >= best_at[k[1]] - 0.05]
    r["vi"] = {"holds": bool(tm_ok), "pareto_front": [list(k) + list(pts[k]) for k in front],
               "tm_qualifying": [list(k) for k in tm_ok], "best_J_at_budget": best_at}
    r["failed_seed_runs"] = n_fail
    res[ds] = r

# (iv): dataset dependence
signs = {ds: np.sign(res[ds]["iv_cmp"]["mean_diff"]) for ds in res}
within = {ds: res[ds]["iv_cmp"]["wins"] >= 2 and res[ds]["iv_cmp"]["losses"] >= 2 for ds in res}
iv_holds = (len(set(signs.values())) > 1) or any(within.values())


def verdict(key):
    h = [res[ds][key]["holds"] for ds in res]
    return "confirmed" if all(h) and len(h) == 2 else ("dataset-dependent" if any(h) else "not supported")


summary = {k: verdict(k) for k in ("i", "ii", "iii", "v", "vi")}
summary["iv"] = "supported" if iv_holds else "not supported"
STATEMENT = {"i": "TM banks competitive with conventional classifiers on unknown detection (matched Boolean)",
             "ii": "conventional classifiers better at known-attack classification",
             "iii": "Boolean representation contributes to the differences",
             "iv": "two-stage effectiveness depends on dataset and family",
             "v": "score saturation and rejection mechanisms influence open-set detection",
             "vi": "TM models offer meaningful performance–compactness trade-offs"}
L += ["## Summary", "", "| obs. | statement | verdict | " + " | ".join(DSN[d] for d in res) + " |",
      "|---|---|---|" + "---|" * len(res)]
for k in ("i", "ii", "iii", "iv", "v", "vi"):
    per = [(f"{res[d]['iv_cmp']['mean_diff']:+.1f} pts, families +{res[d]['iv_cmp']['wins']}/−"
             f"{res[d]['iv_cmp']['losses']}") if k == "iv" else ("holds" if res[d][k]["holds"] else "no") for d in res]
    L.append(f"| ({k}) | {STATEMENT[k]} | **{summary[k]}** | " + " | ".join(per) + " |")
L.append("")
for ds in res:
    r = res[ds]
    L += [f"## {DSN[ds]}", ""]
    L.append("(i) TM_banks_single vs trees, matched 'm':")
    for k, c in r["i"]["comparisons"].items():
        L.append(f"- {k}: {fmt(c)} → {'holds' if c['holds'] else 'fails'}")
    c = r["ii"]["comparison"]
    L.append(f"\n(ii) known-attack F1, best tree {r['ii']['best_tree']} vs best TM {r['ii']['best_tm']}: {fmt(c)}")
    L.append("\n(iii) continuous − Boolean:")
    for k, c in r["iii"]["comparisons"].items():
        L.append(f"- {k}: {fmt(c)} → {'holds' if c['holds'] else 'fails'}")
    c = r["iv_cmp"]
    L.append(f"\n(iv) OpenSATM − TM banks, unknown recall (points): {fmt(c)}")
    v = r["v"]
    L.append(f"\n(v) Spearman(saturation of unknown rows, unknown recall) over {v['n_points']} TM (system, family) "
             f"points: {v['spearman_sat_recall']:.2f}; mean |test known rejection − 5%| = "
             f"{v['mean_abs_rej_offset_points']:.2f} points")
    vi = r["vi"]
    grp = {}
    for a, b, s, j in vi["pareto_front"]:  # the same pipeline is often picked at several budgets
        grp.setdefault((a, round(s), round(j, 3)), []).append(b)
    L.append(f"\n(vi) Pareto front (system, size B, J, budgets): "
             + "; ".join(f"{a} {s:,} {j:.3f} [{', '.join(bs)}]" for (a, s, j), bs in grp.items()))
    L.append(f"TM points qualifying: {vi['tm_qualifying'] or 'none'}")
    L.append(f"\nFailed seed runs in (i): {sum(r['failed_seed_runs'].values())}\n")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "OBSERVATIONS.md").write_text("\n".join(L) + "\n")
json.dump({"summary": summary, "per_dataset": res}, open(OUT / "observations.json", "w"), indent=1, default=float)
print("\n".join(L[:20]))
