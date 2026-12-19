"""
Phase 7 tables: final corrected nested LOAFO evaluation.

Reads <root>/<ds>/outer/<family>.json (92_p7_outer.py) and
<root>/<ds>/selection.json (91_p7_select.py); writes <out>/PHASE7_TABLES.md
and <out>/phase7_summary.json.

Aggregation (as Phase 6): for each seed, the metric is averaged over the
held-out families ("family average"); tables give mean ± SD of the family
average over the five seeds. Per-family tables give mean ± SD over seeds.
No run is dropped silently: every (family, seed, budget) has a status
(primary / fallback / failed); a family average over fewer families than
evaluated is marked ‡ k/n, one that includes validation-selected fallbacks
is marked †. Paired comparisons use the held-out family as the unit
(seed-averaged first), never seeds as independent observations.

Usage: 93_p7_tables.py [root] [out]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results" / "phase7"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
P6 = HERE.parent / "results" / "phase6"
AUD = HERE.parent / "results" / "audit" / "r2"
SYSTEMS = ["TM_mc_single", "TM_banks_single", "OpenSATM_two_stage", "RF_boolean", "XGB_boolean", "RF_continuous",
           "XGB_continuous"]
TM = SYSTEMS[:3]
TREES = SYSTEMS[3:]
SIZES = ["128KB", "256KB", "512KB", "1MB", "unrestricted"]
BUD = ["0.01", "0.05", "0.10"]
DSN = {"unsw": "UNSW-NB15", "cic": "CICIDS2017"}
L = []


def w(s=""):
    L.append(s)


def table(head, rows):
    w("| " + " | ".join(head) + " |")
    w("|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        w("| " + " | ".join(str(x) for x in r) + " |")
    w()


def pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}"


def f3(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.3f}"


def ms(v, f=pct):
    if not v:
        return "—"
    m, s = np.mean(v), np.std(v)
    return f(m) if len(v) == 1 or s == 0 else f"{f(m)} ± {f(s)}"


def load():
    R = {}
    for ds in ("unsw", "cic"):
        d = ROOT / ds / "outer"
        if not d.exists():
            continue
        R[ds] = {p.stem: json.load(open(p)) for p in sorted(d.glob("*.json"))}
    return R


def entry(F, system, size, var="p"):
    e = F["systems"].get(system, {}).get(size, {}).get(var)
    return e if e and e.get("status") == "evaluated" else None


def seed_vals(R, ds, system, size, var, b, key, per_family=False):
    """-> per seed: list over families of (value, status); and per family: list over seeds."""
    by_seed, by_fam, status = {}, {}, {"primary": 0, "fallback": 0, "failed": 0, "not_evaluated": 0}
    fams = sorted(R[ds])
    seeds = None
    for u in fams:
        e = entry(R[ds][u], system, size, var)
        if e is None:
            status["not_evaluated"] += 1
            continue
        seeds = seeds or list(e["per_seed"])
        for s, ps in e["per_seed"].items():
            if b is None:                                       # seed-level quantity (size, train time, native)
                v = ps.get(key) if not isinstance(key, tuple) else (ps.get(key[0]) or {}).get(key[1])
                st = "primary"
            else:
                r = ps["report"][b]
                st = r.get("status", "failed")
                v = r.get(key) if st != "failed" else None
            status[st] = status.get(st, 0) + 1
            if v is not None and np.isfinite(v):
                by_seed.setdefault(s, []).append(v)
                by_fam.setdefault(u, []).append(v)
    return by_seed, by_fam, status, len(fams)


def fam_avg(R, ds, system, size, var, b, key, f=pct):
    by_seed, _, st, nf = seed_vals(R, ds, system, size, var, b, key)
    if not by_seed:
        return "—"
    k = min(len(v) for v in by_seed.values())
    cell = ms([np.mean(v) for v in by_seed.values()], f)
    if k < nf:
        cell += f" ‡ {k}/{nf}"
    elif st.get("fallback"):
        cell += " †"
    return cell


def status_cell(R, ds, system, size, var, b):
    _, _, st, nf = seed_vals(R, ds, system, size, var, b, "pu_recall")
    return f"{st['primary']}/{st['fallback']}/{st['failed']}" + (f" (+{st['not_evaluated']} fam. n/a)"
                                                                 if st["not_evaluated"] else "")


# ------------------------------------------------------------------------------------------------

def sec_selection(R, S):
    w("## P7.1 Selected configurations (inner loop only)")
    w()
    w("Per system, held-out family and size budget: the candidate chosen by 91_p7_select.py from inner results "
      "(mean selection-half J at 5% over the eligible inner families), with the epoch chosen by the tolerance rule "
      "on checkpoints {1, 2, 5, 10}, and the rank actually evaluated after the outer size check (0 = first choice).")
    w()
    for ds in R:
        rows = []
        for system in SYSTEMS:
            for u in sorted(R[ds]):
                e = entry(R[ds][u], system, "unrestricted")
                s = (S.get(ds, {}).get(system, {}).get("unrestricted", {}) or {}).get(u, {})
                if not e:
                    rows.append([system, u, "not evaluated", "", "", "", "", ""])
                    continue
                p = e["pick"]
                cfg = p.get("cfg", {})
                desc = (f"{p.get('st')} {cfg.get('clauses')}/{cfg.get('T')}" if p.get("track")
                        else ", ".join(f"{k}={v}" for k, v in cfg.items() if k in ("n_estimators", "max_leaf_nodes",
                                                                                   "max_depth")))
                rows.append([system, u, desc, p.get("epoch", "—"), "/".join(p["decision"]), f3(p.get("J")),
                             f"{p.get('size_max', 0) / 1024:.0f}", e.get("rank_used", 0)])
        w(f"**{DSN[ds]}, unrestricted size**")
        w()
        table(["system", "held-out family", "configuration", "epoch", "score/arch/rule", "inner J", "inner KB (max)",
               "rank used"], rows)


def sec_closed(R):
    w("## P7.2 Closed-set classification (unrestricted size, model-specific data)")
    w()
    w("Known test rows only, no rejection. Family average, mean ± SD over five seeds. Native = tmu's own "
      "predict() on the outer test rows (multi-class TM); agreement = share of test rows where it equals the "
      "argmax of the clipped votes. Saturated = share of rows with any vote sum beyond ±T. Latency = scoring + "
      "decision per test row on this machine (one process).")
    w()
    for ds in R:
        rows = []
        for system in SYSTEMS:
            rows.append([system, fam_avg(R, ds, system, "unrestricted", "p", "0.05", "closed_f1", f3),
                         fam_avg(R, ds, system, "unrestricted", "p", None, ("native", "closed_f1"), f3),
                         fam_avg(R, ds, system, "unrestricted", "p", None, ("native", "agreement_with_custom_argmax"),
                                 lambda x: pct(x, 2)),
                         fam_avg(R, ds, system, "unrestricted", "p", "0.05", "class_tie_test", lambda x: pct(x, 2)),
                         fam_avg(R, ds, system, "unrestricted", "p", "0.05", "sat_test_known"),
                         fam_avg(R, ds, system, "unrestricted", "p", None, "size_pipeline", lambda x: f"{x / 1024:.0f}"),
                         fam_avg(R, ds, system, "unrestricted", "p", None, "train_s", lambda x: f"{x:.0f}"),
                         fam_avg(R, ds, system, "unrestricted", "p", "0.05", "latency_s_per_row",
                                 lambda x: f"{1e6 * x:.1f}")])
        w(f"**{DSN[ds]}**")
        w()
        table(["system", "closed-set macro F1", "native tmu F1", "native = argmax %", "class-tie rows %",
               "saturated rows (known test) %", "pipeline KB", "train s", "latency µs/row"], rows)


OPEN = [("pu_recall", "unknown recall %", pct), ("pu_precision", "precision %", pct), ("pu_f1", "F1 %", pct),
        ("katk_f1", "known-attack F1", f3), ("auroc", "AUROC", f3), ("auprc", "AUPRC", f3),
        ("known_rej_cal", "known rej. cal %", lambda x: pct(x, 2)), ("known_rej_test", "known rej. test %",
                                                                       lambda x: pct(x, 2)),
        ("normal_fa", "Normal FA %", lambda x: pct(x, 2)), ("pu_to_normal", "unknowns → Normal %", pct)]


def sec_open(R):
    w("## P7.3 Open-set detection (unrestricted size, model-specific data)")
    w()
    w("Thresholds calibrated on known outer validation rows (strict floor budget); metrics on the outer test. "
      "Family average, mean ± SD over five seeds. 'status' = family-seed runs primary / fallback / failed "
      "(Task 1 rule: a fallback is the next inner-ranked decision of the same trained model that is feasible on "
      "outer validation; failed runs have no metrics and mark the cell ‡).")
    w()
    for ds in R:
        for b in BUD:
            rows = []
            for system in SYSTEMS:
                rows.append([system] + [fam_avg(R, ds, system, "unrestricted", "p", b, k, f) for k, _, f in OPEN] +
                            [fam_avg(R, ds, system, "unrestricted", "p", b, "thr_tied_cal", lambda x: f"{x:.0f}"),
                             status_cell(R, ds, system, "unrestricted", "p", b)])
            w(f"**{DSN[ds]}, budget {float(b):.0%}**")
            w()
            table(["system"] + [h for _, h, _ in OPEN] + ["tied rows at θ (cal)", "status p/f/x"], rows)


def sec_sizes(R):
    w("## P7.4 Size budgets (model-specific data, 5% budget)")
    w()
    w("Strict budgets: the largest seed's pipeline (encoder + compact model + rejection state) must fit; a "
      "candidate that does not is discarded unevaluated and the next in the inner fallback order is used. "
      "'n/a' counts folds without a feasible candidate.")
    w()
    for ds in R:
        rows = []
        for system in SYSTEMS:
            for size in SIZES:
                n_na = sum(entry(R[ds][u], system, size) is None for u in R[ds])
                rows.append([system, size, fam_avg(R, ds, system, size, "p", "0.05", "pu_recall"),
                             fam_avg(R, ds, system, size, "p", "0.05", "katk_f1", f3),
                             fam_avg(R, ds, system, size, "p", "0.05", "auroc", f3),
                             fam_avg(R, ds, system, size, "p", None, "size_pipeline", lambda x: f"{x / 1024:.0f}"),
                             n_na])
        w(f"**{DSN[ds]}**")
        w()
        table(["system", "size budget", "unknown recall %", "known-attack F1", "AUROC", "pipeline KB", "n/a folds"],
              rows)


def sec_matched(R):
    w("## P7.5 Strictly matched vs model-specific training data (unrestricted, 5%)")
    w()
    w("m = every system's unrestricted pick retrained on one balanced sample S_bal per fold (same rows and "
      "multiplicities, no class weights; Boolean literals for the TM and *_boolean trees, the same rows' "
      "continuous features for *_continuous). p = model-specific recipe. Configurations and decisions were "
      "selected under p in the inner loop; m changes only the training data.")
    w()
    for ds in R:
        rows = []
        for system in SYSTEMS:
            rows.append([system] + [fam_avg(R, ds, system, "unrestricted", v, "0.05", k, f)
                                    for k, f in (("closed_f1", f3), ("katk_f1", f3), ("pu_recall", pct),
                                                 ("auroc", f3)) for v in ("m", "p")])
        w(f"**{DSN[ds]}**")
        w()
        table(["system", "closed F1 m", "closed F1 p", "known-atk F1 m", "known-atk F1 p", "unk. recall m %",
               "unk. recall p %", "AUROC m", "AUROC p"], rows)


def sec_families(R):
    w("## P7.6 Per held-out family (unrestricted, model-specific, 5%)")
    w()
    w("Mean ± SD over five seeds.")
    w()
    for ds in R:
        for key, lab, f in (("pu_recall", "unknown recall %", pct), ("katk_f1", "known-attack F1", f3),
                            ("auroc", "AUROC", f3), ("pu_to_normal", "unknowns → Normal %", pct)):
            rows = []
            fams = sorted(R[ds])
            for system in SYSTEMS:
                _, by_fam, _, _ = seed_vals(R, ds, system, "unrestricted", "p", "0.05", key)
                rows.append([system] + [ms(by_fam.get(u, []), f) for u in fams])
            w(f"**{DSN[ds]}: {lab}**")
            w()
            table(["system"] + fams, rows)


def sec_seeds(R):
    w("## P7.7 Per seed (family average; unrestricted, model-specific, 5%)")
    w()
    for ds in R:
        rows = []
        for system in SYSTEMS:
            for key, f in (("pu_recall", pct), ("katk_f1", f3), ("auroc", f3)):
                by_seed, _, _, nf = seed_vals(R, ds, system, "unrestricted", "p", "0.05", key)
                rows.append([system, key] + [f(np.mean(v)) + ("" if len(v) == nf else f" ‡{len(v)}/{nf}")
                                             for s, v in sorted(by_seed.items(), key=lambda x: int(x[0]))])
        seeds = sorted({s for u in R[ds].values() for e in [entry(u, "TM_mc_single", "unrestricted")] if e
                        for s in e["per_seed"]}, key=int)
        w(f"**{DSN[ds]}**")
        w()
        table(["system", "metric"] + [f"seed {s}" for s in seeds], rows)


def wilcoxon(d):
    from scipy.stats import wilcoxon as wx
    d = [x for x in d if np.isfinite(x)]
    if len(d) < 2 or all(abs(x) < 1e-12 for x in d):
        return float("nan")
    try:
        return float(wx(d, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
    except Exception:
        return float(wx(d, zero_method="wilcox", alternative="two-sided").pvalue)


def sec_paired(R, summary):
    w("## P7.8 Paired comparisons (unit = held-out family)")
    w()
    w("For each family the metric is first averaged over the five seeds; differences are TM system − baseline "
      "per family (unrestricted, model-specific, 5%). Reported: mean difference, number of families where the "
      "TM system is higher / lower, and the two-sided exact Wilcoxon signed-rank p-value over families. With 6–9 "
      "families per dataset the tests have little power; p-values are descriptive and not corrected for "
      "multiple comparisons.")
    w()
    for scope in list(R) + (["pooled"] if len(R) > 1 else []):
        rows = []
        dss = list(R) if scope == "pooled" else [scope]
        for key, f in (("pu_recall", lambda x: f"{100 * x:+.1f}"), ("katk_f1", lambda x: f"{x:+.3f}"),
                       ("auroc", lambda x: f"{x:+.3f}")):
            for a in TM:
                for bsys in TREES:
                    diffs = []
                    for ds in dss:
                        _, fa, _, _ = seed_vals(R, ds, a, "unrestricted", "p", "0.05", key)
                        _, fb, _, _ = seed_vals(R, ds, bsys, "unrestricted", "p", "0.05", key)
                        diffs += [np.mean(fa[u]) - np.mean(fb[u]) for u in fa if u in fb]
                    if not diffs:
                        continue
                    p = wilcoxon(diffs)
                    rows.append([key, a, bsys, len(diffs), f(np.mean(diffs)), sum(x > 0 for x in diffs),
                                 sum(x < 0 for x in diffs), "—" if not np.isfinite(p) else f"{p:.3f}"])
                    summary.setdefault("paired", []).append({"scope": scope, "metric": key, "a": a, "b": bsys,
                                                             "n": len(diffs), "mean_diff": float(np.mean(diffs)),
                                                             "p": p})
        w(f"**{DSN.get(scope, 'Both datasets (pooled families)')}**")
        w()
        table(["metric", "TM system", "baseline", "families", "mean diff", "TM higher", "TM lower", "Wilcoxon p"],
              rows)


def sec_history(R):
    w("## P7.9 Original Phase 6, retrospective correction and fully corrected Phase 7")
    w()
    w("Unknown recall / known-attack F1 / AUROC at 5%, unrestricted size, family average (mean ± SD over five "
      "seeds). Phase 6: original implementation (score perturbation, rounded budgets, legacy class-conditional "
      "search, 1 epoch). Retrospective (CICIDS2017 only): Phase 6's models and outer evaluation with only the "
      "inner SELECTION corrected for exact row-count budgets (audit A10); UNSW-NB15 had no changed pick. "
      "Phase 7: every correction (A1–A13), separate TM systems, epoch selection, Platt/range scores, five seeds. "
      "Phase 6 'TM' chose among all TM architectures and 'RF'/'XGBoost' among both representations, so they are "
      "compared with the closest Phase 7 systems. The earlier outer-test results had been seen during "
      "development; the corrections were not chosen with reference to them, but the comparison is retrospective.")
    w()
    for ds in R:
        p6 = json.load(open(P6 / ds / "outer_v2.json"))
        retro = {}
        cp = AUD / "phase6_budgetfix_rows_compare.json"
        if cp.exists():
            retro = json.load(open(cp)).get(ds, {}).get("systems", {})
        rows = []

        def p6c(system, key):
            s = p6.get(system, {}).get("unrestricted", {}).get("summary", {}).get("0.05", {}).get("family_average",
                                                                                                 {}).get(key)
            return s

        def fmt(v, f):
            return "—" if not v else (f"{f(v[0])} ± {f(v[1])}" if v[1] else f(v[0]))
        for s6, s7 in (("TM", "TM_mc_single"), ("TM", "TM_banks_single"), ("OpenSATM", "OpenSATM_two_stage"),
                       ("RF", "RF_boolean"), ("RF", "RF_continuous"), ("XGBoost", "XGB_boolean"),
                       ("XGBoost", "XGB_continuous")):
            r = retro.get(f"{s6}|unrestricted", {}).get("0.05", {})
            rows.append([s6, fmt(p6c(s6, "unknown_recall"), pct),
                         fmt((r.get("unknown_recall") or {}).get("budgetfix"), pct) if r else "unchanged",
                         s7, fam_avg(R, ds, s7, "unrestricted", "p", "0.05", "pu_recall"),
                         fmt(p6c(s6, "known_attack_macro_f1"), f3),
                         fmt((r.get("known_attack_macro_f1") or {}).get("budgetfix"), f3) if r else "unchanged",
                         fam_avg(R, ds, s7, "unrestricted", "p", "0.05", "katk_f1", f3),
                         fmt(p6c(s6, "auroc"), f3), fmt((r.get("auroc") or {}).get("budgetfix"), f3) if r else
                         "unchanged", fam_avg(R, ds, s7, "unrestricted", "p", "0.05", "auroc", f3)])
        w(f"**{DSN[ds]}**")
        w()
        table(["Phase 6 system", "recall P6 %", "recall retro %", "Phase 7 system", "recall P7 %", "katk F1 P6",
               "katk F1 retro", "katk F1 P7", "AUROC P6", "AUROC retro", "AUROC P7"], rows)


def main():
    R = load()
    S = {}
    for ds in R:
        p = ROOT / ds / "selection.json"
        if p.exists():
            S[ds] = json.load(open(p))["selection"]
    summary = {}
    w("# Phase 7: final corrected nested LOAFO evaluation")
    w()
    w(f"Generated by `scripts/93_p7_tables.py`. Held-out families evaluated: "
      + "; ".join(f"{DSN[ds]} {len(R[ds])} ({', '.join(sorted(R[ds]))})" for ds in R) + ". Seeds 7, 42, 99, 1234, "
      "2024. Every model, epoch, mechanism and threshold was selected from inner-loop (training-family) data and "
      "outer validation rows only; the outer test was scored once. Percentages unless stated. Markers: † = "
      "includes validation-selected fallbacks for infeasible calibrations; ‡ k/n = only k of n families have a "
      "result for some seed (incomplete aggregate).")
    w()
    sec_selection(R, S)
    sec_closed(R)
    sec_open(R)
    sec_sizes(R)
    sec_matched(R)
    sec_families(R)
    sec_seeds(R)
    sec_paired(R, summary)
    sec_history(R)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "PHASE7_TABLES.md").write_text("\n".join(L) + "\n")
    json.dump(summary, open(OUT / "phase7_summary.json", "w"), indent=1, default=float)
    print(f"wrote {OUT / 'PHASE7_TABLES.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
