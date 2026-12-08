"""
Phase 6 report (revised 2026-12): every Tasks 1/3 table and the Pareto
plots, regenerated from the raw outputs alone.

Reads, per dataset (unsw, cic), <root>/<ds>/:
  selection.json                 (54)  strict selection + fallback order
  outer_v2.json                  (55)  five-seed outer results, strict budgets
  outer_cache_v2.json            (55)  per fold x configuration x seed evaluation,
                                       thresholds and sizes
  outer_budget_enforcement.json  (55)  accepted / fallback / infeasible per fold
  outer_v1_3seed_meansize.json   (v1)  the results before the corrections
  benchmark_v2.json              (56)  model-only and end-to-end inference cost

<root> is ~/tm_scratch/phase6 by default; pass the repository copy
(results/phase6) to regenerate the tables from the published outputs.

Writes <out>/report_<ds>.md and <out>/plots/pareto_<ds>.png, where <out>
defaults to <root>.

Usage: 57_phase6_report.py [--root=DIR] [--out=DIR] [unsw cic]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KB = 1024
BUDGETS = ["128KB", "256KB", "512KB", "1MB", "unrestricted"]
CAPS = {"128KB": 128 * KB, "256KB": 256 * KB, "512KB": 512 * KB, "1MB": 1024 * KB, "unrestricted": None}
SYSTEMS = ["TM", "OpenSATM", "RF", "XGBoost"]
OPS = ["0.01", "0.05", "0.10"]
SEEDS = [7, 42, 99, 1234, 2024]
NAME = {"unsw": "UNSW-NB15", "cic": "CICIDS2017"}
COLS = [("unknown_recall", "unk. rec %", "%"), ("unknown_precision", "unk. prec %", "%"),
        ("known_attack_macro_f1", "atk F1", "f"), ("known_rejection", "known rej %", "%"),
        ("normal_false_alarm", "Normal FA %", "%"), ("auroc", "AUROC", "f"), ("auprc", "AUPRC", "f")]

def fmt(v, kind, sd=True):
    m, s = v if isinstance(v, (list, tuple)) else (v, None)
    if kind == "%":
        return f"{100*m:.1f}" + (f" ± {100*s:.1f}" if sd and s is not None else "")
    return f"{m:.3f}" + (f" ± {s:.3f}" if sd and s is not None else "")

def ckey(u, c, seed):
    if "arch" in c:
        kind = "mc" if c["family"] == "mc" else "bank"
        mk = [kind, c["resampling"], c["cfg"]["clauses"], c["cfg"]["T"]]
    else:
        g = c["cfg"]
        mk = [c["model"], c["repr"], g["n_estimators"], g.get("max_leaf_nodes") or 0, g.get("max_depth") or 0]
    return f"{u}|{json.dumps(mk)}|{seed}|{c.get('arch', c.get('model'))}|{c.get('mech', '')}|{c['rule']}"

def describe(s):
    if "arch" in s:
        return (f"{s['family']}/{s['resampling']} C={s['cfg']['clauses']} T={s['cfg']['T']} "
                f"{s['arch']} {s['mech']} {s['rule']}")
    c = s["cfg"]
    depth = c.get("max_leaf_nodes", c.get("max_depth"))
    return (f"{s['model']} {s['repr']} n={c['n_estimators']} "
            f"{'leaves' if 'max_leaf_nodes' in c else 'depth'}={depth} {s['rule']}")

def report(ds, root, outdir):
    R = root / ds
    sel_all = json.load(open(R / "selection.json"))
    sel = sel_all["selection"]
    outer = json.load(open(R / "outer_v2.json"))
    cache = json.load(open(R / "outer_cache_v2.json"))
    enf = json.load(open(R / "outer_budget_enforcement.json"))
    v1p = R / "outer_v1_3seed_meansize.json"
    v1 = json.load(open(v1p)) if v1p.exists() else None
    fams = [u for u in enf]
    L = [f"# Phase 6 report: {NAME[ds]}", "",
         f"Five seeds ({', '.join(map(str, SEEDS))}); strict size budgets (largest inner-fold pipeline must fit; "
         f"refitted outer pipeline verified for every seed, fallback in the fixed inner ranking, else infeasible). "
         f"Inner pair runs: {sel_all['n_pairs']}.", ""]
    enc_line = ", ".join(f"{u}: bool {enf[u]['_encoder']['enc_bool']} B / cont {enf[u]['_encoder']['enc_cont']} B"
                         f"{'' if enf[u]['_encoder']['verified_boolean'] else ' (NOT VERIFIED)'}" for u in fams)
    L += [f"Refitted outer encoders (bytes, compact; boolean encodings verified identical to the stored test "
          f"arrays): {enc_line}.", ""]
    pts = {}
    # ---- main tables ----
    for op in OPS:
        L += [f"## Outer test, {float(op):.0%} validation-held-out budget (family average, mean ± sd over 5 seeds)", "",
              "| system | budget | " + " | ".join(c[1] for c in COLS) +
              " | pipeline KB (mean / max) | folds feasible | folds with fallback (configs rejected at refit) |",
              "|---" * (len(COLS) + 5) + "|"]
        for system in SYSTEMS:
            for b in BUDGETS:
                o = outer.get(system, {}).get(b)
                if o is None:
                    continue
                nfeas = f"{len(o['feasible_folds'])}/{len(fams)}"
                fbd = o.get("fallbacks", {})
                fb = f"{sum(1 for v in fbd.values() if v)} ({sum(len(v) for v in fbd.values())})"
                if "summary" not in o or op not in o["summary"]:
                    L.append(f"| {system} | {b} | " + " | ".join("infeasible" for _ in COLS) +
                             f" | – | {nfeas} | {fb} |")
                    continue
                fa = o["summary"][op]["family_average"]
                flag = "" if o["complete"] else " (feasible folds only)"
                L.append(f"| {system} | {b}{flag} | " + " | ".join(fmt(fa[k], t) for k, _, t in COLS) +
                         f" | {o['pipeline_bytes_mean']/KB:.0f} / {o['pipeline_bytes_max']/KB:.0f} | {nfeas} | {fb} |")
                if op == "0.05" and o["complete"]:
                    pts.setdefault(system, []).append((b, o["pipeline_bytes_max"], fa["unknown_recall"],
                                                       fa["known_attack_macro_f1"]))
        L.append("")
    # ---- infeasible / fallbacks ----
    L += ["## Budget enforcement per fold", "",
          "| system | budget | fold | outcome | accepted rank | rejected configurations (rank: refit pipeline max KB) |",
          "|---|---|---|---|---|---|"]
    any_row = False
    for system in SYSTEMS:
        for b in BUDGETS:
            for u in fams:
                o = enf[u].get(f"{system}|{b}")
                if o is None:
                    continue
                if o.get("status") == "ok" and not o.get("attempts"):
                    continue
                any_row = True
                rej = "; ".join(f"{a['rank']}: {a['pipeline_max']/KB:.0f}" for a in o.get("attempts", []))
                L.append(f"| {system} | {b} | {u} | {o.get('status')} | {o.get('rank', '–')} | {rej or '–'} |")
    if not any_row:
        L.append("| – | – | – | every first choice fitted | – | – |")
    L.append("")
    # ---- before / after ----
    if v1:
        L += ["## Before and after the corrections (5% budget, family average)", "",
              "v1: 3 seeds, eligibility on the MEAN inner pipeline, refits not checked. "
              "v2: 5 seeds, eligibility on the LARGEST inner pipeline, every refit checked with fallback.", "",
              "| system | budget | v1 unk. rec % | v2 unk. rec % | v1 atk F1 | v2 atk F1 | v1 AUROC | v2 AUROC | "
              "v1 refit model KB max | v2 pipeline KB max | v1 within budget? | v2 within budget? |",
              "|---" * 12 + "|"]
        for system in SYSTEMS:
            for b in BUDGETS:
                a, o = v1.get(system, {}).get(b, {}), outer.get(system, {}).get(b, {})
                fa1 = a.get("summary", {}).get("0.05", {}).get("family_average")
                fa2 = o.get("summary", {}).get("0.05", {}).get("family_average") if o.get("complete") else None
                if fa1 is None and fa2 is None:
                    continue
                cap = CAPS[b]
                v1max = a.get("model_size_compact_max")
                v1ok = "–" if cap is None or v1max is None else ("no" if v1max > cap else "model only")
                v2ok = "–" if cap is None or not o.get("complete") else (
                    "yes" if o["pipeline_bytes_max"] <= cap else "NO")
                g = lambda fa, k, t: fmt(fa[k], t, sd=False) if fa else "infeasible"
                L.append(f"| {system} | {b} | {g(fa1,'unknown_recall','%')} | {g(fa2,'unknown_recall','%')} | "
                         f"{g(fa1,'known_attack_macro_f1','f')} | {g(fa2,'known_attack_macro_f1','f')} | "
                         f"{g(fa1,'auroc','f')} | {g(fa2,'auroc','f')} | "
                         f"{'–' if v1max is None else f'{v1max/KB:.0f}'} | "
                         f"{o['pipeline_bytes_max']/KB:.0f} | {v1ok} | {v2ok} |" if o.get("summary") else
                         f"| {system} | {b} | {g(fa1,'unknown_recall','%')} | infeasible | "
                         f"{g(fa1,'known_attack_macro_f1','f')} | – | {g(fa1,'auroc','f')} | – | "
                         f"{'–' if v1max is None else f'{v1max/KB:.0f}'} | – | {v1ok} | – |")
        L.append("")
    # ---- seed-wise ----
    L += ["## Seed-wise results (5% budget, family average over the feasible folds)", "",
          "| system | budget | metric | " + " | ".join(f"seed {s}" for s in SEEDS) + " |", "|---" * (3 + len(SEEDS)) + "|"]
    for system in SYSTEMS:
        for b in BUDGETS:
            o = outer.get(system, {}).get(b, {})
            if not o.get("feasible_folds"):
                continue
            for k, lab, t in COLS[:3] + COLS[4:6]:
                vals = []
                for sd in SEEDS:
                    xs = []
                    for u in o["feasible_folds"]:
                        c = enf[u][f"{system}|{b}"]["chosen"]
                        e = cache[ckey(u, c, sd)]["eval"][f"{c['rule']}|0.05"]
                        xs.append(e[k])
                    vals.append(fmt(float(np.mean(xs)), t))
                L.append(f"| {system} | {b} | {lab} | " + " | ".join(vals) + " |")
    L.append("")
    # ---- family-wise ----
    L += ["## Attack-family-wise results (5% budget, mean ± sd over 5 seeds)", ""]
    for k, lab, t in [COLS[0], COLS[2], COLS[4], COLS[5]]:
        L += [f"**{lab}**", "", "| system | budget | " + " | ".join(fams) + " |", "|---" * (2 + len(fams)) + "|"]
        for system in SYSTEMS:
            for b in BUDGETS:
                o = outer.get(system, {}).get(b, {})
                pf = o.get("summary", {}).get("0.05", {}).get("per_family", {})
                if not pf:
                    continue
                L.append(f"| {system} | {b} | " + " | ".join(
                    fmt(pf[u.lower()][k], t) if u.lower() in pf else "infeasible" for u in fams) + " |")
        L.append("")
    # ---- selected configurations ----
    L += ["## Selected configuration per outer fold (inner validation only; after size check)", "",
          "| system | budget | fold | inner J | pseudo-unk rec | atk F1 (inner) | inner pipeline KB max | "
          "refit pipeline KB max | rank | configuration |", "|---" * 10 + "|"]
    for system in SYSTEMS:
        for b in BUDGETS:
            for u in fams:
                o = enf[u].get(f"{system}|{b}")
                if o is None or o.get("status") != "ok":
                    s_ = sel.get(system, {}).get(b, {}).get(u, {})
                    L.append(f"| {system} | {b} | {u} | – | – | – | – | – | – | "
                             f"{'infeasible' + (' (smallest candidate ' + str(round(s_.get('smallest_candidate_bytes', 0) / KB)) + ' KB)' if s_.get('infeasible') else ' after refit')} |")
                    continue
                c = o["chosen"]
                L.append(f"| {system} | {b} | {u} | {c['J']:.3f} | {c['pu_recall']:.2f} | {c['katk_f1']:.3f} | "
                         f"{c['size_max']/KB:.0f} | {max(o['pipeline_bytes'])/KB:.0f} | {o['rank']} | {describe(c)} |")
    L.append("")
    # ---- benchmark ----
    bm = R / "benchmark_v2.json"
    if bm.exists():
        B = json.load(open(bm))
        hw = B["hardware"]
        L += ["## Inference cost (one thread, fresh process, batch 10,000 rows)", "",
              f"Hardware: {hw.get('cpu')}, {hw.get('logical_cpus')} logical CPUs, "
              f"{int(hw.get('memory_bytes') or 0)/2**30:.0f} GB, {hw.get('os')}; Python {hw.get('python')}, "
              f"numpy {hw.get('numpy')}, scikit-learn {hw.get('sklearn')}, xgboost {hw.get('xgboost')}. "
              "Throughput: median of 7 timed batches after 3 warm-ups. Latency: 3 x 1,000 single-row calls "
              "after 50 warm-ups. Peak extra = peak RSS over all inference minus RSS after loading (before any inference). The TM runs NumPy clause "
              "evaluation, not bit-parallel kernels.", "",
              "| fold | seed | system/budgets | pipeline KB | model-only rows/s | model-only latency µs (median / p95) | "
              "end-to-end rows/s | end-to-end latency µs (median / p95) | RSS after load MB | peak extra MB (model / e2e) |",
              "|---" * 10 + "|"]
        agg = {}
        for r in B["runs"].values():
            m_, e_ = r.get("model", {}), r.get("e2e", {})
            uses = ", ".join(sorted({f"{a} {b}" for a, b in r["used_by"]}))
            if "error" in m_ or "error" in e_:
                L.append(f"| {r['fold']} | {r['seed']} | {uses} | {r['pipeline_bytes']/KB:.0f} | error | | | | | |")
                continue
            L.append(f"| {r['fold']} | {r['seed']} | {uses} | {r['pipeline_bytes']/KB:.0f} | {m_['rows_per_s']:.0f} | "
                     f"{m_['latency_us_median']:.0f} / {m_['latency_us_p95']:.0f} | {e_['rows_per_s']:.0f} | "
                     f"{e_['latency_us_median']:.0f} / {e_['latency_us_p95']:.0f} | "
                     f"{e_['rss_after_load_MB']:.0f} | {m_['peak_inference_extra_MB']:.1f} / "
                     f"{e_['peak_inference_extra_MB']:.1f} |")
            fam_ = "TM" if "arch" in r["config"] else r["config"]["model"].upper().replace("XGB", "XGBoost")
            if "arch" in r["config"] and r["config"]["arch"] == "two_stage":
                fam_ = "TM (two-stage)"
            for k_, v_ in (("m_rps", m_["rows_per_s"]), ("e_rps", e_["rows_per_s"]), ("m_lat", m_["latency_us_median"]),
                           ("e_lat", e_["latency_us_median"]), ("m_mem", m_["peak_inference_extra_MB"]),
                           ("e_mem", e_["peak_inference_extra_MB"]), ("kb", r["pipeline_bytes"] / KB)):
                agg.setdefault(fam_, {}).setdefault(k_, []).append(v_)
        L += ["", "**Summary over all measured folds, seeds and budgets (median [min–max])**", "",
              "| model family | runs | pipeline KB | model-only rows/s | end-to-end rows/s | model-only latency µs | "
              "end-to-end latency µs | peak extra MB model-only | peak extra MB end-to-end |", "|---" * 9 + "|"]
        for fam_, a in sorted(agg.items()):
            f = lambda xs, d=0: f"{np.median(xs):.{d}f} [{np.min(xs):.{d}f}–{np.max(xs):.{d}f}]"
            L.append(f"| {fam_} | {len(a['kb'])} | {f(a['kb'])} | {f(a['m_rps'])} | {f(a['e_rps'])} | {f(a['m_lat'])} | "
                     f"{f(a['e_lat'])} | {f(a['m_mem'], 1)} | {f(a['e_mem'], 1)} |")
        L.append("")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"report_{ds}.md").write_text("\n".join(L) + "\n")
    # ---- Pareto ----
    (outdir / "plots").mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    mk = {"TM": "o", "OpenSATM": "s", "RF": "^", "XGBoost": "D"}
    for system, P in pts.items():
        P = sorted(P, key=lambda r: r[1])
        x = [r[1] / KB for r in P]
        for i, (k, lab) in enumerate([(2, "unknown recall"), (3, "known-attack macro F1")]):
            ax[i].errorbar(x, [r[k][0] for r in P], yerr=[r[k][1] for r in P], marker=mk[system], label=system,
                           capsize=3)
            ax[i].set_xscale("log"); ax[i].set_xlabel("largest refitted pipeline, KB (log)"); ax[i].set_ylabel(lab)
            for r in P:
                ax[i].annotate(r[0], (r[1] / KB, r[k][0]), fontsize=6, alpha=0.6)
    for a in ax:
        for c in [128, 256, 512, 1024]:
            a.axvline(c, color="grey", lw=0.5, ls=":")
        a.grid(alpha=0.2)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{NAME[ds]}: outer test, 5% budget, strict size budgets, mean ± sd over 5 seeds "
                 f"(budgets with an infeasible fold omitted)", fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "plots" / f"pareto_{ds}.png", dpi=150)
    plt.close(fig)
    print(f"wrote {outdir}/report_{ds}.md, plots/pareto_{ds}.png")

if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    root = Path(args.get("--root", Path.home() / "tm_scratch" / "phase6"))
    outdir = Path(args.get("--out", root))
    for ds in [a for a in sys.argv[1:] if not a.startswith("--")] or ["unsw", "cic"]:
        if (root / ds / "outer_v2.json").exists():
            report(ds, root, outdir)
        else:
            print(f"{ds}: no outer_v2.json yet")
