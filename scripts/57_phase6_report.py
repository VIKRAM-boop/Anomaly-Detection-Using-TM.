"""
Phase 6 report: tables and Pareto plots from the nested-selection outputs.

Reads, per dataset (unsw, cic), ~/tm_scratch/phase6/<ds>/:
  selection.json   (54)  inner-loop picks per system x size budget x outer fold
  outer.json       (55)  one outer evaluation of each pick, seeds 7/42/1234
  pair_*/results.json    (encoder sizes)
  benchmark.json   (56, unsw only, optional)

Pipeline size = encoder + compact model + rejection thresholds (the same
accounting as selection). For the outer refit the model part is the size of
the refitted model; the table flags any fold whose refit pipeline exceeds the
budget it was selected under (selection fits on the inner models).

Writes ~/tm_scratch/phase6/report_<ds>.md and
~/tm_scratch/phase6/plots/pareto_<ds>.png.

Usage: 57_phase6_report.py [unsw cic]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "tm_scratch" / "phase6"
KB = 1024
BUDGETS = ["128KB", "256KB", "512KB", "1MB", "unrestricted"]
CAPS = {"128KB": 128 * KB, "256KB": 256 * KB, "512KB": 512 * KB, "1MB": 1024 * KB, "unrestricted": None}
SYSTEMS = ["TM", "OpenSATM", "RF", "XGBoost"]
OPS = ["0.01", "0.05", "0.10"]
COLS = [("unknown_recall", "unk. rec", "%"), ("unknown_precision", "unk. prec", "%"),
        ("known_attack_macro_f1", "atk F1", "f"), ("known_rejection", "known rej", "%"),
        ("normal_false_alarm", "Normal FA", "%"), ("auroc", "AUROC", "f"), ("auprc", "AUPRC", "f")]

def fmt(v, kind):
    m, s = v
    return f"{100*m:.1f} ± {100*s:.1f}" if kind == "%" else f"{m:.3f} ± {s:.3f}"

def enc_sizes(ds):
    eb, ec = [], []
    for p in (ROOT / ds).glob("pair_*/results.json"):
        z = json.load(open(p))["sizes"]
        eb.append(z["enc_bool"]); ec.append(z["enc_cont"])
    return float(np.max(eb)), float(np.max(ec))

def thr_bytes(p, n_classes):
    """Same as 54.thresholds_bytes: gate + rule threshold(s) as float64, pickle 5 + LZMA 9."""
    import lzma, pickle
    n = 1 + (n_classes if p["rule"] == "classcond" and "arch" in p else 1)
    return len(lzma.compress(pickle.dumps(np.zeros(n), protocol=5), preset=9))

def describe(s):
    if "arch" in s:
        return (f"{s['family']}/{s['resampling']} C={s['cfg']['clauses']} T={s['cfg']['T']} "
                f"{s['arch']} {s['mech']} {s['rule']}")
    c = s["cfg"]
    depth = c.get("max_leaf_nodes", c.get("max_depth"))
    return f"{s['model']} {s['repr']} n={c['n_estimators']} {'leaves' if 'max_leaf_nodes' in c else 'depth'}={depth} {s['rule']}"

def report(ds):
    sel_all = json.load(open(ROOT / ds / "selection.json"))
    sel = sel_all["selection"]
    outer = json.load(open(ROOT / ds / "outer.json"))
    eb, ec = enc_sizes(ds)
    n_cls = 9 if ds == "unsw" else 6   # Normal + (F - 1) known families, as in 54
    L = [f"# Phase 6 report: {ds}", "", f"Inner pair runs: {sel_all['n_pairs']}. "
         f"Encoder bytes (compact): boolean {eb/KB:.1f} KB, continuous {ec/KB:.1f} KB.", ""]
    pts = {}
    for op in OPS:
        L += [f"## Outer test, {float(op):.0%} validation-held-out budget (family average, mean ± sd over seeds)", "",
              "| system | budget | " + " | ".join(c[1] for c in COLS) + " | inner J | pipeline KB (mean / max) | over budget |",
              "|---" * (len(COLS) + 5) + "|"]
        for system in SYSTEMS:
            for b in BUDGETS:
                o = outer.get(system, {}).get(b)
                if o is None:
                    continue
                if "summary" not in o or op not in o["summary"]:
                    L.append(f"| {system} | {b} | " + " | ".join("–" for _ in COLS) +
                             f" | – | – | {o.get('note', 'incomplete')} |")
                    continue
                fa = o["summary"][op]["family_average"]
                picks = sel[system][b]
                inner_J = np.mean([p["J"] for p in picks.values()])
                # refit pipeline = encoder + refitted compact model + thresholds
                fixed = np.array([(eb if ("arch" in p or p["repr"] == "boolean") else ec) +
                                  thr_bytes(p, n_cls) for p in picks.values()])
                pipe_mean = float(np.mean(fixed)) + o["model_size_compact_mean"]
                pipe_max = float(np.max(fixed)) + o["model_size_compact_max"]
                cap = CAPS[b]
                over = "" if cap is None else ("yes" if pipe_max > cap else "")
                L.append(f"| {system} | {b} | " + " | ".join(fmt(fa[k], t) for k, _, t in COLS) +
                         f" | {inner_J:.3f} | {pipe_mean/KB:.0f} / {pipe_max/KB:.0f} | {over} |")
                if op == "0.05":
                    pts.setdefault(system, []).append((b, pipe_mean, fa["unknown_recall"][0],
                                                       fa["known_attack_macro_f1"][0], inner_J))
        L.append("")
    L += ["## Selected configurations (inner loop only)", ""]
    for system in SYSTEMS:
        for b in BUDGETS:
            by_u = sel.get(system, {}).get(b, {})
            if not by_u:
                continue
            L.append(f"**{system}, {b}**")
            L.append("")
            for u, s in by_u.items():
                L.append(f"- {u}: " + ("nothing fits" if s is None else
                                       f"J={s['J']:.3f} (pseudo-unk rec {s['pu_recall']:.2f}, atk F1 {s['katk_f1']:.3f}), "
                                       f"{s['size_compact']/KB:.0f} KB, {describe(s)}"))
            L.append("")
    bm = ROOT / ds / "benchmark.json"
    if bm.exists():
        B = json.load(open(bm))
        L += ["## Inference cost (DoS fold, seed 42, one thread, fresh process)", "",
              "| system | budget | model KB | rows/s | latency median µs | p95 µs | RSS after load MB | peak extra MB |",
              "|---|---|---|---|---|---|---|---|"]
        for v in B.values():
            if "error" in v:
                L.append(f"| {v['system']} | {v['budget']} | {v['model_size_compact']/KB:.0f} | error | | | | |")
                continue
            L.append(f"| {v['system']} | {v['budget']} | {v['model_size_compact']/KB:.0f} | {v['rows_per_s']:.0f} | "
                     f"{v['latency_us_median']:.0f} | {v['latency_us_p95']:.0f} | {v['rss_after_load_MB']:.0f} | "
                     f"{v['peak_inference_extra_MB']:.1f} |")
        L.append("")
    (ROOT / f"report_{ds}.md").write_text("\n".join(L))
    # Pareto plot: size vs unknown recall and vs known-attack F1 (5% budget)
    (ROOT / "plots").mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    mk = {"TM": "o", "OpenSATM": "s", "RF": "^", "XGBoost": "D"}
    for system, P in pts.items():
        P = sorted(P, key=lambda r: r[1])
        x = [r[1] / KB for r in P]
        for i, (k, lab) in enumerate([(2, "unknown recall"), (3, "known-attack macro F1")]):
            ax[i].plot(x, [r[k] for r in P], marker=mk[system], label=system)
            ax[i].set_xscale("log"); ax[i].set_xlabel("pipeline size, KB (log)"); ax[i].set_ylabel(lab)
            for r in P:
                ax[i].annotate(r[0], (r[1] / KB, r[k]), fontsize=6, alpha=0.6)
    for a in ax:
        for c in [128, 256, 512, 1024]:
            a.axvline(c, color="grey", lw=0.5, ls=":")
        a.grid(alpha=0.2)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{ds}: outer test at the 5% budget, systems selected per size budget on inner folds only")
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / f"pareto_{ds}.png", dpi=150)
    print(f"wrote report_{ds}.md, pareto_{ds}.png")

if __name__ == "__main__":
    for ds in sys.argv[1:] or ["unsw", "cic"]:
        if (ROOT / ds / "outer.json").exists():
            report(ds)
        else:
            print(f"{ds}: no outer.json yet")
