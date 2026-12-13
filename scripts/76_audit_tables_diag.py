"""
Tables for the audit's diagnostic experiments (72_diagnostics.py outputs);
imported by 75_audit_tables.py.
"""
import json
from pathlib import Path

import numpy as np

NAMES = {"unsw": "UNSW-NB15", "cic": "CICIDS2017"}
M = ("pu_recall", "pu_precision", "katk_f1", "J", "closed_f1", "auroc", "known_rej", "normal_fa")
MH = ["pseudo-unknown recall", "pseudo-unknown precision", "known-attack macro-F1", "J", "closed-set macro-F1",
      "AUROC", "known rejection", "Normal false alarms"]


def _j(aud, ds, stage):
    p = aud / ds / f"{stage}.json"
    return json.load(open(p)) if p.exists() else None


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f(x, d=1):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}"


def rep(r, b="0.05"):
    x = r.get(b, {})
    return [f(x.get(k)) for k in M]


def cfgs(c):
    s = f"{c['clauses']} cl, T {c['T']}, s {c['s']:g}"
    return s + (", weighted" if c.get("weighted") else "")


def meta_line(aud, ds):
    m = json.load(open(aud / ds / "meta.json"))
    return (f"Pair {{{m['pair'][0]}, {m['pair'][1]}}} (both directions are inner folds: "
            f"{', '.join(f'{t} {n} pseudo-unknown rows' for t, n in m['n_pu'].items())}); "
            f"{m['n_fit']:,} fit rows ({m['n_cap']:,} after Phase 6's 40,000-per-class cap), "
            f"{m['n_val']:,} validation rows. Selection: J at 5% on the 'sel' half of the pseudo-unknown rows, "
            f"mean of the two directions; reported: the 'rep' half.")


def t_c0(aud):
    out = ["## D0. C0: Phase 6's TM grid re-run (1 epoch), selected per track\n"]
    for ds in ("unsw", "cic"):
        c0 = _j(aud, ds, "c0")
        if not c0:
            continue
        out.append(f"### {NAMES[ds]}\n\n{meta_line(aud, ds)}\n")
        rows = []
        for tr, s in c0["selected"].items():
            rows.append([tr, s["st"], cfgs(s["cfg"]), " / ".join(s["decision"]), f(s["J_sel"])] + rep(s["report"]))
        out.append(table(["track", "resampling", "config", "decision (scores / arch / rule)", "J sel."] + MH, rows))
        out.append("")
    return "\n".join(out)


def t_lc(aud):
    out = ["## D1. Learning curves (Task 3): one run, checkpoints of the same run\n"]
    for ds in ("unsw", "cic"):
        lc = _j(aud, ds, "lc")
        if not lc:
            continue
        out.append(f"### {NAMES[ds]}\n\nStopping rule: {lc['stop_rule']}.\n")
        for name, r in lc["runs"].items():
            out.append(f"**{name}** — {r['st']}, {cfgs(r['cfg'])}, decision {' / '.join(r['decision'])}; "
                       f"best epoch {r['best_epoch']} (stop at {r['stop_epoch']}).\n")
            rows = []
            for p in r["per_epoch"]:
                x = p["report"].get("0.05", {})
                s = p["select"].get("0.05", {})
                rows.append([p["epoch"], f(p["train_f1"]), f(x.get("closed_f1")), f(x.get("katk_f1")),
                             f(x.get("pu_recall")), f(x.get("pu_precision")), f(x.get("auroc")), f(x.get("auprc")),
                             f(s.get("J")), f(x.get("J")), f"{p['train_s']:.0f}",
                             f"{p['clauses']['nonempty']}/{p['clauses']['clauses']}",
                             f"{p['clauses']['mean_literals']:.1f}", f(p["train_sat"]), f(x.get("sat_val"))])
            out.append(table(["epochs", "training macro-F1", "validation closed-set macro-F1",
                              "known-attack macro-F1 (5%)", "pseudo-unknown recall (5%)",
                              "pseudo-unknown precision (5%)", "AUROC", "AUPRC", "J sel. half", "J rep. half",
                              "training s (cumulative)", "non-empty clauses", "mean literals / clause",
                              "training rows saturated", "validation rows saturated"], rows))
            out.append("")
    return "\n".join(out)


def t_data(aud):
    out = ["## D2. Training data (Task 4)\n"]
    for ds in ("unsw", "cic"):
        d = _j(aud, ds, "data")
        if not d:
            continue
        out.append(f"### {NAMES[ds]}: training-data sensitivity (4.2)\n")
        rows = []
        for k, r in d["sizes"].items():
            tr, cap, bal = k.split("|")
            x = r["report_fixed_decision"].get("0.05", {})
            rows.append([tr, "all" if cap == "None" else f"{int(cap):,}", bal, f"{r['n_unique_trained']:,}",
                         f"{r['n_rows_trained']:,}", r["best_epoch"], f(r["J_sel_fixed_decision"]), f(x.get("J")),
                         f(x.get("pu_recall")), f(x.get("katk_f1")), f(x.get("closed_f1")), f(r["train_f1"]),
                         f"{r['train_s']:.0f}"])
        out.append(table(["track", "max rows per class (banks: positives)", "resampling",
                          "unique training rows (all models)", "rows after resampling", "best epoch", "J sel.",
                          "J rep. (5%)", "pseudo-unknown recall", "known-attack macro-F1", "closed-set macro-F1",
                          "training macro-F1", "training s"], rows))
        e = d.get("ros_all_estimate")
        if e:
            out.append(f"\nOversampling every class of the whole fit period to its largest class would mean "
                       f"{e['rows_per_epoch']:,} rows per epoch, about {e['hours_per_epoch']:.1f} h per epoch "
                       f"at the measured {e['rows_per_s_single_process']:,.0f} rows/s (one process); not run.\n")
        out.append(f"### {NAMES[ds]}: negative sampling in the binary banks (4.3)\n")
        rows = []
        for mode, r in d["neg_modes"].items():
            x = r["report_fixed_decision"].get("0.05", {})
            y = r["report_best_decision"].get("0.05", {})
            rows.append([mode, r["best_epoch"], f(r["J_sel_fixed_decision"]), f(x.get("J")), f(x.get("pu_recall")),
                         f(x.get("katk_f1")), " / ".join(r["best_decision"]), f(y.get("J"))])
        out.append(table(["negative sampling", "best epoch", "J sel. (C0 decision)", "J rep. (C0 decision)",
                          "pseudo-unknown recall", "known-attack macro-F1", "best decision", "J rep. (best decision)"],
                         rows))
        out.append(f"\n### {NAMES[ds]}: identical observations (4.1) — TM vs trees on the capped real rows\n")
        mt = d["matched"]
        rows = []
        for k in ("tm_mc_none", "tm_mc_ros", "tm_banks_undersample", "tm_banks_oversample"):
            if k in mt:
                r = mt[k]
                x = r["report_best_decision"].get("0.05", {})
                rows.append([k, r["best_epoch"], " / ".join(r["best_decision"]), f(r["J_sel_best_decision"])] + rep(r["report_best_decision"]))
        for k in ("trees_boolean", "trees_continuous", "trees_boolean_tm10k"):
            for kind in ("rf", "xgb"):
                b = mt.get(f"{k}_{kind}_best")
                if b:
                    rows.append([f"{kind} {k}", "–", b["rule"], f(b["J_sel"])] + rep(b["report"]))
        out.append(table(["system", "best epoch", "decision", "J sel."] + MH, rows))
        out.append("")
    return "\n".join(out)


def t_hp(aud):
    out = ["## D3. Hyperparameters (Task 5), on the C3 training data\n"]
    for ds in ("unsw", "cic"):
        h = _j(aud, ds, "hp")
        if not h:
            continue
        for tr, s in h["steps"].items():
            out.append(f"### {NAMES[ds]}, {tr} track (resampling {s['choice']}; checkpoints {s['checkpoints']}; "
                       f"C4 = {cfgs(s['c4_cfg'])})\n")
            rows = []
            for st in s["steps"]:
                for r in st["results"]:
                    x = r["report_fixed_decision"].get("0.05", {})
                    rows.append([st["step"], cfgs(r["cfg"]), r["best_epoch"], f(r["J_sel_fixed_decision"]),
                                 f(x.get("J")), f(x.get("pu_recall")), f(x.get("katk_f1")), f(x.get("auroc")),
                                 f"{r['clauses']['mean_literals']:.1f}", f(r["clauses"]["nonempty_share"]),
                                 f(r["train_sat"]), f(x.get("sat_val")), f"{r['size_compact'] / 1024:.0f}",
                                 f"{r['train_s']:.0f}"])
            out.append(table(["step", "config", "best epoch", "J sel.", "J rep. (5%)", "pseudo-unknown recall",
                              "known-attack macro-F1", "AUROC", "mean literals / clause", "non-empty clauses",
                              "training rows saturated", "validation rows saturated", "model KB", "training s"], rows))
            out.append("")
    return "\n".join(out)


def t_gate(aud):
    out = ["## D4. Rejection orderings on the same trained bank models (Task 6.3)\n"]
    for ds in ("unsw", "cic"):
        g = _j(aud, ds, "gate")
        if not g:
            continue
        for name in ("c0_models", "c4_models"):
            r = g[name]
            out.append(f"### {NAMES[ds]}, {name.replace('_', ' ')} (best for each ordering by J sel.)\n")
            best = {}
            for k, v in r["orderings"].items():
                mech, arch, rule = k.split("|")
                fam = arch if arch.startswith("gate:") else f"{arch}:{rule}"
                if fam not in best or v["J_sel"] > best[fam][1]["J_sel"]:
                    best[fam] = (mech, v)
            rows = []
            for fam, (mech, v) in sorted(best.items(), key=lambda kv: -kv[1][1]["J_sel"]):
                x = v["report"].get("0.05", {})
                rows.append([fam, mech, f(v["J_sel"]), f(x.get("J")), f(x.get("pu_recall")), f(x.get("pu_precision")),
                             f(x.get("katk_f1")), f(x.get("normal_fa")), f(x.get("gate_accepts_pu"))])
            out.append(table(["ordering", "scores", "J sel.", "J rep. (5%)", "pseudo-unknown recall",
                              "pseudo-unknown precision", "known-attack macro-F1", "Normal false alarms",
                              "pseudo-unknowns accepted by the gate"], rows))
            out.append("")
    return "\n".join(out)


def t_ladder(aud):
    out = ["## D5. Controlled diagnostic ladder (Task 10), five seeds, reporting half\n"]
    order = ["C0", "C2", "C3", "C4", "C5", "C6", "C7"]
    for ds in ("unsw", "cic"):
        L = _j(aud, ds, "ladder")
        if not L:
            continue
        for b in ("0.01", "0.05", "0.1"):
            out.append(f"### {NAMES[ds]}, {float(b) * 100:g}% budget (mean ± sd over seeds {L['seeds']})\n")
            rows = []
            keys = sorted(L["steps"], key=lambda k: (k.split("|")[0], order.index(k.split("|")[1])
                                                    if k.split("|")[1] in order else 9))
            for k in keys:
                v = L["steps"][k]
                x = v["mean_sd"].get(b, {})
                g = lambda m: "–" if m not in x or not np.isfinite(x[m][0]) else f"{100 * x[m][0]:.1f} ± {100 * x[m][1]:.1f}"
                tr, st = k.split("|")
                rows.append([tr, st, " / ".join(v["decision"]), v.get("epochs", "–"), g("J"), g("closed_f1"), g("katk_f1"),
                             g("pu_recall"), g("pu_precision"), g("pu_f1"), g("auroc"), g("auprc"), g("known_rej"),
                             g("normal_fa"), f"{v['train_s_mean']:.0f}", f"{v['size_mean'] / 1024:.0f}"])
            out.append(table(["track", "step", "decision", "epochs", "J", "closed-set macro-F1", "known-attack macro-F1",
                              "unknown recall", "unknown precision", "unknown F1", "AUROC", "AUPRC",
                              "known rejection", "Normal false alarms", "training s", "model KB"], rows))
            out.append("")
    return "\n".join(out)


def tables(aud):
    return "\n\n".join(s for s in (t_c0(aud), t_lc(aud), t_data(aud), t_hp(aud), t_gate(aud), t_ladder(aud)) if s)
