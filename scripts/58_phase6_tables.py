"""
Phase 6: build PHASE6_TABLES.md and figures/phase6/ from the outputs
published in this repository (results/phase6/) only -- no ~/tm_scratch
access, so anyone with the repository regenerates them exactly.

  Task 2      results/phase6/task2/score_mechanisms*.json (53): every
              architecture x resampling x mechanism x rule at 1/5/10%,
              mean ± sd over seeds, per-seed family averages, tie-settled
              test shares, saturation; score histograms (score_histograms_*)
  Tasks 1/3   57_phase6_report.py run on results/phase6 (strict budgets,
              five seeds, before/after, seed-wise, family-wise, selections,
              benchmark) and its Pareto plots

Usage: 58_phase6_tables.py
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RES = PAPER / "results" / "phase6"
FIG = PAPER / "figures" / "phase6"
COLS = [("unknown_recall", "unk. rec %", 100), ("unknown_precision", "unk. prec %", 100),
        ("known_attack_macro_f1", "atk F1", 1), ("known_rejection", "known rej %", 100),
        ("normal_false_alarm", "Normal FA %", 100), ("auroc", "AUROC", 1), ("auprc", "AUPRC", 1)]
NAME = {"unsw": "UNSW-NB15", "cic": "CICIDS2017"}

def f(v, m):
    return f"{v[0]*m:.1f} ± {v[1]*m:.1f}" if m == 100 else f"{v[0]:.3f} ± {v[1]:.3f}"

def task2(ds):
    d = json.load(open(RES / "task2" / ("score_mechanisms.json" if ds == "unsw" else "score_mechanisms_cic.json")))
    seeds = d["seeds"]
    L = [f"## Task 2 — scoring mechanisms, {NAME[ds]}", "",
         f"Phase 5 models, seeds {seeds}; family average, mean ± sd over seeds. 'tie test' = share of test "
         "decisions whose raw score lies on both sides of the actual (jittered) decision, i.e. settled by the "
         "tie-break (mean over folds and seeds).", ""]
    for b in ["0.01", "0.05", "0.10"]:
        L += [f"### {float(b):.0%} validation-held-out budget", "",
              "| arch | resampling | mechanism | rule | " + " | ".join(c[1] for c in COLS) + " | tie test % |",
              "|---" * (len(COLS) + 5) + "|"]
        for key, v in d["summary"].items():
            if b not in v:
                continue
            arch, res, mech, rule = key.split()
            fa = v[b]["family_average"]
            t = d["ties"].get(f"{res}|{mech}|{arch}|{rule}|{b}", {}).get("test_tie_any")
            L.append(f"| {arch} | {res} | {mech} | {rule} | " + " | ".join(f(fa[k], m) for k, _, m in COLS) +
                     f" | {'' if t is None else f'{100*t:.1f}'} |")
        L.append("")
    L += ["### Attack-family-wise unknown recall, 5% budget (mean ± sd over seeds)", ""]
    fams = None
    for key, v in d["summary"].items():
        pf = v.get("0.05", {}).get("per_family", {})
        if fams is None and pf:
            fams = list(pf)
            L += ["| system | " + " | ".join(fams) + " |", "|---" * (len(fams) + 1) + "|"]
        if pf:
            L.append(f"| {key} | " + " | ".join(f(pf[x]['unknown_recall'], 100) if x in pf else "–" for x in fams) + " |")
    L.append("")
    if "per_seed" in d:
        L += ["### Seed-wise family averages, 5% budget (unknown recall % / known-attack F1)", "",
              "| system | " + " | ".join(f"seed {s}" for s in seeds) + " |", "|---" * (len(seeds) + 1) + "|"]
        for key, ps in d["per_seed"].items():
            r = ps.get("0.05")
            if r:
                L.append(f"| {key} | " + " | ".join(
                    f"{100*r[str(s)]['unknown_recall']:.1f} / {r[str(s)]['known_attack_macro_f1']:.3f}"
                    if str(s) in r else "–" for s in seeds) + " |")
        L.append("")
    L += ["### Saturation (share of test rows)", ""]
    for model, groups in d["saturation"].items():
        keys = list(next(iter(groups.values())).keys())
        L += [f"**{model}**", "", "| rows | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for g, v in groups.items():
            L.append(f"| {g} | " + " | ".join(f"{100*v[k]:.1f}%" for k in keys) + " |")
        L.append("")
    return L

def explain():
    p_c, p_u = RES / "task2" / "explain_tm_clipped_5seed.json", RES / "task2" / "explain_tm_unclipped_5seed.json"
    if not (p_c.exists() and p_u.exists()):
        return []
    a, b = json.load(open(p_c))["tm"], json.load(open(p_u))["tm"]
    L = ["## Task 2 — TM explanations, clipped vs unclipped scores (UNSW-NB15, five seeds)", "",
         "| fold | group | rows (test) | score | tie share | completeness exact | fidelity@1 | fidelity@5 | "
         "features to reproduce (median) | flips top-3 / random-3 | flips top-10 / random-10 | seed stability | "
         "perturbation stability |", "|---" * 13 + "|"]
    for fold in a:
        for g in a[fold]["groups"]:
            for tag, d in (("clipped", a), ("unclipped", b)):
                x = d[fold]["groups"][g]
                L.append(f"| {fold} | {g} | {d[fold]['group_sizes'][g]} | {tag} | {x['tie_share']:.2f} | "
                         f"{x['completeness_exact_share']:.2f} | {x['fidelity_at_k']['1']:.2f} | "
                         f"{x['fidelity_at_k']['5']:.2f} | {x['k_min_median']:.0f} | "
                         f"{x['faithfulness_flip_top']['3']:.2f} / {x['faithfulness_flip_random']['3']:.2f} | "
                         f"{x['faithfulness_flip_top']['10']:.2f} / {x['faithfulness_flip_random']['10']:.2f} | "
                         f"{x['stability_seed_jaccard_top5']:.2f} | {x['stability_perturb_jaccard_top5']:.2f} |")
    L.append("")
    return L

def main():
    spec = importlib.util.spec_from_file_location("r57", HERE / "57_phase6_report.py")
    r57 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r57)
    sys.path.insert(0, str(HERE))
    import phase6_plots
    FIG.mkdir(parents=True, exist_ok=True)
    rep_dir = RES / "reports"
    for ds in ["unsw", "cic"]:
        r57.report(ds, RES, rep_dir)
        shutil.copy2(rep_dir / "plots" / f"pareto_{ds}.png", FIG / f"pareto_{ds}.png")
        h = RES / "task2" / f"score_histograms_{ds}.json"
        if h.exists():
            phase6_plots.draw_score_hist(json.load(open(h)), FIG / f"score_distributions_{ds}.png")
    L = ["# Phase 6 — full result tables", "",
         "Generated by `scripts/58_phase6_tables.py` from the outputs in `results/phase6/` alone. The "
         "interpretation is in `PHASE6_RESULTS.md`, the protocol and corrections in `PHASE6_PROTOCOL.md`, "
         "and the commands to reproduce everything in `REPRODUCE_PHASE6.md`.", ""]
    for ds in ["unsw", "cic"]:
        L += task2(ds)
    L += explain()
    for ds in ["unsw", "cic"]:
        rep = (rep_dir / f"report_{ds}.md").read_text().splitlines()
        L += [f"## Tasks 1 and 3 — nested selection, strict size budgets, {NAME[ds]}", ""]
        L += ["#" + l if l.startswith("#") else l for l in rep[1:]]
        L.append("")
    (PAPER / "PHASE6_TABLES.md").write_text("\n".join(L) + "\n")
    print("wrote PHASE6_TABLES.md and figures/phase6/")

if __name__ == "__main__":
    main()
