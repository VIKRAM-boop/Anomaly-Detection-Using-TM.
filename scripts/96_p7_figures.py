"""
Phase 7 result figures for the manuscript, from the outer results
(<root>/<ds>/outer/<family>.json, written by 92_p7_outer.py).

Aggregation as 93_p7_tables.py: per seed, the metric is averaged over the
held-out families with a primary or fallback run (failed runs are left out
of that average and counted in the tables, where they are marked); the
figure shows mean ± SD of that family average over seeds. Model-specific
variant ('p') unless stated.

  fig4_tradeoff      unknown recall vs known-attack F1, beta = 5%, unrestricted
  fig5_families      per-family unknown recall, beta = 5%, unrestricted
  fig6_budgets       unknown recall vs rejection budget, unrestricted
  fig7_size          J (5%) vs size budget

Usage: 96_p7_figures.py [root] [out]   (default results/phase7, manuscript/figures)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results" / "phase7"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SYSTEMS = ["TM_mc_single", "TM_banks_single", "OpenSATM_two_stage", "RF_boolean", "XGB_boolean", "RF_continuous",
           "XGB_continuous"]
LABEL = {"TM_mc_single": "TM multi-class", "TM_banks_single": "TM banks", "OpenSATM_two_stage": "OpenSATM",
         "RF_boolean": "RF Boolean", "XGB_boolean": "XGB Boolean", "RF_continuous": "RF continuous",
         "XGB_continuous": "XGB continuous"}
# validated categorical palette (fixed order, one hue per system) + marker as secondary encoding
COLOR = dict(zip(SYSTEMS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
MARK = dict(zip(SYSTEMS, ["o", "s", "D", "^", "v", "P", "X"]))
SIZES = ["128KB", "256KB", "512KB", "1MB", "unrestricted"]
BUD = ["0.01", "0.05", "0.10"]
DSN = {"unsw": "UNSW-NB15", "cic": "CICIDS2017"}
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none", "legend.frameon": False})


def load():
    R = {}
    for ds in DSN:
        d = ROOT / ds / "outer"
        if d.exists():
            R[ds] = {json.load(open(f))["outer"]: json.load(open(f)) for f in sorted(d.glob("*.json"))}
    return R


def runs(R, ds, s, size, b, key, var="p"):
    """-> {family: {seed: value}} over primary/fallback runs."""
    out = {}
    for fam, d in R[ds].items():
        e = d["systems"].get(s, {}).get(size, {}).get(var)
        if not e or e.get("status") != "evaluated":
            continue
        for seed, ps in e["per_seed"].items():
            r = ps["report"].get(b, {})
            if r.get("status") in ("primary", "fallback") and r.get(key) is not None:
                out.setdefault(fam, {})[seed] = float(r[key])
    return out


def fam_avg(per):
    seeds = sorted({sd for v in per.values() for sd in v})
    a = [np.mean([v[sd] for v in per.values() if sd in v]) for sd in seeds]
    return (np.mean(a), np.std(a)) if a else (np.nan, np.nan)


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def grid(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


R = load()
dss = [ds for ds in DSN if ds in R]

# fig 4: trade-off
fig, axs = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 3.0), squeeze=False)
for ax, ds in zip(axs[0], dss):
    for s in SYSTEMS:
        x = fam_avg(runs(R, ds, s, "unrestricted", "0.05", "katk_f1"))
        y = fam_avg(runs(R, ds, s, "unrestricted", "0.05", "pu_recall"))
        ax.errorbar(x[0], 100 * y[0], xerr=x[1], yerr=100 * y[1], fmt=MARK[s], ms=6, color=COLOR[s], mec="white",
                    mew=1, elinewidth=0.8, capsize=0, label=LABEL[s])
    ax.set_title(DSN[ds], color=INK, fontsize=9)
    ax.set_xlabel("known-attack macro F1")
    ax.set_ylabel("unknown recall (%)")
    grid(ax)
axs[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
save(fig, "fig4_tradeoff")

# fig 5: per family
fig, axs = plt.subplots(len(dss), 1, figsize=(7.0, 2.4 * len(dss)), squeeze=False)
for ax, ds in zip(axs[:, 0], dss):
    fams = sorted(R[ds])
    w = 0.8 / len(SYSTEMS)
    for i, s in enumerate(SYSTEMS):
        per = runs(R, ds, s, "unrestricted", "0.05", "pu_recall")
        m = [100 * np.mean(list(per[f].values())) if f in per else np.nan for f in fams]
        ax.bar(np.arange(len(fams)) + (i - 3) * w, m, w * 0.9, color=COLOR[s], label=LABEL[s])
    ax.set_xticks(np.arange(len(fams)), fams, rotation=25 if len(fams) > 6 else 0, ha="right" if len(fams) > 6 else "center")
    ax.set_ylabel("unknown recall (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{DSN[ds]}: held-out family", color=INK, fontsize=9, loc="left")
    grid(ax)
fig.subplots_adjust(hspace=0.6)
axs[0][0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.12))
save(fig, "fig5_families")

# fig 6: rejection budgets; fig 7: size budgets
for name, xs, xl, key, fixed in (("fig6_budgets", BUD, "rejection budget β", "pu_recall", "unrestricted"),
                                 ("fig7_size", SIZES, "size budget", "J", "0.05")):
    fig, axs = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 2.8), squeeze=False)
    for ax, ds in zip(axs[0], dss):
        for s in SYSTEMS:
            pts = [fam_avg(runs(R, ds, s, fixed if name == "fig6_budgets" else x,
                                x if name == "fig6_budgets" else fixed, key)) for x in xs]
            m = np.array([p[0] for p in pts]) * (100 if key == "pu_recall" else 1)
            ax.plot(range(len(xs)), m, marker=MARK[s], ms=5, lw=1.5, color=COLOR[s], mec="white", mew=0.8,
                    label=LABEL[s])
        ax.set_xticks(range(len(xs)), [f"{float(x):.0%}" for x in xs] if name == "fig6_budgets" else
                      [x.replace("unrestricted", "unrestr.") for x in xs])
        ax.set_xlabel(xl)
        ax.set_ylabel("unknown recall (%)" if key == "pu_recall" else "J at β = 5%")
        ax.set_title(DSN[ds], color=INK, fontsize=9)
        grid(ax)
    axs[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, name)
print("wrote figures for", dss, "to", OUT)
