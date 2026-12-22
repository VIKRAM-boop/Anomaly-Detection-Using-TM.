"""
Phase 7 result figures, from the outer results
(<root>/<ds>/outer/<family>.json, written by 92_p7_outer.py).

Aggregation as 93_p7_tables.py: per seed, the metric is averaged over the
held-out families with a primary or fallback run (failed runs are left out
of that average and counted in the tables, where they are marked); the
figure shows mean ± SD of that family average over seeds. Model-specific
variant ('p') unless stated.

  fig4_tradeoff      unknown recall vs known-attack F1, beta = 5%, unrestricted
  fig5_families      per-family unknown recall (mean and SD over seeds), beta = 5%, unrestricted
  fig6_budgets       unknown recall vs the ACTUAL known-test rejection at beta = 1/5/10%,
                     unrestricted (nominal budgets drawn as reference lines)
  fig7_size          outer-test J at beta = 5% vs size budget

Usage: 96_p7_figures.py [root] [out]   (default results/phase7, results/phase7/figures)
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
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "results" / "phase7" / "figures"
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
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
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
    ax.set_title(DSN[ds], color=INK, fontsize=10)
    ax.set_xlabel("known-attack macro F1")
    ax.set_ylabel("unknown recall (%)")
    grid(ax)
axs[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
save(fig, "fig4_tradeoff")

# fig 5: per family
fig, axs = plt.subplots(len(dss), 1, figsize=(7.4, 2.7 * len(dss)), squeeze=False)
for ax, ds in zip(axs[:, 0], dss):
    fams = sorted(R[ds])
    w = 0.8 / len(SYSTEMS)
    for i, s in enumerate(SYSTEMS):
        per = runs(R, ds, s, "unrestricted", "0.05", "pu_recall")
        m = [100 * np.mean(list(per[f].values())) if f in per else np.nan for f in fams]
        sd = [100 * np.std(list(per[f].values())) if f in per else np.nan for f in fams]
        ax.bar(np.arange(len(fams)) + (i - 3) * w, m, w * 0.9, color=COLOR[s], label=LABEL[s],
               yerr=sd, error_kw={"elinewidth": 0.6, "ecolor": MUTED, "capsize": 0})
    ax.set_xticks(np.arange(len(fams)), fams, rotation=25 if len(fams) > 6 else 0, ha="right" if len(fams) > 6 else "center")
    ax.set_ylabel("unknown recall (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{DSN[ds]}: held-out family (β = 5%, unrestricted size)", color=INK, fontsize=10, loc="left")
    grid(ax)
fig.subplots_adjust(hspace=0.6)
axs[0][0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.12))
save(fig, "fig5_families")

# fig 6: unknown recall against the actual known-test rejection, one point per budget
fig, axs = plt.subplots(1, len(dss), figsize=(3.6 * len(dss), 3.0), squeeze=False)
for ax, ds in zip(axs[0], dss):
    for b in BUD:
        ax.axvline(100 * float(b), color=GRID, lw=1.2, ls="--", zorder=0)
    for s in SYSTEMS:
        xr = [fam_avg(runs(R, ds, s, "unrestricted", b, "known_rej_test")) for b in BUD]
        yr = [fam_avg(runs(R, ds, s, "unrestricted", b, "pu_recall")) for b in BUD]
        ax.plot([100 * p[0] for p in xr], [100 * p[0] for p in yr], marker=MARK[s], ms=5, lw=1.5, color=COLOR[s],
                mec="white", mew=0.8, label=LABEL[s])
    ax.set_xlabel("known test rows rejected (%)")
    ax.set_ylabel("unknown recall (%)")
    ax.set_title(f"{DSN[ds]} (β = 1, 5, 10%)", color=INK, fontsize=10)
    grid(ax)
axs[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
save(fig, "fig6_budgets")

# fig 7: outer-test J at beta = 5% against the size budget
fig, axs = plt.subplots(1, len(dss), figsize=(3.6 * len(dss), 2.9), squeeze=False)
for ax, ds in zip(axs[0], dss):
    for s in SYSTEMS:
        m = [fam_avg(runs(R, ds, s, x, "0.05", "J"))[0] for x in SIZES]
        ax.plot(range(len(SIZES)), m, marker=MARK[s], ms=5, lw=1.5, color=COLOR[s], mec="white", mew=0.8,
                label=LABEL[s])
    ax.set_xticks(range(len(SIZES)), ["128 KB", "256 KB", "512 KB", "1 MB", "none"])
    ax.set_xlabel("model-size budget")
    ax.set_ylabel("J on outer test (β = 5%)")
    ax.set_title(DSN[ds], color=INK, fontsize=10)
    grid(ax)
axs[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
save(fig, "fig7_size")
print("wrote figures for", dss, "to", OUT)
