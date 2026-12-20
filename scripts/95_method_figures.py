"""
Method figures for the manuscript (no results): Figure 1 framework,
Figure 2 OpenSATM, Figure 3 nested LOAFO protocol. Writes SVG and PDF to
manuscript/figures/. Pure drawing; reads no data.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SCALE = 1.55
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "svg.fonttype": "none"})

INK, MUTED, LINE = "#1f2328", "#57606a", "#8c959f"
FILL = {"data": "#e8f0fe", "tm": "#fdf0e3", "tree": "#e9f5ec", "dec": "#f3e8fd", "grey": "#f2f3f5"}


def box(ax, x, y, w, h, text, kind="grey", bold=False, fs=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=LINE, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
            fontweight="bold" if bold else "normal", fontsize=fs or 8.5, linespacing=1.25)


def arrow(ax, p, q, text=None, rad=0.0, color=MUTED, ls="-", dx=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=1, shrinkB=1))
    if text:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + 0.12, text, ha="center", va="bottom", fontsize=7.5,
                color=MUTED)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w * SCALE, h * SCALE))
    ax.set_xlim(0, w * 2)
    ax.set_ylim(0, h * 2)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------- Figure 1: framework ----------------
fig, ax = canvas(7.2, 3.0)
box(ax, 0.1, 3.6, 2.0, 1.4, "Flow records\n(UNSW-NB15,\nCICIDS2017)", "data")
box(ax, 2.6, 3.6, 2.2, 1.4, "10-s window\nstatistics\n(completed flows,\nheld-out removed)", "data")
box(ax, 5.3, 4.5, 2.2, 1.0, "Boolean encoder\n(quantile ladder,\none-hot)", "data")
box(ax, 5.3, 3.0, 2.2, 1.0, "Continuous\nfeatures", "data")
arrow(ax, (2.1, 4.3), (2.6, 4.3))
arrow(ax, (4.8, 4.5), (5.3, 5.0))
arrow(ax, (4.8, 4.1), (5.3, 3.5))
box(ax, 8.1, 5.0, 2.3, 0.75, "Multi-class TM", "tm")
box(ax, 8.1, 4.1, 2.3, 0.75, "TM banks (OvR)", "tm")
box(ax, 8.1, 3.2, 2.3, 0.75, "RF / XGB (Boolean)", "tree")
box(ax, 8.1, 2.3, 2.3, 0.75, "RF / XGB (continuous)", "tree")
for y in (5.37, 4.47, 3.57):
    arrow(ax, (7.5, 5.0), (8.1, y))
arrow(ax, (7.5, 3.5), (8.1, 2.67))
box(ax, 11.0, 3.4, 2.3, 1.9, "Class-support\nscores\nclipped · unclipped\nrange · zcal · Platt\nprobabilities", "dec")
for y in (5.37, 4.47, 3.57, 2.67):
    arrow(ax, (10.4, y), (11.0, 4.35))
box(ax, 10.7, 0.4, 3.6, 1.6, "Architectures\nsingle-stage multi-class\nsingle-stage banks\ntwo-stage OpenSATM (Normal gate)", "dec")
box(ax, 6.2, 0.4, 3.9, 1.6, "Rejection rules\nglobal · margin · class-conditional\nrelative margin\ncalibrated at β ∈ {1, 5, 10}% (floor, strict ties)", "dec")
box(ax, 3.2, 0.4, 2.4, 1.6, "Decision\nknown class\nor Unknown", "dec")
box(ax, 0.1, 0.4, 2.6, 1.6, "Selection on\ninner pseudo-unknowns\n(J at 5%, size budget,\nepoch rule)", "grey")
arrow(ax, (12.15, 3.4), (12.5, 2.0))
arrow(ax, (10.7, 1.2), (10.1, 1.2))
arrow(ax, (6.2, 1.2), (5.6, 1.2))
arrow(ax, (2.7, 1.2), (3.2, 1.2), ls="--")
ax.text(0.1, 5.75, "Fitted on fold training data only; evaluation data only transformed", color=MUTED, fontsize=7.5)
save(fig, "fig1_framework")

# ---------------- Figure 2: OpenSATM ----------------
fig, ax = canvas(7.4, 2.4)
box(ax, 0.1, 2.0, 1.7, 1.0, "Boolean\nrecord x", "data")
box(ax, 2.4, 2.0, 2.4, 1.0, "Normal bank\nmargin m_N(x)", "tm")
arrow(ax, (1.8, 2.5), (2.4, 2.5))
box(ax, 5.5, 2.0, 1.9, 1.0, "m_N(x) > τ_B ?", "dec")
arrow(ax, (4.8, 2.5), (5.5, 2.5))
box(ax, 5.6, 3.6, 1.7, 0.8, "Normal", "grey", bold=True)
arrow(ax, (6.45, 3.0), (6.45, 3.6), "yes", dx=0.35)
box(ax, 8.1, 2.0, 2.7, 1.0, "Family banks\nm_k(x), k ∈ A \\ {u}", "tm")
arrow(ax, (7.4, 2.5), (8.1, 2.5), "no")
box(ax, 11.4, 2.0, 2.4, 1.0, "Rejection rule on\nfamily scores", "dec")
arrow(ax, (10.8, 2.5), (11.4, 2.5))
box(ax, 11.0, 0.3, 1.5, 0.8, "argmax_k", "grey", bold=True)
box(ax, 12.7, 0.3, 1.4, 0.8, "Unknown", "grey", bold=True)
arrow(ax, (12.2, 2.0), (11.75, 1.1), "accept", dx=-0.55)
arrow(ax, (13.0, 2.0), (13.4, 1.1), "reject", dx=0.5)
ax.text(0.1, 0.9, "τ_B: smallest threshold admitting ≤ ⌊1% · n_atk⌋ known\n"
        "validation attacks as Normal (ties stay on the attack side).\n"
        "An unknown record admitted by the gate cannot be rejected.",
        fontsize=7.5, color=MUTED, va="center")
save(fig, "fig2_opensatm")

# ---------------- Figure 3: nested LOAFO ----------------
fig, ax = canvas(7.2, 3.6)
ax.text(0.1, 6.85, "Outer fold u (one per attack family)", fontweight="bold", color=INK)
ax.add_patch(FancyBboxPatch((0.1, 0.15), 14.1, 6.5, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="none", ec=LINE, lw=0.8, ls="--"))
# inner loop
ax.text(0.4, 6.15, "Inner loop: every unordered pair {u, v}, v ≠ u (both absent from training)", color=MUTED)
box(ax, 0.4, 4.4, 3.0, 1.4, "Fit rows\nknown classes\n(no u, no v)", "data")
box(ax, 3.8, 4.4, 2.6, 1.4, "Known validation\ncal ½ | rep ½", "data")
box(ax, 6.8, 4.4, 2.6, 1.4, "Pseudo-unknown v\nsel ½ | rep ½\n(≥ 30 rows)", "data")
box(ax, 9.9, 4.4, 4.0, 1.4, "Score candidates (grid)\nthresholds on cal ½\nJ_u = HM(unk. recall on sel ½,\nknown-attack F1 on cal ½) at 5%", "dec")
arrow(ax, (9.4, 5.1), (9.9, 5.1))
box(ax, 9.9, 2.6, 4.0, 1.3, "Select per system × size budget:\nmean J_u over inner v, tie 0.005\n→ smallest; epochs {1,2,5,10}", "grey")
arrow(ax, (11.9, 4.4), (11.9, 3.9))
# outer
ax.text(0.4, 3.55, "Outer refit and single evaluation", color=MUTED)
box(ax, 0.4, 0.5, 3.0, 2.7, "Outer fit rows\n(all known classes,\nno u)\n5 seeds", "data")
box(ax, 3.8, 0.5, 2.6, 2.7, "Outer validation\n(known only)\ncalibrate thresholds\nat β = 1, 5, 10%\n(infeasible →\nfallback, reported)", "data")
box(ax, 6.8, 0.5, 2.6, 2.7, "Outer test\nknown classes\n+ family u\n(scored once)", "data")
box(ax, 9.9, 0.5, 4.0, 1.7, "Report per family and seed:\nclosed / known-attack F1,\nunknown recall · precision · F1,\nAUROC, AUPRC, rejection, size, time", "grey")
arrow(ax, (11.9, 2.6), (2.0, 3.2), rad=0.08)
arrow(ax, (3.4, 1.85), (3.8, 1.85))
arrow(ax, (6.4, 1.85), (6.8, 1.85))
arrow(ax, (9.4, 1.35), (9.9, 1.35))
save(fig, "fig3_loafo")
print("wrote", sorted(p.name for p in OUT.iterdir()))
