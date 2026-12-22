"""
Method figures for the manuscript (no results): Figure 1 framework,
Figure 2 OpenSATM, Figure 3 nested LOAFO protocol. Writes SVG and PDF to
manuscript/figures/. Pure drawing; reads no data.

Revision 2 (review comment 12): drawn at the printed text width (6.3 in),
so 8 pt in the figure is 8 pt on the page; mathematical notation as in the
text; no crossing arrows; every label is checked to fit inside its box.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
WIDTH_IN = 6.3                      # LaTeX text width (A4, 2.5 cm margins)
UNITS = 14.4                        # drawing units across the width
FS, FS_SMALL = 8, 7.5
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "svg.fonttype": "none",
                     "mathtext.fontset": "dejavusans"})
INK, MUTED, LINE = "#1f2328", "#57606a", "#8c959f"
FILL = {"data": "#e8f0fe", "tm": "#fdf0e3", "tree": "#e9f5ec", "dec": "#f3e8fd", "grey": "#f2f3f5"}
COLW, GAP = 3.3, 0.4
COL = [i * (COLW + GAP) for i in range(4)]
CHECK = []


def canvas(h_units):
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * (h_units + 0.06) / (UNITS + 0.24)))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-0.12, UNITS + 0.12)
    ax.set_ylim(-0.06, h_units)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, kind="grey", bold=False, fs=FS):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=FILL[kind], ec=LINE, lw=0.8)
    ax.add_patch(p)
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
                fontweight="bold" if bold else "normal", fontsize=fs, linespacing=1.3)
    CHECK.append((ax, t, (x, y, w, h)))
    return (x, y, w, h)


def arrow(ax, p, q, text=None, rad=0.0, ls="-", off=(0, 0.1), ha="center", style=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=MUTED,
                                 connectionstyle=style or f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha=ha, va="bottom",
                fontsize=FS_SMALL, color=MUTED)


def save(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax, t, (x, y, w, h) in [c for c in CHECK if c[0].figure is fig]:
        bb = t.get_window_extent(r).transformed(ax.transData.inverted())
        if bb.x0 < x + 0.05 or bb.x1 > x + w - 0.05 or bb.y0 < y + 0.03 or bb.y1 > y + h - 0.03:
            raise SystemExit(f"{name}: label overflows its box: {t.get_text()!r}")
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", pad_inches=0.02)
    plt.close(fig)


# ---------------- Figure 1: framework ----------------
fig, ax = canvas(9.6)
ax.text(0, 9.25, "Encoders, score transforms and thresholds are fitted on training-side data only; "
        "test data are only scored.", color=MUTED, fontsize=FS_SMALL)
y1, h1 = 7.3, 1.5
box(ax, COL[0], y1, COLW, h1, "Flow records\nUNSW-NB15,\nCICIDS2017", "data")
box(ax, COL[1], y1, COLW, h1, "10-s window\nstatistics (completed\nflows; held-out\nfamily removed)", "data")
box(ax, COL[2], y1, COLW, h1, "Boolean encoder\n5 quantile thresholds,\none-hot categories", "data")
box(ax, COL[3], y1, COLW, h1, "Continuous features\n(same records)", "data")
for i in (0, 1, 2):
    arrow(ax, (COL[i] + COLW, y1 + h1 / 2), (COL[i + 1], y1 + h1 / 2))
y2, h2 = 4.7, 1.4
box(ax, COL[0], y2, COLW, h2, "Multi-class TM", "tm")
box(ax, COL[1], y2, COLW, h2, "TM banks\n(one-vs-rest)", "tm")
box(ax, COL[2], y2, COLW, h2, "RF / XGBoost\non Boolean literals", "tree")
box(ax, COL[3], y2, COLW, h2, "RF / XGBoost\non continuous features", "tree")
for i in (0, 1, 2):            # Boolean literals feed the TMs and the Boolean trees
    arrow(ax, (COL[2] + COLW / 2, y1), (COL[i] + COLW / 2, y2 + h2))
arrow(ax, (COL[3] + COLW / 2, y1), (COL[3] + COLW / 2, y2 + h2))
y3, h3 = 1.9, 1.9
box(ax, COL[0], y3, COLW, h3, "Class-support scores\nclipped, unclipped,\nrange, zcal, Platt", "dec")
box(ax, COL[1], y3, COLW, h3, "Architecture\nsingle-stage, or\ntwo-stage with\nNormal gate", "dec")
box(ax, COL[2], y3, COLW, h3, "Rejection rule\nglobal, margin,\nclass-conditional;\nβ = 1, 5, 10%", "dec")
box(ax, COL[3], y3, COLW, h3, "Decision\nknown class\nor Unknown", "dec")
for i in range(4):
    arrow(ax, (COL[i] + COLW / 2, y2), (COL[0] + COLW / 2 + (i - 1.5) * 0.25, y3 + h3))
for i in (0, 1, 2):
    arrow(ax, (COL[i] + COLW, y3 + h3 / 2), (COL[i + 1], y3 + h3 / 2))
box(ax, 0, 0.1, UNITS, 1.2, "Selection on inner pseudo-unknown families only: configuration, training epoch, score, "
    "architecture and rule\n(criterion J at β = 5%; strict model-size budget including encoder and rejection state)",
    "grey", fs=FS_SMALL)
save(fig, "fig1_framework")

# ---------------- Figure 2: OpenSATM ----------------
fig, ax = canvas(6.4)
yA, h = 4.4, 1.5
box(ax, COL[0], yA, COLW, h, "Boolean record $x$", "data")
box(ax, COL[1], yA, COLW, h, "Normal bank\nscore $m_N(x)$", "tm")
box(ax, COL[2], yA, COLW, h, "Normal gate\n$m_N(x) > \\tau_B$ ?", "dec")
box(ax, COL[3], yA, COLW, h, "Normal\n(never rejected)", "grey", bold=True)
arrow(ax, (COL[0] + COLW, yA + h / 2), (COL[1], yA + h / 2))
arrow(ax, (COL[1] + COLW, yA + h / 2), (COL[2], yA + h / 2))
arrow(ax, (COL[2] + COLW, yA + h / 2), (COL[3], yA + h / 2), "yes", off=(0, 0.8))
yB = 2.2
box(ax, COL[2], yB, COLW, h, "Attack-family banks\n$m_k(x),\\ k \\in \\mathcal{A}\\setminus\\{u\\}$", "tm")
arrow(ax, (COL[2] + COLW / 2, yA), (COL[2] + COLW / 2, yB + h), "no", off=(0.15, -0.1), ha="left")
box(ax, COL[3], yB, COLW, h, "Rejection rule on\nfamily scores", "dec")
arrow(ax, (COL[2] + COLW, yB + h / 2), (COL[3], yB + h / 2))
yC, hC = 0.1, 1.2
wC = (COLW - 0.3) / 2
box(ax, COL[3], yC, wC, hC, "Known\nfamily", "grey", bold=True)
box(ax, COL[3] + wC + 0.3, yC, wC, hC, "Unknown", "grey", bold=True)
arrow(ax, (COL[3] + COLW * 0.3, yB), (COL[3] + wC / 2, yC + hC), "accept", off=(-0.12, -0.05), ha="right")
arrow(ax, (COL[3] + COLW * 0.7, yB), (COL[3] + wC * 1.5 + 0.3, yC + hC), "reject", off=(0.12, -0.05), ha="left")
ax.text(COL[0], 2.95, "$\\tau_B$: smallest threshold that admits at most\n"
        "$\\lfloor 1\\% \\cdot n_{atk} \\rfloor$ known validation attack records\n"
        "as Normal (ties stay on the attack side).\n\n"
        "A record admitted by the gate is labelled\n"
        "Normal and can never be rejected.", fontsize=FS_SMALL, color=MUTED, va="top", linespacing=1.35)
save(fig, "fig2_opensatm")

# ---------------- Figure 3: nested LOAFO ----------------
fig, ax = canvas(11.2)
ax.text(0, 10.85, "Outer fold $u$ (each attack family in turn is the held-out family $u$)", fontweight="bold",
        color=INK)
ax.add_patch(FancyBboxPatch((0.02, 6.55), UNITS - 0.04, 3.95, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="none", ec=LINE, lw=0.8, ls="--"))
ax.text(0.2, 10.05, "Inner loop: for every other family $v$, a model trained without $u$ and $v$; "
        "$v$ acts as pseudo-unknown", color=MUTED, fontsize=FS_SMALL)
yi, hi = 6.85, 2.85
box(ax, COL[0] + 0.15, yi, COLW - 0.15, hi, "Fit rows\nknown classes\n(no $u$, no $v$)", "data")
box(ax, COL[1], yi, COLW, hi, "Known validation\nrows, split into\ncal ½ and rep ½", "data")
box(ax, COL[2], yi, COLW, hi, "Pseudo-unknown $v$\nsplit into sel ½\nand rep ½\n(at least 30 rows)", "data")
box(ax, COL[3], yi, COLW - 0.15, hi, "Every candidate:\nthresholds on cal ½;\n$J$ = HM(recall on sel ½,\n"
    "known-attack F1\non cal ½), β = 5%", "dec")
for i in (0, 1, 2):
    arrow(ax, (COL[i] + COLW, yi + hi / 2), (COL[i + 1], yi + hi / 2))
ys, hs = 4.75, 1.3
box(ax, 0, ys, UNITS, hs, "Selection from inner runs only, per system and size budget: highest mean $J$ over inner "
    "families $v$\n(within 0.005 of the best: smaller pipeline); training epoch from {1, 2, 5, 10} by the same "
    "tolerance rule", "grey", fs=FS_SMALL)
arrow(ax, (COL[3] + COLW / 2, yi), (COL[3] + COLW / 2, ys + hs))
ax.text(0.2, 4.2, "Outer refit and single evaluation", color=MUTED, fontsize=FS_SMALL)
yo, ho = 0.1, 3.8
box(ax, COL[0], yo, COLW, ho, "Outer fit rows\nall known classes\n(no $u$);\n5 seeds", "data")
box(ax, COL[1], yo, COLW, ho, "Outer validation\n(known classes only):\ncalibrate thresholds\nat β = 1, 5, 10%;\n"
    "infeasible:\nreported fallback", "data")
box(ax, COL[2], yo, COLW, ho, "Outer test\nknown classes\nand family $u$\n(scored once)", "data")
box(ax, COL[3], yo, COLW, ho, "Report per family\nand seed: closed-set\nand known-attack F1,\nunknown recall,\n"
    "precision, F1, AUROC,\nAUPRC, rejection,\nsize, time", "grey")
arrow(ax, (COL[0] + COLW / 2, ys), (COL[0] + COLW / 2, yo + ho))
for i in (0, 1, 2):
    arrow(ax, (COL[i] + COLW, yo + ho / 2), (COL[i + 1], yo + ho / 2))
save(fig, "fig3_loafo")
print("wrote", sorted(p.name for p in OUT.iterdir()))
