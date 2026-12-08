"""
Phase 6: figures drawn only from saved JSON, so the repository copy of the
outputs regenerates them exactly.
"""
import numpy as np

def draw_score_hist(data, path):
    """data: {"title", "panels": [{"title", "bins", "groups": {name: density}}]}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, p in zip(axs.ravel(), data["panels"]):
        for (k, dens), col in zip(p["groups"].items(), ["#3b6fb6", "#c9822b", "#b03a48"]):
            ax.stairs(np.asarray(dens), np.asarray(p["bins"]), lw=1.6, color=col, label=k.replace("_", " "))
        ax.set_title(p["title"], fontsize=10)
        ax.set_yscale("log")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(data["title"])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
