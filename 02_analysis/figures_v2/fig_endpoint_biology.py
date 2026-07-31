"""
NEW Fig (CBC) -- Endpoint definition reshapes signature composition and pathway
enrichment. The paper's central biological result, in one 4-panel figure.

All values are the frozen results reported in the manuscript:
  gene membership : 200 one-year, 200 OS, 114 shared        -> Jaccard 0.40
  directions      : among 114 shared, 93 same / 21 reversed -> signed Jaccard 0.30
  top-50 themes   : immune 17->2, proliferation 5->18
  enrichment sets : 218 one-year, 515 OS, 145 shared        -> Jaccard 0.25
Nothing here is recomputed from data; it is a presentation of stated results.
"""
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (apply_style, save, figsize, INK, NEUTRAL, LIGHT,
                      BSPSD, PROTECTIVE, ACCENT, RISK, HIGHLIGHT)

apply_style()

C_1YR = PROTECTIVE      # one-year-mortality panel (immune-leaning)
C_OS  = BSPSD           # overall-survival panel (proliferation-leaning)
C_SH  = "#BDBDBD"       # shared

fig, axes = plt.subplots(2, 2, figsize=figsize("full", 0.62))
(axA, axB), (axC, axD) = axes


def linear_venn(ax, a_only, shared, b_only, ca, cb, la, lb, jacc, title):
    """Horizontal proportional overlap bar: [A-only | shared | B-only]."""
    total = a_only + shared + b_only
    xs = np.array([0, a_only, a_only + shared]) / total
    ws = np.array([a_only, shared, b_only]) / total
    cols = [ca, C_SH, cb]
    for x, w, c in zip(xs, ws, cols):
        ax.barh(0, w, left=x, height=0.5, color=c, edgecolor="white", lw=1.0)
    ax.text(xs[0] + ws[0] / 2, 0, f"{a_only}", ha="center", va="center",
            color="white", fontsize=8, fontweight="bold")
    ax.text(xs[1] + ws[1] / 2, 0, f"{shared}", ha="center", va="center",
            color=INK, fontsize=8.5, fontweight="bold")
    ax.text(xs[2] + ws[2] / 2, 0, f"{b_only}", ha="center", va="center",
            color="white", fontsize=8, fontweight="bold")
    ax.text(xs[0] + ws[0] / 2, 0.42, la, ha="center", va="bottom",
            color=ca, fontsize=7)
    ax.text(xs[2] + ws[2] / 2, 0.42, lb, ha="center", va="bottom",
            color=cb, fontsize=7)
    ax.text(0.5, -0.62, f"shared = {shared}   (Jaccard = {jacc})",
            ha="center", va="top", color=INK, fontsize=7.2, transform=ax.transData)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.9, 0.8)
    ax.axis("off")
    ax.set_title(title, fontsize=8.2, loc="left", fontweight="bold", color=INK)


# ---- A: gene-membership overlap ----
linear_venn(axA, 86, 114, 86, C_1YR, C_OS,
            "one-year\nonly", "overall-survival\nonly", "0.40",
            "A  Gene membership (200-gene panels)")

# ---- B: directional agreement among the 114 shared genes ----
same, rev = 93, 21
axB.barh(0, same, height=0.5, color=C_OS, edgecolor="white", lw=1.0)
axB.barh(0, rev, left=same, height=0.5, color=RISK, edgecolor="white", lw=1.0)
axB.text(same / 2, 0, f"{same} same direction", ha="center", va="center",
         color="white", fontsize=8, fontweight="bold")
axB.text(same + rev / 2, 0, f"{rev}\nreversed", ha="center", va="center",
         color="white", fontsize=7, fontweight="bold")
axB.text(0.5 * (same + rev), -0.62, "among 114 shared genes   (signed-set Jaccard = 0.30)",
         ha="center", va="top", color=INK, fontsize=7.2)
axB.set_xlim(-1, same + rev + 1)
axB.set_ylim(-0.9, 0.8)
axB.axis("off")
axB.set_title("B  Direction of shared genes", fontsize=8.2, loc="left",
              fontweight="bold", color=INK)

# ---- C: theme shift among top-50 enriched sets ----
groups = ["Immune /\nantigen presentation", "Mitotic /\nproliferation"]
one_yr = [17, 5]
os_ = [2, 18]
y = np.arange(len(groups))
h = 0.36
axC.barh(y + h / 2, one_yr, height=h, color=C_1YR, label="one-year mortality")
axC.barh(y - h / 2, os_, height=h, color=C_OS, label="overall survival")
for yi, v in zip(y + h / 2, one_yr):
    axC.text(v + 0.4, yi, str(v), va="center", fontsize=7.5, color=INK)
for yi, v in zip(y - h / 2, os_):
    axC.text(v + 0.4, yi, str(v), va="center", fontsize=7.5, color=INK)
axC.set_yticks(y)
axC.set_yticklabels(groups, fontsize=7.2)
axC.set_xlim(0, 21)
axC.set_xlabel("Sets among the 50 most significant", fontsize=7.2)
axC.legend(fontsize=6.4, loc="lower right", frameon=False)
axC.spines[["top", "right", "left"]].set_visible(False)
axC.tick_params(axis="y", length=0)
axC.set_title("C  Enriched-theme shift (top 50)", fontsize=8.2, loc="left",
              fontweight="bold", color=INK)

# ---- D: enrichment-profile overlap ----
linear_venn(axD, 73, 145, 370, C_1YR, C_OS,
            "one-year\nonly (218)", "overall-survival\nonly (515)", "0.25",
            "D  Enriched gene sets (FDR < 0.05)")

fig.tight_layout(h_pad=1.8, w_pad=1.5)
save(fig, "Fig_endpoint_biology")
print("  saved Fig_endpoint_biology")
