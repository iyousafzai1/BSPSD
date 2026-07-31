"""
Graphical abstract (CBC / Elsevier). Landscape, ~2.6:1 (>= 531 x 1328 px,
readable at 5 x 13 cm). Vector PDF, so resolution-independent. Not GenAI:
a programmatic schematic of the paper's message.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figstyle import (apply_style, save, INK, NEUTRAL, PROTECTIVE, BSPSD,
                      HIGHLIGHT, RISK)

apply_style()

fig, ax = plt.subplots(figsize=(10.4, 4.0))
ax.set_xlim(0, 104); ax.set_ylim(0, 40)
ax.axis("off")

ax.text(52, 38.2, "Change only how the survival endpoint is defined",
        ha="center", va="center", fontsize=13, fontweight="bold", color=INK)


def box(x, y, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.4,rounding_size=1.2",
                 linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=2))


def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                 mutation_scale=16, lw=1.6, color=NEUTRAL, zorder=1))


# --- Zone A: fixed inputs ---
box(1.5, 12, 24, 15, "#EEEEEE", NEUTRAL)
ax.text(13.5, 23.5, "Same 398 TCGA-LUAD\npatients", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=INK)
ax.text(13.5, 16.6, "same expression matrix,\ncandidate genes and pipeline",
        ha="center", va="center", fontsize=8.6, color="#555555")

arrow(26.5, 33.5, 19.5)

# --- Zone B: two endpoint-specific signatures ---
box(34, 21.5, 34, 12.5, "#EAF2F8", PROTECTIVE)
ax.text(51, 31.0, "One-year mortality", ha="center", va="center",
        fontsize=10, fontweight="bold", color=PROTECTIVE)
ax.text(51, 25.2, "immune / antigen presentation", ha="center", va="center",
        fontsize=9, color=INK)

box(34, 6.0, 34, 12.5, "#EAF6EE", BSPSD)
ax.text(51, 15.5, "Overall survival", ha="center", va="center",
        fontsize=10, fontweight="bold", color=BSPSD)
ax.text(51, 9.7, "mitotic / glycolytic", ha="center", va="center",
        fontsize=9, color=INK)

ax.text(51, 1.8, "200-gene panels: 114 shared · pathway overlap 25%",
        ha="center", va="center", fontsize=8.8, color="#444444")

arrow(69, 76, 20)

# --- Zone C: apparent-performance consequence ---
box(77, 12, 25.5, 16, "#FDF3E3", HIGHLIGHT)
ax.text(89.7, 24.6, "Apparent C-index", ha="center", va="center",
        fontsize=10, fontweight="bold", color=INK)
ax.text(89.7, 20.3, "shifts by up to", ha="center", va="center",
        fontsize=9, color="#555555")
ax.text(89.7, 16.0, "0.193", ha="center", va="center",
        fontsize=20, fontweight="bold", color=RISK)
ax.text(89.7, 9.2, "when the validation endpoint is\nreconstructed "
        "(model unchanged)", ha="center", va="center",
        fontsize=7.8, color="#555555")

fig.tight_layout(pad=0.4)
save(fig, "Fig_graphical_abstract")
print("  saved Fig_graphical_abstract")
