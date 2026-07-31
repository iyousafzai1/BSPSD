"""
Fig S8 -- Coefficient magnitude against bootstrap reproducibility ("volcano").

x = median bootstrap coefficient (signed), y = selection frequency, colour =
dominant direction, marker area scaled by median univariate C-index.

The point of the figure is the shape: the genes with the LARGEST median
coefficients sit at the bottom of the plot. A gene can carry a big effect in the
resamples where it is chosen and still be chosen in under 1% of them. Effect size
and reproducibility are close to orthogonal here, which is exactly why the
signature is defined by selection frequency and not by coefficient magnitude.

Note on the "200-gene boundary": the nested models are cut on stability_score,
not on selection_frequency, and the two orderings are not identical. The
horizontal line is therefore drawn at the LOWEST selection frequency among the
selected 200, and the number of unselected genes lying above it is printed on
the figure rather than hidden.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from adjustText import adjust_text
from figstyle import *

apply_style()

# ---------------------------------------------------------------- data
S = load_stability().sort_values("bspsd_rank").reset_index(drop=True)
sel = (S.bspsd_rank.values <= 200)
coef = S.median_coefficient.values
freq = S.selection_frequency.values
cidx = S.median_univariate_cindex.values

f_bound = float(freq[sel].min())
n_above_unsel = int(((~sel) & (freq > f_bound)).sum())

# marker area from univariate C, on a visible but honest range
cmin, cmax = cidx.min(), cidx.max()
size = 2.0 + 26.0 * ((cidx - cmin) / (cmax - cmin)) ** 2.0

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=figsize("col", 0.9))

ax.axvline(0, color=NEUTRAL, lw=0.6, zorder=2)
ax.axhline(f_bound, color=INK, ls=(0, (4, 3)), lw=0.7, zorder=3)

for lab, col in (("protective", PROTECTIVE), ("risk", RISK)):
    m = (S.dominant_direction.values == lab)
    ax.scatter(coef[m & ~sel], freq[m & ~sel], s=size[m & ~sel],
               c=col, alpha=0.22, linewidths=0, zorder=4, rasterized=True)
    ax.scatter(coef[m & sel], freq[m & sel], s=size[m & sel],
               c=col, alpha=0.95, edgecolors="white", linewidths=0.3, zorder=5)

# --- label the most stable genes plus the biggest-coefficient outliers
lab_idx = list(S.head(8).index)
big = S.reindex(np.argsort(-np.abs(coef))).head(4).index
lab_idx += [i for i in big if i not in lab_idx]

texts = []
for i in lab_idx:
    rr = S.loc[i]
    texts.append(ax.text(rr.median_coefficient, rr.selection_frequency,
                         rr.gene_symbol, fontsize=5.3, color=INK, zorder=8))
adjust_text(texts, ax=ax,
            arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.45),
            expand_points=(1.6, 1.9), expand_text=(1.3, 1.5),
            force_text=(0.5, 1.0), lim=400,
            only_move={"points": "y", "text": "xy"})

ax.set_xlabel("Median bootstrap coefficient")
ax.set_ylabel("Bootstrap selection frequency")
ax.set_xlim(coef.min() * 1.18, coef.max() * 1.22)
ax.set_ylim(-0.03, 1.10)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
hgrid(ax)

ax.text(coef.max() * 1.20, f_bound - 0.020,
        f"Soft-200 boundary ({f_bound*100:.0f}%)\n"
        f"{n_above_unsel} unselected genes lie above it",
        ha="right", va="top", fontsize=5.7, color="#5A5A5A",
        linespacing=1.3)

biggest = ", ".join(S.reindex(np.argsort(-np.abs(coef))).head(3).gene_symbol)
ax.text(coef.max() * 1.20, 0.845,
        f"the three largest coefficients\n({biggest})\n"
        f"are reproduced in < 3% of resamples",
        ha="right", va="center", fontsize=5.8, color="#6B6B6B",
        linespacing=1.35)

handles = [
    Line2D([], [], ls="none", marker="o", ms=3.2, mfc=RISK, mec="white",
           mew=0.3, label="hazardous"),
    Line2D([], [], ls="none", marker="o", ms=3.2, mfc=PROTECTIVE, mec="white",
           mew=0.3, label="protective"),
    Line2D([], [], ls="none", marker="o", ms=2.0, mfc=NEUTRAL, mec="none",
           label=f"univariate C {cmin:.2f}"),
    Line2D([], [], ls="none", marker="o", ms=5.0, mfc=NEUTRAL, mec="none",
           label=f"univariate C {cmax:.2f}"),
]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.015, 1.005),
          ncol=2, fontsize=5.8, handletextpad=0.4, labelspacing=0.32,
          columnspacing=1.0)

fig.tight_layout()
save(fig, "FigS08_coefficient_volcano")

# ---------------------------------------------------------------- report
from scipy.stats import spearmanr
rho_all, _ = spearmanr(np.abs(coef), freq)
rho_sel, _ = spearmanr(np.abs(coef[sel]), freq[sel])
print(f"  |coef| vs selection frequency, all 2,636 genes: rho = {rho_all:+.3f}")
print(f"  |coef| vs selection frequency, Soft-200 only  : rho = {rho_sel:+.3f}")
print(f"  boundary selection frequency (min of Soft-200): {f_bound:.4f}")
print(f"  unselected genes above that frequency          : {n_above_unsel}")
top = S.reindex(np.argsort(-np.abs(coef))).head(3)
for _, rr in top.iterrows():
    print(f"  largest |coef|: {rr.gene_symbol:<9s} coef {rr.median_coefficient:+.4f} "
          f"selected in {rr.selection_frequency*100:.2f}% of resamples "
          f"(rank {int(rr.bspsd_rank)})")
