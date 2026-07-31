"""
Fig 3b -- Bootstrap stability is not a re-labelling of univariate association.

Selection frequency (y) against median univariate C-index (x) for all 2,636
candidate genes, with the selected Soft-200 highlighted.

The honest reading, computed below and printed at run time: the two quantities
ARE positively correlated (Spearman rho ~ 0.61), so the figure does not claim
independence. What it shows is that the correlation is far from deterministic --
a large block of genes matches or beats the univariate strength of the weakest
selected gene yet is almost never selected, because their contribution is not
reproducible across bootstrap resamples once the other genes are competing for
the same signal. That block is the argument for multivariate stability selection
over univariate screening, and it is counted on the figure.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, pearsonr
from adjustText import adjust_text
from figstyle import *

apply_style()

# ---------------------------------------------------------------- data
S = load_stability().sort_values("bspsd_rank").reset_index(drop=True)
x = S.median_univariate_cindex.values
y = S.selection_frequency.values

sel = S.bspsd_rank.values <= 200
c_floor = float(x[sel].min())            # weakest univariate C among the selected
f_floor = float(y[sel].min())            # weakest selection freq among the selected

rho, p_rho = spearmanr(x, y)
r, p_r = pearsonr(x, y)

# genes that clear the univariate bar of the weakest selected gene but were NOT
# selected -- the population univariate screening would have kept and stability
# selection discards
missed = (~sel) & (x >= c_floor)
n_missed = int(missed.sum())
# ... and selected genes whose univariate C is below the median of all candidates
c_med_all = float(np.median(x))
n_weak_sel = int((sel & (x < c_med_all)).sum())

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=figsize("col", 0.9))

# quadrant showing the discarded-but-univariately-strong block
ax.add_patch(plt.Rectangle((c_floor, 0), x.max() * 1.02 - c_floor, f_floor,
                           facecolor=HIGHLIGHT, alpha=0.10, lw=0, zorder=1))

ax.plot(x[~sel], y[~sel], ".", ms=1.7, color="#BFBFBF", zorder=2,
        rasterized=True, label="not selected")

for lab, col in (("risk", RISK), ("protective", PROTECTIVE)):
    m = sel & (S.dominant_direction.values == lab)
    ax.plot(x[m], y[m], "o", ms=2.9, mfc=col, mec="white", mew=0.35,
            zorder=4, ls="none")

ax.axvline(c_floor, color=NEUTRAL, ls=(0, (3, 2.5)), lw=0.6, zorder=3)
ax.axhline(f_floor, color=NEUTRAL, ls=(0, (3, 2.5)), lw=0.6, zorder=3)

# --- label the top 10 by stability rank
texts = []
for _, rr in S.head(10).iterrows():
    texts.append(ax.text(rr.median_univariate_cindex, rr.selection_frequency,
                         rr.gene_symbol, fontsize=5.4, color=INK, zorder=6))
adjust_text(texts, ax=ax,
            arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.45),
            expand_points=(1.6, 1.9), expand_text=(1.3, 1.5),
            force_text=(0.5, 1.0), force_points=(0.3, 0.6),
            lim=400, only_move={"points": "y", "text": "xy"})

ax.set_xlabel("Median univariate C-index")
ax.set_ylabel("Bootstrap selection frequency")
ax.set_xlim(x.min() - 0.004, x.max() + 0.010)
ax.set_ylim(-0.03, 1.15)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
hgrid(ax)

ax.text(0.035, 0.975,
        f"Spearman $\\rho$ = {rho:.2f}\nPearson $r$ = {r:.2f}",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=6.6, color=INK, linespacing=1.4)

ax.annotate(
    f"{n_missed:,} genes match or beat the\nunivariate strength of the weakest\n"
    f"selected gene, yet are not selected",
    xy=(c_floor + 0.030, f_floor * 0.42),
    xytext=(0.985, 0.315), textcoords="axes fraction",
    ha="right", va="top", fontsize=5.9, color="#8A6200", linespacing=1.35,
    arrowprops=dict(arrowstyle="-|>", color="#8A6200", lw=0.6,
                    connectionstyle="arc3,rad=0.25", shrinkA=1, shrinkB=2),
)

handles = [
    Line2D([], [], ls="none", marker="o", ms=3.0, mfc=RISK, mec="white",
           mew=0.35, label="Soft-200, hazardous"),
    Line2D([], [], ls="none", marker="o", ms=3.0, mfc=PROTECTIVE, mec="white",
           mew=0.35, label="Soft-200, protective"),
    Line2D([], [], ls="none", marker=".", ms=4.0, color="#BFBFBF",
           label="not selected"),
]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.028, 0.845),
          fontsize=5.9, handletextpad=0.35, labelspacing=0.30)

fig.tight_layout()
save(fig, "Fig03b_stability_vs_univariate")

# ---------------------------------------------------------------- report
print(f"  Spearman rho = {rho:.4f}  (p = {p_rho:.2e})")
print(f"  Pearson  r   = {r:.4f}  (p = {p_r:.2e})")
print(f"  rho^2 = {rho**2:.3f}  -> {rho**2*100:.0f}% of rank variance shared")
print(f"  weakest selected gene: univariate C = {c_floor:.4f}, "
      f"selection freq = {f_floor:.4f}")
print(f"  genes >= that univariate C but NOT selected: {n_missed}")
print(f"  selected genes below the all-candidate median univariate C "
      f"({c_med_all:.4f}): {n_weak_sel}")
