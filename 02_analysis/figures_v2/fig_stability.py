"""
Fig 3 -- Bootstrap stability distillation.

(a) Selection frequency across ALL 2,636 candidate genes on a log rank axis.
    The old version plotted ranks 1-120 on a linear axis, which hid the shape of
    the decay entirely. On a log axis the "stability cliff" -- the narrow rank
    window over which selection frequency collapses from 50% to 10% -- becomes
    the visual point of the figure, and the 50/100/200 nested cut-points can be
    read against it.

(b) The top-20 genes as a lollipop chart. Direction is colour, direction
    consistency is marker fill (hollow = the bootstrap disagreed about the sign),
    and the median univariate C-index is annotated at the right so the reader can
    see that stability rank and univariate strength are not the same ordering.

Everything is computed from the frozen B4 stability table.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *

apply_style()

# ---------------------------------------------------------------- data
S = load_stability().sort_values("bspsd_rank").reset_index(drop=True)
rank = S.bspsd_rank.values.astype(float)
freq = S.selection_frequency.values.astype(float)
score = S.stability_score.values.astype(float)   # monotone; defines the ranking
N = len(S)

# The "cliff": the rank window over which the stability score -- the quantity the
# ranking is actually built on -- falls from 50% to 10%. stability_score is
# monotone in rank by construction, so the crossings are well defined.
def first_below(thr):
    return float(rank[np.argmax(score < thr)])

cliff_lo, cliff_hi = first_below(0.50), first_below(0.10)

CUTS = [50, 100, 200]
score_at = {c: float(S.loc[S.bspsd_rank == c, "stability_score"].iloc[0]) for c in CUTS}

# ---------------------------------------------------------------- layout
fig, axes = plt.subplots(1, 2, figsize=figsize("full", 0.42),
                         gridspec_kw=dict(width_ratios=[1.0, 1.12], wspace=0.42))
ax = axes[0]

# --- (a) decay curve -------------------------------------------------
ax.axvspan(cliff_lo, cliff_hi, color=HIGHLIGHT, alpha=0.14, lw=0, zorder=1)

# every gene's raw selection frequency (not monotone in rank), then the monotone
# stability score that the ranking is defined by
ax.plot(rank, freq, ".", ms=1.1, color="#B9B9B9", zorder=2, rasterized=True)
ax.plot(rank, score, color=INK, lw=1.15, zorder=4, solid_capstyle="round")

for c in CUTS:
    ax.axvline(c, color=BSPSD, ls=(0, (3, 2.5)), lw=0.75, zorder=3)
    ax.plot([c], [score_at[c]], "o", ms=3.8, mfc="white", mec=BSPSD,
            mew=1.1, zorder=6)
    ax.text(c, 1.015, f"{c}", ha="center", va="bottom",
            fontsize=6.4, color=BSPSD, fontweight="bold")

ax.set_xscale("log")
ax.set_xlim(1, N * 1.05)
ax.set_ylim(0, 1.0)
ax.set_xlabel("Stability rank (log scale)")
ax.set_ylabel("Bootstrap selection frequency (points)\nand stability score (line)")
ax.set_xticks([1, 10, 100, 1000])
ax.set_xticklabels(["1", "10", "100", "1,000"])
ax.plot([], [], ".", ms=4, color="#B9B9B9", label="selection frequency, per gene")
ax.plot([], [], color=INK, lw=1.15, label="stability score (rank tie-break)")
ax.legend(loc="upper right", fontsize=6.1, borderpad=0.2)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
hgrid(ax)

ax.text(np.sqrt(cliff_lo * cliff_hi), 0.035,
        f"stability cliff\nrank {cliff_lo:.0f}–{cliff_hi:.0f}",
        ha="center", va="bottom", fontsize=6.2, color="#8A6200",
        linespacing=1.25, zorder=7)
ax.text(0.03, 0.34,
        f"2,769 screened; {N:,} selected in ≥1 bootstrap\n"
        + "\n".join(f"rank {c}: {score_at[c]*100:.0f}%" for c in CUTS),
        transform=ax.transAxes, ha="left", va="top",
        fontsize=6.2, color="#6B6B6B", linespacing=1.5)
panel(ax, "a", dx=-0.20)

# --- (b) top-20 lollipop --------------------------------------------
ax2 = axes[1]
T = S.head(20).iloc[::-1].reset_index(drop=True)   # rank 20 at bottom -> 1 at top
y = np.arange(len(T))
CVAL_X = 1.28          # right edge of the aligned univariate-C column

for i, r in T.iterrows():
    col = RISK if r.dominant_direction == "risk" else PROTECTIVE
    solid = r.direction_consistency >= 0.95
    ax2.hlines(i, 0, r.selection_frequency, color=col, lw=1.1,
               alpha=0.75, zorder=2)
    ax2.plot([r.selection_frequency], [i], "o", ms=4.6, zorder=4,
             mfc=col if solid else "white", mec=col, mew=1.1)
    ax2.text(CVAL_X, i, f"{r.median_univariate_cindex:.3f}",
             va="center", ha="right", fontsize=5.9, color="#6B6B6B")

ax2.set_yticks(y)
ax2.set_yticklabels(T.gene_symbol, fontsize=6.2)
ax2.set_ylim(-0.75, len(T) - 0.30)
ax2.set_xlim(0, CVAL_X + 0.02)
ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax2.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
ax2.set_xlabel("Bootstrap selection frequency")
ax2.text(CVAL_X, len(T) - 0.28, "univariate C",
         ha="right", va="bottom", fontsize=6.0, color="#6B6B6B")
hgrid(ax2, axis="x")
ax2.tick_params(axis="y", length=0)
ax2.spines["left"].set_visible(False)

handles = [
    Line2D([], [], color=RISK, marker="o", ms=4.4, lw=1.1, label="hazardous"),
    Line2D([], [], color=PROTECTIVE, marker="o", ms=4.4, lw=1.1, label="protective"),
    Line2D([], [], color=NEUTRAL, marker="o", ms=4.4, lw=0, mfc="white",
           mec=NEUTRAL, mew=1.1, label="sign unstable (consistency < 0.95)"),
]
ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.46, -0.135),
           ncol=2, fontsize=5.9, handletextpad=0.4, labelspacing=0.28,
           columnspacing=1.2)
panel(ax2, "b", dx=-0.24)

fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.24)
save(fig, "Fig03_stability_distillation")

# ---------------------------------------------------------------- report
print(f"  genes                 {N}")
print(f"  cliff rank window     {cliff_lo:.0f} - {cliff_hi:.0f}"
      f"  (stability score 50% -> 10%)")
for c in CUTS:
    print(f"  stability score at rank {c:<4d} {score_at[c]:.4f}")
n_hollow = int((S.head(20).direction_consistency < 0.95).sum())
print(f"  top-20 with direction consistency < 0.95: {n_hollow}")
print(f"  top-20 direction mix: "
      f"{dict(S.head(20).dominant_direction.value_counts())}")
