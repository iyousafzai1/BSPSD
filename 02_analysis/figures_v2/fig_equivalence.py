"""
Fig 6 -- Soft-BSPSD-200 versus the L2-Cox reference, paired per cohort.

This figure exists to show EQUIVALENCE, not a win. Two panels:

  (a) the paired values, so the reader sees which model is higher where;
  (b) the paired difference delta-C = BSPSD - L2-Cox with the bootstrap
      interval, zero line emphasised.

Neither model dominates: the sign of delta-C flips across the four cohorts and
the mean delta is -0.015, i.e. slightly in the reference's favour. Nothing in
the figure is coloured or ordered to suggest otherwise -- in particular the
bars are NOT coloured win/loss, and the mean line is drawn NEUTRAL.

The bootstrap CI in the source table is the CI of the BSPSD C-index, not of the
difference; the interval on delta is therefore drawn as the BSPSD CI shifted by
the (fixed) reference value, and labelled as such rather than implied to be a
CI of the paired difference.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *

apply_style()

E = pd.read_csv(f"{TAB}/equivalence_bootstrap_vs_oldcox_OS.csv" if MODEL=="OS" else f"{TAB}/equivalence_bootstrap_vs_oldcox.csv")
E["delta"] = E.cindex - E.old
E["dlo"] = E.lo - E.old
E["dhi"] = E.hi - E.old
E = E.sort_values("delta").reset_index(drop=True)
MEAN_D = float(E.delta.mean())

fig, (axa, axb) = plt.subplots(1, 2, figsize=figsize("full", 0.34))
y = np.arange(len(E))

# ---------------------------------------------------------------- panel (a)
for i, r in E.iterrows():
    axa.plot([r.old, r.cindex], [i, i], color=NEUTRAL, lw=1.0, alpha=0.45,
             zorder=2, solid_capstyle="round")
    axa.plot([r.lo, r.hi], [i, i], color=BSPSD, lw=1.1, alpha=0.55, zorder=3,
             solid_capstyle="butt")
    axa.scatter([r.old], [i], s=36, color=REFERENCE, zorder=4,
                edgecolor="white", lw=0.4)
    axa.scatter([r.cindex], [i], s=38, color=BSPSD, zorder=5,
                edgecolor="white", lw=0.4)

axa.axvline(0.5, color=NEUTRAL, ls=(0, (3, 2.5)), lw=0.8, zorder=1)
axa.set_yticks(y)
axa.set_yticklabels(E.cohort, fontsize=7)
axa.set_xlim(0.42, 0.78)
axa.set_ylim(-1.30, len(E) - 0.4)
axa.set_xlabel("Harrell's C-index")
axa.tick_params(axis="y", length=0)
axa.spines["left"].set_visible(False)
hgrid(axa, axis="x")
panel(axa, "a", dx=-0.30)

axa.legend(handles=[
    Line2D([], [], marker="o", ls="none", color=BSPSD, ms=4.5,
           label="Soft-BSPSD-200"),
    Line2D([], [], marker="o", ls="none", color=REFERENCE, ms=4.5,
           label="L2-Cox reference"),
], loc="lower left", bbox_to_anchor=(-0.02, 1.00), fontsize=6.6,
    ncol=2, handletextpad=0.4, columnspacing=1.2)

axa.text(0.425, -1.05, "bar = bootstrap CI of the Soft-BSPSD-200 C-index",
         fontsize=6.0, color="#6B6B6B", ha="left", va="center")

# ---------------------------------------------------------------- panel (b)
for i, r in E.iterrows():
    axb.plot([r.dlo, r.dhi], [i, i], color=NEUTRAL, lw=1.1, alpha=0.55,
             zorder=3, solid_capstyle="butt")
    axb.scatter([r.delta], [i], s=42, color=REFERENCE, zorder=5,
                edgecolor="white", lw=0.4)
    axb.text(r.delta, i + 0.30, f"{r.delta:+.3f}", fontsize=6.3, ha="center",
             va="bottom", color=INK)

axb.axvline(0.0, color=INK, lw=1.0, zorder=2)
axb.axvline(MEAN_D, color=NEUTRAL, ls=(0, (4, 3)), lw=0.9, zorder=1)

axb.set_yticks(y)
axb.set_yticklabels([])
axb.set_xlim(-0.20, 0.16)
axb.set_ylim(-1.30, len(E) - 0.4)
axb.set_xlabel("ΔC  (Soft-BSPSD-200 − L2-Cox)")
axb.tick_params(axis="y", length=0)
axb.spines["left"].set_visible(False)
hgrid(axb, axis="x")
panel(axb, "b", dx=-0.10)

axb.text(0.0, len(E) - 0.55, "no difference", fontsize=6.2, color=INK,
         ha="center", va="center")
axb.text(MEAN_D - 0.006, -0.60, f"mean {MEAN_D:+.3f}", fontsize=6.2,
         color=NEUTRAL, ha="right", va="center")
axb.text(-0.198, -1.05,
         "ΔC changes sign across cohorts: neither model dominates.",
         fontsize=6.0, color="#6B6B6B", ha="left", va="center")

fig.tight_layout()
save(fig, "Fig06_equivalence_vs_reference")

print("  cohort     BSPSD    L2-Cox   deltaC    BSPSD CI contains L2-Cox?")
for _, r in E.iloc[::-1].iterrows():
    print(f"  {r.cohort:9s} {r.cindex:.4f}  {r.old:.4f}  {r.delta:+.4f}  "
          f"{'yes' if r['within'] else 'no '}  (CI {r.lo:.4f}-{r.hi:.4f})")
print(f"  mean deltaC = {MEAN_D:+.4f}   (manuscript -0.015)")
print(f"  sign split: {int((E.delta > 0).sum())} favour BSPSD, "
      f"{int((E.delta < 0).sum())} favour L2-Cox")
