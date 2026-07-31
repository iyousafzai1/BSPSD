"""
Supplementary -- controlled gene-masking experiment.

Tests the paper's own coverage hypothesis rather than asserting it. Within each
high-coverage cohort we delete exactly the signature genes that a given
low-coverage platform cannot measure, holding patients, endpoint, biology and
platform fixed, and re-score the frozen model.

The result is NEGATIVE: coverage does not explain the low-coverage cohorts'
behaviour. The figure is drawn to make that legible rather than to bury it.
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from figstyle import *

apply_style()

M = pd.read_csv(f"{TAB}/coverage_masking_experiment_OS.csv")
C = pd.read_csv(f"{TAB}/coverage_threshold_curve_OS.csv")
M = M[M.mask_source != "NONE_baseline"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize("full", 0.40))

# ---- (a) threshold curve -----------------------------------------------------
g = C.groupby("target_pct_of_200").agg(
    c=("mean_cindex", "mean"), lo=("p2.5", "mean"), hi=("p97.5", "mean")).reset_index()
g = g[g.target_pct_of_200 <= 100].sort_values("target_pct_of_200")
a1.fill_between(g.target_pct_of_200, g.lo, g.hi, color=BSPSD, alpha=0.15, lw=0)
a1.plot(g.target_pct_of_200, g.c, "o-", color=BSPSD, ms=4, lw=1.4, zorder=3)

base = float(g.loc[g.target_pct_of_200 == 100, "c"].iloc[0])
a1.axhline(base, color=NEUTRAL, ls=(0, (4, 3)), lw=0.8, zorder=1)
a1.text(55, base + 0.0012, "full coverage", fontsize=6.4, color=NEUTRAL, va="bottom")

# mark where the real low-coverage platforms sit
for src, x in M.groupby("mask_source").pct_retained_of_200.mean().items():
    a1.axvline(x, color=RISK, lw=0.7, alpha=0.55, zorder=1)
    a1.text(x, g.c.min() - 0.0035, src.replace("GSE", ""), rotation=90,
            fontsize=5.6, color=RISK, ha="center", va="top")

a1.set_xlabel("Signature genes retained (%)")
a1.set_ylabel("Mean C-index (7 high-coverage cohorts)")
a1.set_xlim(49, 103)
hgrid(a1)
panel(a1, "a")
a1.text(0.02, 0.06, f"60% of the signature still gives {g.c.min():.3f}\nvs {base:.3f} at full coverage",
        transform=a1.transAxes, fontsize=6.6, color=INK, va="bottom")

# ---- (b) real missingness pattern vs random removal of the same size ---------
lim = max(M.delta_vs_baseline.abs().max(), (M.rand_mean_cindex - M.cindex + M.delta_vs_baseline).abs().max()) * 1.25
rand_delta = M.rand_mean_cindex - (M.cindex - M.delta_vs_baseline)
a2.scatter(rand_delta, M.delta_vs_baseline, s=26, color=RISK, alpha=0.75,
           edgecolor="white", linewidth=0.5, zorder=3)
a2.plot([-lim, lim], [-lim, lim], color=NEUTRAL, ls=(0, (4, 3)), lw=0.8, zorder=1)
a2.axhline(0, color="#BBBBBB", lw=0.6, zorder=1)
a2.axvline(0, color="#BBBBBB", lw=0.6, zorder=1)
a2.set_xlabel("$\\Delta$C from random removal of equal size")
a2.set_ylabel("$\\Delta$C from the real missingness pattern")
a2.set_xlim(-lim, lim); a2.set_ylim(-lim, lim)
a2.set_aspect("equal")
hgrid(a2)
panel(a2, "b")
a2.text(0.03, 0.95, "points above the diagonal:\nreal pattern less damaging\nthan random",
        transform=a2.transAxes, fontsize=6.4, color="#6B6B6B", va="top")

fig.tight_layout()
save(fig, "FigS10_coverage_masking")

print(f"  pairs {len(M)}   mean real dC {M.delta_vs_baseline.mean():+.4f}")
print(f"  mean (real - random)         {M.real_vs_rand_delta.mean():+.4f}")
print(f"  C at 60% retention {g.c.min():.4f} vs {base:.4f} at 100%")
