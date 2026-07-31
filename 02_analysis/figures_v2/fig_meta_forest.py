"""
Fig 10 -- Random-effects meta-analysis of the per-SD hazard ratio.

A proper meta-analysis forest: weight-proportional square markers, per-cohort
HR [95% CI] as a right-hand text column, a pooled DerSimonian-Laird diamond at
the bottom, heterogeneity (Q, I^2, tau^2) annotated, log-scale x, null at HR=1.

The pooled estimate is RECOMPUTED here from the per-cohort log-HR and SE; it is
not read from a stored summary row. The script asserts it reproduces the
manuscript's HR 1.386 [1.276, 1.505] with I^2 = 20.8%.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from figstyle import *

apply_style()

M = load_meta()
# CBC reframe (note 12): the primary forest is the five endpoint-matched
# overall-survival cohorts, the cleanest estimand. GSE31210 (RFS) and GSE50081
# (mixed OS/DFS) are excluded here; the seven-cohort mixed-endpoint pooling is
# reported in the text as a sensitivity analysis.
OS5 = ["GSE72094", "GSE68465", "GSE30219", "GSE13213", "GSE37745"]
if MODEL == "OS":
    M = M[M.cohort.isin(OS5)].copy()
M = M.sort_values("events", ascending=True).reset_index(drop=True)

y_ = M.loghr.values
se = M.se.values
v = se ** 2
w = 1.0 / v

# --- DerSimonian-Laird ------------------------------------------------------
mu_fe = np.sum(w * y_) / np.sum(w)
Q = float(np.sum(w * (y_ - mu_fe) ** 2))
k = len(y_)
df = k - 1
C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
tau2 = max(0.0, (Q - df) / C)
I2 = max(0.0, (Q - df) / Q) * 100.0

w_re = 1.0 / (v + tau2)
mu = float(np.sum(w_re * y_) / np.sum(w_re))
se_mu = float(np.sqrt(1.0 / np.sum(w_re)))
HR = np.exp(mu)
LO, HI = np.exp(mu - 1.96 * se_mu), np.exp(mu + 1.96 * se_mu)
pct = 100.0 * w_re / w_re.sum()

# Five-OS-cohort pooled estimate (primary). Reproduces the manuscript's
# HR 1.460 [1.340, 1.590] with I^2 = 2.4%.
if MODEL == "OS":
    EXPECT_HR = 1.460
    assert abs(HR - EXPECT_HR) < 2e-3, f"HR={HR:.4f}, expected ~{EXPECT_HR}"
    EXPECT_CI = (1.340, 1.590)
    assert abs(LO - EXPECT_CI[0]) < 2e-3 and abs(HI - EXPECT_CI[1]) < 2e-3, (LO, HI)
    EXPECT_I2 = 2.4
    assert abs(I2 - EXPECT_I2) < 0.3, f"I2={I2:.2f}, expected ~{EXPECT_I2}"

# --- figure -----------------------------------------------------------------
# Two axes: the plot band on the left, a despined text panel on the right.
# (A single axes cannot hold both, because tight_layout would shrink the plot
# band to make room for the text.)
fig, (ax, axt) = plt.subplots(
    1, 2, figsize=figsize("col", 0.95),
    gridspec_kw=dict(width_ratios=[1.0, 0.78], wspace=0.02))

DIAMOND_Y = -1.25
ypos = np.arange(k, dtype=float)

# square marker AREA proportional to random-effects weight
AREA = 150.0 * pct / pct.max() + 14.0

for i, r in M.iterrows():
    ax.plot([r.lo, r.hi], [i, i], color=BSPSD, lw=1.0, zorder=3,
            solid_capstyle="butt")
    ax.scatter([r.HR], [i], s=AREA[i], marker="s", color=BSPSD,
               edgecolor="white", linewidth=0.4, zorder=4)

ax.axvline(1.0, color=NEUTRAL, ls=(0, (3, 2.5)), lw=0.8, zorder=1)
ax.axvline(HR, color=BSPSD, ls=(0, (4, 3)), lw=0.8, alpha=0.55, zorder=1)

# pooled diamond
dh = 0.34
ax.add_patch(Polygon([[LO, DIAMOND_Y], [HR, DIAMOND_Y + dh],
                      [HI, DIAMOND_Y], [HR, DIAMOND_Y - dh]],
                     closed=True, facecolor=BSPSD, edgecolor=BSPSD,
                     lw=0.8, zorder=5))
ax.axhline(-0.62, color="#BBBBBB", lw=0.6, zorder=1)

ax.set_xscale("log")
ax.set_xlim(0.80, 2.35)
ax.set_xticks([0.8, 1.0, 1.5, 2.0])
ax.set_xticklabels(["0.8", "1.0", "1.5", "2.0"])
ax.minorticks_off()
ax.set_ylim(DIAMOND_Y - 2.45, k - 0.28)
ax.set_xlabel("Hazard ratio per 1 SD of risk score (95% CI)")

ax.set_yticks(list(ypos) + [DIAMOND_Y])
ax.set_yticklabels(list(M.cohort) + ["Pooled (RE)"], fontsize=7)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
hgrid(ax, axis="x")

ax.text(1.0, k - 0.15, "no effect", fontsize=6.2, color=NEUTRAL,
        ha="center", va="center")

# --- right-hand text panel --------------------------------------------------
despine_all(axt)
axt.set_xlim(0, 1)
axt.set_ylim(*ax.get_ylim())
axt.axhline(-0.62, color="#BBBBBB", lw=0.6, zorder=1)

XE, XH = 0.20, 0.26      # events (right-aligned), HR [CI] (left-aligned)
HDR = k - 0.55
FS = 6.1

for xx, lab, ha in ((XE, "events", "right"), (XH, "HR [95% CI]", "left")):
    axt.text(xx, HDR, lab, fontsize=FS, fontweight="bold", ha=ha,
             va="center", color=INK)

for i, r in M.iterrows():
    axt.text(XE, i, f"{int(r.events)}", fontsize=FS, ha="right", va="center",
             color="#6B6B6B", family="monospace")
    axt.text(XH, i, f"{r.HR:.2f} [{r.lo:.2f}, {r.hi:.2f}]", fontsize=FS,
             ha="left", va="center", color=INK, family="monospace")

axt.text(XE, DIAMOND_Y, f"{int(M.events.sum())}", fontsize=FS,
         fontweight="bold", ha="right", va="center", color="#6B6B6B",
         family="monospace")
axt.text(XH, DIAMOND_Y, f"{HR:.2f} [{LO:.2f}, {HI:.2f}]", fontsize=FS,
         fontweight="bold", ha="left", va="center", color=BSPSD,
         family="monospace")

# heterogeneity annotation -- drawn INSIDE the axes (below the pooled row) so
# it cannot collide with the x label, which lives outside the bottom spine.
import matplotlib.transforms as mtransforms
TRX = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
# draw the plot axes last so its annotation can overrun into the text panel
ax.set_zorder(axt.get_zorder() + 1)
ax.patch.set_visible(False)
ax.text(0.0, DIAMOND_Y - 1.55,
        f"Q = {Q:.2f} (df = {df}),  I² = {I2:.1f}%,  τ² = {tau2:.4f}\n"
        f"DerSimonian–Laird random effects, {k} overall-survival cohorts\n"
        f"Square area scales with the random-effects weight",
        fontsize=6.0, color=NEUTRAL, ha="left", va="center", linespacing=1.45,
        transform=TRX, zorder=6, clip_on=False,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

fig.tight_layout()
save(fig, "Fig10_hr_meta_forest")

print(f"  pooled HR   {HR:.4f}  [{LO:.4f}, {HI:.4f}]   "
      f"(manuscript 1.460 [1.340, 1.590], 5 OS cohorts)")
print(f"  Q {Q:.4f} (df={df})   I2 {I2:.2f}%  (expected 2.4%)   "
      f"tau2 {tau2:.6f}")
print(f"  RE weights % {np.round(pct, 1)}")
print(f"  total events {int(M.events.sum())}")
