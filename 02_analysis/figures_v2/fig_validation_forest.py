"""
Fig 4 -- External validation forest, Soft-BSPSD-200, 11 cohorts, two tiers.

Marker AREA is proportional to event count (information content). The
high-coverage tier is drawn solid; the low-coverage supplementary tier is drawn
at 0.45 alpha and separated by a rule + tier label, so a reader cannot mistake
the lowest-coverage cohort for a primary result.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from figstyle import *

apply_style()

V = load_validation()
V["tier2"] = np.where(V.cohort.isin(HIGH_COV), "high", "low")

hi = V[V.tier2 == "high"].sort_values("cindex", ascending=False).reset_index(drop=True)
lo = V[V.tier2 == "low"].sort_values("cindex", ascending=False).reset_index(drop=True)

MEAN7 = float(hi.cindex.mean())

# y layout: low tier at the bottom, a gap, then the high tier
rows = []
for _, r in lo[::-1].iterrows():
    rows.append((r, "low"))
GAP = 1.15
for _, r in hi[::-1].iterrows():
    rows.append((r, "high"))

ypos = []
y = 0.0
for i, (_, t) in enumerate(rows):
    if i > 0 and rows[i - 1][1] == "low" and t == "high":
        y += GAP
    ypos.append(y)
    y += 1.0
ypos = np.array(ypos)
SEP = (ypos[len(lo) - 1] + ypos[len(lo)]) / 2.0

fig, ax = plt.subplots(figsize=figsize("col", 1.02))

# marker AREA proportional to events
ev = np.array([r["events"] for r, _ in rows], dtype=float)
AREA = 105.0 * ev / ev.max() + 12.0

for (r, t), yy, a in zip(rows, ypos, AREA):
    al = TIER_ALPHA[t]
    ax.plot([r.ci_low, r.ci_high], [yy, yy], color=BSPSD, lw=1.15,
            alpha=al, solid_capstyle="butt", zorder=3)
    ax.scatter([r.cindex], [yy], s=a, color=BSPSD, alpha=al,
               edgecolor="white", linewidth=0.5, zorder=4)

# reference lines
ax.axvline(0.5, color=NEUTRAL, ls=(0, (3, 2.5)), lw=0.8, zorder=1)
ax.axvline(MEAN7, color=BSPSD, ls=(0, (4, 3)), lw=0.9, zorder=2)

# tier separator
ax.axhline(SEP, color="#BBBBBB", lw=0.6, ls="-", zorder=1)

ax.set_yticks(ypos)
ax.set_yticklabels([r.cohort for r, _ in rows], fontsize=7)
for tick, (_, t) in zip(ax.get_yticklabels(), rows):
    tick.set_alpha(TIER_ALPHA[t])

ax.set_xlim(0.32, 0.90)
ax.set_ylim(ypos[0] - 1.35, ypos[-1] + 2.30)
ax.set_xlabel("Harrell's C-index (95% CI)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
hgrid(ax, axis="x")

# right-hand text column: n / events, then C
XT, XC = 0.925, 1.075
HEADY = ypos[-1] + 0.80
HDR = ypos[-1] + 1.55
ax.text(XT, HDR, "n / ev", fontsize=6.3, color=INK,
        ha="left", va="center", fontweight="bold", clip_on=False)
ax.text(XC, HDR, "C", fontsize=6.3, color=INK,
        ha="left", va="center", fontweight="bold", clip_on=False)
for (r, t), yy in zip(rows, ypos):
    ax.text(XT, yy, f"{int(r.n)}/{int(r.events)}", fontsize=6.3,
            color=INK, alpha=TIER_ALPHA[t], ha="left", va="center",
            clip_on=False, family="monospace")
    ax.text(XC, yy, f"{r.cindex:.3f}", fontsize=6.3, color=INK,
            alpha=TIER_ALPHA[t], ha="left", va="center", clip_on=False,
            family="monospace")

# tier labels
ax.text(0.335, HEADY,
        f"High coverage — {len(hi)} cohorts, ≥{hi['pct'].min():.0f}% of signature measured",
        fontsize=6.3, color=BSPSD, ha="left", va="center", fontweight="bold")
ax.text(0.335, ypos[len(lo) - 1] + 0.62,
        f"Low coverage — {len(lo)} cohorts, {lo['pct'].min():.0f}–{lo['pct'].max():.0f}% measured (supplementary)",
        fontsize=6.3, color=NEUTRAL, ha="left", va="center")

# annotate the two reference lines, above the plot
ax.text(0.5, ypos[-1] + 1.55, "chance", fontsize=6.2, color=NEUTRAL,
        ha="center", va="center")
ax.text(MEAN7 + 0.005, ypos[-1] + 1.55, f"7-cohort mean {MEAN7:.3f}",
        fontsize=6.2, color=BSPSD, ha="left", va="center")

ax.text(0.335, ypos[0] - 1.05, "marker area scales with event count",
        fontsize=6.0, color="#6B6B6B", ha="left", va="center")

fig.tight_layout()
save(fig, "Fig04_external_validation_forest")

print(f"  high-tier mean C = {MEAN7:.4f}  (n={len(hi)})")
print(f"  all-11    mean C = {V.cindex.mean():.4f}")
print(f"  events range {int(ev.min())}-{int(ev.max())}")
