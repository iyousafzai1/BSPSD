"""
Fig 11 -- Benchmark against published LUAD signatures, 4 core cohorts.

Small multiples: one panel per core cohort, models on y ordered by mean C over
the cohorts each model actually covers. Marker SHAPE encodes the scoring
convention ([coef] filled circle vs [z-sum] open square), colour encodes model
class (ours / reference / published).

HONESTY: every CI overlaps every other CI except Huang 2016 in GSE68465. No
rank order, no ordering rule, and no connective visual implies significance.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *

apply_style()

B = pd.read_csv(f"{TAB}/published_signature_benchmark_OS.csv" if MODEL=="OS" else f"{TAB}/published_signature_benchmark_v2.csv")
B["mean_C"] = pd.to_numeric(B.mean_C, errors="coerce")
# The manuscript states that the two scoring conventions are NOT combined into a
# single league table. The figure must not undercut that: sort WITHIN each
# convention and keep the two as visually separate blocks.
B["_mode"] = B.scoring_mode.astype(str).str.strip()
B["_grp"] = np.where(B._mode.eq("[z-sum]"), 0, 1)   # z-sum block at bottom
B = B.sort_values(["_grp", "mean_C"]).reset_index(drop=True)
N_ZSUM = int((B._grp == 0).sum())                   # divider sits above this many rows


def parse_ci(s):
    if not isinstance(s, str):
        return (np.nan, np.nan)
    m = re.findall(r"-?\d+\.\d+", s)
    return (float(m[0]), float(m[1])) if len(m) == 2 else (np.nan, np.nan)


def colour_for(sig):
    if "BSPSD" in sig:
        return BSPSD
    if "L2-Cox" in sig:
        return REFERENCE
    return None                                             # assigned below


def _deepen(hexc, f=0.55):
    """Blend a light PUBLISHED tone toward the darkest PUBLISHED purple.
    Stays inside the published-comparator hue family (so it cannot be confused
    with REFERENCE grey) while reaching printable contrast."""
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    dr, dg, db = (int(PUBLISHED[0][i:i + 2], 16) for i in (1, 3, 5))
    m = lambda a, c: int(round(a * f + c * (1 - f)))
    return "#%02X%02X%02X" % (m(r, dr), m(g, dg), m(b, db))


PUB = [PUBLISHED[0], PUBLISHED[1], PUBLISHED[2],
       _deepen(PUBLISHED[3]), _deepen(PUBLISHED[4], 0.40), PUBLISHED[5]]

pub_i = 0
COLS = {}
for s in B.signature:
    c = colour_for(s)
    if c is None:
        c = PUB[pub_i % len(PUB)]
        pub_i += 1
    COLS[s] = c

fig, axes = plt.subplots(1, 4, figsize=figsize("full", 0.40), sharey=True)
y = np.arange(len(B))

for ax, coh in zip(axes, CORE):
    for i, r in B.iterrows():
        sig = r.signature
        col = COLS[sig]
        ours = "BSPSD" in sig
        ref = "L2-Cox" in sig
        try:
            c = float(str(r[coh + "_C"]).strip())
        except (ValueError, TypeError):
            continue
        if not np.isfinite(c):
            continue
        lo, hi = parse_ci(r.get(coh + "_CI"))
        zsum = str(r.scoring_mode).strip() == "[z-sum]"

        if np.isfinite(lo):
            ax.plot([lo, hi], [i, i], color=col, lw=1.5 if ours else 0.9,
                    alpha=0.95 if (ours or ref) else 0.75, zorder=3,
                    solid_capstyle="butt")
        kw = dict(zorder=5, linewidth=0.9)
        if zsum:
            ax.scatter([c], [i], s=34, marker="s", facecolor="white",
                       edgecolor=col, **kw)
        else:
            ax.scatter([c], [i], s=44 if ours else 30, marker="o",
                       color=col, edgecolor="white", **kw)
        if ours:                                            # halo for emphasis
            ax.scatter([c], [i], s=115, marker="o", facecolor="none",
                       edgecolor=BSPSD, linewidth=0.7, alpha=0.45, zorder=4)

    ax.axvline(0.5, color=NEUTRAL, ls=(0, (3, 2.5)), lw=0.7, zorder=1)
    ax.axhline(N_ZSUM - 0.5, color="#8A8A8A", lw=0.9, ls=(0, (2.5, 2.0)), zorder=2)
    ax.set_xlim(0.38, 0.78)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7])
    ax.set_title("")
    ax.text(0.5, 1.02, coh, transform=ax.transAxes, fontsize=7.4,
            fontweight="bold", ha="center", va="bottom", color=INK)
    hgrid(ax, axis="x")
    ax.set_ylim(-0.75, len(B) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

axes[0].set_yticks(y)
labels = []
for s in B.signature:
    lab = s.replace(" (ours)", "")
    labels.append(lab)
axes[0].set_yticklabels(labels, fontsize=6.8)
for tick, s in zip(axes[0].get_yticklabels(), B.signature):
    if "BSPSD" in s:
        tick.set_fontweight("bold")
        tick.set_color(BSPSD)
    elif "L2-Cox" in s:
        tick.set_color(REFERENCE)

# name the two blocks inside the figure so the separation is explicit
axes[-1].text(1.015, (N_ZSUM + len(B) - 1) / 2 / (len(B) - 0.4 + 0.75) + 0.055,
              "frozen fitted models\n(published coefficients)",
              transform=axes[-1].transAxes, fontsize=6.0, va="center", ha="left",
              color=INK, linespacing=1.35)
axes[-1].text(1.015, (N_ZSUM - 1) / 2 / (len(B) - 0.4 + 0.75) + 0.045,
              "gene-set transport\n(equal direction-only weights)",
              transform=axes[-1].transAxes, fontsize=6.0, va="center", ha="left",
              color=INK, linespacing=1.35)

fig.supxlabel("Harrell's C-index (95% CI)", fontsize=8, y=0.205)

# caveat footnotes -- both concern GSE68465, so they sit under that panel
fig.text(0.5, 0.135,
         "GSE68465 only: Huang uses 5/6 genes (the one CI that does not overlap all others); "
         "Song uses 3/5 genes, so GSE68465 is\n"
         "dropped and its mean is over 3 cohorts. Every other CI overlaps every other: no ranking is implied.",
         fontsize=6.0, color="#6B6B6B", ha="center", va="top", linespacing=1.45)

handles = [
    Line2D([], [], marker="o", ls="none", color=BSPSD, ms=5,
           label="Soft-BSPSD-200 (ours)"),
    Line2D([], [], marker="o", ls="none", color=REFERENCE, ms=4,
           label="L2-Cox reference"),
    Line2D([], [], marker="o", ls="none", color=PUBLISHED[1], ms=4,
           label="published signature"),
    Line2D([], [], marker="o", ls="none", color=NEUTRAL, ms=4,
           label="[coef] scoring"),
    Line2D([], [], marker="s", ls="none", markerfacecolor="white",
           markeredgecolor=NEUTRAL, ms=4.5, label="[z-sum] scoring"),
]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.6,
           bbox_to_anchor=(0.55, 0.005), handletextpad=0.35)

fig.tight_layout(rect=[0, 0.25, 1, 1])
save(fig, "Fig11_published_benchmark")

print("  mean C by model (ascending):")
for _, r in B.iterrows():
    print(f"    {r.signature:32s} {r.mean_C:.4f}  n_cohorts={r.n_cohorts}  "
          f"{r.scoring_mode}")
