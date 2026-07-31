"""
Fig 1 -- study workflow.

Rebuild of the legacy flowchart, which wasted ~30% of its canvas on empty space,
had no visual hierarchy, and carried a now-incorrect claim ("4 with mature-
reference endpoints" -> only TWO cohorts have a documented reference endpoint).

Design: two tracks separated by a hard leakage barrier, with the live cohort
numbers embedded so the schematic doubles as a data-flow summary.
"""
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from figstyle import *

apply_style()

V = load_validation()
S = load_stability()
n_all = int(V.n.sum())
n_high = int(V[V.cohort.isin(HIGH_COV)].n.sum())
ev_high = int(V[V.cohort.isin(HIGH_COV)].events.sum())
n_cand = len(S)

fig, ax = plt.subplots(figsize=(FULL, FULL * 0.46))
ax.set_xlim(0, 100); ax.set_ylim(0, 62)
despine_all(ax)

DEV_X, VAL_X, W = 4.0, 54.0, 42.0
BAR_X = 50.0


def box(x, y, w, h, title, body, edge, fill, bold_title=True):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
        linewidth=1.0, edgecolor=edge, facecolor=fill, zorder=3))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
            fontsize=8, fontweight="bold" if bold_title else "normal",
            color=INK, zorder=4)
    if body:
        ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top",
                fontsize=6.9, color="#4A4A4A", linespacing=1.45, zorder=4)


def arrow(x, y0, y1, color=INK):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.0, color=color, zorder=4))


# ---------------------------------------------------------------- headers
ax.text(DEV_X + W / 2, 60.4, "DEVELOPMENT", ha="center", va="center",
        fontsize=8.6, fontweight="bold", color=PROTECTIVE)
ax.text(DEV_X + W / 2, 57.4, "TCGA-LUAD only", ha="center", va="center",
        fontsize=7.2, color=PROTECTIVE)
ax.text(VAL_X + W / 2, 60.4, "EXTERNAL VALIDATION", ha="center", va="center",
        fontsize=8.6, fontweight="bold", color=RISK)
ax.text(VAL_X + W / 2, 57.4, "11 GEO cohorts, single pass", ha="center",
        va="center", fontsize=7.2, color=RISK)

# ---------------------------------------------------------------- dev track
DF = "#EAF2F8"
DEV_N, DEV_EV = (398, 182) if MODEL == "OS" else (413, 59)
box(DEV_X, 42.5, W, 11.5, "TCGA-LUAD discovery cohort",
    "398 patients, 2,769 candidate genes screened\n"
    "two endpoint definitions: one-year (57 ev) and OS (182 ev)", PROTECTIVE, DF)
arrow(DEV_X + W / 2, 42.0, 37.2)
box(DEV_X, 25.5, W, 11.0, "Signature construction",
    "2,000-bootstrap stability-based selection\n"
    "(same patients, matrix and pipeline per endpoint)",
    PROTECTIVE, DF)
arrow(DEV_X + W / 2, 25.0, 20.2)
box(DEV_X, 7.0, W, 12.5, "Controlled endpoint comparison",
    "one-year vs overall-survival signatures\n"
    "114/200 shared genes; immune-to-proliferative shift\n"
    "frozen OS signature carried to validation",
    PROTECTIVE, DF)

# ---------------------------------------------------------------- val track
VF = "#FBEEE6"
box(VAL_X, 42.5, W, 11.5, "Cross-platform coverage",
    "5 OS cohorts (primary) · 7 high-coverage (sensitivity)\n"
    "4 low-coverage, 53–87% (supplementary)", RISK, VF)
arrow(VAL_X + W / 2, 42.0, 37.2)
box(VAL_X, 25.5, W, 11.0, "Endpoint reconciliation",
    "2 cohorts have a documented reference endpoint\n"
    "GSE72094 398/113 vs 442/228 as re-processed", RISK, VF)
arrow(VAL_X + W / 2, 25.0, 20.2)
box(VAL_X, 7.0, W, 12.5, "Frozen-model evaluation",
    "endpoint-matched validation · controlled masking\n"
    "HR per SD · benchmark vs 6 published signatures", RISK, VF)

# ---------------------------------------------------------------- barrier
ax.add_patch(Rectangle((BAR_X - 0.55, 4.0), 1.1, 52.0,
                       facecolor="#FFFFFF", edgecolor="none", zorder=5))
ax.plot([BAR_X, BAR_X], [4.0, 56.0], ls=(0, (3.2, 2.6)), lw=1.3,
        color="#9A9A9A", zorder=6)
ax.text(BAR_X, 2.0,
        "no GEO information of any kind enters development — models are frozen before this line",
        ha="center", va="center", fontsize=6.8, style="italic", color="#6B6B6B", zorder=6)

# frozen-model handoff, crossing the barrier once
ax.add_patch(FancyArrowPatch((DEV_X + W, 13.2), (VAL_X, 13.2),
                             arrowstyle="-|>", mutation_scale=10, lw=1.3,
                             color=BSPSD, zorder=7,
                             connectionstyle="arc3,rad=0.0"))
ax.text(BAR_X, 15.0, "apply frozen models", ha="center", va="bottom",
        fontsize=7.0, fontweight="bold", color=BSPSD, zorder=8)
ax.text(BAR_X, 10.9, f"{n_all:,} patients scored, no refitting", ha="center",
        va="top", fontsize=6.6, color=BSPSD, zorder=8)

fig.tight_layout(pad=0.2)
save(fig, "Fig01_workflow")
print(f"  {n_cand:,} candidates · {n_high:,}/{ev_high:,} high-cov · {n_all:,} total patients")
