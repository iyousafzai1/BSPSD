"""
Fig 5 -- Endpoint audit. THE centrepiece.

Same model, same expression matrix, same patients. Only the survival endpoint
changes. A dumbbell per cohort connects the C-index under the cohort's
unaudited endpoint (RISK) to the reconciled endpoint (HIGHLIGHT). Cohorts are
ordered by |delta|, and the event-count mismatch is shown as the mechanism.

Honesty note drawn in-axes: two of the four cohorts have NO documented
reference endpoint, so their delta ~ 0 is the null result, not a match.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *

apply_style()

# AUDIT A1: the cohort_summary file's mean_* columns average SIX BSPSD variants
# (BSPSD-10/20/30, Soft-50/100/200). Every other result in the paper is
# Soft-BSPSD-200 alone, so plotting the 6-model mean under a Soft-200 axis label
# was wrong. We take Soft-BSPSD-200 from the per-model file and additionally
# report the across-model range, which shows the effect is model-independent.
PM = pd.read_csv(f"{TAB}/endpoint_audit_centerpiece_per_model.csv")
SUM = pd.read_csv(f"{TAB}/endpoint_audit_centerpiece_cohort_summary.csv")

rng = (PM.groupby("cohort")["delta_enhanced_minus_current"]
         .agg(d_min="min", d_max="max").reset_index())
E = (PM[PM.model.eq("Soft-BSPSD-200")]
     .rename(columns={"current_cindex": "cur", "enhanced_cindex": "enh",
                      "delta_enhanced_minus_current": "delta"})
     .merge(rng, on="cohort")
     .merge(SUM[["cohort", "event_diff_reconciled_minus_current"]], on="cohort"))
E["absd"] = E.delta.abs()
E = E.sort_values("absd").reset_index(drop=True)          # largest at top
E["has_ref"] = E.endpoint_match_status.eq("MATCHES_OLD_MATURE_ENDPOINT")

fig, ax = plt.subplots(figsize=figsize("col", 0.86))
y = np.arange(len(E))

for i, r in E.iterrows():
    a, b = r.cur, r.enh
    solid = bool(r.has_ref)
    ax.plot([a, b], [i, i], color=INK if solid else NEUTRAL,
            lw=1.5 if solid else 1.0, alpha=0.75 if solid else 0.35,
            zorder=2, solid_capstyle="round")
    ax.scatter([a], [i], s=46, color=RISK if solid else NEUTRAL, zorder=4,
               alpha=1.0 if solid else 0.6, edgecolor="white", lw=0.5)
    ax.scatter([b], [i], s=46, color=HIGHLIGHT if solid else NEUTRAL, zorder=4,
               alpha=1.0 if solid else 0.6, edgecolor="white", lw=0.5)

    # delta annotation, placed past the right-hand end of the dumbbell
    d = r.delta
    xr = max(a, b)
    if solid:
        ax.text(xr + 0.014, i + 0.20, f"Δ +{d:.3f}", fontsize=7.2,
                fontweight="bold", color=HIGHLIGHT, va="center", ha="left")
        ev = int(r.event_diff_reconciled_minus_current)
        ax.text(xr + 0.014, i - 0.22,
                f"{ev:+d} events vs reported\n"
                f"all six BSPSD variants: {r.d_min:+.3f} to {r.d_max:+.3f}",
                fontsize=6.2, color="#6B6B6B", va="center", ha="left",
                linespacing=1.35)
    else:
        ax.text(xr + 0.014, i, f"Δ {d:+.4f}   (no reference endpoint)",
                fontsize=6.2, color=NEUTRAL, va="center", ha="left")

ax.set_yticks(y)
ax.set_yticklabels(E.cohort, fontsize=7.4)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Harrell's C-index")
ax.set_xlim(0.44, 0.86)
ax.set_ylim(-1.35, len(E) - 0.30)
hgrid(ax, axis="x")

# legend
handles = [
    Line2D([], [], marker="o", ls="none", color=RISK, ms=5.5,
           label="Re-processed endpoint"),
    Line2D([], [], marker="o", ls="none", color=HIGHLIGHT, ms=5.5,
           label="Documented reference endpoint"),
    Line2D([], [], marker="o", ls="none", color=NEUTRAL, ms=5.5,
           label="Scoring control (same patient set, no reference endpoint)"),
]
ax.legend(handles=handles, loc="lower left",
          bbox_to_anchor=(-0.02, 1.00), ncol=1, fontsize=6.6,
          handletextpad=0.4)

# the honesty note, in-axes
ax.text(0.445, -0.90,
        "GSE68465 and GSE31210 have no documented reference endpoint:\n"
        "their Δ ≈ 0 is a scoring control (same patient set), not endpoint agreement.",
        fontsize=6.2, color=NEUTRAL, ha="left", va="center", linespacing=1.35)

fig.tight_layout()
save(fig, "Fig05_endpoint_audit")

for _, r in E.iloc[::-1].iterrows():
    print(f"  {r.cohort:9s} {r.cur:.4f} -> "
          f"{r.enh:.4f}  d={r.delta:+.4f}  range[{r.d_min:+.4f},{r.d_max:+.4f}]  "
          f"events {int(r.event_diff_reconciled_minus_current):+d}  "
          f"{r.endpoint_match_status}")
