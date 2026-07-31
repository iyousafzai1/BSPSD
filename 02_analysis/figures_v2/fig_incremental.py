"""
Fig 9 -- Incremental value over clinical covariates, ALL 10 cohorts.

Uses incremental_value_complete.csv, the superset. The previous version of this
figure showed only 3 cohorts, which is exactly the subset where the effect looks
largest; showing all 10 is the honest version.

Dumbbell per cohort: clinical-only C -> clinical + signature C, with the
likelihood-ratio-test p annotated. Only GSE72094 (p = 5.6e-4) survives
correction for the 10 cohorts tested. GSE30219 is NOMINALLY significant
(p = 0.041) and is flagged as such rather than hidden or promoted; the other
eight are drawn in NEUTRAL so the eye does not read a general effect.

NUMERIC NOTE. Three rows of incremental_value_complete.csv (GSE68465, GSE72094,
GSE31210 -- the three with the ['age','gender','stage'] covariate set) store a
lrt_p that is exactly HALF the chi-square tail probability of their own
lrt_stat at df = 1. The other seven rows store the correct df = 1 value. This
script recomputes every p from lrt_stat with df = 1, which reproduces the
manuscript's GSE72094 p = 5.6e-4 (the stored value there is 2.8e-4).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import chi2
from figstyle import *

apply_style()

D = pd.read_csv(f"{FRZ}/incremental_value_complete.csv")
D["p_df1"] = chi2.sf(D.lrt_stat.values, 1)
D["delta"] = D.full_c - D.clin_c
ALPHA, NCOH = 0.05, len(D)
D["sig"] = D.p_df1 < ALPHA / NCOH          # survives Bonferroni over 10 tests
D["nominal"] = (D.p_df1 < ALPHA) & ~D.sig  # nominal only, not corrected
D = D.sort_values("delta").reset_index(drop=True)

fig, ax = plt.subplots(figsize=figsize("col", 1.00))

for i, r in D.iterrows():
    sig = bool(r.sig)
    nom = bool(r.nominal)
    line_c = INK if sig else NEUTRAL
    al = 1.0 if sig else (0.72 if nom else 0.42)
    ax.plot([r.clin_c, r.full_c], [i, i], color=line_c,
            lw=1.5 if sig else 0.9, alpha=0.8 if sig else 0.32, zorder=2,
            solid_capstyle="round")
    ax.scatter([r.clin_c], [i], s=34, color=REFERENCE, zorder=4,
               alpha=al, edgecolor="white", lw=0.4)
    if sig:
        dot_c = BSPSD
    elif nom:
        dot_c = BSPSD                      # same meaning, lower emphasis
    else:
        dot_c = NEUTRAL
    ax.scatter([r.full_c], [i], s=38, color=dot_c, zorder=4, alpha=al,
               edgecolor="white", lw=0.4)

    p = r.p_df1
    ptxt = f"p = {p:.1e}".replace("e-0", "e−") if p < 0.01 else f"p = {p:.2f}"
    ax.text(0.855, i, ptxt, fontsize=6.3, ha="right", va="center",
            color=BSPSD if sig else (INK if nom else NEUTRAL),
            fontweight="bold" if sig else "normal", family="monospace")
    ax.text(0.862, i, f"  Δ {r.delta:+.3f}", fontsize=6.3, ha="left",
            va="center", color=INK if (sig or nom) else NEUTRAL,
            family="monospace")
    if nom:
        ax.text(0.968, i, "nominal", fontsize=5.7, ha="left", va="center",
                color=NEUTRAL, style="italic")

ax.set_yticks(np.arange(len(D)))
ax.set_yticklabels(D.dataset, fontsize=7)
for tick, s, n in zip(ax.get_yticklabels(), D.sig, D.nominal):
    if s:
        tick.set_fontweight("bold")
    elif not n:
        tick.set_color("#6B6B6B")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)

ax.set_xlim(0.49, 1.02)
ax.set_xticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
ax.set_ylim(-2.60, len(D) - 0.35)
ax.set_xlabel("Harrell's C-index")
hgrid(ax, axis="x")

handles = [
    Line2D([], [], marker="o", ls="none", color=REFERENCE, ms=4.5,
           label="clinical covariates only"),
    Line2D([], [], marker="o", ls="none", color=BSPSD, ms=4.5,
           label="clinical + Soft-BSPSD-200"),
]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.00),
          fontsize=6.6, ncol=1, handletextpad=0.4)

ax.text(0.492, -1.62,
        "Likelihood-ratio test, 1 df, 10 cohorts. Only GSE72094 survives\n"
        "Bonferroni correction (p < 0.005); GSE30219 is nominally significant\n"
        "only. The other eight are consistent with no incremental value and\n"
        "are drawn in grey. Clinical covariate sets differ between cohorts.",
        fontsize=6.1, color=NEUTRAL, ha="left", va="center", linespacing=1.45)

fig.tight_layout()
save(fig, "Fig09_incremental_value")

print("  cohort      clin_c   full_c   delta     p(df=1)    p(stored)")
for _, r in D.iloc[::-1].iterrows():
    print(f"  {r.dataset:10s} {r.clin_c:.4f}  {r.full_c:.4f}  "
          f"{r.delta:+.4f}  {r.p_df1:.3e}  {r.lrt_p:.3e}"
          f"{'   <-- HALVED IN CSV' if abs(r.p_df1 - r.lrt_p) > 1e-9 else ''}")
print(f"  Bonferroni-significant (p<{ALPHA/NCOH:.4f}): {list(D[D.sig].dataset)}")
print(f"  nominal only (p<0.05): {list(D[D.nominal].dataset)}")
