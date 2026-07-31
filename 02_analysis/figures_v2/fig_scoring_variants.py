"""
Fig S5 -- Patient ranking is invariant to the scoring conventions.

The frozen B8A table holds a risk score for every patient under 12 combinations
of three arbitrary implementation choices:

    model        Soft-BSPSD-50 / -100 / -200          (how many genes)
    coefficients freq_weighted / freq_direction_weighted
    scoring      tcga_locked_scaling / geo_unsupervised_zscore

If the reported performance depended on which of those a reader happened to
pick, the result would not be a finding. This figure computes the patient-level
Spearman rank correlation between every pair of variants, pooling the 7 primary
cohorts (correlations are computed WITHIN cohort and then averaged weighted by
cohort size, so between-cohort scale differences cannot inflate them), and
displays the matrix with the variants hierarchically clustered.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from figstyle import *

apply_style()

# ---------------------------------------------------------------- data
B = pd.read_csv(f"{FRZ}/B8A_SOFT_BSPSD_PRIMARY7_RISK_SCORES_LONG.csv")
B["variant"] = (B.model.str.replace("Soft-BSPSD-", "S", regex=False)
                + " | " + B.coefficient_mode.map({"freq_weighted": "freq",
                                                  "freq_direction_weighted": "freq+dir"})
                + " | " + B.scoring_mode.map({"tcga_locked_scaling": "TCGA-locked",
                                              "geo_unsupervised_zscore": "GEO z-score"}))

variants = sorted(B.variant.unique())
V = len(variants)
cohorts = sorted(B.cohort.unique())
assert V == 12, V

# per-cohort wide matrices: rows = patients (row_index), cols = variant
per_cohort = {}
for c in cohorts:
    w = (B[B.cohort == c]
         .pivot_table(index="row_index", columns="variant", values="risk_score"))
    per_cohort[c] = w.reindex(columns=variants)

# within-cohort Spearman, averaged across cohorts weighted by n patients
num = np.zeros((V, V))
den = 0.0
per_pair_min = np.ones((V, V))
for c, w in per_cohort.items():
    rho = spearmanr(w.values, nan_policy="omit").statistic
    rho = np.atleast_2d(rho)
    n = w.shape[0]
    num += rho * n
    den += n
    per_pair_min = np.minimum(per_pair_min, rho)
R = num / den
R = pd.DataFrame(R, index=variants, columns=variants)

off = ~np.eye(V, dtype=bool)
min_pooled = float(R.values[off].min())
min_any_cohort = float(per_pair_min[off].min())
i, j = np.unravel_index(np.argmin(np.where(off, R.values, 2)), R.shape)
min_pair = (variants[i], variants[j])

# ---------------------------------------------------------------- clustering
d = squareform(np.clip(1.0 - R.values, 0, None), checks=False)
order = leaves_list(linkage(d, method="average"))
Ro = R.iloc[order, order]
labels = [variants[k] for k in order]

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=figsize("col", 0.95))

vmin = np.floor(min_pooled * 100) / 100
im = ax.imshow(Ro.values, cmap="RdYlBu_r", vmin=vmin, vmax=1.0,
               aspect="equal", origin="upper")

for a in range(V):
    for b in range(V):
        v = Ro.values[a, b]
        t = (v - vmin) / (1.0 - vmin)          # position within the colour ramp
        ax.text(b, a, "1" if v >= 0.9995 else f"{v:.2f}".lstrip("0"),
                ha="center", va="center", fontsize=4.9,
                color="white" if (t > 0.86 or t < 0.14) else INK)

# the matrix is symmetric, so one set of variant labels is enough; the x axis
# carries only the index so the reader can find the matching row
ax.set_xticks(range(V)); ax.set_yticks(range(V))
ax.set_xticklabels([str(k + 1) for k in range(V)], fontsize=5.4)
ax.set_yticklabels([f"{k+1}  {lab}" for k, lab in enumerate(labels)], fontsize=5.4)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, V, 1), minor=True)
ax.set_yticks(np.arange(-0.5, V, 1), minor=True)
ax.grid(which="minor", color="white", lw=0.7)
ax.tick_params(which="minor", length=0)

cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.025)
cb.set_label("Spearman $\\rho$ of patient risk rank", fontsize=6.4)
cb.ax.tick_params(labelsize=5.6, length=1.8)
cb.outline.set_visible(False)

ax.text(0.0, -0.105,
        f"minimum off-diagonal $\\rho$ = {min_pooled:.3f}\n"
        f"{len(cohorts)} cohorts, n = {int(den):,} scored patients\n(rank concordance needs no follow-up, so this exceeds the\n1,849 with usable survival used elsewhere)",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.0,
        color=INK, linespacing=1.4)

fig.tight_layout()
save(fig, "FigS05_scoring_variant_concordance")

# ---------------------------------------------------------------- report
print(f"  variants {V}, cohorts {len(cohorts)}, patients {int(den):,}")
print(f"  MIN off-diagonal Spearman (size-weighted, within-cohort): {min_pooled:.4f}")
print(f"     attained by: {min_pair[0]}  vs  {min_pair[1]}")
print(f"  MIN of any single cohort/pair: {min_any_cohort:.4f}")
print(f"  median off-diagonal: {np.median(R.values[off]):.4f}")
same_model = np.array([[variants[a].split(" |")[0] == variants[b].split(" |")[0]
                        for b in range(V)] for a in range(V)])
print(f"  min rho within the same gene-count model: "
      f"{R.values[off & same_model].min():.4f}")
print(f"  min rho across different gene-count models: "
      f"{R.values[off & ~same_model].min():.4f}")
