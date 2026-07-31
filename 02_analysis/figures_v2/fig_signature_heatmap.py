"""
Fig 12 -- Expression of the Soft-200 signature across patients, ordered by risk.

Cohort choice: GSE68465. It is the only candidate that is simultaneously the
largest external cohort (442 patients with usable follow-up), the one with the
most events (236), and one of the five cohorts measuring all 200 signature genes
(200/200). GSE72094 is the obvious alternative but measures only 194/200 and has
half the events (113), so it would force six blank rows into the map for no gain.

Rows are the 200 genes, z-scored across patients and hierarchically clustered
(correlation distance, average linkage). Columns are patients, ordered by the
frozen Soft-BSPSD-200 risk score -- the same score used everywhere else in the
paper (verified at run time to be the freq_weighted / geo_unsupervised_zscore
variant that reproduces soft_bspsd200_persample_ALL.csv exactly). The strip at
the left marks each gene's bootstrap direction, so the expected block structure
-- hazardous genes up and protective genes down as risk increases -- can be read
directly instead of taken on trust.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from figstyle import *

apply_style()

COHORT = "GSE68465"
MATRIX = os.path.join(ROOT, "01_data", "external_tier1_core_4", COHORT,
                      f"{COHORT}_gene_symbol_matrix.csv")

# ---------------------------------------------------------------- signature
# Model-aware: OS uses the corrected-endpoint coefficients, 1yr the frozen ones.
sig = load_coefficients().drop_duplicates("gene_symbol").set_index("gene_symbol")
G200 = list(sig.index)
assert len(G200) == 200, f"expected 200 signature genes, got {len(G200)}"

# ---------------------------------------------------------------- risk scores
# The canonical per-sample table is the single source of truth for both models.
# (For the 1yr model this equals the frozen B8A scores; that equivalence was
#  verified when the v2 figures were first built.)
R = pd.read_csv(f"{TAB}/soft_bspsd200_persample_ALL_OS_withid.csv")
R = R[(R.cohort == COHORT) & R.time.notna() & (R.time > 0)] \
    .sort_values("risk_score").reset_index(drop=True)
assert len(R) > 0, f"no per-sample rows for {COHORT}"
R["sample_id"] = R.sample_id.astype(str).str.strip()

# ---------------------------------------------------------------- expression
head = pd.read_csv(MATRIX, nrows=0).columns
colmap = {}
for g in G200:
    if "expr__" + g in head:
        colmap[g] = "expr__" + g
    elif g in head:
        colmap[g] = g
assert len(colmap) == 200, f"only {len(colmap)}/200 signature genes found"

IDCOL = head[0]
X = pd.read_csv(MATRIX, usecols=[IDCOL] + list(colmap.values()))
X = X.rename(columns={v: k for k, v in colmap.items()})
X[IDCOL] = X[IDCOL].astype(str).str.strip()
X = X.set_index(IDCOL)
missing = [i for i in R.sample_id if i not in X.index]
assert not missing, f"{len(missing)} per-sample IDs absent from the expression matrix"
E = X.loc[R.sample_id, G200].to_numpy(dtype=float).T            # genes x patients, ID-joined

# z-score each gene across patients, then clip so a handful of outliers do not
# flatten the whole colour range
Z = (E - np.nanmean(E, axis=1, keepdims=True)) / np.nanstd(E, axis=1, keepdims=True)
Z = np.nan_to_num(Z, nan=0.0)
VLIM = 2.0
Zc = np.clip(Z, -VLIM, VLIM)

# ---------------------------------------------------------------- clustering
row_order = leaves_list(linkage(pdist(Z, metric="correlation"), method="average"))
Zc = Zc[row_order]
gene_order = [G200[i] for i in row_order]
direction = sig.loc[gene_order, "dominant_direction"].values

# ---------------------------------------------------------------- annotations
risk = R.risk_score.values
event = R.event.values.astype(int)
median = float(np.median(risk))
grp = (risk > median).astype(int)          # 1 = high risk

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=figsize("full", 0.62))
gs = fig.add_gridspec(4, 3, height_ratios=[0.30, 0.30, 0.30, 8.0],
                      width_ratios=[0.16, 10.0, 0.42],
                      hspace=0.14, wspace=0.02,
                      left=0.075, right=0.945, top=0.90, bottom=0.115)

ax_score = fig.add_subplot(gs[0, 1])
ax_grp = fig.add_subplot(gs[1, 1])
ax_evt = fig.add_subplot(gs[2, 1])
ax_dir = fig.add_subplot(gs[3, 0])
ax = fig.add_subplot(gs[3, 1])
ax_cb = fig.add_subplot(gs[3, 2])

n = len(risk)

# --- risk score profile
ax_score.fill_between(np.arange(n), risk.min(), risk, color=NEUTRAL,
                      alpha=0.45, lw=0)
ax_score.plot(np.arange(n), risk, color=INK, lw=0.7)
ax_score.axvline(np.searchsorted(risk, median), color=INK, lw=0.6, ls=(0, (3, 2)))
ax_score.set_xlim(-0.5, n - 0.5)
ax_score.set_ylim(risk.min(), risk.max())
ax_score.set_yticks([])
ax_score.set_xticks([])
for s in ax_score.spines.values():
    s.set_visible(False)
ax_score.set_ylabel("risk\nscore", fontsize=5.4, rotation=0, ha="right",
                    va="center", labelpad=4, linespacing=1.15, color="#6B6B6B")

# --- risk group and event strips
for a, vals, cmap, lab in (
        (ax_grp, grp, ListedColormap([PROTECTIVE, RISK]), "risk group"),
        (ax_evt, event, ListedColormap([LIGHT, INK]), "death")):
    a.imshow(vals[None, :], aspect="auto", cmap=cmap, vmin=0, vmax=1,
             interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.set_ylabel(lab, fontsize=5.4, rotation=0, ha="right", va="center",
                 labelpad=4, color="#6B6B6B")

# --- gene direction strip
ax_dir.imshow((direction == "risk").astype(int)[:, None], aspect="auto",
              cmap=ListedColormap([PROTECTIVE, RISK]), vmin=0, vmax=1,
              interpolation="nearest")
ax_dir.set_xticks([]); ax_dir.set_yticks([])
for s in ax_dir.spines.values():
    s.set_visible(False)
ax_dir.set_ylabel(f"{len(G200)} signature genes\n(clustered)", fontsize=6.4,
                  labelpad=4, linespacing=1.3)

# --- main heatmap
im = ax.imshow(Zc, aspect="auto", cmap="RdBu_r", vmin=-VLIM, vmax=VLIM,
               interpolation="nearest", rasterized=True)
ax.set_yticks([])
ax.set_xticks([0, n - 1])
ax.set_xticklabels(["lowest risk", "highest risk"], fontsize=6.0)
ax.tick_params(length=0)
for tick, ha in zip(ax.get_xticklabels(), ["left", "right"]):
    tick.set_ha(ha)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel(f"{n} patients, ordered by Soft-BSPSD-200 risk score",
              fontsize=6.8, labelpad=3)

cb = fig.colorbar(im, cax=ax_cb)
cb.set_label(f"expression z-score (clipped at $\\pm${VLIM:.0f})", fontsize=6.0)
cb.set_ticks([-VLIM, 0, VLIM])
cb.ax.tick_params(labelsize=5.6, length=1.8)
cb.outline.set_visible(False)

leg = [Patch(facecolor=RISK, label="high risk / hazardous gene"),
       Patch(facecolor=PROTECTIVE, label="low risk / protective gene"),
       Patch(facecolor=INK, label="death observed"),
       Patch(facecolor=LIGHT, label="censored")]
fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.075, 0.955),
           ncol=4, fontsize=6.0, handlelength=1.0, handleheight=0.9,
           handletextpad=0.4, columnspacing=1.8)

save(fig, "Fig12_signature_heatmap")

# ---------------------------------------------------------------- report
from scipy.stats import spearmanr
lo, hi = grp == 0, grp == 1
print(f"  cohort {COHORT}: {n} patients, {int(event.sum())} deaths "
      f"({event.mean()*100:.0f}%), {len(G200)}/200 genes measured")
print(f"  patients joined to expression by sample_id: {len(R)}/{len(R)}")
print(f"  median-split groups: low n={int(lo.sum())} ({event[lo].mean()*100:.0f}% deaths), "
      f"high n={int(hi.sum())} ({event[hi].mean()*100:.0f}% deaths)")
haz = direction == "risk"
mean_lo = Z[row_order][:, lo].mean(axis=1)
mean_hi = Z[row_order][:, hi].mean(axis=1)
print(f"  mean z, hazardous genes ({haz.sum()}): "
      f"low-risk {mean_lo[haz].mean():+.3f} -> high-risk {mean_hi[haz].mean():+.3f}")
print(f"  mean z, protective genes ({(~haz).sum()}): "
      f"low-risk {mean_lo[~haz].mean():+.3f} -> high-risk {mean_hi[~haz].mean():+.3f}")
rho, _ = spearmanr(risk, event)
print(f"  Spearman(risk score, event) = {rho:+.3f}")
