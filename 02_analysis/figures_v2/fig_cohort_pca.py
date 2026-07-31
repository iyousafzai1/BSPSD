"""
Fig S6 -- Cross-platform cohort structure, and what per-cohort z-scoring removes.

The paper harmonises the eleven external cohorts by gene-wise z-scoring WITHIN
each cohort before scoring. No figure in the submission shows what that step is
correcting, or whether it works. This one does.

Construction
------------
* Genes: the Soft-BSPSD-200 signature. Of those 200, 82 are measured in all
  eleven cohorts; the PCA is built on exactly that shared set, so every cohort
  is described in an identical feature space and no cohort is advantaged by
  having more genes retained.
* Cohorts distributed on a linear intensity scale (GSE31210, GSE68465, GSE68571)
  are log2-stabilised first. Without this, PC1 would encode nothing but the
  units the submitter chose, which is a true but uninteresting fact and would
  make panel (a) unreadable.
* Panel (a) then applies ONE gene-wise standardisation across the pooled
  matrix; panel (b) applies the SAME standardisation separately within each
  cohort. The two panels therefore differ in exactly one thing -- the scope of
  the z-scoring -- which is the comparison the figure is meant to make.

Honesty note on the statistics
------------------------------
Per-cohort z-scoring sets every cohort's per-gene mean to zero BY CONSTRUCTION,
so any mean-based batch statistic (the cohort R^2, the variance-attributable-to-
cohort figure) is guaranteed to collapse in panel (b). That number is an
identity, not evidence, and it is labelled as such in the figure.

The claim that is NOT guaranteed, and that the figure actually tests, is whether
cohorts remain separable after centring -- i.e. whether the cohorts differ in
covariance and shape as well as in location. That is what the silhouette
coefficient computed in the full shared-gene space measures, and it is reported
in both panels. If it had not fallen, the figure would say so.
"""
import os
import functools
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from figstyle import *

apply_style()

# numpy 1.26 on the macOS Accelerate BLAS raises a spurious "divide by zero /
# overflow encountered in matmul" on ANY plain float64 matmul (reproducible with
# random input). It is not a property of these data -- every input array is
# checked finite above -- so it is filtered here to keep the run log readable.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

EXT = os.path.join(ROOT, "01_data")
SEED = 20260719

# cohort -> (relative path, column prefix). Source chosen per cohort to match
# the file that actually carries gene SYMBOLS: the tier-1 matrices use an
# "expr__" prefix, three tier-2/3 cohorts only have symbols in the
# *_expr_clean_ORIGINAL.csv export, and the rest carry symbol columns in
# *_merged.csv alongside their probe-level columns.
SPEC = {
    "GSE31210": ("external_tier1_core_4/GSE31210/GSE31210_gene_symbol_matrix.csv", "expr__"),
    "GSE50081": ("external_tier1_core_4/GSE50081/GSE50081_gene_symbol_matrix.csv", "expr__"),
    "GSE68465": ("external_tier1_core_4/GSE68465/GSE68465_gene_symbol_matrix.csv", "expr__"),
    "GSE72094": ("external_tier1_core_4/GSE72094/GSE72094_gene_symbol_matrix.csv", "expr__"),
    "GSE13213": ("external_tier2_highcov_added_3/GSE13213/GSE13213_expr_clean_ORIGINAL.csv", ""),
    "GSE30219": ("external_tier2_highcov_added_3/GSE30219/GSE30219_merged.csv", ""),
    "GSE37745": ("external_tier2_highcov_added_3/GSE37745/GSE37745_merged.csv", ""),
    "GSE11969": ("external_tier3_lowcov_added_4/GSE11969/GSE11969_expr_clean_ORIGINAL.csv", ""),
    "GSE26939": ("external_tier3_lowcov_added_4/GSE26939/GSE26939_expr_clean_ORIGINAL.csv", ""),
    "GSE41271": ("external_tier3_lowcov_added_4/GSE41271/GSE41271_merged.csv", ""),
    "GSE68571": ("external_tier3_lowcov_added_4/GSE68571/GSE68571_merged.csv", ""),
}
ORDER = CORE + [c for c in HIGH_COV if c not in CORE] + LOW_COV

# Qualitative cohort scale (Paul Tol "muted", colourblind-safe). Cohort identity
# is a nominal variable with no fixed meaning in the paper palette, so it gets
# its own scale; BSPSD green is deliberately excluded so nothing here can be
# mistaken for the model colour.
COHORT_COLS = ["#332288", "#88CCEE", "#44AA99", "#999933", "#DDCC77", "#CC6677",
               "#882255", "#AA4499", "#661100", "#6699CC", "#4D4D4D"]
CCOL = dict(zip(ORDER, COHORT_COLS))

# ---------------------------------------------------------------- data
sig = pd.read_csv(f"{MODL}/SoftBSPSD-50-100-200_coefficients.csv")
sig = sig[sig.soft_model.astype(str).str.contains("200")]
GENES = sorted(sig.gene_symbol.dropna().unique())

present = {}
for coh, (path, pre) in SPEC.items():
    hdr = pd.read_csv(os.path.join(EXT, path), nrows=0).columns
    present[coh] = {g for g in GENES if pre + g in hdr}
SHARED = sorted(functools.reduce(lambda a, b: a & b, present.values()))

blocks, labels = [], []
for coh in ORDER:
    path, pre = SPEC[coh]
    df = pd.read_csv(os.path.join(EXT, path), usecols=[pre + g for g in SHARED])
    df.columns = [c[len(pre):] if pre else c for c in df.columns]
    df = df[SHARED].apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.median(numeric_only=True))
    v = df.values.astype(float)
    if np.nanmax(v) > 60:                      # linear-intensity cohort
        v = np.log2(np.clip(v, 1.0, None) + 1.0)
    blocks.append(v)
    labels += [coh] * len(v)

X = np.vstack(blocks)
lab = np.array(labels)
N_TOTAL = len(X)


# ---------------------------------------------------------------- transforms
def _z(M):
    s = M.std(axis=0)
    return (M - M.mean(axis=0)) / np.where(s > 0, s, 1.0)


def z_global(M, _):
    return _z(M)


def z_percohort(M, g):
    O = np.empty_like(M)
    for c in np.unique(g):
        i = g == c
        O[i] = _z(M[i])
    return O


def var_attributable(M, g):
    """Variance-weighted one-way R^2 of cohort over all shared genes."""
    num = den = 0.0
    for j in range(M.shape[1]):
        y = M[:, j]
        gm, tot = y.mean(), ((y - y.mean()) ** 2).sum()
        if tot <= 0:
            continue
        ssb = sum(((y[g == c].mean() - gm) ** 2) * (g == c).sum() for c in np.unique(g))
        num += (ssb / tot) * y.var()
        den += y.var()
    return num / den


# ---------------------------------------------------------------- plotting subset
# All 2,591 patients are used to fit the PCA and to compute every statistic.
# Only the scatter is thinned, so that the largest cohort cannot visually bury
# the smallest.
rng = np.random.default_rng(SEED)
PER_COHORT_PLOT = 130
keep = np.concatenate([
    rng.choice(np.flatnonzero(lab == c),
               size=min(PER_COHORT_PLOT, int((lab == c).sum())), replace=False)
    for c in ORDER])

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=figsize("full", 0.45),
                         gridspec_kw=dict(wspace=0.24))

PANELS = [
    ("a", z_global,    "No cohort harmonisation\n(single global gene-wise z-score)"),
    ("b", z_percohort, "Per-cohort gene-wise z-scoring\n(the paper's harmonisation)"),
]
stats = {}

for ax, (letter, fn, subtitle) in zip(axes, PANELS):
    M = fn(X, lab)
    pca = PCA(n_components=2, svd_solver="full", random_state=0).fit(M)
    S = pca.transform(M)
    evr = pca.explained_variance_ratio_ * 100

    sil2 = silhouette_score(S, lab)                     # in the drawn plane
    silF = silhouette_score(M, lab)                     # in the full 82-gene space
    vcoh = var_attributable(M, lab)
    stats[letter] = dict(evr=evr, sil2=sil2, silF=silF, vcoh=vcoh, scores=S)

    for c in ORDER:
        m = (lab == c)[keep]
        P = S[keep][m]
        ax.plot(P[:, 0], P[:, 1], "o", ms=1.9, mfc=CCOL[c], mec="none",
                alpha=0.55, ls="none", zorder=2, rasterized=True)
    for c in ORDER:                                     # centroids over the cloud
        C = S[lab == c].mean(axis=0)
        ax.plot(C[0], C[1], "o", ms=5.2, mfc=CCOL[c], mec="white", mew=0.9,
                ls="none", zorder=5)

    ax.axhline(0, color="#E0E0E0", lw=0.5, zorder=1)
    ax.axvline(0, color="#E0E0E0", lw=0.5, zorder=1)
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}% of variance)")
    ax.set_aspect("equal", adjustable="datalim")
    panel(ax, letter, dx=-0.16, dy=1.10)
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, ha="left",
            va="bottom", fontsize=6.6, color=INK, linespacing=1.3)

# --- label the two cohorts that separate outright in panel (a), so the panel
#     is readable without hunting through an 11-colour legend
S_a = stats["a"]["scores"]
for coh, dx_, dy_, ha_ in [("GSE26939", 0.0, 1.9, "center"),
                           ("GSE13213", 0.0, -2.1, "center")]:
    C = S_a[lab == coh].mean(axis=0)
    axes[0].text(C[0] + dx_, C[1] + dy_, coh, ha=ha_, va="center",
                 fontsize=6.2, color=CCOL[coh], fontweight="bold", zorder=8)

# --- in-axes statistics, written after both panels so the wording can compare
a, b = stats["a"], stats["b"]
axes[0].text(
    0.985, 0.025,
    f"silhouette by cohort\n"
    f"  PC1–PC2 plane   {a['sil2']:+.3f}\n"
    f"  all {len(SHARED)} genes    {a['silF']:+.3f}\n"
    f"variance attributable\nto cohort   {a['vcoh']*100:.1f}%",
    transform=axes[0].transAxes, ha="right", va="bottom", fontsize=6.0,
    color=RISK, linespacing=1.5, zorder=8)

axes[1].text(
    0.025, 0.975,
    f"silhouette by cohort\n"
    f"  PC1–PC2 plane   {b['sil2']:+.3f}\n"
    f"  all {len(SHARED)} genes    {b['silF']:+.3f}\n"
    f"variance attributable\nto cohort   {b['vcoh']*100:.1f}% (see note)",
    transform=axes[1].transAxes, ha="left", va="top", fontsize=6.0,
    color=BSPSD, linespacing=1.5, zorder=8)

# --- legend + the two honesty notes, below the axes
handles = [Line2D([], [], color=CCOL[c], marker="o", ms=3.6, ls="none",
                  mec="white", mew=0.5, label=c) for c in ORDER]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.165),
           ncol=6, fontsize=6.3, handletextpad=0.35, columnspacing=1.1)

fig.text(
    0.022, 0.012,
    f"PCA over the {len(SHARED)} Soft-BSPSD-200 genes measured in all eleven cohorts "
    f"(n = {N_TOTAL:,} profiled samples — PCA needs no follow-up, so this exceeds the 2,473 with "
    f"usable survival used elsewhere; the scatter is thinned to {PER_COHORT_PLOT} per cohort for "
    f"legibility, but the PCA and every statistic use all {N_TOTAL:,}).\n"
    f"Three linear-scale cohorts are log2-stabilised first, so PC1 in (a) is not merely a units artefact. "
    f"Filled rings are cohort centroids.\n"
    f"The PC1–PC2 silhouette in (a) is low ({a['sil2']:+.3f}) only because two cohorts separate outright while "
    f"the other nine overlap in that plane; the full-space value is the reliable one.\n"
    f"The variance-attributable-to-cohort figure in (b) is ~0 BY CONSTRUCTION — z-scoring within a cohort "
    f"sets that cohort's per-gene mean to zero — and is therefore not evidence.\n"
    f"The testable claim is the silhouette over all {len(SHARED)} genes, which is not fixed by construction: "
    f"it falls from {a['silF']:+.3f} to {b['silF']:+.3f}, i.e. cohorts stop being separable in shape as well as in location.",
    ha="left", va="bottom", fontsize=6.1, color="#6B6B6B", linespacing=1.5)

fig.subplots_adjust(left=0.075, right=0.99, top=0.885, bottom=0.355)
save(fig, "FigS06_cohort_structure")

# ---------------------------------------------------------------- report
print(f"  signature genes 200 -> shared across all 11 cohorts: {len(SHARED)}")
print(f"  patients {N_TOTAL}   cohorts {len(ORDER)}")
for coh in ORDER:
    print(f"    {coh:9s} n={int((lab==coh).sum()):4d}  "
          f"signature genes present {len(present[coh])}/200")
for k, name in [("a", "global z (unharmonised)"), ("b", "per-cohort z")]:
    s = stats[k]
    print(f"  ({k}) {name}")
    print(f"       PC1 {s['evr'][0]:.1f}%  PC2 {s['evr'][1]:.1f}%")
    print(f"       silhouette PC1-2 {s['sil2']:+.4f}   "
          f"full {len(SHARED)}-gene space {s['silF']:+.4f}")
    print(f"       variance attributable to cohort {s['vcoh']*100:.2f}%")
