"""
Fig S4 -- Which of the 200 signature genes each cohort can actually measure.

The coverage tiering in this paper (7 high-coverage cohorts carry the main
result, 4 low-coverage cohorts are reported separately) rests on a per-cohort
percentage. That percentage hides the structure: whether the missing genes are
scattered or concentrated, and whether the same genes are missing everywhere.
This figure shows the raw presence/absence matrix.

Presence is determined with exactly the rule used to build
02_analysis/tables/cohort_coverage_platform_11.csv -- a gene counts as measured
if its symbol, or "expr__"+symbol, appears as a column of that cohort's
expression matrix -- and the per-cohort totals reproduced here are checked
against that frozen table at run time.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from figstyle import *

apply_style()

DATA = os.path.join(ROOT, "01_data")
T1 = os.path.join(DATA, "external_tier1_core_4")
T2 = os.path.join(DATA, "external_tier2_highcov_added_3")
T3 = os.path.join(DATA, "external_tier3_lowcov_added_4")

# same source file per cohort as build_coverage_table.py
SRC = {c: os.path.join(T1, c, f"{c}_gene_symbol_matrix.csv")
       for c in ["GSE68465", "GSE72094", "GSE31210", "GSE50081"]}
for c, base in [("GSE13213", T2), ("GSE11969", T3), ("GSE26939", T3)]:
    SRC[c] = os.path.join(base, c, f"{c}_expr_clean_ORIGINAL.csv")
for c, base in [("GSE30219", T2), ("GSE37745", T2),
                ("GSE41271", T3), ("GSE68571", T3)]:
    SRC[c] = os.path.join(base, c, f"{c}_merged.csv")

# ---------------------------------------------------------------- data
# RECURRING-BUG GUARD: read the gene list through the model-aware loader, never
# straight off the 1-year artefact -- otherwise this figure silently renders the
# wrong signature while its own assertion certifies the stale value as correct.
coef = load_coefficients()
G200 = list(dict.fromkeys(coef["gene_symbol"].dropna()))
assert len(G200) == 200, len(G200)

pres = {}
for c in ALL11:
    cols = set(map(str, pd.read_csv(SRC[c], nrows=2).columns))   # header only
    pres[c] = [1 if (g in cols or "expr__" + g in cols) else 0 for g in G200]
P = pd.DataFrame(pres, index=G200).T                             # cohorts x genes

# cross-check against the frozen coverage table
# guard parameterised on the active model, not on a literal
if MODEL == "OS":
    frozen = pd.read_csv(f"{TAB}/coverage_old_vs_new_OS.csv").set_index("cohort")
    exp_of = lambda c: int(frozen.loc[c, "genes_new"])
else:
    frozen = pd.read_csv(f"{TAB}/cohort_coverage_platform_11.csv").set_index("cohort")
    exp_of = lambda c: int(frozen.loc[c, "BSPSD_cov"].split("/")[0])
for c in ALL11:
    got, exp = int(P.loc[c].sum()), exp_of(c)
    assert got == exp, f"{c}: recomputed {got} != frozen {exp} (MODEL={MODEL})"

cov = P.sum(axis=1).sort_values(ascending=False)
P = P.loc[cov.index]
n_cohorts = P.sum(axis=0)                                        # per gene
gene_order = n_cohorts.sort_values(ascending=False, kind="mergesort").index
P = P[gene_order]
n_cohorts = n_cohorts[gene_order]

ubiquitous = int((n_cohorts == len(ALL11)).sum())

# ---------------------------------------------------------------- figure
fig, (axb, ax) = plt.subplots(
    2, 1, figsize=figsize("full", 0.5), sharex=True,
    gridspec_kw=dict(height_ratios=[1.0, 4.0], hspace=0.10,
                     left=0.115, right=0.895, top=0.775, bottom=0.235))

# --- top marginal: in how many cohorts is each gene measurable.
# a step line, not bars: every value lies between 6 and 11, so bars from zero
# would render as one solid block and show nothing.
axb.step(np.arange(200), n_cohorts.values, where="mid", color=INK, lw=0.9)
axb.fill_between(np.arange(200), 5.5, n_cohorts.values, step="mid",
                 color=LIGHT, alpha=0.6, lw=0)
axb.axvline(ubiquitous - 0.5, color=HIGHLIGHT, lw=0.8, ls=(0, (3, 2)))
axb.set_ylim(5.5, len(ALL11) + 0.35)
axb.set_yticks([6, 8, 10, 11])
axb.set_yticklabels(["6", "8", "10", "11"], fontsize=5.5)
axb.set_ylabel("cohorts\nmeasuring", fontsize=5.8, labelpad=2, linespacing=1.2)
axb.spines["bottom"].set_visible(False)
axb.tick_params(axis="x", length=0)

# --- name the genes that fall out of the most cohorts. They all sit in the last
# few columns, so the labels are fanned out to the left over a wider span and
# joined to their true column by a leader.
worst_genes = n_cohorts[n_cohorts <= 7]
xs_true = [list(n_cohorts.index).index(g) for g in worst_genes.index]
xs_lab = np.linspace(122, 199, len(worst_genes))
y0, y1 = len(ALL11) + 0.10, len(ALL11) + 0.80
for g, xt, xl in zip(worst_genes.index, xs_true, xs_lab):
    axb.plot([xt, xt, xl, xl], [y0, y0 + 0.22, y0 + 0.48, y1],
             color="#C79A4A", lw=0.4, clip_on=False, zorder=3,
             solid_capstyle="butt")
    axb.text(xl, y1 + 0.06, g, rotation=90, ha="center", va="bottom",
             fontsize=4.6, color="#8A6200", clip_on=False)
axb.text(0, y1 + 0.06, "measurable in $\\leq$ 7 of 11 cohorts:",
         ha="left", va="bottom", fontsize=5.6, color="#8A6200", clip_on=False)

# --- main matrix
ax.imshow(P.values, aspect="auto", interpolation="nearest",
          cmap=ListedColormap([HIGHLIGHT, LIGHT]), vmin=0, vmax=1)

ax.set_yticks(range(len(P)))
ax.set_yticklabels(P.index, fontsize=6.0)
for tick, c in zip(ax.get_yticklabels(), P.index):
    tick.set_color(INK if c in HIGH_COV else "#7A7A7A")
ax.set_xticks([0, 49, 99, 149, 199])
ax.set_xticklabels(["1", "50", "100", "150", "200"], fontsize=5.8)
ax.set_xlabel("Soft-200 signature genes, ordered by how many cohorts measure them",
              fontsize=6.6, labelpad=3)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_yticks(np.arange(-0.5, len(P), 1), minor=True)
ax.grid(which="minor", axis="y", color="white", lw=0.8)
ax.tick_params(which="minor", length=0)

# --- per-cohort coverage annotation on the right
for i, c in enumerate(P.index):
    n = int(P.loc[c].sum())
    ax.text(201.5, i, f"{n}/200   {n/2:.0f}%", va="center", ha="left",
            fontsize=5.9, color=INK if c in HIGH_COV else "#7A7A7A",
            clip_on=False)
ax.text(201.5, -0.80, "coverage", va="center", ha="left",
        fontsize=5.9, color="#6B6B6B", clip_on=False)

leg = [Patch(facecolor=LIGHT, label="measured"),
       Patch(facecolor=HIGHLIGHT, label="not on the platform")]
ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.0, -0.165),
          ncol=2, fontsize=5.9, handlelength=1.0, handletextpad=0.4,
          columnspacing=1.6)
ax.text(0.30, -0.165,
        f"dark cohort label = high-coverage tier   |   "
        f"{ubiquitous} genes measurable in all 11 cohorts, "
        f"{200 - ubiquitous} missing from at least one",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=5.9, color="#6B6B6B")

save(fig, "FigS04_coverage_matrix")

# ---------------------------------------------------------------- report
print(f"  cohorts {len(ALL11)}, signature genes {len(G200)}")
print(f"  genes measurable in all 11 cohorts        : {ubiquitous}")
print(f"  genes missing from >= 1 cohort            : {200 - ubiquitous}")
print(f"  genes measurable in the 7 high-cov cohorts: "
      f"{int((P.loc[[c for c in P.index if c in HIGH_COV]].sum(axis=0) == 7).sum())}")
print("  per-cohort coverage (recomputed, matches frozen table):")
for c in P.index:
    tier = "high" if c in HIGH_COV else "low "
    print(f"    {c}  {tier}  {int(P.loc[c].sum())}/200")
worst = n_cohorts[n_cohorts <= 7]
print(f"  genes measurable in <= 7 of 11 cohorts ({len(worst)}): "
      f"{', '.join(worst.index)}")
