"""
Fig S9 -- Over-representation analysis of the Soft-200 signature.

Top 20 gene sets by FDR from 02_analysis/tables/bspsd_ora_enrichment.csv.
x = fraction of the gene set recovered by the signature, dot area = number of
overlapping genes, colour = -log10(FDR). The collection each set comes from is
carried in the label prefix rather than in a fourth colour channel, so the
figure keeps one meaning per colour.

Read honestly, the ranking is redundant: MHC class II antigen processing appears
under several near-identical names across C2 and GO_BP, which is a property of
the gene-set databases and not twenty independent findings. The run-time report
prints how many of the top 20 sets share the HLA class II core so the caption
can say so.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *

apply_style()

TOP_N = 20

# ---------------------------------------------------------------- data
O = pd.read_csv(f"{TAB}/bspsd_ora_enrichment.csv")
O = O.sort_values("fdr").head(TOP_N).reset_index(drop=True)
O["ratio"] = O.overlap / O.set_size_bg
O["nlogq"] = -np.log10(O.fdr)

PREFIX = {"GO_BP": "GO", "Hallmark": "H", "C2": "C2"}

# Explicit short names. MSigDB names for this result set are long and several
# differ only in a tail that a generic truncation would cut off, leaving three
# identical-looking rows. Every name in the top 20 must appear here -- the
# assertion below fails loudly if the ranking ever changes, rather than silently
# falling back to an ambiguous label.
NAMES = {
 "KEGG_MEDICUS_REFERENCE_ANTIGEN_PROCESSING_AND_PRESENTATION_BY_MHC_CLASS_II_MOLECULES":
     "Ag processing/presentation by MHC-II",
 "KEGG_MEDICUS_PATHOGEN_HTLV_1_TAX_TO_NFY_MEDIATED_TRANSCRIPTION":
     "HTLV-1 Tax to NF-Y transcription",
 "KEGG_ASTHMA": "Asthma",
 "MCLACHLAN_DENTAL_CARIES_UP": "McLachlan dental caries (up)",
 "YU_MYC_TARGETS_DN": "Yu MYC targets (down)",
 "MORI_MATURE_B_LYMPHOCYTE_UP": "Mori mature B lymphocyte (up)",
 "GOBP_PEPTIDE_ANTIGEN_ASSEMBLY_WITH_MHC_CLASS_II_PROTEIN_COMPLEX":
     "Peptide Ag assembly, MHC-II complex",
 "GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_EXOGENOUS_PEPTIDE_ANTIGEN_VIA_MHC_CLASS_II":
     "Ag pres.: exogenous peptide via MHC-II",
 "MORI_LARGE_PRE_BII_LYMPHOCYTE_DN": "Mori large pre-B-II lymphocyte (down)",
 "GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_EXOGENOUS_ANTIGEN":
     "Ag pres.: exogenous antigen",
 "GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_PEPTIDE_OR_POLYSACCHARIDE_ANTIGEN_VIA_MHC_CLASS_II":
     "Ag pres.: peptide/polysacch. via MHC-II",
 "GOBP_PEPTIDE_ANTIGEN_ASSEMBLY_WITH_MHC_PROTEIN_COMPLEX":
     "Peptide Ag assembly, MHC complex",
 "KEGG_INTESTINAL_IMMUNE_NETWORK_FOR_IGA_PRODUCTION":
     "Intestinal immune network for IgA",
 "GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_EXOGENOUS_PEPTIDE_ANTIGEN":
     "Ag pres.: exogenous peptide antigen",
 "GOBP_POSITIVE_REGULATION_OF_CELL_ACTIVATION":
     "Positive regulation of cell activation",
 "KEGG_LEISHMANIA_INFECTION": "Leishmania infection",
 "KEGG_ALLOGRAFT_REJECTION": "Allograft rejection",
 "GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION": "Ag processing and presentation",
 "MORI_IMMATURE_B_LYMPHOCYTE_UP": "Mori immature B lymphocyte (up)",
 "KEGG_ANTIGEN_PROCESSING_AND_PRESENTATION": "Ag processing and presentation",
}

unmapped = sorted(set(O.pathway) - set(NAMES))
assert not unmapped, f"add short labels for: {unmapped}"

O["label"] = [f"[{PREFIX[c]}] {NAMES[p]}" for p, c in zip(O.pathway, O.collection)]
O = O.iloc[::-1].reset_index(drop=True)          # best FDR at the top

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=figsize("col", 1.0))
y = np.arange(len(O))

ax.hlines(y, 0, O.ratio, color=LIGHT, lw=0.6, zorder=1)

smin, smax = O.overlap.min(), O.overlap.max()
size = 8 + 46 * (O.overlap - smin) / (smax - smin)
sc = ax.scatter(O.ratio, y, s=size, c=O.nlogq, cmap="viridis",
                edgecolors="white", linewidths=0.35, zorder=3)

ax.set_yticks(y)
ax.set_yticklabels(O.label, fontsize=5.0)
ax.set_ylim(-0.8, len(O) - 0.2)
ax.set_xlim(0, 1.06)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("Fraction of gene set recovered", fontsize=6.6)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
hgrid(ax, axis="x")

cb = fig.colorbar(sc, ax=ax, fraction=0.038, pad=0.02)
cb.set_label("$-\\log_{10}$ FDR", fontsize=6.2)
cb.ax.tick_params(labelsize=5.6, length=1.8)
cb.outline.set_visible(False)

handles = [Line2D([], [], ls="none", marker="o", mfc=NEUTRAL, mec="white",
                  mew=0.35, ms=np.sqrt(8 + 46 * (n - smin) / (smax - smin)),
                  label=f"{n} genes")
           for n in (smin, int(round((smin + smax) / 2)), smax)]
ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.015, 0.035),
          fontsize=5.6, handletextpad=0.5, labelspacing=0.55,
          borderpad=0.4, title="overlap", title_fontsize=5.6)

fig.tight_layout()
save(fig, "FigS09_ora_pathways")

# ---------------------------------------------------------------- report
full = pd.read_csv(f"{TAB}/bspsd_ora_enrichment.csv")
print(f"  gene sets tested {len(full):,}; FDR < 0.05: {int((full.fdr < 0.05).sum())}")
print(f"  top {TOP_N} by collection: {dict(O.collection.value_counts())}")
print(f"  best FDR: {full.fdr.min():.2e} "
      f"({full.loc[full.fdr.idxmin(), 'pathway']})")
top = full.sort_values("fdr").head(TOP_N)
mhc = top[top.genes.fillna("").str.count("HLA-D") >= 5]
print(f"  of the top {TOP_N}, {len(mhc)} share >= 5 HLA class II genes "
      f"(the same immune block under different set names)")
print(f"  overlap size range {int(top.overlap.min())}-{int(top.overlap.max())} genes; "
      f"recovered fraction {top.eval('overlap/set_size_bg').min():.2f}-"
      f"{top.eval('overlap/set_size_bg').max():.2f}")
print("  Hallmark sets do not reach the top 20; best Hallmark: "
      f"{full[full.collection=='Hallmark'].sort_values('fdr').iloc[0].pathway} "
      f"(FDR {full[full.collection=='Hallmark'].fdr.min():.2e})")
