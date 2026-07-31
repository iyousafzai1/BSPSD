# Code and frozen outputs for: *Endpoint Definition Reshapes Transcriptomic Prognostic Signatures in Lung Adenocarcinoma: A Leakage-Controlled Multi-Cohort Study*

This repository reproduces the figures, tables and headline numbers of the
paper (Computational Biology and Chemistry). It contains the analysis and
figure-generation scripts together with the **frozen intermediate outputs**
(gene stability rankings, model coefficients, per-cohort summaries) needed to
regenerate every result.

## Layout

```
01_data/
  frozen_intermediates/   bootstrap gene-stability rankings (2,000 resamples)
  models/                 frozen coefficients: Soft-BSPSD-50/100/200, hard
                          variants, matched L2-Cox reference
02_analysis/
  tables/                 per-cohort validation, meta-analysis, benchmark,
                          coefficient and enrichment summary tables (CSV)
  figures_v2/             all analysis + figure scripts; figstyle.py is shared
03_figures/v2_OS/         output directory (figures are written here)
requirements.txt
LICENSE
```

## Data provenance

Raw expression matrices are **public and are not redistributed here**:

- **Development:** TCGA-LUAD (The Cancer Genome Atlas), 398 patients, RNA-seq
  (TPM, log2). Available from the GDC / TCGA.
- **External validation (11 GEO cohorts):** GSE68465, GSE72094, GSE31210,
  GSE50081, GSE13213, GSE30219, GSE37745, GSE41271, GSE11969, GSE68571,
  GSE26939.

The **frozen intermediate outputs** derived from those data (selection
frequencies, coefficients, per-cohort C-indices, hazard ratios, enrichment
tables) are included so that all figures and tables regenerate without
re-downloading the raw data.

## Reproducing the results

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cd 02_analysis/figures_v2
python fig_endpoint_biology.py     # Fig. 3  (endpoint reshapes biology)
python fig_thesis_effects.py       # Fig. 9  (relative-magnitude synthesis)
python fig_meta_forest.py          # 5-OS-cohort hazard-ratio meta-analysis
python fig_endpoint_slope.py       # endpoint-provenance C-index shift
python fig_workflow.py             # study workflow
# ... remaining fig_*.py scripts
```

Figures are written to `03_figures/v2_OS/`. The primary overall-survival model
is selected by default (`BSPSD_MODEL=OS`).

Two figures additionally require the public GEO expression matrices (not
included): `fig_coverage_matrix.py` and `fig_signature_heatmap.py`. Download the
corresponding cohorts from GEO to regenerate those.

## Random seeds

All stochastic procedures use fixed seeds: the patient-level percentile and
paired bootstraps use **seed 42**; the controlled gene-masking analysis uses
**seed 20260721** (`analysis_coverage_masking.py`). Seeds are set at the top of
each script.

## License

Code is released under the MIT License (see `LICENSE`). The underlying TCGA and
GEO data are subject to their respective providers' terms.
