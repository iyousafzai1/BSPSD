"""
Shared re-scoring core for the two journal-revision analyses.

NO model refitting. NO bootstrap redevelopment. The Soft-BSPSD-200 coefficients
are read frozen from 01_data/models/SoftBSPSD-50-100-200_coefficients.csv and are
never touched.

Scoring rule (must match the frozen pipeline, see 02_analysis/run_all.py::zc):

    risk_i = sum_{g in signature AND g on platform}  soft_coef_g * z_g(expr_ig)

    z_g  = within-cohort gene-wise z-score, pandas .std() (ddof=1);
           a gene with zero variance contributes 0;
           a gene absent from the platform is simply omitted.

Concordance: lifelines.concordance_index(time, -risk, event) is numerically
identical (<5e-5) to the sksurv concordance_index_censored(event, time, risk)
used by the frozen pipeline -- verified against validation_11cohort_tiered.csv.
"""
import os
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from figstyle import ROOT, TAB, MODL, HIGH_COV, LOW_COV, CORE, ALL11

D   = os.path.join(ROOT, "01_data")
T1  = os.path.join(D, "external_tier1_core_4")
T2  = os.path.join(D, "external_tier2_highcov_added_3")
T3  = os.path.join(D, "external_tier3_lowcov_added_4")


# ---------------------------------------------------------------- coefficients
def load_coefficients(model="200"):
    cf = pd.read_csv(os.path.join(MODL, "SoftBSPSD-50-100-200_coefficients.csv"))
    s = cf[cf.soft_model.astype(str).str.contains(model)][["gene_symbol", "soft_coef"]].dropna()
    return dict(zip(s.gene_symbol, s.soft_coef))


# ------------------------------------------------------------------- z-scoring
def zc(x):
    """Exactly the frozen pipeline's z-score (run_all.py line 15)."""
    x = pd.to_numeric(x, errors="coerce").astype(float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


# ------------------------------------------------------- per-cohort expression
# Each entry: (expression file, id column, clinical file, clinical id column,
#              strip 'expr__' prefix?)
_SPEC = {
    "GSE31210": dict(expr=f"{T1}/GSE31210/GSE31210_gene_symbol_matrix.csv", eid="sample_id",
                     clin=f"{T1}/GSE31210/GSE31210_clinical_survival_enhanced.csv", cid="sample_id"),
    "GSE50081": dict(expr=f"{T1}/GSE50081/GSE50081_gene_symbol_matrix.csv", eid="sample_id",
                     clin=f"{T1}/GSE50081/GSE50081_clinical_survival_enhanced.csv", cid="sample_id"),
    "GSE68465": dict(expr=f"{T1}/GSE68465/GSE68465_gene_symbol_matrix.csv", eid="sample_id",
                     clin=f"{T1}/GSE68465/GSE68465_clinical.csv", cid="name"),
    "GSE72094": dict(expr=f"{T1}/GSE72094/GSE72094_gene_symbol_matrix.csv", eid="sample_id",
                     clin=f"{T1}/GSE72094/GSE72094_clinical_survival_enhanced.csv", cid="sample_id"),
    "GSE13213": dict(expr=f"{T2}/GSE13213/GSE13213_expr_clean_ORIGINAL.csv", eid=0,
                     clin=f"{T2}/GSE13213/GSE13213_merged.csv", cid="name"),
    "GSE30219": dict(expr=f"{T2}/GSE30219/GSE30219_merged.csv", eid=0, clin=None, cid=None),
    "GSE37745": dict(expr=f"{T2}/GSE37745/GSE37745_merged.csv", eid=0, clin=None, cid=None),
    "GSE41271": dict(expr=f"{T3}/GSE41271/GSE41271_merged.csv", eid=0, clin=None, cid=None),
    "GSE68571": dict(expr=f"{T3}/GSE68571/GSE68571_merged.csv", eid=0, clin=None, cid=None),
    "GSE11969": dict(expr=f"{T3}/GSE11969/GSE11969_expr_clean_ORIGINAL.csv", eid=0,
                     clin=f"{T3}/GSE11969/GSE11969_merged.csv", cid="name"),
    "GSE26939": dict(expr=f"{T3}/GSE26939/GSE26939_expr_clean_ORIGINAL.csv", eid=0,
                     clin=f"{T3}/GSE26939/GSE26939_merged.csv", cid="Unnamed: 0"),
}


def _header(path):
    return pd.read_csv(path, nrows=0).columns.tolist()


def load_cohort(cohort, genes):
    """Return (expr_df[gene columns present], time, event, sample ids).

    Only the signature columns are read off disk (usecols), so the 50-90 MB
    matrices never land in memory in full.
    """
    sp = _SPEC[cohort]
    cols = _header(sp["expr"])
    idcol = cols[sp["eid"]] if isinstance(sp["eid"], int) else sp["eid"]

    # map signature gene -> actual column name (handles the "expr__" prefix)
    colmap = {}
    for c in cols:
        g = c[6:] if c.startswith("expr__") else c
        if g in genes and g not in colmap:
            colmap[g] = c

    need = [idcol] + list(colmap.values())
    if sp["clin"] is None:                       # survival lives in the same file
        need += ["time_days", "vital_status"]
    ex = pd.read_csv(sp["expr"], usecols=need)
    ex = ex.rename(columns={v: k for k, v in colmap.items()})
    ex = ex.rename(columns={idcol: "_sid"})
    ex["_sid"] = ex["_sid"].astype(str)

    if sp["clin"] is not None:
        cl = pd.read_csv(sp["clin"], usecols=[sp["cid"], "time_days", "vital_status"])
        cl = cl.rename(columns={sp["cid"]: "_sid"})
        cl["_sid"] = cl["_sid"].astype(str)
        ex = ex.merge(cl, on="_sid", how="inner")

    # IMPORTANT -- matches the frozen pipeline exactly: gene z-scores are computed
    # over EVERY sample present in the cohort file, and only afterwards are the
    # patients with unusable follow-up dropped. Doing the filter first shifts the
    # gene means/SDs and breaks reproduction (verified on GSE11969, GSE31210).
    t = pd.to_numeric(ex["time_days"], errors="coerce")
    e = pd.to_numeric(ex["vital_status"], errors="coerce")
    ok = (t.notna() & e.notna() & (t > 0)).values

    gcols = [g for g in colmap if g in ex.columns]
    if cohort == "GSE13213":
        # Agilent two-colour cohort: 1,226 missing spots across 41 signature
        # genes. The frozen pipeline imputes the gene median (reproduces r=1.000).
        sub = ex[gcols].apply(pd.to_numeric, errors="coerce")
        ex[gcols] = sub.fillna(sub.median())

    return (ex[gcols], t.values.astype(float),
            (e.values == 1).astype(int), ex["_sid"].values, ok)


# --------------------------------------------------------------------- scoring
# Population over which the within-cohort gene z-scores are computed. Ten of the
# eleven cohorts were frozen by a pipeline that z-scored every sample in the file
# and only then dropped patients with unusable follow-up ("all"). GSE72094 was
# frozen by the later B10A/v2 pipeline, which z-scored the analysis set
# ("valid"). Both are reproduced exactly below; the choice is empirical, not a
# preference, and switching it costs GSE72094 r=1.0 -> 0.99997.
ZPOP = {c: "all" for c in ALL11}
ZPOP["GSE72094"] = "valid"


def zmatrix(expr):
    """Pre-compute the within-cohort z-scored matrix once (n x g)."""
    return pd.DataFrame({g: zc(expr[g]).values for g in expr.columns})


def prepare(cohort, genes):
    """Cohort-ready (Z, time, event) on the analysis set, frozen-pipeline exact."""
    expr, t, e, sid, ok = load_cohort(cohort, genes)
    if ZPOP[cohort] == "valid":
        Z = zmatrix(expr.loc[ok].reset_index(drop=True))
    else:
        Z = zmatrix(expr).loc[ok].reset_index(drop=True)
    return Z, t[ok], e[ok]


def score_from_z(Z, coef, use_genes=None, equal_weight=False):
    genes = list(Z.columns) if use_genes is None else [g for g in use_genes if g in Z.columns]
    if not genes:
        return np.zeros(len(Z))
    w = np.array([np.sign(coef[g]) if equal_weight else coef[g] for g in genes], float)
    return Z[genes].values @ w


def cidx(time, event, risk):
    """sksurv-convention concordance: higher risk == shorter survival."""
    return concordance_index(np.asarray(time, float),
                             -np.asarray(risk, float),
                             np.asarray(event, int))
