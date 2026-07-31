"""
Review item 3.6 -- PAIRED patient-level bootstrap for model comparisons.

The manuscript's model-comparison intervals are NOT paired-difference intervals:
they are one model's bootstrap C-index interval, against which the other model's
fixed point estimate is checked for containment (see build_equivalence_test.py,
`OLDCOX`, and the caption of Supplementary Table S8, which states that bootstrap
intervals were never regenerated for the reference). That procedure ignores the
positive correlation between two models scored on the same patients, so it is
both the wrong estimand and (usually) too wide.

This script computes the correct thing where the inputs allow it:
    * resample PATIENTS once per replicate (n = 2000, seed 42);
    * recompute BOTH models' C-index on that SAME replicate;
    * take the difference; report the percentile CI and a two-sided bootstrap
      p-value for delta != 0.

WHAT IS AND IS NOT COMPUTABLE
-----------------------------
Computable: Soft-BSPSD-200 vs each of the six verified published comparators on
the four core cohorts. Per-patient comparator scores are re-derived here with the
scoring rules of 02_analysis/scripts/build_published_benchmark_v2.py, and the
resulting point C-indices are asserted against
02_analysis/tables/published_signature_benchmark_v2.csv.

NOT computable: Soft-BSPSD-200 vs the L2-Cox reference. See the audit block at
the top of main() -- the reference exists in this repository only as four frozen
point C-indices; its per-patient linear predictors were never stored, and the
stored coefficient file does not reproduce them. No paired test is fabricated for
that comparison; it is emitted with delta/CI/p as NA and an explicit reason.

Writes 02_analysis/tables/paired_bootstrap_comparisons.csv
"""
import os
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from figstyle import *

DATA = os.path.join(ROOT, "01_data", "external_tier1_core_4")
COHORTS = ["GSE68465", "GSE72094", "GSE31210", "GSE50081"]
CLIN = {
    "GSE72094": "GSE72094_clinical_survival_enhanced.csv",
    "GSE50081": "GSE50081_clinical_survival_enhanced.csv",
    "GSE31210": "GSE31210_clinical_survival_enhanced.csv",
    "GSE68465": "GSE68465_clinical.csv",
}
N_BOOT, SEED, COVERAGE_MIN = 2000, 42, 0.80

# --- comparator panel, copied verbatim from build_published_benchmark_v2.py ---
COMPARATOR_SIGNATURES = {
    "Zhou2022_3gene": {"COL1A1": 0.1446053, "GPX3": -0.2426827, "PLEK2": 0.2697514},
    "Liu2019_glycolysis_4gene": {"AGRN": 0.2486, "AKR1A1": -0.6790,
                                 "DDIT4": 0.1966, "HMMR": 0.3151},
    "Huang2016_NSCLC_6gene": {"ABCC4": -0.22096, "ADRBK2": -0.52732,
                              "KLHL23": -0.64501, "PDS5A": -0.62813,
                              "UHRF1": 0.45151, "ZNF551": -0.28384},
    "Mo2020_hypoxia_4gene": {"XPNPEP1": 1, "SLC2A1": 1, "ANGPTL4": 1, "PFKP": 1},
    "Song2022_necroptosis_5gene": {"RIPK3": -1, "MLKL": 1, "TLR2": -1,
                                   "TNFRSF1A": 1, "ALDH2": -1},
    "Wang2020_immune_18gene": {"ARNTL2": 1, "PLA2G4F": -1, "CYP17A1": -1,
                               "LOXL2": 1, "HMMR": 1, "NKX2-5": 1, "GJB2": 1,
                               "DSG3": 1, "SIX1": -1, "MC4R": -1, "TRPA1": 1,
                               "RAET1L": 1, "KLF4": 1, "HSF2BP": 1, "GRIP1": 1,
                               "PTPRN": 1, "MAPK4": 1, "PLOD2": 1},
}
SIGNATURE_ALIASES = {
    "ADRBK2": ["ADRBK2", "GRK3"],
    "NKX2-5": ["NKX2-5", "NKX2.5", "NKX25"],
    "RAET1L": ["RAET1L", "ULBP6"],
    "KLHL23": ["KLHL23", "KLHL23 PHOSPHO2-KLHL23", "PHOSPHO2-KLHL23"],
}
DISPLAY = {
    "Zhou2022_3gene": "Zhou 2022 (3g)",
    "Liu2019_glycolysis_4gene": "Liu 2019 glycolysis (4g)",
    "Huang2016_NSCLC_6gene": "Huang 2016 NSCLC (6g)",
    "Mo2020_hypoxia_4gene": "Mo 2020 hypoxia (4g)",
    "Song2022_necroptosis_5gene": "Song 2022 necroptosis (5g)",
    "Wang2020_immune_18gene": "Wang 2020 immune (18g)",
}
L2COX_REF = {"GSE68465": 0.5431, "GSE72094": 0.6803,
             "GSE31210": 0.6694, "GSE50081": 0.5790}


# ---------------------------------------------------------------------------
def cindex(ev, t, r):
    """Harrell's C. Risk score is hazardous-high, so it enters negated."""
    return float(concordance_index(np.asarray(t, float),
                                   -np.asarray(r, float),
                                   np.asarray(ev).astype(int)))


def zc(x):
    x = pd.to_numeric(x, errors="coerce").astype(float)
    sd = x.std()
    return (x - x.mean()) / sd if sd and sd > 0 else x * 0.0


def load_cohort(coh):
    """Expression x reconciled endpoint merge -- the frozen patient set."""
    ex = pd.read_csv(os.path.join(DATA, coh, coh + "_gene_symbol_matrix.csv"),
                     low_memory=False)
    ex = ex.rename(columns={ex.columns[0]: "sample_id"})
    cl = pd.read_csv(os.path.join(DATA, coh, CLIN[coh]))
    if "sample_id" not in cl.columns and "name" in cl.columns:
        cl = cl.rename(columns={"name": "sample_id"})
    m = ex.merge(cl[["sample_id", "time_days", "vital_status"]],
                 on="sample_id", how="inner")
    t = pd.to_numeric(m.time_days, errors="coerce")
    e = pd.to_numeric(m.vital_status, errors="coerce")
    ok = t.notna() & e.notna() & (t > 0)
    m = m[ok.values].reset_index(drop=True)
    return (m,
            (pd.to_numeric(m.vital_status) == 1).values,
            pd.to_numeric(m.time_days).values.astype(float))


def score_signature(m, weights):
    sc = np.zeros(len(m))
    found, missing = [], []
    for g, w in weights.items():
        col = None
        for cand in SIGNATURE_ALIASES.get(g, [g]):
            if "expr__" + cand in m.columns:
                col = "expr__" + cand
                break
        if col is None:
            missing.append(g)
            continue
        sc = sc + float(w) * zc(m[col]).values
        found.append(g)
    return sc, found, missing


def frozen_bspsd200(coh):
    src = pd.read_csv(os.path.join(
        FRZ, "B10A_V2_KEY_RISK_SCORES.csv" if coh in ("GSE72094", "GSE50081")
        else "B8A_SOFT_BSPSD_PRIMARY7_RISK_SCORES_LONG.csv"))
    d = src[(src.cohort == coh) & (src.model == "Soft-BSPSD-200")]
    if "geo_unsupervised_zscore" in set(d.scoring_mode):
        d = d[d.scoring_mode == "geo_unsupervised_zscore"]
    if (d.coefficient_mode == "freq_weighted").any():
        d = d[d.coefficient_mode == "freq_weighted"]
    d = d.drop_duplicates("row_index").sort_values("row_index")
    t = pd.to_numeric(d.time, errors="coerce")
    e = pd.to_numeric(d.event, errors="coerce")
    r = pd.to_numeric(d.risk_score, errors="coerce")
    ok = t.notna() & e.notna() & r.notna() & (t > 0)
    return (e[ok].values == 1), t[ok].values.astype(float), r[ok].values.astype(float)


# ---------------------------------------------------------------------------
def l2cox_audit():
    """Can the L2-Cox reference be scored per patient? Documented, not assumed."""
    print("=" * 78)
    print("AUDIT: is a PAIRED test against the L2-Cox reference computable?")
    print("=" * 78)
    coefs = pd.read_csv(os.path.join(MODL, "OLD_tcga_cox_reference_coefficients.csv"))
    print(f"  stored artefact: OLD_tcga_cox_reference_coefficients.csv "
          f"({len(coefs)} genes, columns {list(coefs.columns)})")
    print("  stored per-patient linear predictors: NONE FOUND. The only "
          "per-patient score files in\n  this repository "
          "(B10A_V2_KEY_RISK_SCORES.csv, B8A_SOFT_BSPSD_PRIMARY7_RISK_SCORES_LONG.csv,\n"
          "  soft_bspsd200_persample_ALL.csv) contain BSPSD / Soft-BSPSD models only.")
    rows = []
    for coh in COHORTS:
        m, ev, tt = load_cohort(coh)
        pairs = [(g, c) for g, c in zip(coefs.gene_symbol, coefs.coef)
                 if "expr__" + str(g) in m.columns]
        Z = np.column_stack([zc(m["expr__" + g]).values for g, _ in pairs])
        b = np.array([c for _, c in pairs], float)
        c_z = cindex(ev, tt, Z @ b)
        raw = np.column_stack([pd.to_numeric(m["expr__" + g], errors="coerce")
                               .astype(float).values for g, _ in pairs])
        raw = np.where(np.isnan(raw), np.nanmedian(raw, axis=0), raw)
        c_raw = cindex(ev, tt, raw @ b)
        rows.append((coh, len(pairs), L2COX_REF[coh], c_z, c_raw))
    print("\n  reconstruction attempt from the stored coefficients:")
    print("  cohort     genes  frozen C   z-score C  raw-expr C")
    for coh, ng, tgt, cz, cr in rows:
        print(f"  {coh:<10} {ng:5d}  {tgt:8.4f}   {cz:9.4f}  {cr:10.4f}")
    err = max(min(abs(cz - t), abs(cr - t)) for _, _, t, cz, cr in rows)
    print(f"\n  worst-case |reconstructed - frozen| = {err:.4f}.")
    print("  The frozen values are labelled `old_cohort_adaptive_cox_cindex` in the")
    print("  source-of-truth script b10a_v2_bspsd_on_exact_enhanced_endpoint_4core.py,")
    print("  i.e. the reference was scored by a COHORT-ADAPTIVE procedure that is not")
    print("  recoverable from a fixed coefficient vector. Reconstruction therefore")
    print("  fails and NO paired test against the L2-Cox reference is reported.")
    print("=" * 78 + "\n")
    return rows


# ---------------------------------------------------------------------------
def main():
    l2cox_audit()

    bench = pd.read_csv(os.path.join(TAB, "published_signature_benchmark_v2.csv"))
    bench = bench.set_index("signature")

    per_cohort = {}       # cohort -> dict(model -> score vector), plus ev/t
    for coh in COHORTS:
        m, ev, tt = load_cohort(coh)
        fev, ftt, frr = frozen_bspsd200(coh)
        assert len(fev) == len(ev) and (fev == ev).all() and np.allclose(ftt, tt), \
            f"{coh}: frozen per-patient rows are not aligned with the merge"
        scores = {"Soft-BSPSD-200": frr}
        cov = {"Soft-BSPSD-200": "frozen"}
        for key, w in COMPARATOR_SIGNATURES.items():
            sc, found, missing = score_signature(m, w)
            if len(found) / len(w) < COVERAGE_MIN:
                continue
            scores[DISPLAY[key]] = sc
            cov[DISPLAY[key]] = f"{len(found)}/{len(w)}"
        per_cohort[coh] = dict(ev=ev, t=tt, scores=scores, cov=cov)

        # reproduce the published point estimates before trusting the pairing
        for name, sc in scores.items():
            c = cindex(ev, tt, sc)
            key = "Soft-BSPSD-200 (ours)" if name == "Soft-BSPSD-200" else name
            ref = bench.loc[key, coh + "_C"]
            assert abs(c - float(ref)) < 1.5e-3, (coh, name, c, ref)
        print(f"  {coh}: {len(scores)} models reproduce their frozen C-index "
              f"(n={len(ev)}, events={int(ev.sum())})")

    # ---------------- paired bootstrap -------------------------------------
    print(f"\nPaired patient-level bootstrap: {N_BOOT} replicates, seed {SEED}")
    boot_c = {}           # cohort -> model -> array of bootstrap C-indices
    for coh in COHORTS:
        d = per_cohort[coh]
        ev, tt = d["ev"], d["t"]
        n = len(ev)
        rng = np.random.default_rng(SEED)
        names = list(d["scores"])
        acc = {nm: [] for nm in names}
        kept = 0
        for _ in range(N_BOOT):
            i = rng.integers(0, n, n)          # ONE patient resample ...
            if ev[i].sum() < 3:
                continue
            e_b, t_b = ev[i], tt[i]
            for nm in names:                   # ... shared by every model
                acc[nm].append(cindex(e_b, t_b, d["scores"][nm][i]))
            kept += 1
        boot_c[coh] = {nm: np.asarray(v) for nm, v in acc.items()}
        print(f"  {coh}: {kept}/{N_BOOT} replicates retained")

    def boot_p(delta):
        """Two-sided bootstrap p for H0: delta = 0, (r+1)/(B+1) convention."""
        B = len(delta)
        lo = (1 + np.sum(delta <= 0)) / (B + 1)
        hi = (1 + np.sum(delta >= 0)) / (B + 1)
        return float(min(1.0, 2 * min(lo, hi)))

    rows = []
    A = "Soft-BSPSD-200"
    for coh in COHORTS:
        d = per_cohort[coh]
        ev, tt = d["ev"], d["t"]
        cA = cindex(ev, tt, d["scores"][A])
        for B_ in [nm for nm in d["scores"] if nm != A]:
            cB = cindex(ev, tt, d["scores"][B_])
            delta = boot_c[coh][A] - boot_c[coh][B_]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            rows.append(dict(
                cohort=coh, model_a=A, model_b=B_,
                c_a=round(cA, 4), c_b=round(cB, 4), delta=round(cA - cB, 4),
                ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                p_value=round(boot_p(delta), 4),
                n_patients=len(ev), n_events=int(ev.sum()),
                n_boot=len(delta), method="paired patient-level bootstrap",
                coverage_b=d["cov"][B_], note=""))

        # L2-Cox: emitted, but explicitly NOT tested
        rows.append(dict(
            cohort=coh, model_a=A, model_b="L2-Cox reference",
            c_a=round(cA, 4), c_b=L2COX_REF[coh],
            delta=round(cA - L2COX_REF[coh], 4),
            ci_lo=np.nan, ci_hi=np.nan, p_value=np.nan,
            n_patients=len(ev), n_events=int(ev.sum()), n_boot=0,
            method="NOT COMPUTABLE - no paired test",
            coverage_b="n/a",
            note="per-patient linear predictors for the L2-Cox reference are not "
                 "stored anywhere in the repository and are not reproducible from "
                 "OLD_tcga_cox_reference_coefficients.csv (cohort-adaptive scoring); "
                 "delta is a difference of point estimates only, with no valid CI "
                 "or p-value"))

    # ---------------- mean over the 4 core cohorts -------------------------
    common = set.intersection(*[set(per_cohort[c]["scores"]) for c in COHORTS])
    nb = min(len(boot_c[c][A]) for c in COHORTS)
    for B_ in sorted(common - {A}):
        deltas = np.mean([(boot_c[c][A][:nb] - boot_c[c][B_][:nb])
                          for c in COHORTS], axis=0)
        obs = np.mean([cindex(per_cohort[c]["ev"], per_cohort[c]["t"],
                              per_cohort[c]["scores"][A])
                       - cindex(per_cohort[c]["ev"], per_cohort[c]["t"],
                                per_cohort[c]["scores"][B_]) for c in COHORTS])
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        rows.append(dict(
            cohort="MEAN(4 core)", model_a=A, model_b=B_,
            c_a=np.nan, c_b=np.nan, delta=round(float(obs), 4),
            ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
            p_value=round(boot_p(deltas), 4),
            n_patients=int(sum(len(per_cohort[c]["ev"]) for c in COHORTS)),
            n_events=int(sum(per_cohort[c]["ev"].sum() for c in COHORTS)),
            n_boot=nb,
            method="paired bootstrap, mean of per-cohort deltas per replicate",
            coverage_b="", note="cohorts resampled independently within a replicate"))

    R = pd.DataFrame(rows)

    # Benjamini-Hochberg over the per-cohort comparisons only (the MEAN rows are
    # not independent of them, and the L2-Cox rows carry no p-value).
    from statsmodels.stats.multitest import multipletests
    fam = R.p_value.notna() & (R.cohort != "MEAN(4 core)")
    R["q_value_BH"] = np.nan
    R.loc[fam, "q_value_BH"] = multipletests(
        R.loc[fam, "p_value"].values, method="fdr_bh")[1].round(4)

    out = os.path.join(TAB, "paired_bootstrap_comparisons.csv")
    R.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    print()
    print(R[["cohort", "model_b", "c_a", "c_b", "delta", "ci_lo", "ci_hi",
             "p_value", "q_value_BH", "n_patients", "n_events"]].to_string(index=False))
    print(f"\nWROTE {out}")

    sig = R[(R.p_value.notna()) & (R.p_value < 0.05)]
    print(f"\nsignificant paired differences (p < 0.05): {len(sig)} of "
          f"{int(R.p_value.notna().sum())} computable comparisons")
    if len(sig):
        print(sig[["cohort", "model_b", "delta", "ci_lo", "ci_hi",
                   "p_value", "q_value_BH"]].to_string(index=False))
    q = R[(R.q_value_BH.notna()) & (R.q_value_BH < 0.05)]
    print(f"\nsurviving Benjamini-Hochberg FDR < 0.05 across the "
          f"{int(fam.sum())} per-cohort comparisons: {len(q)}")
    if len(q):
        print(q[["cohort", "model_b", "delta", "p_value",
                 "q_value_BH"]].to_string(index=False))


if __name__ == "__main__":
    main()
