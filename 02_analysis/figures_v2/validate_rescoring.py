"""
VALIDATION GATE.

Recompute the Soft-BSPSD-200 score from raw expression using the documented rule
and check it reproduces the frozen canonical scores in
02_analysis/tables/soft_bspsd200_persample_ALL.csv.

Pass criteria: Pearson r > 0.999 and C-index agreeing to ~3 decimals.
If this fails, the two revision analyses must not be run.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from figstyle import TAB, ALL11, HIGH_COV
from rescore_core import load_coefficients, prepare, score_from_z, cidx

COEF = load_coefficients("200")
GENES = set(COEF)

frozen = pd.read_csv(os.path.join(TAB, "soft_bspsd200_persample_ALL.csv"))
val = pd.read_csv(os.path.join(TAB, "validation_11cohort_tiered.csv")).set_index("cohort")

rows = []
for c in ALL11:
    Z, t, e = prepare(c, GENES)
    r = score_from_z(Z, COEF)
    fz = frozen[frozen.cohort == c]
    same_rows = (len(r) == len(fz)) and np.allclose(t, fz.time.values)
    pr = pearsonr(r, fz.risk_score.values)[0] if same_rows else np.nan
    sr = spearmanr(r, fz.risk_score.values)[0] if same_rows else np.nan
    ci_new, ci_frz = cidx(t, e, r), float(val.loc[c, "cindex"])
    rows.append(dict(cohort=c, tier="high" if c in HIGH_COV else "low",
                     n=len(t), n_frozen=len(fz), row_order_matches=same_rows,
                     n_genes_available=Z.shape[1],
                     pct_coverage=round(100 * Z.shape[1] / 200, 1),
                     cindex_recomputed=round(ci_new, 4), cindex_frozen=round(ci_frz, 4),
                     delta_cindex=round(ci_new - ci_frz, 5),
                     pearson_r=round(pr, 8), spearman_r=round(sr, 8)))

G = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(G.to_string(index=False))

ok_c = bool((G.delta_cindex.abs() < 5e-4).all())
ok_r = bool((G.pearson_r > 0.999).all())
print(f"\nGATE  C-index  max |delta| = {G.delta_cindex.abs().max():.5f}   -> {'PASS' if ok_c else 'FAIL'}")
print(f"GATE  Pearson  min r       = {G.pearson_r.min():.8f} -> {'PASS' if ok_r else 'FAIL'}")
print(f"GATE  exact (r == 1.0) in {int((G.pearson_r >= 1 - 1e-12).sum())}/11 cohorts")
print(f"OVERALL: {'PASS' if (ok_c and ok_r) else 'FAIL'}")
G.to_csv(os.path.join(TAB, "rescoring_validation_gate.csv"), index=False)
print("wrote tables/rescoring_validation_gate.csv")
