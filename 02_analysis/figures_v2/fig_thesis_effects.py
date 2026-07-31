"""
Fig 2 (new) -- "What the methodology is worth".

Places the methodological sources of variation in a reported external-validation
C-index on the SAME axis as the difference between the models being compared.
This is the paper's central claim and no existing figure states it.

All numbers computed live from the frozen result tables; nothing hardcoded
except the labels.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from figstyle import *

apply_style()
from decimal import Decimal, ROUND_HALF_UP
def _fmt3(v):
    return str(Decimal(repr(float(v))).quantize(Decimal('0.001'), ROUND_HALF_UP))

# ---------------------------------------------------------------- data
V = load_validation()
B = pd.read_csv(f"{TAB}/published_signature_benchmark_OS.csv" if MODEL=="OS"
                else f"{TAB}/published_signature_benchmark_v2.csv")
# AUDIT A1: use Soft-BSPSD-200 (the primary model), not the 6-model mean that
# the cohort_summary file stores. Every other result in the paper is Soft-200.
PM = pd.read_csv(f"{TAB}/endpoint_audit_centerpiece_per_model.csv")
E = PM[PM.model.eq("Soft-BSPSD-200")]

# 1. endpoint provenance: largest audited shift, same model & expression
endpoint_max = float(E.delta_enhanced_minus_current.max())            # 0.1933 GSE72094
endpoint_2nd = float(E.delta_enhanced_minus_current.sort_values().iloc[-2])  # 0.0728 GSE50081
_rng = PM.groupby("cohort").delta_enhanced_minus_current.agg(["min", "max"])
_r72 = _rng.loc["GSE72094"]

# 2. gene coverage: mean C over adequately-measured vs all cohorts
mean_high = float(V[V.cohort.isin(HIGH_COV)].cindex.mean())
mean_all  = float(V.cindex.mean())
coverage_mean = mean_high - mean_all
# and the per-cohort extreme: the worst low-coverage cohort falls below chance
worst = V.loc[V.cindex.idxmin()]
coverage_worst = float(Decimal('0.5') - Decimal(str(round(float(worst.cindex), 4))))  # exact halfway -> half-up in _fmt3

# 3. scoring convention: inflation from post-hoc direction choice max(C, 1-C)
infl = []
for _, r in B.iterrows():
    for c in CORE:
        try:
            v = float(str(r.get(c + "_C", "")).strip())
        except ValueError:
            continue
        infl.append(max(v, 1 - v) - v)
scoring_max = max(infl)

# 4. model choice: the full spread of every model in the benchmark
# R4.8: the spread must be taken over MUTUALLY COMMENSURABLE models only --
# those carried with their own published coefficients. Mixing in gene sets
# rescored under an imposed direction-only rule compares different questions.
FITTED = B[B.scoring_mode.astype(str).str.strip().eq("[coef]")]
means = pd.to_numeric(FITTED.mean_C, errors="coerce").dropna()
model_spread = float(means.max() - means.min())
N_FITTED = len(means)
bspsd = float(means[FITTED.signature.str.contains("BSPSD", na=False)].iloc[0])
best  = float(means.max())
others = means[~FITTED.signature.str.contains("BSPSD", na=False)]
bspsd_gap = abs(bspsd - float(others.max()))

# ---------------------------------------------------------------- layout
# CBC reframe (note 15): four scientifically meaningful contrasts only.
# Dropped: "worst cohort vs chance" and "our model vs best other model",
# which reintroduced the algorithm-competition framing.
items = [
    ("Endpoint provenance",
     endpoint_max, HIGHLIGHT,
     f"GSE72094, 115-event mismatch; {endpoint_2nd:.3f} in GSE50081\nall six BSPSD variants: {_r72['min']:.3f}–{_r72['max']:.3f}"),
    (f"Model choice\n({N_FITTED} commensurably fitted models)",
     model_spread, BSPSD,
     f"full spread {means.min():.3f}–{means.max():.3f}"),
    ("Cohort inclusion\n(mean, 7 vs 11 cohorts)",
     coverage_mean, RISK,
     f"{mean_high:.3f} to {mean_all:.3f}"),
    ("Scoring convention\n(post-hoc direction)",
     scoring_max, ACCENT,
     "max(C, 1−C) inflation"),
]
items.sort(key=lambda x: x[1])

fig, ax = plt.subplots(figsize=figsize("full", 0.42))
y = np.arange(len(items))

for i, (lab, val, col, note) in enumerate(items):
    is_model = lab.startswith("Model choice") or lab.startswith("Our model")
    ax.barh(i, val, height=0.55, color=col,
            alpha=0.95 if not is_model else 0.55,
            edgecolor=col, linewidth=0.8,
            hatch="///" if is_model else None, zorder=3)
    ax.text(val + 0.004, i, _fmt3(val), va="center", ha="left",
            fontsize=8, fontweight="bold", color=INK, zorder=4)
    ax.text(val + 0.030, i, note, va="center", ha="left",
            fontsize=6.2, color="#6B6B6B", zorder=4)

ax.set_yticks(y)
ax.set_yticklabels([it[0] for it in items], fontsize=7.2)
ax.set_xlabel("Effect on the reported external C-index")
ax.set_xlim(0, max(v for _, v, _, _ in items) * 1.62)
hgrid(ax, axis="x")

# Reference line: the spread of the models being compared. The bars summarise
# different descriptive contrasts on a shared axis (order-of-magnitude only);
# no ratio annotation, per the CBC reframe (note 15).
ax.axvline(model_spread, color=BSPSD, ls=(0, (4, 3)), lw=0.9, zorder=2)
ax.text(model_spread, -0.92, "spread of every\nmodel compared",
        fontsize=6.2, color=BSPSD, ha="center", va="top")

for s in ("left",):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)

fig.tight_layout()
save(fig, "Fig02_methodology_effect_sizes")

print(f"  endpoint max   {endpoint_max:.4f}")
print(f"  coverage worst {coverage_worst:.4f}   mean {coverage_mean:.4f}")
print(f"  model spread   {model_spread:.4f}")
print(f"  scoring max    {scoring_max:.4f}")
