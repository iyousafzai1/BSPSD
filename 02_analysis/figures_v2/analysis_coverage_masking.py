"""
ANALYSIS 1 -- GENE MASKING: isolating the causal effect of platform coverage.

The manuscript contrasts 7 high-coverage cohorts against 4 low-coverage cohorts,
but those tiers also differ in platform, era, case mix and endpoint. Coverage is
therefore confounded with everything else. This experiment removes the confound:

    for each high-coverage cohort H and each low-coverage platform L,
    delete from H exactly the signature genes that L cannot measure, re-score,
    recompute the C-index.

Patients, endpoint, biology, platform and follow-up are all held fixed; only gene
availability moves. A random-masking control (same k, 200 draws) separates
"which genes are lost" from "how many genes are lost".

NO refitting: soft_coef is read frozen and never altered.

Outputs
  02_analysis/tables/coverage_masking_experiment.csv
  03_figures/v2/FigS10_coverage_masking.{pdf,png}
"""
import os
import numpy as np
import pandas as pd

from figstyle import *            # noqa: F401,F403
from rescore_core import load_coefficients, load_cohort, prepare, score_from_z, cidx

apply_style()

SEED = 20260721
N_RAND = 200
FRACTIONS = [1.00, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60]

COEF = load_coefficients("200")
GENES = set(COEF)
SIG = sorted(GENES)

print("Loading cohorts (signature columns only)...")
COH = {}                                   # cohort -> (Z, t, e)
AVAIL = {}                                 # cohort -> list of signature genes present
for c in ALL11:
    Z, t, e = prepare(c, GENES)
    COH[c] = (Z, t, e)
    AVAIL[c] = list(Z.columns)
    print(f"  {c:10s} n={len(t):4d} events={int(e.sum()):4d} genes={Z.shape[1]:3d}")

rng = np.random.default_rng(SEED)
rows = []

# ---------------------------------------------------------------------------
# (1) real platform masks + matched random controls
# ---------------------------------------------------------------------------
print("\nReal platform masks + random controls...")
for H in HIGH_COV:
    Z, t, e = COH[H]
    full_genes = AVAIL[H]
    c_full = cidx(t, e, score_from_z(Z, COEF, full_genes))

    for L in LOW_COV:
        l_genes = set(AVAIL[L])
        retained = [g for g in full_genes if g in l_genes]
        k = len(full_genes) - len(retained)
        c_mask = cidx(t, e, score_from_z(Z, COEF, retained)) if retained else np.nan

        # random control: drop k genes at random from H's available set
        rc = np.empty(N_RAND)
        for i in range(N_RAND):
            keep = rng.choice(full_genes, size=len(retained), replace=False)
            rc[i] = cidx(t, e, score_from_z(Z, COEF, list(keep)))
        # one-sided empirical p: how often does random masking hurt as much?
        p_emp = float((rc <= c_mask).mean())

        rows.append(dict(
            experiment="real_platform_mask", host_cohort=H, mask_pattern=L,
            n=len(t), events=int(e.sum()),
            genes_full=len(full_genes), genes_retained=len(retained), genes_masked=k,
            frac_retained=round(len(retained) / len(full_genes), 4),
            pct_of_200=round(100 * len(retained) / 200, 1),
            cindex_full=round(c_full, 4), cindex_masked=round(c_mask, 4),
            delta_cindex=round(c_mask - c_full, 4),
            rand_cindex_mean=round(rc.mean(), 4),
            rand_cindex_lo=round(np.percentile(rc, 2.5), 4),
            rand_cindex_hi=round(np.percentile(rc, 97.5), 4),
            rand_delta_mean=round(rc.mean() - c_full, 4),
            real_minus_random=round(c_mask - rc.mean(), 4),
            p_random_worse_or_equal=round(p_emp, 4),
        ))
        print(f"  {H} <- {L:9s} keep {len(retained):3d}/{len(full_genes):3d} "
              f"C {c_full:.4f} -> {c_mask:.4f} ({c_mask-c_full:+.4f}) | "
              f"random {rc.mean():.4f} [{np.percentile(rc,2.5):.4f},{np.percentile(rc,97.5):.4f}]")

# ---------------------------------------------------------------------------
# (2) coverage-threshold sensitivity curve (random subsets, per high-cov cohort)
# ---------------------------------------------------------------------------
print("\nCoverage-threshold sensitivity curve...")
for H in HIGH_COV:
    Z, t, e = COH[H]
    full_genes = AVAIL[H]
    c_full = cidx(t, e, score_from_z(Z, COEF, full_genes))
    for f in FRACTIONS:
        k_keep = min(int(round(200 * f)), len(full_genes))
        if k_keep == len(full_genes):
            vals = np.array([c_full])
        else:
            vals = np.empty(N_RAND)
            for i in range(N_RAND):
                keep = rng.choice(full_genes, size=k_keep, replace=False)
                vals[i] = cidx(t, e, score_from_z(Z, COEF, list(keep)))
        rows.append(dict(
            experiment="coverage_curve", host_cohort=H, mask_pattern=f"frac_{f:.2f}",
            n=len(t), events=int(e.sum()),
            genes_full=len(full_genes), genes_retained=k_keep,
            genes_masked=len(full_genes) - k_keep,
            frac_retained=round(k_keep / len(full_genes), 4),
            pct_of_200=round(100 * k_keep / 200, 1),
            cindex_full=round(c_full, 4), cindex_masked=round(float(vals.mean()), 4),
            delta_cindex=round(float(vals.mean() - c_full), 4),
            rand_cindex_mean=round(float(vals.mean()), 4),
            rand_cindex_lo=round(float(np.percentile(vals, 2.5)), 4),
            rand_cindex_hi=round(float(np.percentile(vals, 97.5)), 4),
            rand_delta_mean=round(float(vals.mean() - c_full), 4),
            real_minus_random=0.0, p_random_worse_or_equal=np.nan,
        ))
    print(f"  {H} done")

# ---------------------------------------------------------------------------
# (3) attribution: how much of each low-coverage cohort's observed C-index is
#     explainable by its gene coverage alone? Compare the actual C-index of L
#     with the mean C-index the 7 high-coverage cohorts reach once L's exact
#     gene pattern is imposed on them. The residual is everything coverage does
#     NOT explain (platform chemistry, era, case mix, endpoint, sample size).
# ---------------------------------------------------------------------------
val = load_validation().set_index("cohort")
_real = pd.DataFrame([r for r in rows if r["experiment"] == "real_platform_mask"])
for L in LOW_COV:
    sub = _real[_real.mask_pattern == L]
    expected = float(sub.cindex_masked.mean())
    actual = float(val.loc[L, "cindex"])
    rows.append(dict(
        experiment="coverage_attribution", host_cohort=L, mask_pattern=L,
        n=int(val.loc[L, "n"]), events=int(val.loc[L, "events"]),
        genes_full=200, genes_retained=len(AVAIL[L]),
        genes_masked=200 - len(AVAIL[L]),
        frac_retained=round(len(AVAIL[L]) / 200, 4),
        pct_of_200=round(100 * len(AVAIL[L]) / 200, 1),
        cindex_full=round(float(sub.cindex_full.mean()), 4),
        cindex_masked=round(expected, 4),
        delta_cindex=round(actual - expected, 4),     # residual, not coverage
        rand_cindex_mean=round(actual, 4),
        rand_cindex_lo=round(float(val.loc[L, "ci_low"]), 4),
        rand_cindex_hi=round(float(val.loc[L, "ci_high"]), 4),
        rand_delta_mean=round(float(sub.delta_cindex.mean()), 4),
        real_minus_random=round(actual - expected, 4),
        p_random_worse_or_equal=np.nan))

R = pd.DataFrame(rows)
R.to_csv(os.path.join(TAB, "coverage_masking_experiment.csv"), index=False)
print(f"\nwrote tables/coverage_masking_experiment.csv  ({len(R)} rows)")

print("\n--- attribution: coverage-predicted vs observed low-coverage C-index ---")
att = R[R.experiment == "coverage_attribution"]
for _, r in att.iterrows():
    print(f"  {r.host_cohort} ({r.pct_of_200:.0f}% cov): coverage predicts "
          f"C={r.cindex_masked:.4f}, observed C={r.rand_cindex_mean:.4f}, "
          f"residual {r.delta_cindex:+.4f}")
print(f"  mean |residual| = {att.delta_cindex.abs().mean():.4f} vs "
      f"mean |coverage effect| = {att.rand_delta_mean.abs().mean():.4f}")

# ---------------------------------------------------------------------------
# aggregate summary printed for the report
# ---------------------------------------------------------------------------
real = R[R.experiment == "real_platform_mask"]
print("\n--- mean delta C-index per masking pattern (averaged over the 7 hosts) ---")
agg = real.groupby("mask_pattern").agg(
    pct_kept=("pct_of_200", "mean"),
    mean_delta_real=("delta_cindex", "mean"),
    mean_delta_random=("rand_delta_mean", "mean"),
    mean_real_minus_random=("real_minus_random", "mean"),
).sort_values("pct_kept", ascending=False)
print(agg.round(4).to_string())
print(f"\nOverall mean delta C (real masks)   = {real.delta_cindex.mean():+.4f}")
print(f"Overall mean delta C (random ctrl)  = {real.rand_delta_mean.mean():+.4f}")
print(f"Observed low-cov minus high-cov gap in the paper "
      f"(from validation table) is computed separately.")

curve = R[R.experiment == "coverage_curve"].copy()
# nominal target fraction, so the 7 cohorts share an x-grid (GSE72094 and
# GSE13213 top out at 97%/98.5% of the 200 genes and would otherwise each form
# their own singleton bin)
curve["frac_nominal"] = curve.mask_pattern.str.replace("frac_", "").astype(float)
curve["x"] = 100 * curve.frac_nominal
print("\n--- coverage curve, mean over 7 high-coverage cohorts ---")
cc = curve.groupby("x").agg(
    mean_cindex=("cindex_masked", "mean"),
    mean_delta=("delta_cindex", "mean")).sort_index(ascending=False)
print(cc.round(4).to_string())

# how much of the published high-vs-low tier gap does coverage actually explain?
val = load_validation().set_index("cohort")
gap = val.loc[HIGH_COV, "cindex"].mean() - val.loc[LOW_COV, "cindex"].mean()
print(f"\nPublished tier gap: high-cov mean C = {val.loc[HIGH_COV,'cindex'].mean():.4f}, "
      f"low-cov mean C = {val.loc[LOW_COV,'cindex'].mean():.4f}, gap = {gap:+.4f}")
print(f"Coverage-attributable loss (mean real mask) = {real.delta_cindex.mean():+.4f} "
      f"-> explains {100*abs(real.delta_cindex.mean())/abs(gap):.0f}% of the gap")

# ---------------------------------------------------------------------------
# FIGURE
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=figsize("full", 0.42))
ax = axes[0]

for H in HIGH_COV:
    sub = curve[curve.host_cohort == H].sort_values("x")
    ax.plot(sub.x, sub.cindex_masked, color=NEUTRAL, lw=0.8, alpha=0.55,
            marker="o", ms=2.2, zorder=2)

mean_curve = curve.groupby("x").cindex_masked.mean().sort_index()
ax.plot(mean_curve.index, mean_curve.values, color=BSPSD, lw=2.0, marker="o", ms=4,
        zorder=4, label="mean of 7 high-cov cohorts")

ax.set_xlim(56, 104)
ax.invert_xaxis()
ax.set_ylim(0.52, 0.70)

# the 97% coverage threshold the manuscript uses to split the tiers
ax.axvline(97, color=HIGHLIGHT, ls="--", lw=1.0, zorder=1)
ax.text(95.6, 0.697, "97% threshold", color=HIGHLIGHT, fontsize=6.0,
        rotation=90, va="top", ha="center")

# real low-coverage platform patterns, imposed on the high-coverage cohorts
for L in LOW_COV:
    x = 100 * len(AVAIL[L]) / 200
    y = real[real.mask_pattern == L].cindex_masked.mean()
    ax.scatter([x], [y], color=RISK, s=26, zorder=5, marker="D",
               edgecolor="white", linewidth=0.5)
    ax.annotate(L, (x, y), textcoords="offset points",
                xytext=(0, -10), ha="center", fontsize=5.6, color=RISK)
ax.scatter([], [], color=RISK, s=26, marker="D", label="real low-cov gene pattern")

ax.set_xlabel("Signature genes retained (% of 200)")
ax.set_ylabel("C-index")
ax.legend(loc="lower left", fontsize=6.2)
hgrid(ax)
panel(ax, "a")

# ---- panel b: real vs random masking ----
ax = axes[1]
order = sorted(LOW_COV, key=lambda L: -len(AVAIL[L]))
xs, labs = [], []
for j, L in enumerate(order):
    sub = real[real.mask_pattern == L]
    xr = np.full(len(sub), j) - 0.16
    xn = np.full(len(sub), j) + 0.16
    ax.errorbar(xn, sub.rand_cindex_mean,
                yerr=[sub.rand_cindex_mean - sub.rand_cindex_lo,
                      sub.rand_cindex_hi - sub.rand_cindex_mean],
                fmt="none", ecolor="#BBBBBB", elinewidth=0.8, zorder=1)
    ax.scatter(xr, sub.cindex_masked, color=RISK, s=16, zorder=3,
               label="real platform mask" if j == 0 else None)
    ax.scatter(xn, sub.rand_cindex_mean, color=NEUTRAL, s=16, zorder=3,
               label="random mask, same $k$" if j == 0 else None)
    ax.scatter(np.full(len(sub), j) - 0.34, sub.cindex_full, color=BSPSD, s=16,
               marker="_", zorder=3, label="unmasked" if j == 0 else None)
    for xa, xb, ya, yb in zip(xr, xn, sub.cindex_masked, sub.rand_cindex_mean):
        ax.plot([xa, xb], [ya, yb], color="#CCCCCC", lw=0.5, zorder=0)
    xs.append(j)
    labs.append(f"{L}\n{100*len(AVAIL[L])/200:.0f}%")

ax.set_xticks(xs)
ax.set_xticklabels(labs, fontsize=6.2)
ax.set_xlim(-0.6, len(order) - 0.4)
ax.set_ylim(0.505, 0.715)
ax.set_xlabel("Low-coverage platform whose gene pattern is imposed")
ax.set_ylabel("C-index in high-coverage cohorts")
ax.legend(loc="lower center", fontsize=6.0, ncol=3, bbox_to_anchor=(0.5, -0.02))
hgrid(ax)
panel(ax, "b")

fig.tight_layout(w_pad=2.0)
save(fig, "FigS10_coverage_masking")
