"""
ANALYSIS 2 -- EQUAL-WEIGHT vs FITTED COEFFICIENTS.

The Discussion claims that fitting 200 coefficients "adds essentially nothing over
asserting four directions". That comparison uses two DIFFERENT gene sets, so it
confounds gene selection with coefficient weighting. This isolates weighting by
scoring the SAME Soft-BSPSD-200 gene set two ways:

    (a) fitted        risk = sum  soft_coef_g       * z(expr_g)
    (b) equal-weight  risk = sum  sign(soft_coef_g) * z(expr_g)

Same genes, same patients, same z-scoring, same endpoint. The only thing that
changes is whether the fitted magnitudes are used or discarded. This is the clean
test of whether coefficient magnitudes estimated from 59 development events carry
information.

Uncertainty: PAIRED patient-level bootstrap -- one patient resample per replicate,
BOTH scores' C-index recomputed on that same replicate, difference taken. n=2000,
fixed seed. Nothing is refitted; the frozen coefficients are reused throughout.

Outputs
  02_analysis/tables/equal_weight_vs_fitted.csv
  03_figures/v2/Fig13_equal_weight_vs_fitted.{pdf,png}
"""
import os
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from figstyle import *            # noqa: F401,F403
from rescore_core import load_coefficients, prepare, score_from_z, cidx

apply_style()

N_BOOT = 2000
SEED = 1                     # same seed convention as the frozen pipeline

COEF = load_coefficients("200")
GENES = set(COEF)

print(f"Signature: {len(COEF)} genes | "
      f"{sum(v > 0 for v in COEF.values())} risk / {sum(v < 0 for v in COEF.values())} protective")
print(f"|soft_coef| range {min(abs(v) for v in COEF.values()):.5f} - "
      f"{max(abs(v) for v in COEF.values()):.5f}\n")

# FIGONLY=1 re-draws the figure from the stored table without re-bootstrapping.
FIGONLY = bool(os.environ.get("FIGONLY"))
if FIGONLY:
    E = pd.read_csv(os.path.join(TAB, "equal_weight_vs_fitted.csv"))
    rows = E.to_dict("records")
    POOLED = {r["cohort"].replace("POOLED_", ""): r
              for r in rows if r["tier"] == "pooled"}

rows = [] if not FIGONLY else rows
POOL = {}
for c in (ALL11 if not FIGONLY else []):
    Z, t, e = prepare(c, GENES)
    r_fit = score_from_z(Z, COEF)
    r_eq = score_from_z(Z, COEF, equal_weight=True)
    POOL[c] = (t, e, r_fit, r_eq)

    c_fit, c_eq = cidx(t, e, r_fit), cidx(t, e, r_eq)

    # ---- paired patient-level bootstrap on the difference ----
    rng = np.random.default_rng(SEED)
    n = len(t)
    d = np.empty(N_BOOT)
    d[:] = np.nan
    for b in range(N_BOOT):
        i = rng.integers(0, n, n)
        if e[i].sum() < 3:
            continue
        try:
            d[b] = (concordance_index(t[i], -r_eq[i], e[i])
                    - concordance_index(t[i], -r_fit[i], e[i]))
        except Exception:
            continue
    d = d[~np.isnan(d)]

    rows.append(dict(
        cohort=c, tier="high" if c in HIGH_COV else "low",
        core=c in CORE, n=n, events=int(e.sum()),
        genes_used=Z.shape[1],
        cindex_fitted=round(c_fit, 4), cindex_equalweight=round(c_eq, 4),
        delta_eq_minus_fit=round(c_eq - c_fit, 4),
        boot_delta_mean=round(float(d.mean()), 4),
        boot_delta_lo=round(float(np.percentile(d, 2.5)), 4),
        boot_delta_hi=round(float(np.percentile(d, 97.5)), 4),
        p_two_sided=round(float(2 * min((d <= 0).mean(), (d >= 0).mean())), 4),
        n_boot_used=len(d),
        spearman_fit_vs_eq=round(float(pd.Series(r_fit).corr(pd.Series(r_eq),
                                                             method="spearman")), 4),
    ))
    print(f"  {c:10s} n={n:4d} ev={int(e.sum()):4d} g={Z.shape[1]:3d} | "
          f"fitted {c_fit:.4f}  equal {c_eq:.4f}  delta {c_eq-c_fit:+.4f} "
          f"[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]  "
          f"rho={rows[-1]['spearman_fit_vs_eq']:.3f}")

# ---------------------------------------------------------------------------
# POOLED estimate: one bootstrap replicate resamples patients within every
# cohort, both scores are re-evaluated, and the per-cohort deltas are averaged.
# ---------------------------------------------------------------------------
print("\nPooled paired bootstrap (resampling within all 11 cohorts jointly)...")


def pooled(cohorts, seed=SEED):
    rng = np.random.default_rng(seed)
    out = np.empty(N_BOOT)
    out[:] = np.nan
    for b in range(N_BOOT):
        ds = []
        for c in cohorts:
            t, e, rf, re_ = POOL[c]
            i = rng.integers(0, len(t), len(t))
            if e[i].sum() < 3:
                continue
            ds.append(concordance_index(t[i], -re_[i], e[i])
                      - concordance_index(t[i], -rf[i], e[i]))
        if ds:
            out[b] = np.mean(ds)
    out = out[~np.isnan(out)]
    return out


POOLED = {} if not FIGONLY else POOLED
for label, cohorts in ([] if FIGONLY else
                       [("all11", ALL11), ("high_cov7", HIGH_COV), ("core4", CORE)]):
    d = pooled(cohorts)
    obs = np.mean([rows[[r["cohort"] for r in rows].index(c)]["delta_eq_minus_fit"]
                   for c in cohorts])
    POOLED[label] = dict(
        cohort=f"POOLED_{label}", tier="pooled", core=False,
        n=int(sum(len(POOL[c][0]) for c in cohorts)),
        events=int(sum(POOL[c][1].sum() for c in cohorts)),
        genes_used=np.nan,
        cindex_fitted=round(float(np.mean([rows[[r["cohort"] for r in rows].index(c)]["cindex_fitted"] for c in cohorts])), 4),
        cindex_equalweight=round(float(np.mean([rows[[r["cohort"] for r in rows].index(c)]["cindex_equalweight"] for c in cohorts])), 4),
        delta_eq_minus_fit=round(float(obs), 4),
        boot_delta_mean=round(float(d.mean()), 4),
        boot_delta_lo=round(float(np.percentile(d, 2.5)), 4),
        boot_delta_hi=round(float(np.percentile(d, 97.5)), 4),
        p_two_sided=round(float(2 * min((d <= 0).mean(), (d >= 0).mean())), 4),
        n_boot_used=len(d), spearman_fit_vs_eq=np.nan)
    print(f"  {label:10s} mean delta = {obs:+.4f}  95% CI "
          f"[{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]  p={POOLED[label]['p_two_sided']:.3f}")
    rows.append(POOLED[label])

E = pd.DataFrame(rows)
if not FIGONLY:
    E.to_csv(os.path.join(TAB, "equal_weight_vs_fitted.csv"), index=False)
    print(f"\nwrote tables/equal_weight_vs_fitted.csv ({len(E)} rows)")

per = E[E.tier != "pooled"]
print(f"\nEqual-weight wins in {(per.delta_eq_minus_fit > 0).sum()}/11 cohorts, "
      f"loses in {(per.delta_eq_minus_fit < 0).sum()}/11")
print(f"CIs excluding 0: {(per.boot_delta_lo * per.boot_delta_hi > 0).sum()}/11 "
      f"({', '.join(per[per.boot_delta_lo*per.boot_delta_hi>0].cohort)})")
print(f"median delta = {per.delta_eq_minus_fit.median():+.4f}, "
      f"median |delta| = {per.delta_eq_minus_fit.abs().median():.4f}")

# leave-one-cohort-out sensitivity of the pooled mean (no new bootstrap: this is
# just the observed per-cohort deltas re-averaged, to show which cohorts drive it)
d = per.set_index("cohort").delta_eq_minus_fit
loo = pd.Series({c: d.drop(c).mean() for c in d.index}).sort_values()
print("\nLeave-one-out pooled mean delta (all-11 pooled = "
      f"{d.mean():+.4f}):")
print(f"  range {loo.min():+.4f} (drop {loo.idxmin()}) to "
      f"{loo.max():+.4f} (drop {loo.idxmax()})")
print(f"  still positive in {int((loo > 0).sum())}/11 leave-one-out subsets")

# ---------------------------------------------------------------------------
# FIGURE
# ---------------------------------------------------------------------------
plot = per.sort_values("delta_eq_minus_fit").reset_index(drop=True)
fig, ax = plt.subplots(figsize=figsize("col", 0.85))
y = np.arange(len(plot))

ax.axvline(0, color=NEUTRAL, lw=0.8, ls="--", zorder=1)
ax.errorbar(plot.delta_eq_minus_fit, y,
            xerr=[plot.delta_eq_minus_fit - plot.boot_delta_lo,
                  plot.boot_delta_hi - plot.delta_eq_minus_fit],
            fmt="none", ecolor="#999999", elinewidth=0.9, capsize=1.8, zorder=2)
cols = [BSPSD if tt == "high" else NEUTRAL for tt in plot.tier]
ax.scatter(plot.delta_eq_minus_fit, y, c=cols, s=22, zorder=3)

# pooled row, offset below
p = POOLED["all11"]
yp = -1.6
ax.errorbar([p["delta_eq_minus_fit"]], [yp],
            xerr=[[p["delta_eq_minus_fit"] - p["boot_delta_lo"]],
                  [p["boot_delta_hi"] - p["delta_eq_minus_fit"]]],
            fmt="none", ecolor=HIGHLIGHT, elinewidth=1.4, capsize=2.4, zorder=2)
ax.scatter([p["delta_eq_minus_fit"]], [yp], color=HIGHLIGHT, marker="D", s=30, zorder=3)

ax.set_yticks(list(y) + [yp])
ax.set_yticklabels([f"{r.cohort}  ({r.events} ev)" for _, r in plot.iterrows()]
                   + ["pooled (11 cohorts)"], fontsize=6.4)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.set_ylim(yp - 1.0, len(plot) - 0.4)
ax.set_xlabel(r"$\Delta$ C-index   (equal-weight $-$ fitted)")

ax.scatter([], [], color=BSPSD, s=22, label="high-coverage cohort")
ax.scatter([], [], color=NEUTRAL, s=22, label="low-coverage cohort")
ax.legend(loc="upper left", fontsize=6.2)
hgrid(ax, axis="x")

xl = max(abs(np.array(ax.get_xlim()))) * 1.02
ax.set_xlim(-xl, xl)
ax.text(0.02, 1.02, "equal-weight worse", transform=ax.transAxes, fontsize=6,
        color=NEUTRAL, ha="left", va="bottom")
ax.text(0.98, 1.02, "equal-weight better", transform=ax.transAxes, fontsize=6,
        color=NEUTRAL, ha="right", va="bottom")

fig.tight_layout()
save(fig, "Fig13_equal_weight_vs_fitted")
