"""
Fig S2 -- Deep survival models on the seven added cohorts.

The legacy figure plotted a single C-index point per model per cohort. That
version (i) hid the seed-to-seed variability, which at these sample sizes is of
the same order as the between-model differences, and (ii) dropped the integrated
Brier score entirely, so a model could look competitive on discrimination while
being badly miscalibrated.

Both dimensions are restored here:

(a) C-index, mean +/- 1 SD across repeats, drawn as points rather than bars so
    that no value has to be truncated at an arbitrary baseline (DeepHit falls to
    0.388 on GSE68571, below any sensible bar origin). CoxPH is the reference and
    is fitted deterministically, so its SD is 0 by construction and it carries no
    error bar.
(b) Integrated Brier score, lower is better. Defined only for the three deep
    models, which emit a full predicted survival function; the penalised Cox
    reference in this experiment does not, so it is absent from (b) by design
    rather than by omission.

What the numbers actually say -- and what the figure is drawn to show -- is that
DeepSurv and Cox-Time do gain a modest mean C-index over CoxPH here, but that
this gain buys nothing usable: all three deep models sit at or above the
uninformative integrated Brier score of 0.25 in most cohorts, DeepHit is worse
than CoxPH on discrimination in 6 of 7, and the CoxPH reference itself falls
below chance in 3 of 7 -- which is a statement about the unreconciled endpoints
in these cohorts, not about the models. No deep-learning win is implied.

Everything is computed from the frozen summary table.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *

apply_style()

# ---------------------------------------------------------------- data
D = pd.read_csv(f"{FRZ}/deep_survival_robust_summary.csv")
D = D.sort_values("dataset").reset_index(drop=True)
COH = D.dataset.tolist()
n_cohorts = len(D)

# model -> (c-mean, c-std, ibs-mean, ibs-std, colour, marker, label)
MODELS = [
    ("coxph_test_c_mean", "coxph_test_c_std", None, None,
     REFERENCE,     "s", "CoxPH (reference)"),
    ("deepsurv_c_mean",   "deepsurv_c_std",
     "deepsurv_ibs_mean", "deepsurv_ibs_std", PUBLISHED[0], "o", "DeepSurv"),
    ("coxtime_c_mean",    "coxtime_c_std",
     "coxtime_ibs_mean",  "coxtime_ibs_std",  PUBLISHED[1], "^", "Cox-Time"),
    ("deephit_c_mean",    "deephit_c_std",
     "deephit_ibs_mean",  "deephit_ibs_std",  PUBLISHED[2], "D", "DeepHit"),
]

# ---------------------------------------------------------------- stats
ref = D.coxph_test_c_mean.values
cmat = np.column_stack([D[m[0]].values for m in MODELS])
n_cox_best = int((cmat.argmax(axis=1) == 0).sum())
n_cox_chance = int((ref < 0.5).sum())
n_dh_worse = int((D.deephit_c_mean.values < ref).sum())

wins = {}
for cm, cs, _, _, _, _, lab in MODELS[1:]:
    d = D[cm].values - ref
    wins[lab] = dict(n_better=int((d > 0).sum()),
                     n_clear=int((d > D[cs].values).sum()),
                     mean_delta=float(d.mean()))

n_bad = {lab: int((D[im].values >= 0.25).sum())
         for _, _, im, _, _, _, lab in MODELS if im}

# ---------------------------------------------------------------- layout
fig, axes = plt.subplots(1, 2, figsize=figsize("full", 0.42),
                         gridspec_kw=dict(width_ratios=[1.0, 0.92], wspace=0.24))
x = np.arange(n_cohorts)
OFF = 0.19          # horizontal dodge between models


def _cohort_axis(ax):
    for i in range(1, n_cohorts, 2):          # faint cohort banding
        ax.axvspan(i - 0.5, i + 0.5, color="#F4F4F4", lw=0, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(COH, rotation=30, ha="right", fontsize=6.1)
    ax.set_xlim(-0.58, n_cohorts - 0.42)
    ax.tick_params(axis="x", length=0)


# ---- (a) C-index -----------------------------------------------------
ax = axes[0]
for j, (cm, cs, _, _, col, mk, lab) in enumerate(MODELS):
    xs = x + (j - 1.5) * OFF
    mu, sd = D[cm].values, D[cs].values
    if np.any(sd > 1e-6):
        ax.errorbar(xs, mu, yerr=sd, fmt="none", ecolor=col,
                    elinewidth=0.9, capsize=1.6, capthick=0.9, zorder=3)
    ax.plot(xs, mu, mk, ms=3.4, mfc=col, mec="white", mew=0.5,
            ls="none", zorder=4, label=lab)

ax.axhline(0.5, color=NEUTRAL, ls=(0, (4, 3)), lw=0.8, zorder=2)
ax.text(n_cohorts - 0.45, 0.503, "chance", fontsize=6.0, color=NEUTRAL,
        ha="right", va="bottom")
ax.set_ylim(0.355, 0.705)
ax.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
ax.set_ylabel("Test C-index (mean $\\pm$ SD across repeats)", labelpad=2)
hgrid(ax)
_cohort_axis(ax)
panel(ax, "a", dx=-0.155, dy=1.07)

# in-axes provenance caveat, in the empty lower-left band
ax.text(0.015, 0.025,
        "All seven cohorts carry unreconciled\n"
        "survival endpoints: the CoxPH reference\n"
        f"falls below chance in {n_cox_chance} of {n_cohorts}.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.1,
        color=RISK, linespacing=1.4, zorder=8)

# ---- (b) integrated Brier score --------------------------------------
ax2 = axes[1]
W = 0.24
for j, (cm, cs, im, istd, col, mk, lab) in enumerate(MODELS):
    if im is None:
        continue
    xs = x + (j - 2.0) * W
    mu, sd = D[im].values, D[istd].values
    ax2.bar(xs, mu, width=W * 0.86, color=col, edgecolor=col,
            linewidth=0.5, alpha=0.92, zorder=3, label=lab)
    ax2.errorbar(xs, mu, yerr=sd, fmt="none", ecolor=INK,
                 elinewidth=0.7, capsize=1.4, capthick=0.7, zorder=5)

ax2.axhline(0.25, color=NEUTRAL, ls=(0, (4, 3)), lw=0.9, zorder=4)
ax2.set_ylim(0, 0.72)
ax2.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
ax2.set_ylabel("Integrated Brier score (lower is better)")
hgrid(ax2)
_cohort_axis(ax2)
# extra right margin so the reference-line label sits clear of every bar
ax2.set_xlim(-0.58, n_cohorts - 0.42 + 0.95)
ax2.text(n_cohorts - 0.36, 0.25, "uninformative\n(0.25)", fontsize=6.0,
         color=NEUTRAL, ha="left", va="center", linespacing=1.3, zorder=6)
panel(ax2, "b", dx=-0.145, dy=1.07)

# ---- shared legend + the two reading notes, below the axes -----------
handles = [Line2D([], [], color=m[4], marker=m[5], ms=3.8, ls="none",
                  mec="white", mew=0.5, label=m[6]) for m in MODELS]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.165),
           ncol=4, fontsize=6.6, handletextpad=0.4, columnspacing=1.6)

fig.text(0.030, 0.075,
         f"(a) DeepSurv and Cox-Time gain {wins['DeepSurv']['mean_delta']:+.3f} and "
         f"{wins['Cox-Time']['mean_delta']:+.3f} mean C over CoxPH, clearing their own SD in "
         f"{wins['DeepSurv']['n_clear']} and {wins['Cox-Time']['n_clear']} of {n_cohorts} cohorts; "
         f"DeepHit is worse than CoxPH in {n_dh_worse} of {n_cohorts}.\n"
         f"(b) That gain does not survive calibration: DeepSurv and Cox-Time exceed the uninformative "
         f"0.25 in {n_bad['DeepSurv']} of {n_cohorts} cohorts and DeepHit in {n_bad['DeepHit']} of {n_cohorts}. "
         f"No model family dominates.\n"
         f"There is no CoxPH bar in (b): the penalised Cox reference fitted in this experiment does not emit a "
         f"full predicted survival function, so its IBS is undefined rather than omitted.",
         ha="left", va="bottom", fontsize=6.2, color="#6B6B6B",
         linespacing=1.55)

fig.subplots_adjust(left=0.075, right=0.995, top=0.925, bottom=0.325)
save(fig, "FigS02_deep_survival")

# ---------------------------------------------------------------- report
print(f"  cohorts {n_cohorts}   CoxPH single best in {n_cox_best}   "
      f"CoxPH below chance in {n_cox_chance}")
for lab, v in wins.items():
    print(f"  {lab:10s} beats CoxPH in {v['n_better']}/{n_cohorts} "
          f"(clears own SD in {v['n_clear']})  mean delta {v['mean_delta']:+.4f}")
for _, _, im, _, _, _, lab in MODELS:
    if im:
        print(f"  {lab:10s} IBS {D[im].min():.3f}-{D[im].max():.3f}  "
              f"mean {D[im].mean():.3f}   >=0.25 in {n_bad[lab]}/{n_cohorts}")
print(f"  full C-index range across all 4 models: {cmat.min():.3f}-{cmat.max():.3f}")
