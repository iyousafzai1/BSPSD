"""
Fig S1 -- Kaplan-Meier by median-split Soft-BSPSD-200 risk, all 11 validation cohorts.

Compact 3x4 companion to Fig 7: CI bands and censoring ticks retained, no
at-risk table. High-coverage cohorts are drawn at full opacity, low-coverage
cohorts at alpha 0.45, with the tier stated in each panel.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from figstyle import *

apply_style()

XMAX = 5.0
TICKS = [0, 1, 2, 3, 4, 5]

df = load_persample()
order = HIGH_COV + LOW_COV   # high-coverage first, then low-coverage

# NB: no sharex/sharey -- the unused 12th cell is despined, and axis sharing
# would propagate that tick removal to every panel.
fig, axes = plt.subplots(3, 4, figsize=figsize("full", 0.78))
axes = axes.ravel()
rows = []

for k, coh in enumerate(order):
    ax = axes[k]
    sub = df[df.cohort == coh].copy()
    sub["grp"] = (sub.risk_score > sub.risk_score.median()).astype(int)
    tier = "high" if coh in HIGH_COV else "low"
    a = TIER_ALPHA[tier]

    for g, colr in ((0, PROTECTIVE), (1, RISK)):
        s = sub[sub.grp == g]
        kmf = KaplanMeierFitter().fit(s.time_years, s.event)
        kmf.plot_survival_function(ax=ax, color=colr, lw=1.2, alpha=a,
                                   ci_show=True, ci_alpha=0.14 * a,
                                   show_censors=True,
                                   censor_styles={"ms": 2.4, "mew": 0.6, "alpha": a},
                                   legend=False)

    lr = logrank_test(sub.loc[sub.grp == 0, "time_years"], sub.loc[sub.grp == 1, "time_years"],
                      sub.loc[sub.grp == 0, "event"], sub.loc[sub.grp == 1, "event"])
    p = lr.p_value
    cph = CoxPHFitter().fit(sub[["time_years", "event", "grp"]],
                            duration_col="time_years", event_col="event")
    hr = float(np.exp(cph.params_["grp"]))
    ptxt = "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"

    ax.text(0.5, 1.02, f"{coh} \u00b7 {ENDPOINT[coh]}", transform=ax.transAxes, fontsize=7.0,
            fontweight="bold", ha="center", va="bottom", color=INK, alpha=a)
    ax.text(0.04, 0.10, f"log-rank {ptxt}", transform=ax.transAxes,
            fontsize=5.8, ha="left", va="bottom", color=INK)
    ax.text(0.04, 0.015, f"{tier}-coverage  (n={len(sub)}, {int(sub.event.sum())} events)",
            transform=ax.transAxes, fontsize=5.4, ha="left", va="bottom",
            color=NEUTRAL if tier == "low" else REFERENCE,
            style="italic" if tier == "low" else "normal")

    ax.set_xlim(0, XMAX); ax.set_ylim(0, 1.02)
    ax.set_xticks(TICKS); ax.set_yticks([0, 0.5, 1.0])
    hgrid(ax)
    ax.set_xlabel(""); ax.set_ylabel("")
    if k % 4 == 0:
        ax.set_ylabel("Cohort-specific\nevent-free probability", fontsize=6.6)
    else:
        ax.tick_params(labelleft=False)
    if k >= 7:
        ax.set_xlabel("Time (years)")
    else:
        ax.tick_params(labelbottom=False)
    panel(ax, "abcdefghijk"[k], dx=-0.22 if k % 4 == 0 else -0.14, dy=1.00)

    rows.append(dict(cohort=coh, tier=tier, n=len(sub), events=int(sub.event.sum()),
                     HR=hr, logrank_p=p))

# 12th cell unused -> carry the legend instead of an empty frame
lax = axes[11]
despine_all(lax)
h = [plt.Line2D([], [], color=PROTECTIVE, lw=1.6),
     plt.Line2D([], [], color=RISK, lw=1.6),
     plt.Line2D([], [], color=INK, lw=1.6, alpha=TIER_ALPHA["high"]),
     plt.Line2D([], [], color=INK, lw=1.6, alpha=TIER_ALPHA["low"])]
lax.legend(h, ["Low risk (below median)", "High risk (above median)",
               "High-coverage cohort", "Low-coverage cohort (faded)"],
           loc="center", fontsize=6.4, frameon=False)

fig.tight_layout(h_pad=1.3, w_pad=0.9)
save(fig, "FigS01_km_all11")

R = pd.DataFrame(rows)
print(R.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
