"""
Fig 7 -- Kaplan-Meier survival by median-split risk, 5 overall-survival cohorts.

Adds everything the v1 figure lacked:
  * shaded 95% confidence bands
  * censoring tick marks
  * a number-at-risk table beneath every panel
  * in-panel HR (95% CI) from a Cox model on the binary group, and log-rank p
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

# Five endpoint-matched overall-survival cohorts (primary estimand).
OS5 = ["GSE72094", "GSE68465", "GSE30219", "GSE37745", "GSE13213"]

fig = plt.figure(figsize=figsize("full", 0.66))
outer = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.30,
                         left=0.085, right=0.99, top=0.92, bottom=0.09)

stats_rows = []

for k, coh in enumerate(OS5):
    sub = df[df.cohort == coh].copy()
    sub["grp"] = (sub.risk_score > sub.risk_score.median()).astype(int)  # 1 = high risk

    inner = outer[k // 3, k % 3].subgridspec(2, 1, height_ratios=[3.6, 1.0], hspace=0.26)
    ax = fig.add_subplot(inner[0])
    axt = fig.add_subplot(inner[1], sharex=ax)

    fitters = {}
    for g, colr, lab in ((0, PROTECTIVE, "Low risk"), (1, RISK, "High risk")):
        s = sub[sub.grp == g]
        kmf = KaplanMeierFitter()
        kmf.fit(s.time_years, s.event, label=lab)
        fitters[g] = kmf
        kmf.plot_survival_function(ax=ax, color=colr, lw=1.4, ci_show=True,
                                   ci_alpha=0.16, censor_styles={"ms": 3.2, "mew": 0.7},
                                   show_censors=True, legend=False)

    # ---- statistics
    lr = logrank_test(sub.loc[sub.grp == 0, "time_years"], sub.loc[sub.grp == 1, "time_years"],
                      sub.loc[sub.grp == 0, "event"], sub.loc[sub.grp == 1, "event"])
    p = lr.p_value
    cph = CoxPHFitter().fit(sub[["time_years", "event", "grp"]],
                            duration_col="time_years", event_col="event")
    hr = float(np.exp(cph.params_["grp"]))
    lo, hi = np.exp(cph.confidence_intervals_.loc["grp"].values)
    ptxt = "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"
    ax.text(0.035, 0.055,
            f"HR {hr:.2f} (95% CI {lo:.2f}–{hi:.2f})\nlog-rank {ptxt}",
            transform=ax.transAxes, fontsize=6.4, va="bottom", ha="left", color=INK)
    ax.text(0.5, 1.015, f"{coh} \u00b7 {ENDPOINT[coh]}", transform=ax.transAxes, fontsize=7.8,
            fontweight="bold", va="bottom", ha="center", color=INK)
    stats_rows.append(dict(cohort=coh, n=len(sub), events=int(sub.event.sum()),
                           HR=hr, lo=lo, hi=hi, logrank_p=p))

    ax.set_xlim(0, XMAX); ax.set_ylim(0, 1.02)
    ax.set_xticks(TICKS); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    hgrid(ax)
    ax.set_xlabel("")
    ax.tick_params(labelbottom=False)
    if k % 3 == 0:
        ax.set_ylabel("Cohort-specific event-free probability", fontsize=7.2)
    else:
        ax.set_ylabel("")
    panel(ax, "abcde"[k], dx=-0.185, dy=1.02)

    # ---- number at risk
    for row, (g, colr, lab) in enumerate(((1, RISK, "High"), (0, PROTECTIVE, "Low"))):
        s = sub[sub.grp == g]
        y = 0.60 - row * 0.52
        for t in TICKS:
            n = int((s.time_years >= t).sum())
            axt.text(t, y, str(n), fontsize=6.0, ha="center", va="center", color=INK)
        axt.text(-0.035, y, lab, fontsize=6.0, ha="right", va="center",
                 color=colr, fontweight="bold", transform=axt.transAxes)
    axt.set_ylim(-0.25, 1.0)
    axt.set_xlim(0, XMAX)
    axt.set_yticks([])
    axt.set_xticks(TICKS)
    for s_ in axt.spines.values():
        s_.set_visible(False)
    axt.tick_params(axis="y", length=0)
    axt.tick_params(axis="x", length=2.5, labelsize=7)
    axt.set_xlabel("Time (years)", labelpad=1.5)
    axt.text(-0.035, 1.16, "No. at risk", fontsize=6.0, style="italic",
             color=NEUTRAL, ha="right", va="center", transform=axt.transAxes)

h = [plt.Line2D([], [], color=PROTECTIVE, lw=1.6),
     plt.Line2D([], [], color=RISK, lw=1.6)]
fig.legend(h, ["Low risk (below cohort median)", "High risk (above cohort median)"],
           loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.005), frameon=False)

save(fig, "Fig07_km_risk_groups")

S = pd.DataFrame(stats_rows)
print(S.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
