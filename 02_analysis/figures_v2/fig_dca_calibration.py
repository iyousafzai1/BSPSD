"""
Two supplementary figures on clinical usefulness and calibration at 3 years.

  Fig_S07_decision_curves -- decision curve analysis (net benefit vs threshold
      probability) for the 4 CORE cohorts, with treat-all and treat-none
      references. New to the paper.

  FigS03_calibration -- predicted vs observed 3-year survival by risk quintile,
      every cohort where it is estimable, against the 45-degree line.

Both use censoring-aware estimates: event probabilities come from Kaplan-Meier
within the relevant subgroup rather than from naive counting, so administrative
censoring before 3 years does not bias the curves downward.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from figstyle import *

apply_style()

T0 = 3.0                      # horizon, years
RNG = np.random.default_rng(20260719)

df = load_persample()


def km_event_prob(time, event, t0):
    """1 - S(t0) by Kaplan-Meier. NaN if nobody is followed to t0."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    if len(time) < 5 or time.max() < t0:
        return np.nan
    kmf = KaplanMeierFitter().fit(time, event)
    return float(1.0 - kmf.predict(t0))


def km_surv_ci(time, event, t0, n_boot=500):
    """S(t0) with a percentile-bootstrap 95% CI."""
    s = 1.0 - km_event_prob(time, event, t0)
    if not np.isfinite(s):
        return np.nan, np.nan, np.nan
    n = len(time)
    time = np.asarray(time, float); event = np.asarray(event, int)
    bs = []
    for _ in range(n_boot):
        i = RNG.integers(0, n, n)
        v = km_event_prob(time[i], event[i], t0)
        if np.isfinite(v):
            bs.append(1.0 - v)
    if len(bs) < 50:
        return s, np.nan, np.nan
    return s, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ===========================================================================
# (A) Decision curve analysis
# ===========================================================================
# Predicted 3-year event risk per patient comes from a Cox model on the
# continuous BSPSD risk score, fitted in-cohort (the score itself is external;
# only the baseline hazard, which DCA needs on a probability scale, is local).
fig, axes = plt.subplots(2, 2, figsize=figsize("full", 0.74))
axes = axes.ravel()
dca_report = []

thresholds = np.linspace(0.01, 0.60, 120)

for k, coh in enumerate(CORE):
    ax = axes[k]
    sub = df[df.cohort == coh].copy()
    n = len(sub)

    cph = CoxPHFitter().fit(sub[["time_years", "event", "risk_score"]],
                            duration_col="time_years", event_col="event")
    surv = cph.predict_survival_function(sub, times=[T0])
    phat = 1.0 - np.asarray(surv.iloc[0].values, float)     # predicted 3-yr event risk

    # treat-all: KM event probability in the whole cohort
    p_all = km_event_prob(sub.time_years, sub.event, T0)
    nb_all = p_all - (1 - p_all) * thresholds / (1 - thresholds)

    nb_model = np.full_like(thresholds, np.nan)
    for j, pt in enumerate(thresholds):
        sel = phat >= pt
        frac = sel.mean()
        if sel.sum() < 8:
            nb_model[j] = 0.0                      # nobody treated -> net benefit 0
            continue
        p_ev = km_event_prob(sub.time_years[sel], sub.event[sel], T0)
        if not np.isfinite(p_ev):
            continue
        nb_model[j] = (p_ev * frac) - ((1 - p_ev) * frac) * pt / (1 - pt)

    ax.axhline(0.0, color=NEUTRAL, lw=0.9, ls=(0, (4, 3)), zorder=1)     # treat none
    ax.plot(thresholds, nb_all, color=REFERENCE, lw=1.1, ls=(0, (5, 2)),
            zorder=2, label="Treat all")
    ax.plot(thresholds, nb_model, color=BSPSD, lw=1.6, zorder=3,
            label="Soft-BSPSD-200")

    ax.set_xlim(0, 0.60)
    lo = min(-0.05, np.nanmin(nb_model) - 0.02)
    ax.set_ylim(lo, max(0.05, np.nanmax([np.nanmax(nb_model), p_all]) * 1.15))
    hgrid(ax)
    ax.text(0.5, 1.015, coh, transform=ax.transAxes, fontsize=7.8,
            fontweight="bold", ha="center", va="bottom", color=INK)
    ax.text(0.985, 0.03, "Treat none", transform=ax.transAxes, fontsize=5.8,
            ha="right", va="bottom", color=NEUTRAL)
    if k >= 2:
        ax.set_xlabel("Threshold probability")
    if k % 2 == 0:
        ax.set_ylabel("Net benefit")
    if k == 0:
        ax.legend(loc="upper right", fontsize=6.4)
    panel(ax, "abcd"[k], dx=-0.17, dy=1.01)

    # where does the model beat both defaults?
    better = (nb_model > np.maximum(nb_all, 0) + 1e-4)
    rng_txt = (f"{thresholds[better].min():.2f}-{thresholds[better].max():.2f}"
               if better.any() else "none")
    dca_report.append(dict(cohort=coh, n=n, p3yr_event=p_all,
                           beats_defaults_over=rng_txt))

axes[2].text(0.0, -0.36,
             "Threshold = probability of the cohort-specific event by 3 years at which a clinician would act.\n"
             "Predicted risk from a Cox model on the frozen Soft-BSPSD-200 score; event\n"
             "probabilities are Kaplan-Meier, so censoring before 3 years is handled.",
             transform=axes[2].transAxes, fontsize=6.0, color=NEUTRAL,
             ha="left", va="top")

fig.tight_layout(h_pad=1.6, w_pad=0.2)
fig.subplots_adjust(bottom=0.155, wspace=0.30)  # tightened column gap
save(fig, "Fig_S07_decision_curves")

print("\nDecision curve analysis, 3-year horizon")
print(pd.DataFrame(dca_report).to_string(index=False,
                                         float_format=lambda v: f"{v:.3f}"))

# ===========================================================================
# (B) Calibration: predicted vs observed 3-year survival, risk quintiles
# ===========================================================================
fig, axes = plt.subplots(3, 4, figsize=figsize("full", 0.80))
axes = axes.ravel()
cal_report = []
skipped = []

for k, coh in enumerate(ALL11):
    ax = axes[k]
    sub = df[df.cohort == coh].copy()
    tier = "high" if coh in HIGH_COV else "low"
    a = TIER_ALPHA[tier]

    if sub.time_years.max() < T0 or sub.event.sum() < 5:
        skipped.append((coh, "no follow-up to 3 years"))
        despine_all(ax)
        ax.text(0.5, 0.5, f"{coh}\nnot estimable at 3 y", ha="center", va="center",
                fontsize=6.4, color=NEUTRAL, transform=ax.transAxes)
        continue

    cph = CoxPHFitter().fit(sub[["time_years", "event", "risk_score"]],
                           duration_col="time_years", event_col="event")
    sub["pred"] = np.asarray(
        cph.predict_survival_function(sub, times=[T0]).iloc[0].values, float)
    sub["q"] = pd.qcut(sub.risk_score, 5, labels=False, duplicates="drop")

    xs, ys, los, his = [], [], [], []
    for q, g in sub.groupby("q"):
        obs, lo, hi = km_surv_ci(g.time_years.values, g.event.values, T0)
        if not np.isfinite(obs):
            continue
        xs.append(float(g.pred.mean())); ys.append(obs); los.append(lo); his.append(hi)
        cal_report.append(dict(cohort=coh, quintile=int(q) + 1, n=len(g),
                               predicted=float(g.pred.mean()), observed=obs))

    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.8, ls=(0, (4, 3)), zorder=1)
    yerr = np.vstack([np.array(ys) - np.array(los), np.array(his) - np.array(ys)])
    ax.errorbar(xs, ys, yerr=yerr, fmt="o", ms=3.4, lw=0.9, capsize=1.6,
                color=BSPSD, ecolor=BSPSD, alpha=a, zorder=3)
    ax.plot(xs, ys, color=BSPSD, lw=0.9, alpha=0.55 * a, zorder=2)

    # small headroom so a quintile with observed survival 1.0 is not half-clipped
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_aspect("equal", adjustable="box")
    hgrid(ax)
    ax.text(0.5, 1.02, coh, transform=ax.transAxes, fontsize=6.8,
            fontweight="bold", ha="center", va="bottom", color=INK, alpha=a)
    ax.text(0.04, 0.90, f"{tier}-cov.", transform=ax.transAxes, fontsize=5.4,
            ha="left", va="top", color=NEUTRAL if tier == "low" else REFERENCE,
            style="italic" if tier == "low" else "normal")
    if k % 4 == 0:
        ax.set_ylabel("Observed (KM)")
    else:
        ax.tick_params(labelleft=False)
    if k >= 7:
        ax.set_xlabel("Predicted")
    else:
        ax.tick_params(labelbottom=False)
    panel(ax, "abcdefghijk"[k], dx=-0.26 if k % 4 == 0 else -0.16, dy=1.00)

lax = axes[11]
despine_all(lax)
lax.text(0.5, 0.5,
         "3-year event-free\nprobability by risk quintile\n(cohort-specific endpoint)\n\npoints: quintile mean\nbars: 95% bootstrap CI\n"
         "dashed: perfect calibration\nlow-coverage cohorts faded\n\n"
         "baseline hazard is fitted\nin-cohort, so this tests\nrisk ORDERING, not the\n"
         "absolute level",
         ha="center", va="center", fontsize=6.0, color=INK, transform=lax.transAxes)

fig.tight_layout(h_pad=1.2, w_pad=0.8)
save(fig, "FigS03_calibration")

C = pd.DataFrame(cal_report)
print("\nCalibration at 3 years (predicted vs observed survival, by quintile)")
print(C.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
if skipped:
    print("\nnot estimable:", skipped)
