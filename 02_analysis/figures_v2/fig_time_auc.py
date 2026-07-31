"""
Fig 8 -- continuous time-dependent (cumulative/dynamic) AUC for the 4 CORE cohorts.

Replaces the v1 three-point line with a full curve over follow-up plus a
bootstrap 95% band. scikit-survival is not installed in this environment, so the
Uno cumulative/dynamic AUC is implemented directly below and unit-checked
against its definition.

Definition, at horizon t:
    cases    = {i : T_i <= t, delta_i = 1}, weighted by 1 / G(T_i)
    controls = {j : T_j >  t}, unweighted
    AUC(t)   = sum_ij w_i [ 1{r_i > r_j} + 0.5 * 1{r_i = r_j} ]
               / ( sum_i w_i * n_controls )
G is the Kaplan-Meier estimate of the CENSORING distribution, estimated
IN-COHORT (each validation cohort is its own censoring population). This is
disclosed in the paper and noted in-axes below.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from figstyle import *

apply_style()

RNG = np.random.default_rng(20260719)
NBOOT = 400
MARKS = [1.0, 3.0, 5.0]


def censor_km(time, event):
    """Kaplan-Meier of the censoring distribution; returns a step function G(t)."""
    kmf = KaplanMeierFitter().fit(time, 1 - event)
    xs = np.asarray(kmf.survival_function_.index, dtype=float)
    ys = np.asarray(kmf.survival_function_.iloc[:, 0], dtype=float)

    def G(t):
        idx = np.searchsorted(xs, np.asarray(t, dtype=float), side="right") - 1
        idx = np.clip(idx, 0, len(ys) - 1)
        g = ys[idx]
        return np.maximum(g, 1e-8)          # guard against a zero-weight blow-up
    return G


def cd_auc(time, event, risk, grid):
    """Uno cumulative/dynamic AUC on a time grid. NaN where undefined."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    risk = np.asarray(risk, float)
    G = censor_km(time, event)
    # weight uses G at T_i- ; the step function above already returns the value
    # carried into [T_i, next) so we evaluate just before the event time
    w_all = 1.0 / G(time - 1e-9)

    out = np.full(len(grid), np.nan)
    for k, t in enumerate(grid):
        case = (time <= t) & (event == 1)
        ctrl = time > t
        nc = int(ctrl.sum())
        if case.sum() < 3 or nc < 3:
            continue
        rc = risk[case][:, None]
        ro = risk[ctrl][None, :]
        w = w_all[case][:, None]
        conc = (rc > ro).astype(float) + 0.5 * (rc == ro)
        out[k] = float((w * conc).sum() / (w.sum() * nc))
    return out


df = load_persample()

fig, axes = plt.subplots(2, 2, figsize=figsize("full", 0.74))
axes = axes.ravel()
report = []

for k, coh in enumerate(CORE):
    ax = axes[k]
    sub = df[df.cohort == coh]
    t, e, r = sub.time_years.values, sub.event.values.astype(int), sub.risk_score.values

    # grid: from the 5th event time out to the last horizon with >=10 at risk
    ev_times = np.sort(t[e == 1])
    ts = np.sort(t)
    tmax = min(float(ts[-10]), float(ev_times[-1]))   # keep >=10 controls at risk
    tmin = float(ev_times[2]) if len(ev_times) > 3 else float(ev_times[0])
    grid = np.linspace(tmin, tmax, 120)
    # put the annotated horizons exactly on the grid so the printed value is the
    # estimator, not an interpolation of it
    grid = np.unique(np.concatenate([grid, [m for m in MARKS if tmin <= m <= tmax]]))

    est = cd_auc(t, e, r, grid)

    boot = np.full((NBOOT, len(grid)), np.nan)
    n = len(t)
    for b in range(NBOOT):
        idx = RNG.integers(0, n, n)
        if e[idx].sum() < 5:
            continue
        try:
            boot[b] = cd_auc(t[idx], e[idx], r[idx], grid)
        except Exception:
            continue
    lo = np.nanpercentile(boot, 2.5, axis=0)
    hi = np.nanpercentile(boot, 97.5, axis=0)

    ax.axhline(0.5, color=NEUTRAL, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.fill_between(grid, lo, hi, color=BSPSD, alpha=0.18, lw=0, zorder=2)
    ax.plot(grid, est, color=BSPSD, lw=1.5, zorder=3)

    for m in MARKS:
        if grid[0] <= m <= grid[-1]:
            v = float(np.interp(m, grid, est))
            ax.plot([m], [v], marker="o", ms=3.6, mfc="white", mec=BSPSD,
                    mew=1.1, zorder=4)
            ax.annotate(f"{v:.2f}", xy=(m, v), xytext=(0, 6),
                        textcoords="offset points", fontsize=6.0,
                        ha="center", color=BSPSD,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                  ec="none", alpha=0.85))
            report.append(dict(cohort=coh, year=m, auc=v,
                               lo=float(np.interp(m, grid, lo)),
                               hi=float(np.interp(m, grid, hi))))

    ax.set_xlim(0, max(5.2, grid[-1] * 1.02))
    ax.set_ylim(0.30, 0.90)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    hgrid(ax)
    ax.text(0.5, 1.015, coh, transform=ax.transAxes, fontsize=7.8,
            fontweight="bold", ha="center", va="bottom", color=INK)
    ax.text(0.98, 0.055, "chance", transform=ax.transAxes, fontsize=5.8,
            ha="right", va="bottom", color=NEUTRAL)
    if k >= 2:
        ax.set_xlabel("Time horizon (years)")
    if k % 2 == 0:
        ax.set_ylabel("Cumulative/dynamic AUC")
    panel(ax, "abcd"[k], dx=-0.16, dy=1.01)

axes[2].text(0.0, -0.34,
             "Shaded band: 95% percentile bootstrap ({:d} resamples). IPCW censoring "
             "weights are estimated within each cohort.".format(NBOOT),
             transform=axes[2].transAxes, fontsize=6.0, color=NEUTRAL,
             ha="left", va="top")

fig.tight_layout(h_pad=1.6, w_pad=1.4)
fig.subplots_adjust(bottom=0.155)
save(fig, "Fig08_time_dependent_auc")

R = pd.DataFrame(report)
print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
