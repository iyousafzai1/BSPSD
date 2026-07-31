"""
Review item 3.8 -- robust small-k meta-analysis of the per-SD log hazard ratio.

DerSimonian-Laird is anti-conservative when k is small (here k = 7). This script
recomputes the pooled effect under:
    (a) DerSimonian-Laird  (reproduces the manuscript value as a check)
    (b) REML tau^2         (Fisher-scoring / fixed-point iteration)
    (c) Paule-Mandel tau^2 (generalised-Q moment estimator, Brent root-find)
    (d) Hartung-Knapp-Sidik-Jonkman variance correction, t_{k-1} quantile
        -- applied to BOTH the DL and the REML random-effects estimates
    (e) 95% prediction interval, mu +/- t_{k-2} * sqrt(tau^2 + SE_mu^2)

All arithmetic is on the log-HR scale; exponentiation happens only at reporting.

Writes 02_analysis/tables/meta_analysis_robust.csv and
       03_figures/v2/Fig10b_meta_sensitivity.{pdf,png}
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats
import matplotlib.pyplot as plt
from figstyle import *

apply_style()

M = pd.read_csv(f"{TAB}/bspsd_hr_meta.csv")
y = M.loghr.values.astype(float)
v = (M.se.values.astype(float)) ** 2
k = len(y)
print(f"k = {k} cohorts: {', '.join(M.cohort)}")


# ---------------------------------------------------------------------------
# tau^2 estimators
# ---------------------------------------------------------------------------
def wmean(y, w):
    return float(np.sum(w * y) / np.sum(w))


def tau2_DL(y, v):
    w = 1.0 / v
    mu_fe = wmean(y, w)
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    return max(0.0, (Q - (len(y) - 1)) / C), Q


def tau2_REML(y, v, tol=1e-12, maxit=500):
    """Fixed-point REML update (Viechtbauer 2005, eq. for the REML estimator)."""
    t2 = tau2_DL(y, v)[0]          # DL as the starting value
    for _ in range(maxit):
        w = 1.0 / (v + t2)
        mu = wmean(y, w)
        num = np.sum(w ** 2 * ((y - mu) ** 2 - v)) + 1.0 / np.sum(w) * np.sum(w ** 2)
        den = np.sum(w ** 2)
        new = max(0.0, num / den)
        if abs(new - t2) < tol:
            t2 = new
            break
        t2 = new
    return t2


def tau2_PM(y, v):
    """Paule-Mandel: solve sum w_i (y_i - mu_w)^2 = k - 1 with w = 1/(v + t2)."""
    def f(t2):
        w = 1.0 / (v + t2)
        mu = wmean(y, w)
        return float(np.sum(w * (y - mu) ** 2) - (len(y) - 1))
    if f(0.0) <= 0:
        return 0.0
    hi = 1.0
    while f(hi) > 0 and hi < 1e6:
        hi *= 10.0
    return float(optimize.brentq(f, 0.0, hi, xtol=1e-14))


# ---------------------------------------------------------------------------
# pooling + inference
# ---------------------------------------------------------------------------
def pool(y, v, t2):
    w = 1.0 / (v + t2)
    mu = wmean(y, w)
    se = float(np.sqrt(1.0 / np.sum(w)))
    return mu, se, w


def wald_ci(mu, se, alpha=0.05):
    z = stats.norm.ppf(1 - alpha / 2)
    return mu - z * se, mu + z * se


def hksj(y, v, t2, alpha=0.05):
    """Hartung-Knapp-Sidik-Jonkman: q-scaled SE with a t_{k-1} quantile."""
    k = len(y)
    w = 1.0 / (v + t2)
    mu = wmean(y, w)
    se_hk = float(np.sqrt(np.sum(w * (y - mu) ** 2) / ((k - 1) * np.sum(w))))
    tq = stats.t.ppf(1 - alpha / 2, k - 1)
    return mu, se_hk, mu - tq * se_hk, mu + tq * se_hk, tq


def pred_interval(mu, se_mu, t2, k, alpha=0.05):
    """True effect in a new cohort: mu +/- t_{k-2} sqrt(tau^2 + SE_mu^2)."""
    tq = stats.t.ppf(1 - alpha / 2, k - 2)
    half = tq * np.sqrt(t2 + se_mu ** 2)
    return mu - half, mu + half, tq


# ---------------------------------------------------------------------------
t2_dl, Q = tau2_DL(y, v)
t2_reml = tau2_REML(y, v)
t2_pm = tau2_PM(y, v)
df_Q = k - 1
I2 = max(0.0, (Q - df_Q) / Q) * 100.0
p_Q = 1.0 - stats.chi2.cdf(Q, df_Q)
H2 = Q / df_Q

# I^2 recomputed under each tau^2 (typical within-study variance, Higgins)
w_fe = 1.0 / v
s2_typ = (k - 1) * np.sum(w_fe) / (np.sum(w_fe) ** 2 - np.sum(w_fe ** 2))


def I2_from_tau2(t2):
    return 100.0 * t2 / (t2 + s2_typ)


rows = []


def add(method, mu, lo, hi, t2, se_report, dist, note):
    p = None
    if dist.startswith("t"):
        dfree = int(dist.split("_")[1])
        p = 2 * (1 - stats.t.cdf(abs(mu / se_report), dfree))
    elif dist == "normal":
        p = 2 * (1 - stats.norm.cdf(abs(mu / se_report)))
    rows.append(dict(
        method=method, tau2=t2, tau=np.sqrt(t2), I2_pct=I2_from_tau2(t2),
        loghr=mu, se=se_report, ci_dist=dist,
        loghr_lo=lo, loghr_hi=hi,
        HR=np.exp(mu), HR_lo=np.exp(lo), HR_hi=np.exp(hi),
        p_value=p, excludes_1=bool(np.exp(lo) > 1.0), note=note))


# --- fixed effect (context only) ---
mu_fe, se_fe, _ = pool(y, v, 0.0)
lo, hi = wald_ci(mu_fe, se_fe)
add("Fixed-effect (inverse-variance)", mu_fe, lo, hi, 0.0, se_fe, "normal",
    "context only; ignores between-cohort heterogeneity")

# --- (a) DL ---
mu_dl, se_dl, _ = pool(y, v, t2_dl)
lo, hi = wald_ci(mu_dl, se_dl)
add("Random-effects DerSimonian-Laird", mu_dl, lo, hi, t2_dl, se_dl, "normal",
    "manuscript's current method")

# --- (b) REML ---
mu_re, se_re, _ = pool(y, v, t2_reml)
lo, hi = wald_ci(mu_re, se_re)
add("Random-effects REML", mu_re, lo, hi, t2_reml, se_re, "normal",
    "REML tau^2, normal (uncorrected) CI")

# --- (c) Paule-Mandel ---
mu_pm, se_pm, _ = pool(y, v, t2_pm)
lo, hi = wald_ci(mu_pm, se_pm)
add("Random-effects Paule-Mandel", mu_pm, lo, hi, t2_pm, se_pm, "normal",
    "PM tau^2, normal (uncorrected) CI")

# --- (d) HKSJ on DL and on REML ---
mu_h, se_h, lo, hi, tq = hksj(y, v, t2_dl)
add("HKSJ (tau^2 = DL)", mu_h, lo, hi, t2_dl, se_h, f"t_{k-1}",
    f"Hartung-Knapp-Sidik-Jonkman, t_{k-1} quantile = {tq:.3f}")

mu_h2, se_h2, lo2, hi2, tq2 = hksj(y, v, t2_reml)
add("HKSJ (tau^2 = REML)", mu_h2, lo2, hi2, t2_reml, se_h2, f"t_{k-1}",
    f"primary robustness analysis; t_{k-1} quantile = {tq2:.3f}")

mu_h3, se_h3, lo3, hi3, _ = hksj(y, v, t2_pm)
add("HKSJ (tau^2 = PM)", mu_h3, lo3, hi3, t2_pm, se_h3, f"t_{k-1}", "")

# --- (e) prediction intervals ---
plo, phi, ptq = pred_interval(mu_re, se_re, t2_reml, k)
rows.append(dict(
    method="95% prediction interval (REML)", tau2=t2_reml, tau=np.sqrt(t2_reml),
    I2_pct=I2_from_tau2(t2_reml), loghr=mu_re, se=np.sqrt(t2_reml + se_re ** 2),
    ci_dist=f"t_{k-2}", loghr_lo=plo, loghr_hi=phi,
    HR=np.exp(mu_re), HR_lo=np.exp(plo), HR_hi=np.exp(phi),
    p_value=np.nan, excludes_1=bool(np.exp(plo) > 1.0),
    note=f"true effect in a NEW cohort; t_{k-2} quantile = {ptq:.3f}"))

plo_d, phi_d, _ = pred_interval(mu_dl, se_dl, t2_dl, k)
rows.append(dict(
    method="95% prediction interval (DL)", tau2=t2_dl, tau=np.sqrt(t2_dl),
    I2_pct=I2_from_tau2(t2_dl), loghr=mu_dl, se=np.sqrt(t2_dl + se_dl ** 2),
    ci_dist=f"t_{k-2}", loghr_lo=plo_d, loghr_hi=phi_d,
    HR=np.exp(mu_dl), HR_lo=np.exp(plo_d), HR_hi=np.exp(phi_d),
    p_value=np.nan, excludes_1=bool(np.exp(plo_d) > 1.0),
    note="prediction interval under the DL tau^2"))

R = pd.DataFrame(rows)
for c in ["tau2", "tau", "loghr", "se", "loghr_lo", "loghr_hi"]:
    R[c] = R[c].round(6)
for c in ["HR", "HR_lo", "HR_hi"]:
    R[c] = R[c].round(4)
R["I2_pct"] = R["I2_pct"].round(2)
R["p_value"] = R["p_value"].astype(float).round(6)
R.insert(0, "k", k)

out = f"{TAB}/meta_analysis_robust.csv"
R.to_csv(out, index=False)

print(f"\nQ = {Q:.3f} on {df_Q} df, p = {p_Q:.4f}, H^2 = {H2:.3f}, "
      f"I^2(DL) = {I2:.1f}%")
print(f"tau^2:  DL = {t2_dl:.6f}   REML = {t2_reml:.6f}   PM = {t2_pm:.6f}")
print()
print(R[["method", "tau2", "I2_pct", "HR", "HR_lo", "HR_hi", "ci_dist",
         "p_value", "excludes_1"]].to_string(index=False))
print(f"\nWROTE {out}")

# ---------------------------------------------------------------------------
# Figure 10b -- small sensitivity forest
# ---------------------------------------------------------------------------
show = [
    ("Fixed-effect", "Fixed-effect (inverse-variance)", REFERENCE),
    ("DL (current)", "Random-effects DerSimonian-Laird", BSPSD),
    ("REML", "Random-effects REML", BSPSD),
    ("Paule-Mandel", "Random-effects Paule-Mandel", BSPSD),
    ("HKSJ (DL)", "HKSJ (tau^2 = DL)", HIGHLIGHT),
    ("HKSJ (REML)", "HKSJ (tau^2 = REML)", HIGHLIGHT),
    ("Prediction int.", "95% prediction interval (REML)", RISK),
]
lab = [s[0] for s in show]
sub = R.set_index("method")
ypos = np.arange(len(show))[::-1].astype(float)

fig, ax = plt.subplots(figsize=figsize("col", 0.6))

ax.axvline(1.0, color=NEUTRAL, lw=0.7, ls="--", zorder=0)
ax.axvspan(0, 1, color=LIGHT, alpha=0.35, zorder=0, lw=0)

for i, (nm, key, col) in enumerate(show):
    r = sub.loc[key]
    yy = ypos[i]
    ispi = key.startswith("95%")
    ax.plot([r.HR_lo, r.HR_hi], [yy, yy], color=col,
            lw=1.9 if ispi else 1.3, solid_capstyle="butt",
            ls=(0, (2.2, 1.1)) if ispi else "-", zorder=3)
    for xe in (r.HR_lo, r.HR_hi):
        ax.plot([xe, xe], [yy - 0.16, yy + 0.16], color=col, lw=1.0, zorder=3)
    ax.plot([r.HR], [yy], marker="D", ms=4.2,
            color=col, mec="white", mew=0.5, zorder=4)
    ax.text(2.95, yy, f"{r.HR:.2f} [{r.HR_lo:.2f}, {r.HR_hi:.2f}]",
            va="center", ha="right", fontsize=6.2,
            color=INK, family="monospace")

ax.set_yticks(ypos)
ax.set_yticklabels(lab, fontsize=6.8)
ax.set_ylim(-0.7, len(show) - 0.3)
ax.set_xscale("log")
ax.set_xlim(0.85, 3.00)
ax.set_xticks([0.9, 1.0, 1.2, 1.4, 1.6])
ax.set_xticklabels(["0.9", "1.0", "1.2", "1.4", "1.6"])
ax.minorticks_off()
ax.set_xlabel("Pooled hazard ratio per SD of risk score (log scale)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
fig.subplots_adjust(right=0.99)

save(fig, "Fig10b_meta_sensitivity")
