"""
Review item 3.4 -- OS-only primary analysis.

The 11 external cohorts do not share one endpoint (Table I of the manuscript):
    GSE31210 -> RFS (relapse-free survival)
    GSE50081 -> OS/DFS (disease-free survival used for the frozen evaluation)
    all nine others -> OS
Pooling C-indices and hazard ratios over that mixture does not estimate a single
estimand. This script recomputes the two headline aggregates restricted to the
OS-only cohorts, next to the current mixed-endpoint values.

Aggregates recomputed
  1. mean C-index over the high-coverage tier (currently 7 cohorts, mixed endpoint)
  2. random-effects pooled HR per SD (currently 7 cohorts, mixed endpoint),
     under DL, REML and HKSJ, plus the 95% prediction interval

Writes 02_analysis/tables/os_only_sensitivity.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from figstyle import *

# --- endpoint map, transcribed from manuscript Table I ----------------------
ENDPOINT = {
    "GSE68465": "OS", "GSE72094": "OS", "GSE31210": "RFS", "GSE50081": "OS/DFS",
    "GSE13213": "OS", "GSE30219": "OS", "GSE37745": "OS",
    "GSE41271": "OS", "GSE11969": "OS", "GSE68571": "OS", "GSE26939": "OS",
}
OS_ONLY = [c for c, e in ENDPOINT.items() if e == "OS"]
NON_OS = [c for c, e in ENDPOINT.items() if e != "OS"]
print("OS-only cohorts:", OS_ONLY)
print("excluded (non-OS):", {c: ENDPOINT[c] for c in NON_OS})

V = pd.read_csv(f"{TAB}/validation_11cohort_tiered.csv")
V["endpoint"] = V.cohort.map(ENDPOINT)
M = pd.read_csv(f"{TAB}/bspsd_hr_meta.csv")
M["endpoint"] = M.cohort.map(ENDPOINT)

rows = []


# ---------------------------------------------------------------------------
# 1. mean C-index
# ---------------------------------------------------------------------------
def cstats(sub, label, scope):
    c = sub.cindex.values.astype(float)
    n = sub.n.values.astype(float)
    ev = sub.events.values.astype(float)
    m = float(c.mean())
    sd = float(c.std(ddof=1)) if len(c) > 1 else np.nan
    sem = sd / np.sqrt(len(c)) if len(c) > 1 else np.nan
    tq = stats.t.ppf(0.975, len(c) - 1) if len(c) > 1 else np.nan
    return dict(
        analysis="mean C-index", scope=scope, endpoint_set=label,
        k=len(c), cohorts=";".join(sub.cohort),
        n_patients=int(n.sum()), n_events=int(ev.sum()),
        estimate=round(m, 4),
        ci_lo=round(m - tq * sem, 4), ci_hi=round(m + tq * sem, 4),
        sd_across_cohorts=round(sd, 4),
        event_weighted=round(float((c * ev).sum() / ev.sum()), 4),
        method="unweighted mean over cohorts, t-based CI on the cohort mean")


HIGH = V[V.tier == "high_cov(main)"]
rows.append(cstats(HIGH, "mixed (OS + RFS + OS/DFS)", "high-coverage tier"))
rows.append(cstats(HIGH[HIGH.endpoint == "OS"], "OS only", "high-coverage tier"))
rows.append(cstats(V, "mixed (OS + RFS + OS/DFS)", "all 11 cohorts"))
rows.append(cstats(V[V.endpoint == "OS"], "OS only", "all 11 cohorts"))
CORE_V = V[V.cohort.isin(CORE)]
rows.append(cstats(CORE_V, "mixed (OS + RFS + OS/DFS)", "4 core cohorts"))
rows.append(cstats(CORE_V[CORE_V.endpoint == "OS"], "OS only", "4 core cohorts"))


# ---------------------------------------------------------------------------
# 2. pooled HR
# ---------------------------------------------------------------------------
def tau2_DL(y, v):
    w = 1.0 / v
    mu = float((w * y).sum() / w.sum())
    Q = float((w * (y - mu) ** 2).sum())
    C = w.sum() - (w ** 2).sum() / w.sum()
    return max(0.0, (Q - (len(y) - 1)) / C), Q


def tau2_REML(y, v, tol=1e-12, maxit=500):
    t2 = tau2_DL(y, v)[0]
    for _ in range(maxit):
        w = 1.0 / (v + t2)
        mu = float((w * y).sum() / w.sum())
        num = (w ** 2 * ((y - mu) ** 2 - v)).sum() + (w ** 2).sum() / w.sum()
        new = max(0.0, float(num / (w ** 2).sum()))
        if abs(new - t2) < tol:
            return new
        t2 = new
    return t2


def meta_block(sub, label):
    y = sub.loghr.values.astype(float)
    v = (sub.se.values.astype(float)) ** 2
    k = len(y)
    t2d, Q = tau2_DL(y, v)
    t2r = tau2_REML(y, v)
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100.0 if k > 1 else 0.0
    out = []
    for nm, t2 in (("DL", t2d), ("REML", t2r)):
        w = 1.0 / (v + t2)
        mu = float((w * y).sum() / w.sum())
        se = float(np.sqrt(1.0 / w.sum()))
        z = stats.norm.ppf(0.975)
        out.append(dict(
            analysis=f"pooled HR per SD ({nm})", scope="meta-analysis cohorts",
            endpoint_set=label, k=k, cohorts=";".join(sub.cohort),
            n_patients=np.nan, n_events=int(sub.events.sum()),
            estimate=round(np.exp(mu), 4),
            ci_lo=round(np.exp(mu - z * se), 4),
            ci_hi=round(np.exp(mu + z * se), 4),
            sd_across_cohorts=round(np.sqrt(t2), 5),
            event_weighted=np.nan,
            method=f"random effects, tau^2={t2:.6f}, I^2={I2:.1f}%, Q={Q:.3f}"))
    # HKSJ on REML
    w = 1.0 / (v + t2r)
    mu = float((w * y).sum() / w.sum())
    se_hk = float(np.sqrt((w * (y - mu) ** 2).sum() / ((k - 1) * w.sum())))
    tq = stats.t.ppf(0.975, k - 1)
    out.append(dict(
        analysis="pooled HR per SD (HKSJ/REML)", scope="meta-analysis cohorts",
        endpoint_set=label, k=k, cohorts=";".join(sub.cohort),
        n_patients=np.nan, n_events=int(sub.events.sum()),
        estimate=round(np.exp(mu), 4),
        ci_lo=round(np.exp(mu - tq * se_hk), 4),
        ci_hi=round(np.exp(mu + tq * se_hk), 4),
        sd_across_cohorts=round(np.sqrt(t2r), 5), event_weighted=np.nan,
        method=f"Hartung-Knapp, t_{k-1}, tau^2(REML)={t2r:.6f}"))
    # prediction interval
    se_mu = float(np.sqrt(1.0 / w.sum()))
    tq2 = stats.t.ppf(0.975, k - 2)
    half = tq2 * np.sqrt(t2r + se_mu ** 2)
    out.append(dict(
        analysis="95% prediction interval (REML)", scope="meta-analysis cohorts",
        endpoint_set=label, k=k, cohorts=";".join(sub.cohort),
        n_patients=np.nan, n_events=int(sub.events.sum()),
        estimate=round(np.exp(mu), 4),
        ci_lo=round(np.exp(mu - half), 4), ci_hi=round(np.exp(mu + half), 4),
        sd_across_cohorts=round(np.sqrt(t2r), 5), event_weighted=np.nan,
        method=f"effect in a new cohort, t_{k-2}"))
    return out


rows += meta_block(M, "mixed (OS + RFS + OS/DFS)")
rows += meta_block(M[M.endpoint == "OS"], "OS only")

R = pd.DataFrame(rows)
out = f"{TAB}/os_only_sensitivity.csv"
R.to_csv(out, index=False)

pd.set_option("display.width", 200)
print()
print(R[["analysis", "scope", "endpoint_set", "k", "n_events",
         "estimate", "ci_lo", "ci_hi", "method"]].to_string(index=False))
print(f"\nWROTE {out}")

# --- explicit deltas --------------------------------------------------------
print("\n--- headline deltas ---")
a = R[(R.analysis == "mean C-index") & (R.scope == "high-coverage tier")]
mix = float(a[a.endpoint_set.str.startswith("mixed")].estimate.iloc[0])
oso = float(a[a.endpoint_set == "OS only"].estimate.iloc[0])
print(f"mean C-index, high-cov: mixed(k=7) {mix:.4f}  ->  OS-only(k=5) {oso:.4f}"
      f"   delta {oso - mix:+.4f}")
b = R[R.analysis == "pooled HR per SD (DL)"]
print("pooled HR (DL):        mixed(k=7) %.4f [%.4f, %.4f]  ->  OS-only(k=5) "
      "%.4f [%.4f, %.4f]" % (
          b.iloc[0].estimate, b.iloc[0].ci_lo, b.iloc[0].ci_hi,
          b.iloc[1].estimate, b.iloc[1].ci_lo, b.iloc[1].ci_hi))
c = R[R.analysis == "pooled HR per SD (HKSJ/REML)"]
print("pooled HR (HKSJ):      mixed(k=7) %.4f [%.4f, %.4f]  ->  OS-only(k=5) "
      "%.4f [%.4f, %.4f]" % (
          c.iloc[0].estimate, c.iloc[0].ci_lo, c.iloc[0].ci_hi,
          c.iloc[1].estimate, c.iloc[1].ci_lo, c.iloc[1].ci_hi))
d = R[R.analysis == "95% prediction interval (REML)"]
print("prediction interval:   mixed(k=7) [%.4f, %.4f]  ->  OS-only(k=5) "
      "[%.4f, %.4f]" % (d.iloc[0].ci_lo, d.iloc[0].ci_hi,
                        d.iloc[1].ci_lo, d.iloc[1].ci_hi))
