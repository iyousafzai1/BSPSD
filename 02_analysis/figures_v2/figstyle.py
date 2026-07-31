"""
Shared figure design system for the IEEE Access submission (v2 figures).

Import this FIRST in every v2 figure script:

    from figstyle import *
    apply_style()

Design rules enforced here:
  * one type family, locked sizes calibrated to IEEE Access final print size
  * exactly two widths: COL (single column) and FULL (double column)
  * left+bottom spines only, outward ticks, optional light horizontal grid
  * ONE MEANING PER COLOUR across the entire paper
  * vector PDF primary output with embedded Type-42 fonts
  * no titles inside figures -- the LaTeX caption carries them

Nothing here modifies or reads the legacy figure code in ../run_all.py.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB  = os.path.join(ROOT, "02_analysis", "tables")
FRZ  = os.path.join(ROOT, "01_data", "frozen_intermediates")
MODL = os.path.join(ROOT, "01_data", "models")
DEV  = os.path.join(ROOT, "01_data", "development_tcga")
# ----------------------------------------------------------------------------
# Which development model the figures describe.
#   "OS"  = signature developed on the proper overall-survival endpoint (PRIMARY)
#   "1yr" = signature developed on the mis-specified 1-year endpoint (fallback)
# Override with:  BSPSD_MODEL=1yr python3 <script>.py
# Outputs are kept in separate directories so one never overwrites the other.
# ----------------------------------------------------------------------------
MODEL = os.environ.get("BSPSD_MODEL", "OS")
if MODEL not in ("OS", "1yr"):
    raise ValueError(f"BSPSD_MODEL must be 'OS' or '1yr', got {MODEL!r}")
_SUF = "_OS" if MODEL == "OS" else ""

OUT = os.path.join(ROOT, "03_figures", "v2_OS" if MODEL == "OS" else "v2")
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# Geometry -- IEEE Access column widths, in inches
# ----------------------------------------------------------------------------
COL  = 3.50    # single column
FULL = 7.16    # double column (full text width)


def figsize(width="col", ratio=0.72):
    """Canonical figure size. width in {'col','full'} or a float in inches."""
    w = COL if width == "col" else FULL if width == "full" else float(width)
    return (w, w * ratio)


# ----------------------------------------------------------------------------
# Palette -- Okabe-Ito derived, colourblind-safe. ONE MEANING PER COLOUR.
# ----------------------------------------------------------------------------
RISK        = "#D55E00"   # hazardous gene / high-risk group / unaudited endpoint
PROTECTIVE  = "#0072B2"   # protective gene / low-risk group
BSPSD       = "#117733"   # our model, everywhere
REFERENCE   = "#555555"   # L2-Cox reference model
HIGHLIGHT   = "#E69F00"   # audited / reconciled / the thing being drawn attention to
ACCENT      = "#CC79A7"   # secondary emphasis
NEUTRAL     = "#7F7F7F"   # null lines, chance, annotation
LIGHT       = "#D9D9D9"   # fills, bands
INK         = "#222222"   # text and primary strokes

# published comparators -- deliberately desaturated so BSPSD reads as the subject
PUBLISHED = ["#6A51A3", "#807DBA", "#9E9AC8", "#BCBDDC", "#DADAEB", "#8C6BB1"]

# cohort tier encoding
TIER_ALPHA = {"high": 1.00, "low": 0.45}

CB_SAFE = [PROTECTIVE, RISK, BSPSD, HIGHLIGHT, ACCENT, "#56B4E9", "#F0E442", "#000000"]


# ----------------------------------------------------------------------------
# Typography + rcParams
# ----------------------------------------------------------------------------
def _pick_font():
    """Prefer a modern humanist sans; fall back gracefully."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Source Sans 3", "Source Sans Pro", "Inter",
                 "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"):
        if cand in installed:
            return cand
    return "DejaVu Sans"


FONT = _pick_font()


def apply_style():
    plt.rcParams.update({
        # type
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 9,
        # spines: left + bottom only
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.edgecolor": "#4D4D4D",
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        # ticks outward, short
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.color": "#4D4D4D",
        "ytick.color": "#4D4D4D",
        # grid off by default; enable per-axes with hgrid()
        "axes.grid": False,
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.7,
        # legend
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.3,
        # lines
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "lines.solid_capstyle": "round",
        # figure / output
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        # embed real fonts in the PDF (Type 42 = TrueType), not Type 3
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def hgrid(ax, axis="y"):
    """Light reference grid on one axis only, drawn beneath the data."""
    ax.grid(True, axis=axis, color="#CCCCCC", lw=0.4, alpha=0.7)
    ax.set_axisbelow(True)


def panel(ax, letter, dx=-0.14, dy=1.04):
    """Bold panel letter placed outside the axes, top-left."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left", color=INK)


def despine_all(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])


def save(fig, name, also_png=True):
    """Vector PDF primary; PNG for quick visual review only."""
    pdf = os.path.join(OUT, name + ".pdf")
    fig.savefig(pdf)
    if also_png:
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print(f"  saved {name}.pdf")
    return pdf


# ----------------------------------------------------------------------------
# Domain constants -- single source of truth for the v2 figures
# ----------------------------------------------------------------------------
HIGH_COV = ["GSE72094", "GSE13213", "GSE68465", "GSE30219",
            "GSE37745", "GSE31210", "GSE50081"]
LOW_COV  = ["GSE41271", "GSE68571", "GSE11969", "GSE26939"]
CORE     = ["GSE72094", "GSE68465", "GSE31210", "GSE50081"]
ALL11    = HIGH_COV + LOW_COV

# Explicit follow-up time units per cohort.
# Verified 2026-07-19 from soft_bspsd200_persample_ALL.csv: every cohort is in
# days except GSE50081, whose median follow-up is 4.12 (years). The legacy code
# inferred this with a `median > 200` heuristic; we state it explicitly instead
# so a future cohort with short follow-up cannot silently break the conversion.
TIME_UNIT = {c: "days" for c in ALL11}
TIME_UNIT["GSE50081"] = "years"


def to_years(t, cohort):
    """Convert a follow-up value or vector to years using the explicit unit map."""
    unit = TIME_UNIT.get(cohort)
    if unit is None:
        raise KeyError(f"No TIME_UNIT entry for cohort {cohort!r}")
    t = np.asarray(t, dtype=float)
    return t / 365.25 if unit == "days" else t


# Per-cohort endpoint, matching Table 2 of the manuscript exactly. The paper is
# about endpoint provenance, so no figure may label a relapse-free or mixed
# endpoint as "overall survival". Use ENDPOINT_LABEL[c] for axis labels.
ENDPOINT = {
    "GSE68465": "OS",  "GSE72094": "OS",  "GSE31210": "RFS", "GSE50081": "OS/DFS",
    "GSE13213": "OS",  "GSE30219": "OS",  "GSE37745": "OS",  "GSE41271": "OS",
    "GSE11969": "OS",  "GSE68571": "OS",  "GSE26939": "OS",
}
ENDPOINT_LABEL = {
    "OS":     "Overall survival",
    "RFS":    "Relapse-free probability",
    "OS/DFS": "Reported OS/DFS probability",
}


def endpoint_ylabel(cohort):
    """Axis label naming the cohort's actual endpoint (never a generic 'survival')."""
    return ENDPOINT_LABEL[ENDPOINT[cohort]]


def load_persample():
    """Per-patient risk score + follow-up for all 11 cohorts, time in YEARS."""
    df = pd.read_csv(os.path.join(TAB, f"soft_bspsd200_persample_ALL{_SUF}.csv"))
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    div = df["cohort"].map(lambda c: 365.25 if TIME_UNIT[c] == "days" else 1.0)
    df["time_years"] = df["time"].astype(float) / div.astype(float)
    df["tier"] = np.where(df.cohort.isin(HIGH_COV), "high", "low")
    missing = set(df.cohort.unique()) - set(TIME_UNIT)
    if missing:
        raise KeyError(f"cohorts missing from TIME_UNIT: {sorted(missing)}")
    return df


def load_stability():
    """Per-gene bootstrap stability table for the active model (2,000 resamples).

    OS  -> 2,319 genes from the corrected-endpoint run
    1yr -> 2,636 genes from the original run
    """
    if MODEL == "OS":
        p = os.path.join(TAB, "B3_gene_stability_OS.csv")
        if os.path.exists(p):
            return pd.read_csv(p)
    return pd.read_csv(os.path.join(FRZ, "B4_gene_stability_final_2000_ranked.csv"))


def load_meta():
    """Per-cohort per-SD hazard ratios for the active model."""
    return pd.read_csv(os.path.join(TAB, f"bspsd_hr_meta{_SUF}.csv"))


def load_coefficients():
    """Signature coefficients for the active model."""
    if MODEL == "OS":
        c = pd.read_csv(os.path.join(TAB, "SoftBSPSD200_OS_coefficients.csv"))
        c["soft_coef"] = c.selection_frequency * c.mean_bootstrap_coef
        return c
    c = pd.read_csv(os.path.join(MODL, "SoftBSPSD-50-100-200_coefficients.csv"))
    return c[c.iloc[:, 0].astype(str).str.contains("200")]


def load_validation():
    return pd.read_csv(os.path.join(TAB, f"validation_11cohort_tiered{_SUF}.csv"))
