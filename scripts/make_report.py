"""Build the PDF report from the pipeline and validation outputs.

    python scripts/run_pipeline.py && python scripts/validate.py && python scripts/make_report.py

Writes figures to ``outputs/report_figures/`` and the report to ``reports/Problem_1.10_report.pdf``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sample_instrument_beam.classify import DEFAULT_THRESHOLDS, FIXED, LEARNED  # noqa: E402
from sample_instrument_beam.dataset import load_manifest  # noqa: E402
from sample_instrument_beam.features import _predict_from_others, load_case  # noqa: E402
from sample_instrument_beam.imaging import fourier_shift, normalized, power_spectrum, robust_sigma  # noqa: E402

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# --- visual system (validated categorical slots 1-3; shapes double-encode class) ----------------------------------
CLASS_COLOR = {"sample": "#2a78d6", "instrument": "#eb6834", "beam": "#1baf7a"}
CLASS_MARKER = {"sample": "o", "instrument": "s", "beam": "^"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
TEST_COLOR = "#898781"
ORIGINS = ("sample", "instrument", "beam")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 9,
    "axes.titleweight": "semibold",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "legend.frameon": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plain_log(ax, axis="x"):
    """Log axis with readable 1-2-5 tick labels and no minor labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, path: Path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def show_img(ax, a, title, clip=(1, 99), cmap="gray"):
    lo, hi = np.percentile(a, clip)
    ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title(title, fontsize=7.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def log_ps(a):
    return np.log(np.fft.fftshift(power_spectrum(a)) + 1e-12)


def legend_handles(include_test=True):
    h = [plt.Line2D([], [], ls="", marker=CLASS_MARKER[o], ms=6, mfc=CLASS_COLOR[o], mec=SURFACE, mew=1.0,
                    label=f"dev: {o}") for o in ORIGINS]
    if include_test:
        h.append(plt.Line2D([], [], ls="", marker="o", ms=5, mfc="none", mec=TEST_COLOR, mew=1.0, label="test (unlabelled)"))
    return h


def scatter_cases(ax, df, x, y, jitter=False):
    rng = np.random.default_rng(0)
    test = df[df.split == "test"]
    xs = test[x].to_numpy(float)
    ys = test[y].to_numpy(float) if isinstance(y, str) else np.full(len(test), y) + (rng.uniform(-0.25, 0.25, len(test)) if jitter else 0)
    ax.scatter(xs, ys, s=22, facecolors="none", edgecolors=TEST_COLOR, linewidths=0.9, zorder=2)
    for o in ORIGINS:
        d = df[(df.split == "dev") & (df.label == o)]
        ys = d[y].to_numpy(float) if isinstance(y, str) else np.full(len(d), y) + (rng.uniform(-0.25, 0.25, len(d)) if jitter else 0)
        ax.scatter(d[x], ys, s=34, marker=CLASS_MARKER[o], c=CLASS_COLOR[o], edgecolors=SURFACE, linewidths=1.0, zorder=3)


def threshold_line(ax, value, axis="x", text=None, bottom=False):
    (ax.axvline if axis == "x" else ax.axhline)(value, color=INK2, lw=1.0, ls="-", zorder=1)
    if text:
        if axis == "x":
            ax.annotate(text, (value, 0.0 if bottom else 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, 4 if bottom else -10), textcoords="offset points", color=INK2, fontsize=7)
        else:
            ax.annotate(text, (1.0, value), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                        textcoords="offset points", color=INK2, fontsize=7, ha="right")


# --- figures ---------------------------------------------------------------------------------------------------------
def fig_gallery(data_dir: Path, rows_by_case: dict, details: dict, out: Path) -> Path:
    fig, axes = plt.subplots(5, 4, figsize=(10, 12.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})

    def frames(cid):
        s = load_case(data_dir, rows_by_case[cid])
        return s, normalized(s.raw)

    # A. sample: everything follows the stage
    s, f = frames("case-014")
    pos = -(s.stage_px - s.stage_px[0])
    reg4 = fourier_shift(f[4], -pos[4][0], -pos[4][1])
    show_img(axes[0, 0], f[0], "case-014 (Au, sample): frame 0")
    show_img(axes[0, 1], f[4], f"frame 4 (stage moved {np.hypot(*s.stage_px[4]):.1f} px)")
    t = int(np.ceil(np.abs(pos).max())) + 3
    show_img(axes[0, 2], (reg4 - f[0])[t:-t, t:-t], "frame 4 aligned by the stage log - frame 0", cmap="RdBu_r")
    S = details["case-014"]["matrices"]["sim"]
    ax = axes[0, 3]
    ax.plot(range(1, 5), [S[k - 1, k] for k in range(1, 5)], "-o", color=CLASS_COLOR["sample"], lw=2, ms=5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(1, 5), ["0-1", "1-2", "2-3", "3-4"])
    ax.set_title("similarity of aligned neighbours")
    ax.set_xlabel("frame pair")

    # B. detector defect
    s, f = frames("case-073")
    r = f[3] - _predict_from_others(f, s.stage_px, 3)
    ok = np.isfinite(r)
    z = np.zeros_like(r)
    z[ok] = (r[ok] - np.median(r[ok])) / robust_sigma(r[ok])
    show_img(axes[1, 0], f[2], "case-073 (graphene, instrument): frame 2")
    show_img(axes[1, 1], np.clip(f[3], 0, np.percentile(f[3], 99.0)), "frame 3: saturated pixels + gain column")
    show_img(axes[1, 2], np.clip(z, -10, 10), "residual vs other frames (z), frame 3", clip=(0.5, 99.5), cmap="RdBu_r")
    ax = axes[1, 3]
    dd = details["case-073"]["defects"]
    ax.bar(range(5), dd["saturated_per_frame"], width=0.5, color=CLASS_COLOR["instrument"])
    ax.set_xticks(range(5))
    ax.set_xlabel("frame")
    ax.set_title("full-scale pixels fixed on the detector")

    # C. unlogged drift
    s, f = frames("case-048")
    pos = -(s.stage_px - s.stage_px[0])
    t = int(np.ceil(np.abs(pos).max())) + 3
    reg = [fourier_shift(a, -p[0], -p[1]) for a, p in zip(f, pos)]
    show_img(axes[2, 0], (reg[2] - reg[0])[t:-t, t:-t], "case-048 (Si, instrument): f2-f0 by stage", cmap="RdBu_r")
    show_img(axes[2, 1], (reg[4] - reg[0])[t:-t, t:-t], "f4-f0 by stage: specimen moved", cmap="RdBu_r")
    show_img(axes[2, 2], f[4], "frame 4")
    ax = axes[2, 3]
    p = details["case-048"]["registration"]["position_nm"]
    ax.plot(range(5), p[:, 0], "-o", color=CLASS_COLOR["instrument"], lw=2, ms=5, label="x")
    ax.plot(range(5), p[:, 1], "--s", color=INK2, lw=1.5, ms=4, label="y")
    ax.axhspan(-0.04, 0.04, color=GRID, zorder=0)
    ax.set_xlabel("frame")
    ax.set_ylabel("position not in the stage log (nm)")
    ax.set_title("unlogged drift from 10 pairwise registrations")
    ax.legend(loc="lower left", fontsize=7)

    # D. optics step
    s, f = frames("case-020")
    show_img(axes[3, 0], log_ps(f[1]), "case-020 (Si, instrument): log |FFT| frame 1", clip=(55, 99.9), cmap="magma")
    show_img(axes[3, 1], log_ps(f[2]), "frame 2: Thon rings turn elliptical", clip=(55, 99.9), cmap="magma")
    show_img(axes[3, 2], f[2], "frame 2")
    ax = axes[3, 3]
    th = details["case-020"]["matrices"]["thon"]
    ax.bar(range(1, 5), [th[k - 1, k] for k in range(1, 5)], width=0.5, color=CLASS_COLOR["instrument"])
    threshold_line(ax, DEFAULT_THRESHOLDS["thon_step@ausi"], "y", "threshold")
    ax.set_xticks(range(1, 5), ["0-1", "1-2", "2-3", "3-4"])
    ax.set_xlabel("frame pair")
    ax.set_title("oscillating spectral change (Thon rings)")

    # E. beam
    s, f = frames("case-025")
    show_img(axes[4, 0], f[0], "case-025 (graphene 200 kV, beam): frame 0")
    show_img(axes[4, 1], f[4], "frame 4: lattice disordered")
    show_img(axes[4, 2], log_ps(f[4]), "log |FFT| frame 4: diffuse ring grows", clip=(55, 99.9), cmap="magma")
    ax = axes[4, 3]
    D = details["case-025"]
    dose = s.frame_dose / 1000
    ax.plot(dose, D["bragg_x"], "-o", color=CLASS_COLOR["beam"], lw=2, ms=5, label="log Bragg power")
    ax.plot(dose, D["env_x"] / 4, "--^", color=INK2, lw=1.5, ms=4, label="high-freq. slope / 4")
    ax.set_xlabel("accumulated dose (10³ e/Å²)")
    ax.set_title("loss keeps growing with dose")
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout(h_pad=1.2)
    return save(fig, out)


def fig_flowchart(out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, text, color=INK2, fill="#f0efec"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fill, ec=color, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, color=INK)

    def arrow(x0, y0, x1, y1, label, dx=0.0, dy=0.0):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, label, fontsize=7, color=INK2, va="center", ha="center")

    h, ys = 6.6, [40, 30, 20, 10]
    steps = ["1  Detector\nclipped pixels, hot pixels or gain column\nfixed on the detector?",
             "2  Stage\nunlogged position from 10 pairwise\nregistrations, self-consistent?",
             "3  Dose\nchange keeps accumulating with a damage\nsignature, where material & dose allow it?",
             "4  Optics / structure\none-step change of Thon rings, lattice\ncontrast or aligned-image similarity?"]
    for y, txt in zip(ys, steps):
        box(4, y, 40, h, txt)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(24, y0 - 0.6, 24, y1 + h + 0.6, "no", dx=2.2)
    box(4, 0.8, 40, 5.2, "everything follows the stage log  →  SAMPLE", color=CLASS_COLOR["sample"], fill="#e8f0fb")
    arrow(24, ys[-1] - 0.6, 24, 6.6, "no", dx=2.2)
    outcomes = [("INSTRUMENT: detector defect (+ onset frame)", "instrument"),
                ("INSTRUMENT: drift jump / steady drift (+ onset)", "instrument"),
                ("BEAM: knock-on (graphene ≥ 86 kV) or radiolysis\n(MOF; apoferritin above the critical exposure)", "beam"),
                ("INSTRUMENT: focus / astigmatism / contrast step\n(+ frame of the step)", "instrument")]
    for y, (txt, cls) in zip(ys, outcomes):
        fill = {"instrument": "#fdeee7", "beam": "#e6f6f0"}[cls]
        box(58, y + 0.4, 38, h - 0.8, txt, color=CLASS_COLOR[cls], fill=fill)
        arrow(44.6, y + h / 2, 57.4, y + h / 2, "yes", dy=1.3)
    ax.text(4, 50.5, "Decision order (each rule reports its margin to the threshold → confidence high / medium / low)",
            fontsize=8.5, color=INK, weight="semibold")
    return save(fig, out)


def fig_rules(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(3, 2, figsize=(10, 11.2))
    t = DEFAULT_THRESHOLDS

    ax = axes[0, 0]
    d = df.copy()
    d["det"] = np.maximum(d.col_persistent, d.col_z_last).clip(lower=0.5)
    d["hot"] = d.hot_persistent * (d.hot_consistency >= t["hot_consistency"])
    scatter_cases(ax, d, "det", "hot")
    plain_log(ax, "x")
    threshold_line(ax, t["column_persistent_z"], "x", "column z = 12")
    threshold_line(ax, t["hot_persistent"], "y", "3 consistent hot pixels")
    ax.set_xlabel("strongest detector-fixed column (residual z)")
    ax.set_ylabel("consistent hot pixels")
    ax.set_title("1  Detector defects")

    ax = axes[0, 1]
    d = df[df.drift_misfit_nm < FIXED["drift_misfit_nm"]]
    scatter_cases(ax, d, "drift_step_max_nm", "drift_velocity_nm")
    plain_log(ax, "x")
    plain_log(ax, "y")
    threshold_line(ax, t["drift_step_nm"], "x", "0.14 nm jump", bottom=True)
    threshold_line(ax, t["drift_velocity_nm"], "y", "0.08 nm/frame")
    ax.set_xlabel("largest unlogged jump between neighbours (nm)")
    ax.set_ylabel("unlogged drift velocity (nm/frame)")
    ax.set_title("2  Stage log (self-consistent registrations only)")

    ax = axes[1, 0]
    d = df[df.specimen.isin(["gr", "bio", "mof"])].copy()
    d["prog"] = d.sim_progressive.clip(upper=6)
    d["y"] = d.specimen.map({"gr": 2, "bio": 1, "mof": 0})
    scatter_cases(ax, d, "prog", "y")
    plain_log(ax, "x")
    threshold_line(ax, t["progressive"], "x", "1.12", bottom=True)
    ax.set_yticks([0, 1, 2], ["MOF", "apoferritin", "graphene"])
    ax.set_xlabel("progressive index (far-apart vs neighbour dissimilarity; >6 clipped)")
    ax.set_title("3  Does the change keep accumulating?")

    ax = axes[1, 1]
    d = df[df.specimen == "bio"]
    scatter_cases(ax, d, "total_dose", "sim_progressive")
    plain_log(ax, "x")
    threshold_line(ax, 14.0, "x", "critical exposure 14 e/Å²")
    threshold_line(ax, t["progressive"], "y", "progressive 1.12")
    ax.set_xlabel("accumulated dose over the series (e/Å²)")
    ax.set_ylabel("progressive index")
    ax.set_title("3  Apoferritin: physics prior vs image evidence agree")

    ax = axes[2, 0]
    d = df[df.specimen.isin(["au", "si"])].copy()
    d["dis"] = 1 - d.sim_nb_worst
    scatter_cases(ax, d, "thon_nb_worst", "dis")
    plain_log(ax, "x")
    plain_log(ax, "y")
    threshold_line(ax, t["thon_step@ausi"], "x", "Thon step 2", bottom=True)
    threshold_line(ax, t["sim_step@ausi"], "y", "similarity 0.80")
    ax.set_xlabel("worst neighbour Thon-ring change")
    ax.set_ylabel("1 - worst neighbour similarity")
    ax.set_title("4  Au and Si: optics steps")

    ax = axes[2, 1]
    d = df[df.specimen == "sto"].copy()
    d["bj"] = d.bragg_jump.abs().clip(lower=0.003)
    d["dis"] = 1 - d.sim_nb_worst
    scatter_cases(ax, d, "bj", "dis")
    plain_log(ax, "x")
    threshold_line(ax, t["bragg_step@sto"], "x", "0.20", bottom=True)
    threshold_line(ax, t["sim_step@sto"], "y", "similarity 0.50")
    ax.set_xlabel("|lattice (Bragg) power step| between neighbours (log)")
    ax.set_ylabel("1 - worst neighbour similarity")
    ax.set_title("4  SrTiO₃: lattice-contrast steps")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005), fontsize=8)
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=2.0)
    return save(fig, out)


def fig_confusions(val: dict, out: Path) -> Path:
    blocks = [("Public baseline", val["baseline"]), ("Original leave-one-out", val["loo_original"]),
              ("Refined leave-one-out", val["loo"])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, (title, b) in zip(axes, blocks):
        m = np.array(b["confusion"])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=10)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=10,
                        color="white" if m[i, j] >= 6 else INK)
        ax.set_xticks(range(3), ORIGINS)
        ax.set_yticks(range(3), ORIGINS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true (dev)")
        ax.grid(False)
        s = b["score"]
        ax.set_title(f"{title}\nfinal {s['final']}  (all {s['all']}, contested {s['contested']})", fontsize=8.5)
    fig.tight_layout()
    return save(fig, out)


def fig_frames(val: dict, df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ns = [2, 3, 4, 5]
    for o in ORIGINS:
        rec = [val["frames"][str(n)]["full"]["per_class"][o]["recall"] for n in ns]
        ax.plot(ns, rec, "-" + CLASS_MARKER[o], color=CLASS_COLOR[o], lw=2, ms=6, label=f"{o} recall (dev)")
    fin = [val["frames"][str(n)]["full"]["score"]["final"] / 100 for n in ns]
    ax.plot(ns, fin, "-o", color=INK, lw=2, ms=5, label="final score / 100 (dev)")
    ax.set_xticks(ns)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("frames used (first n of 5)")
    ax.set_title("How many frames decide a case?")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    dd = df[df.pred_full != "sample"]
    for k, o in enumerate(("instrument", "beam")):
        on = dd[dd.pred_full == o].onset_full
        counts = [int((on == f).sum()) for f in range(5)]
        ax.bar(np.arange(5) + (k - 0.5) * 0.36, counts, width=0.34, color=CLASS_COLOR[o], label=o)
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xticks(range(5))
    ax.set_xlabel("onset frame (all 90 cases)")
    ax.set_ylabel("cases")
    ax.set_title("When does the change start?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return save(fig, out)


def fig_test_counts(df: pd.DataFrame, out: Path) -> Path:
    test = df[df.split == "test"]
    order = ["au", "si", "sto", "mof", "gr", "bio"]
    names = {"au": "Au", "si": "Si", "sto": "SrTiO₃", "mof": "UiO-66", "gr": "graphene", "bio": "apoferritin"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    left = np.zeros(len(order))
    for o in ORIGINS:
        v = np.array([int(((test.specimen == s) & (test.pred_full == o)).sum()) for s in order])
        ax.barh(range(len(order)), v, left=left, height=0.55, color=CLASS_COLOR[o], label=o, edgecolor=SURFACE, lw=2)
        for i, (l, w) in enumerate(zip(left, v)):
            if w >= 1:
                ax.text(l + w / 2, i, str(w), ha="center", va="center", color="white" if o != "beam" else INK, fontsize=7.5)
        left += v
    ax.set_yticks(range(len(order)), [names[s] for s in order])
    ax.invert_yaxis()
    ax.set_xlabel("test cases")
    ax.set_title("Test predictions by specimen")
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    conf = ["high", "medium", "low"]
    for k, o in enumerate(ORIGINS):
        v = [int(((test.pred_full == o) & (test.confidence_full == c)).sum()) for c in conf]
        ax.bar(np.arange(3) + (k - 1) * 0.26, v, width=0.24, color=CLASS_COLOR[o], label=o)
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xticks(range(3), conf)
    ax.set_ylabel("test cases")
    ax.set_title("Confidence of the test decisions")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return save(fig, out)


def fig_nuisance(df: pd.DataFrame, details: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, sp, title in ((axes[0], "bio", "Apoferritin: frames 0-1 blurred in every class"),
                          (axes[1], "au", "Au: the same blur in some series")):
        d = df[df.specimen == sp]
        for _, r in d[d.split == "test"].iterrows():
            ax.plot(range(5), details[r.case]["blur"]["aniso"], color=TEST_COLOR, lw=1, alpha=0.6)
        for _, r in d[d.split == "dev"].iterrows():
            ax.plot(range(5), details[r.case]["blur"]["aniso"], "-" + CLASS_MARKER[r.label], color=CLASS_COLOR[r.label],
                    lw=2, ms=5)
        ax.set_xticks(range(5))
        ax.set_xlabel("frame")
        ax.set_ylabel("power-spectrum anisotropy")
        ax.set_title(title)
    axes[1].legend(handles=[plt.Line2D([], [], color=CLASS_COLOR[o], marker=CLASS_MARKER[o], lw=2, label=f"dev: {o}")
                            for o in ORIGINS] + [plt.Line2D([], [], color=TEST_COLOR, lw=1, label="test")], fontsize=7)
    fig.tight_layout()
    return save(fig, out)


def fig_sensitivity(val: dict, out: Path) -> Path:
    sens = pd.DataFrame(val["sensitivity"])
    keys = list(LEARNED)
    factors = sorted(sens.factor.unique())
    dev = sens.pivot(index="threshold", columns="factor", values="dev_correct").loc[keys]
    tst = sens.pivot(index="threshold", columns="factor", values="test_changed").loc[keys]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, m, title, cmap, vmin, vmax in ((axes[0], dev, "dev cases correct (of 30)", "Blues", 25, 30),
                                           (axes[1], tst, "test predictions changed (of 60)", "Oranges", 0, 6)):
        ax.imshow(m.to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = int(m.to_numpy()[i, j])
                dark = (v >= 29) if cmap == "Blues" else (v >= 4)
                ax.text(j, i, v, ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
        ax.set_xticks(range(len(factors)), [f"×{f:g}" for f in factors])
        ax.set_yticks(range(len(keys)), keys if ax is axes[0] else [""] * len(keys))
        ax.set_title(title)
        ax.grid(False)
    fig.suptitle("Scaling one learned threshold at a time", fontsize=9, color=INK)
    fig.tight_layout()
    return save(fig, out)


# --- PDF ---------------------------------------------------------------------------------------------------------------
def register_fonts():
    """DejaVu ships with matplotlib, so the PDF renders the same everywhere and has the glyphs we need (≈ ≤ − ₃)."""
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in (("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                       ("DejaVu-Oblique", "DejaVuSans-Oblique.ttf"), ("DejaVu-BoldOblique", "DejaVuSans-BoldOblique.ttf"),
                       ("DejaVuMono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(ttf / file)))
    addMapping("DejaVu", 0, 0, "DejaVu")
    addMapping("DejaVu", 1, 0, "DejaVu-Bold")
    addMapping("DejaVu", 0, 1, "DejaVu-Oblique")
    addMapping("DejaVu", 1, 1, "DejaVu-BoldOblique")


def build_pdf(paths: dict, df: pd.DataFrame, val: dict, metrics: dict, out_pdf: Path):
    register_fonts()
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontName="DejaVu", fontSize=8.8, leading=12.2,
                          textColor=colors.HexColor(INK), alignment=TA_LEFT, spaceAfter=5)
    small = ParagraphStyle("small", parent=body, fontSize=7.6, leading=9.6, textColor=colors.HexColor(INK2))
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="DejaVu-Bold", fontSize=13.5, leading=17,
                        textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=6, keepWithNext=1)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="DejaVu-Bold", fontSize=10.5, leading=14,
                        textColor=colors.HexColor(INK), spaceBefore=8, spaceAfter=4, keepWithNext=1)
    title = ParagraphStyle("title", parent=h1, fontSize=19, leading=23, spaceAfter=4)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2)
    W = A4[0] - 3.4 * cm

    def P(text, st=body):
        return Paragraph(text, st)

    def bullets(items):
        return [Paragraph(i, bullet, bulletText="•") for i in items]

    def fig(key, width=W, caption=None, head=()):
        from reportlab.lib.utils import ImageReader
        iw, ih = ImageReader(str(paths[key])).getSize()
        items = list(head) + [Image(str(paths[key]), width=width, height=width * ih / iw)]
        if caption:
            items.append(P(caption, small))
        return KeepTogether(items)

    def table(rows, col_widths, header=True, font=7.6, zebra=True):
        tb = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
        st = [("FONTNAME", (0, 0), (-1, -1), "DejaVu"), ("FONTSIZE", (0, 0), (-1, -1), font),
              ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(AXIS)),
              ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]
        if header:
            st.append(("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"))
        if zebra:
            for i in range(1, len(rows)):
                if i % 2 == 0:
                    st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f4f3ef")))
        tb.setStyle(TableStyle(st))
        return tb

    test = df[df.split == "test"]
    dev = df[df.split == "dev"]
    ins, fit_ins, loo, bl = (val["default_in_sample"], val["fitted_in_sample"], val["loo"], val["baseline"])
    loo_original = val["loo_original"]
    nested_loo = val["nested_step_cutoff_loo"]
    nod, nop = val["no_dose_prior"], val["no_priors"]
    counts = test.pred_full.value_counts().to_dict()
    conf = test.confidence_full.value_counts().to_dict()
    fr = val["frames"]

    story = []
    story += [P("Sample, instrument or beam?", title),
              P("Hackathon 3, Problem 1.10 — distinguishing real features from artifacts in TEM image series", h2),
              P(f"Report generated {date.today().isoformat()} · repository "
                f"<font color='#2a78d6'>github.com/Adam-Jaafar/distinguish-real-feature</font>", small),
              Spacer(1, 6)]

    story += [P("1  Summary", h1),
              P("The task (Miro board card 1.10, Roberto dos Reis, Northwestern University): decide whether the change "
                "seen in each five-frame TEM series comes from the <b>sample</b> (only the logged stage moves), the "
                "<b>instrument</b> (focus or astigmatism step, drift the stage log does not show, detector defect) or "
                "the <b>beam</b> (dose-dependent damage). <b>Expected outcome:</b> the origin of each of the 60 test "
                "cases, scored against the simulation ground truth by macro-F1, averaged with the macro-F1 on the "
                "contested specimens (graphene and apoferritin)."),
              P("We built an interpretable, rule-based pipeline that does what a microscopist does: check the "
                "detector, check the stage log, ask whether the change keeps growing with dose, and ask whether the "
                "optics changed in one step. Every decision carries a reason, a margin to its threshold "
                "(confidence) and, for changes, the frame where they start.")]
    head = [["", "dev final score", "dev correct", "95 % bootstrap CI (final)"],
            ["Public baseline (rules from registration)", f"{bl['score']['final']}", f"{bl['correct']}/30",
             f"{bl['bootstrap95_final'][0]}–{bl['bootstrap95_final'][1]}"],
            ["Current rules, default cutoffs (in-sample)", f"{ins['score']['final']}", f"{ins['correct']}/30",
             f"{ins['bootstrap95_final'][0]}–{ins['bootstrap95_final'][1]}"],
            ["Learned cutoffs fitted on all dev (in-sample)", f"{fit_ins['score']['final']}", f"{fit_ins['correct']}/30",
             f"{fit_ins['bootstrap95_final'][0]}–{fit_ins['bootstrap95_final'][1]}"],
            ["Original leave-one-out (before guard)", f"{loo_original['score']['final']}", f"{loo_original['correct']}/30",
             f"{loo_original['bootstrap95_final'][0]}–{loo_original['bootstrap95_final'][1]}"],
            ["Refined leave-one-out", f"{loo['score']['final']}", f"{loo['correct']}/30",
             f"{loo['bootstrap95_final'][0]}–{loo['bootstrap95_final'][1]}"],
            ["Nested cutoff-selection leave-one-out", f"{nested_loo['score']['final']}", f"{nested_loo['correct']}/30",
             f"{nested_loo['bootstrap95_final'][0]}–{nested_loo['bootstrap95_final'][1]}"],
            ["Image evidence only (no material or dose prior)", f"{nop['score']['final']}", f"{nop['correct']}/30",
             f"{nop['bootstrap95_final'][0]}–{nop['bootstrap95_final'][1]}"]]
    story += [table(head, [7.3 * cm, 2.6 * cm, 2.2 * cm, 4.2 * cm], font=8.2), Spacer(1, 4)]
    story += bullets([
        f"<b>Test predictions</b> (the deliverable, Appendix A): {counts.get('sample', 0)} sample, "
        f"{counts.get('instrument', 0)} instrument, {counts.get('beam', 0)} beam. These are prediction counts, not "
        f"test-set accuracy. Confidence: {conf.get('high', 0)} high, {conf.get('medium', 0)} medium, "
        f"{conf.get('low', 0)} low.",
        f"<b>Frames needed</b>: with 4 of 5 frames the dev score is {fr['4']['full']['score']['final']}, with 3 it is "
        f"{fr['3']['full']['score']['final']}; most instrument steps in this data happen at frames 3–4 and cannot be "
        "seen before they occur.",
        "The refined 30/30 leave-one-out results are development diagnostics, not an independent test: the features and "
        "rule guard were developed after inspecting the same 30 labels. The nested run selects its cutoff without the "
        "outer held-out label, but cannot remove that design-stage information."])

    story += [P("2  Data and scoring", h1),
              P("90 simulated series (TEM-view), 30 labelled <i>dev</i> and 60 unlabelled <i>test</i>. The 30 dev "
                "labels have ten examples of each origin; the test class distribution is unknown. "
                "Each series has five 112 × 112 count images taken 2 s apart and the logged stage position of each "
                "frame (readout error ≈ 0.02 nm). <font face='DejaVuMono'>cases.csv</font> gives specimen, kV, pixel size, "
                "dose rate and counts. Specimens: Au, Si and SrTiO₃ are never <i>beam</i>; UiO-66 (MOF) is always "
                "<i>beam</i>; graphene and apoferritin in ice occur in all three classes and form the contested "
                "subset that counts twice in the score."),
              table([["specimen", "dev", "test", "kV", "pixel (Å)", "dose rate (e/Å²/s)", "classes in dev"],
                     ["Au", "4", "8", "200", "0.89", "2.8–105", "sample, instrument"],
                     ["Si", "4", "8", "200", "0.89", "3.4–186", "sample, instrument"],
                     ["SrTiO₃", "4", "8", "200", "0.89", "3.5–185", "sample, instrument"],
                     ["UiO-66 (MOF)", "4", "7", "300", "0.89", "0.3–2.3", "beam"],
                     ["graphene", "7", "15", "80 / 200", "0.27", "210–7540", "all three"],
                     ["apoferritin", "7", "14", "300", "1.79", "0.27–4.0", "all three"]],
                    [2.8 * cm, 1.0 * cm, 1.0 * cm, 1.6 * cm, 1.6 * cm, 3.0 * cm, 4.0 * cm], font=7.8),
              Spacer(1, 4),
              P("<b>Evaluation protocol.</b> Only the 30 dev labels were used for score calculation. No test truth was "
                "searched for or inferred. Test images are unlabelled inputs to the final pipeline; their image-only "
                "diagnostics are not accuracy evidence. A label-free envelope-noise estimate uses the available series, "
                "so this is not a fully blind test of a frozen pipeline. Scores are computed with a re-implementation of the official "
                "<font face='DejaVuMono'>score_origin.py</font> (unit-tested). <b>Baseline</b>: the public "
                "<font face='DejaVuMono'>baseline.py</font> scores 50.2 on the hidden test set; on dev it gets "
                f"{bl['correct']}/30 (final {bl['score']['final']}), calling 9 of 10 sample cases <i>instrument</i> or "
                "<i>beam</i>. The changes below were made because of that failure mode and of the specific "
                "observations in Section 3.")]

    gallery = fig("gallery", caption="Figure 1. One dev case per signature. Rows: a sample that follows the stage "
                  "log; a detector defect that appears at frame 3 and stays at fixed detector coordinates; drift not in "
                  "the stage log (from frame 3); an astigmatism step (elliptical Thon rings from frame 2); knock-on "
                  "damage of graphene at 200 kV (lattice and Bragg power keep fading with dose).")
    story += [P("3  What the data show", h1),
              P("Figure 1 shows one dev case for each signature; the observations that shaped the method are:")]
    story += bullets([
        "<b>Content moves opposite to the logged stage move</b>, with stage_px = stage_nm · 10 / pixel_Å. The baseline "
        "registers correctly but thresholds raw correlations, which a sub-pixel stage error, a lattice or a blur "
        "already lowers.",
        "<b>Crystals defeat ordinary registration.</b> A lattice correlates with itself at every lattice vector. "
        "Masking the Bragg peaks before phase correlation registers on the non-periodic content (amorphous film, "
        "grain boundary) instead; ten pairwise registrations are solved for one position per frame and the misfit "
        "rejects lattice ambiguities.",
        "<b>Single-pixel-sharp atom columns</b> in SrTiO₃ look like hot pixels to a local-median test (the baseline's "
        "hot-pixel rule fires on sample cases). A defect is fixed on the detector: comparing each frame with the median "
        "of the other frames moved into its coordinates cancels the specimen and keeps the defect.",
        "<b>Clipped detector pixels need their own signal.</b> The colleagues' notes identify saturation in case-073. "
        "Its 12 full-scale coordinates repeat in frames 3 and 4; the pipeline now records and repairs these before "
        "Fourier analysis, separately from the bright-atom test.",
        "<b>A nuisance in every class.</b> In all 21 apoferritin series and several Au/Si series, frames 0–1 are "
        "directionally blurred (anisotropic power spectrum, lower high frequencies) and the blur stops abruptly "
        "(Figure 2). It occurs in sample cases too, so it is not a label; a naive step detector calls it an "
        "instrument change. Rules therefore use Thon-ring <i>positions</i> (blur only changes the envelope) and skip "
        "detected blur boundaries.",
        "<b>Slow creep in every class</b>: up to 0.03 nm/frame of unlogged motion in sample cases; drift cases move "
        "0.15–0.20 nm/frame or jump by 0.25–0.6 nm.",
        "<b>Apoferritin fades with dose in every class</b> (−1 % low-pass contrast at 4.5 e/Å², about −25 % at 9–27 "
        "e/Å²); labels follow the dose regime, so contrast loss alone cannot separate a sample at 9 e/Å² from beam "
        "at 15 e/Å². What separates them is whether the change keeps <i>accumulating</i> across frames."])
    story += [fig("nuisance", caption="Figure 2. Power-spectrum anisotropy per frame. Coloured: dev cases by label; "
                  "grey: test. Frames 0–1 are blurred regardless of origin."), gallery]

    story += [fig("flow", head=[P("4  Method", h1)])]
    story += [P("All evidence is computed after repairing detected defects, on registered frame pairs restricted to "
                "their common field of view (which removes field-of-view effects such as a nanoparticle approaching "
                "the window edge).", body)]
    story += bullets([
        "<b>Detector</b>: exact full-scale values in the raw 16-bit frames are counted separately; at least 3 saturated "
        "coordinates must repeat across frames and make up ≥ 50 % of the largest per-frame saturation count. They are "
        "repaired before transforms. Other defects use the residual of each frame against the median of the other frames "
        "moved by the stage log; robust z-scores of single pixels (must beat all eight neighbours) and column means. "
        "A hot-pixel defect needs ≥ 3 repeated pixels that make up ≥ 50 % of an affected frame's hot pixels, or a column "
        "with z ≥ 12 in two frames (≥ 20 if it only appears in the last frame).",
        "<b>Stage</b>: unlogged position per frame by least squares over ten Bragg-suppressed, partially whitened phase "
        "correlations; drift if a jump ≥ 0.14 nm (≈ 5σ of the difference of two 0.02 nm readouts) or a velocity "
        "≥ 0.08 nm/frame, and only if the pairwise measurements agree within 0.05 nm.",
        "<b>Pairwise comparison</b> on the common field of view: similarity of high-passed images; change of Bragg "
        "(lattice) power; change of diffuse power; and the log-power difference in four angular sectors split into a "
        "straight line in |q| (envelope: blur, fading) and an oscillating residual in units of its statistical scatter "
        "(Thon rings: defocus, astigmatism). Per-frame trajectories are solved from all ten pairs.",
        "<b>Temporal pattern</b>: the <i>progressive index</i> = mean dissimilarity of frames ≥ 2 apart / largest "
        "neighbour dissimilarity (above the noise floor). A single step gives ≤ 1; a change that keeps going gives "
        "clearly more (MOF 2.2–21, graphene at 200 kV 1.3–4.6, high-dose apoferritin 1.14–1.39, everything else ≤ 1.10).",
        "<b>Beam</b> = progressive index ≥ 1.12 <i>and</i> a damage signature for the material (crystals lose Bragg "
        "power; graphene loses high-frequency contrast while holes raise low-pass contrast; apoferritin loses "
        "low-pass contrast). Physics priors gate it in the full method: UiO-66 always beam and Au/Si/SrTiO₃ never "
        "(README), graphene only above the ≈ 86 kV knock-on threshold, apoferritin when the series dose exceeds the "
        "critical exposure at ~10 Å (Grant &amp; Grigorieff 2015: 0.245·10^1.665 + 2.81 ≈ 14 e/Å²).",
        "<b>Optics step</b> (specimen-specific evidence): Au/Si — Thon-ring step or neighbour similarity < 0.80; "
        "SrTiO₃ — lattice-power step > 0.20 (≈ 3× the largest dev fluctuation) or similarity < 0.50; graphene — worst "
        "neighbour similarity < 60 % of the others or lattice-power step > 0.25; apoferritin (sharp frames) — "
        "envelope step > 0.5 (≈ 2.3σ of the late-frame scatter over all 21 series), contrast step > 0.5 or a "
        "Thon-ring step twice the others. A step must also clear a 0.4 log-margin confidence floor, unless a weaker "
        "step is corroborated by a separate registration signal above the unlogged-displacement threshold."])

    trows = [["threshold", "value", "kind", "fitted on all dev"]]
    kinds = {"thon_step@ausi": "dev gap", "sim_step@ausi": "dev gap", "bragg_step@sto": "3× dev fluctuation",
             "sim_step@sto": "dev gap", "sim_ratio_step@gr": "dev gap", "bragg_step@gr": "2× dev fluctuation",
             "env_step@bio": "≈2.3σ noise (label-free)", "bragg_step@bio": "dev gap", "thon_ratio@bio": "noise ratio",
             "gr_env_damage": "dev gap", "gr_fade_damage": "dev gap", "progressive": "dev gap",
             "crystal_loss": "dev gap", "bio_fade": "dev gap"}
    for k in LEARNED:
        trows.append([k, f"{DEFAULT_THRESHOLDS[k]:g}", kinds.get(k, ""), f"{val['thresholds'][k]['fitted_all_dev']:.3g}"])
    fixed_kinds = {"saturated_persistent": "detector encoding", "saturated_fixed_ratio": "fixed-position ratio"}
    for k, v in FIXED.items():
        trows.append([k, f"{v:g}", fixed_kinds.get(k, "physics / statistics"), "—"])
    trows.append(["graphene knock-on", "86 kV", "physics", "—"])
    trows.append(["apoferritin critical exposure", "14 e/Å²", "physics (literature)", "—"])
    story += [KeepTogether([
        P("Thresholds", h2),
        P("Fixed thresholds come from physics, detector encoding, or counting statistics. Learned ones sit in the dev gap between "
          "classes, mostly further from the negatives than a max-margin fit would put them; the last column shows the "
          "max-margin value refitted on all 30 dev cases (used for final test predictions).", body),
        table(trows, [4.6 * cm, 2.2 * cm, 4.6 * cm, 3.4 * cm], font=7.4)])]

    story += [fig("rules", head=[P("5  Results", h1)], caption="Figure 3. Evidence behind each rule. Filled markers: dev cases by true label "
                  "(shape and colour); hollow grey: unlabelled test cases. Lines: thresholds. Panel 3 right shows that the "
                  "dose prior and the dose-independent image evidence split the apoferritin series identically.")]
    rows = [["variant", "all", "contested", "final", "correct", "beam P/R", "instrument P/R", "sample P/R"]]
    for name, b in (("public baseline", bl), ("default cutoffs (in-sample)", ins),
                    ("all-dev fitted cutoffs (in-sample)", fit_ins),
                    ("original leave-one-out", loo_original), ("refined leave-one-out", loo),
                    ("nested cutoff selection", nested_loo),
                    ("no dose prior", nod), ("image evidence only", nop)):
        p = b["per_class"]
        rows.append([name, b["score"]["all"], b["score"]["contested"], b["score"]["final"], f"{b['correct']}/30"] +
                    [f"{p[o]['precision']:.2f}/{p[o]['recall']:.2f}" for o in ("beam", "instrument", "sample")])
    story += [P("Development-set statistics", h2),
              table(rows, [3.7 * cm, 1.2 * cm, 1.6 * cm, 1.2 * cm, 1.4 * cm, 2.2 * cm, 2.6 * cm, 2.2 * cm], font=7.6),
              Spacer(1, 6), fig("conf", caption="Figure 4. Dev confusion matrices (rows: true, columns: predicted).")]
    corrected = ", ".join(m["case"] for m in val["step_guard_corrections"])
    nested_cutoffs = ", ".join(f"{count} folds at {cutoff}"
                                for cutoff, count in nested_loo["selected_cutoff_counts"].items())
    story += [P(f"<b>Leave-one-out.</b> For each dev case every learned threshold was refitted on the other 29 cases "
                f"(geometric middle of the gap between the classes) and the held-out case classified. The original "
                f"classifier got {loo_original['correct']}/30 (final {loo_original['score']['final']}); its five errors "
                f"were cases 003, 009, 031, 070 and 085, all sample called instrument. A 0.4 log-margin guard corrected "
                f"all five ({corrected}) and kept case-021's weak step because a separate large registration displacement "
                f"also supported instrument. Refined LOO: {loo['correct']}/30 (final {loo['score']['final']}). "
                f"Nested cutoff selection: {nested_loo['correct']}/30 (final {nested_loo['score']['final']}; "
                f"{nested_cutoffs}). This nested result still reflects a guard designed after studying these labels; "
                "neither number is an independent generalization estimate."),
              P(f"<b>Ablations.</b> Without the dose prior, {nod['correct']}/30; without any prior (no README material "
                f"facts, no knock-on threshold, no critical dose), {nop['correct']}/30. These are development-set "
                "ablations; agreement between methods on unlabeled test images cannot establish their accuracy."),
              P(f"<b>Bootstrap.</b> Resampling the 30 dev cases gives a 95 % interval of {ins['bootstrap95_final'][0]}–"
                f"{ins['bootstrap95_final'][1]} for the in-sample final score and {loo['bootstrap95_final'][0]}–"
                f"{loo['bootstrap95_final'][1]} for the refined leave-one-out score: with 30 cases, one case moves the score by "
                "several points.")]
    story += [fig("sens", caption="Figure 5. Robustness: each learned threshold scaled by ×0.5 to ×2, one at a time. "
                  "At ×0.75–×1.33 at most one dev case and two test predictions change.")]
    story += [fig("frames", head=[P("Sample efficiency and onset (bonus)", h2)], caption="Figure 6. Left: dev recall per class and final score when only the first n frames "
                  "are used. Right: onset frame of the detected change (all 90 cases); for beam it is the frame by which "
                  "a third of the final loss is visible."),
              P(f"Beam damage is recognised from 3 frames for most cases (progressive index needs at least three); "
                f"instrument steps need a frame after the step, and in this data most steps occur at frame 3 or 4. "
                f"Test decisions with 4 frames agree with the 5-frame decisions in "
                f"{val['frames_test_agreement_with_5']['4'] * 100:.0f} % of cases, with 3 frames in "
                f"{val['frames_test_agreement_with_5']['3'] * 100:.0f} %. The kind of artifact (detector defect, drift "
                "jump or steady drift, Thon-ring/focus step, contrast step, knock-on damage, radiolysis) and its onset "
                "frame are reported for every case in Appendix A.")]
    story += [fig("test", caption="Figure 7. Test predictions by specimen, and the confidence of each decision.")]

    story += [P("Independent published-image checks", h2),
              P("The Markdown report embeds two external labeled TEM figure sets from a peer-reviewed open-access study: "
                "<link href='https://www.beilstein-journals.org/bjnano/content/figures/2190-4286-6-99-1.png?background=FFFFFF&amp;max-width=1024&amp;scale=2.0' color='#2a78d6'>Figure 1: same area before/after beam exposure</link> "
                "and <link href='https://www.beilstein-journals.org/bjnano/content/figures/2190-4286-6-99-2.png?background=FFFFFF&amp;max-width=1024&amp;scale=2.0' color='#2a78d6'>Figure 2: dose controls</link>. "
                "The authors attribute particle growth and new-particle formation to intense beam exposure. These are "
                "qualitative mechanism checks, not numerical classifier scores: the published panels are not raw five-frame "
                "challenge series with stage logs. A second independent reference is the "
                "<link href='https://www.nature.com/articles/s41467-024-55632-w' color='#2a78d6'>UiO-66(Hf) dose-series study</link>, "
                "which reports dose-dependent structural changes and Bragg-spot fading. The full images are shown in the "
                "Markdown version of this report.", body)]

    low = test[test.confidence_full == "low"]
    story += [P("6  Where we are not sure", h1),
              P("Confidence is the margin of the deciding rule: high ≥ 0.5, medium ≥ 0.15, low below (log-ratio units; "
                "for a 'sample' decision it is the margin of the closest rule that did not fire). Low-confidence test "
                "cases, which a microscopist should re-acquire or inspect:")]
    nm = {"au": "Au", "si": "Si", "sto": "SrTiO₃", "mof": "UiO-66", "gr": "graphene", "bio": "apoferritin"}
    story += bullets([f"<b>{r.case}</b> ({nm[r.specimen]}, {r.kV:.0f} kV): {r.pred_full} — {r.reason_full}; "
                      f"margin {r.margin_full:+.2f}. {r.notes_full if isinstance(r.notes_full, str) else ''}"
                      for r in low.itertuples()])
    story += [P("Systematic uncertainties: (i) apoferritin instrument steps are subtle (envelope changes of ≈ 3σ), so "
                "apoferritin <i>sample</i> vs <i>instrument</i> is the least certain split; (ii) the 0.14 nm drift "
                "threshold sits between the creep of sample cases (≤ 0.06 nm jumps) and the drift cases, but a slow "
                "drift below ≈ 0.04 nm/frame would be called sample; (iii) graphene registration is noisy (0.27 Å "
                "pixels: the 0.02 nm readout error is 0.75 px)."),
              P("7  What generalises, and what does not", h1)]
    story += bullets([
        "<b>Likely to transfer to real microscopes</b>: detector defects found as residuals fixed in detector "
        "coordinates; drift from self-consistent pairwise registration; Bragg masking to register crystals; Thon-ring "
        "positions as a blur-insensitive focus/astigmatism gauge; the progressive index (step vs. accumulation); the "
        "physics priors (knock-on threshold, critical exposure).",
        "<b>Simulator-specific</b>: the early-frame blur, the exact thresholds, the clean onset of defects, and the fact "
        "that dose accumulates per session in TEM-view. Detector defects are added after simulation; charging, stray "
        "fields and contamination are not simulated. A score here is not proof that the method works on real data.",
        "<b>Small data</b>: 30 labels, 1–4 negatives per rule. The original leave-one-out score was "
        f"{loo_original['score']['final']}; the refined result is {loo['score']['final']} after development-informed "
        "guard refinement. More labeled series, or raw real series with known causes, are the most valuable next step."])
    story += [P("8  Reproducibility", h1),
              P("<font face='DejaVuMono' size='8'>python scripts/fetch_challenge_data.py<br/>python scripts/run_pipeline.py"
                "<br/>python scripts/validate.py<br/>python scripts/make_report.py<br/>python -m pytest</font>"),
              P(f"Feature extraction for all 90 series takes about {metrics.get('extract_seconds', 0):.0f} s on a laptop "
                "CPU (NumPy/SciPy only). Code: <font face='DejaVuMono'>src/sample_instrument_beam/</font> "
                "(<font face='DejaVuMono'>imaging.py</font>, <font face='DejaVuMono'>features.py</font>, "
                "<font face='DejaVuMono'>classify.py</font>, <font face='DejaVuMono'>evaluate.py</font>). Challenge data and "
                "run outputs are not stored in Git; the submission file is "
                "<font face='DejaVuMono'>submission/predictions.csv</font> (format <font face='DejaVuMono'>case,origin</font>).")]

    # appendix A: test predictions
    rows = [["case", "specimen", "kV", "dose\n(e/Å²)", "origin", "conf.", "kind of change", "onset", "reason"]]
    names = {"au": "Au", "si": "Si", "sto": "SrTiO₃", "mof": "UiO-66", "gr": "graphene", "bio": "apoferritin"}
    cell = ParagraphStyle("cell", parent=small, fontSize=6.6, leading=7.8, textColor=colors.HexColor(INK))
    for r in test.sort_values("case").itertuples():
        dose = f"{r.total_dose:,.0f}" if r.total_dose >= 100 else f"{r.total_dose:.1f}"
        rows.append([r.case, names[r.specimen], f"{r.kV:.0f}", dose, r.pred_full, r.confidence_full,
                     Paragraph(r.kind_full if r.kind_full != "none" else "—", cell),
                     (str(r.onset_full) if r.onset_full >= 0 else "—"), Paragraph(r.reason_full, cell)])
    story += [PageBreak(), P("Appendix A — test predictions (deliverable)", h1),
              P("Onset: frame index (0–4) where the change starts; for detector defects the first affected frame, for "
                "drift the frame of the largest jump, for optics steps the first frame after the step.", small),
              table(rows, [1.5 * cm, 1.6 * cm, 0.8 * cm, 1.3 * cm, 1.6 * cm, 1.2 * cm, 2.6 * cm, 0.9 * cm, 6.0 * cm],
                    font=6.8)]
    rows = [["case", "specimen", "true", "predicted", "conf.", "reason"]]
    for r in dev.sort_values("case").itertuples():
        rows.append([r.case, names[r.specimen], r.label, r.pred_full, r.confidence_full, Paragraph(r.reason_full, cell)])
    story += [PageBreak(), P("Appendix B — dev decisions", h1),
              table(rows, [1.7 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.2 * cm, 8.4 * cm], font=6.8),
              Spacer(1, 8),
              P("References: TEM-view Hackathon 2026, challenge 05 README, baseline.py and score_origin.py "
                "(github.com/Advanced-EM/TEM-view-hackathon-2026). T. Grant &amp; N. Grigorieff, eLife 4:e06980 (2015), "
                "critical exposure of protein structure. J. C. Meyer et al., Phys. Rev. Lett. 108, 196102 (2012), "
                "knock-on threshold of graphene.", small)]

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVu", 7)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(1.7 * cm, 1.0 * cm, "Problem 1.10 — sample, instrument or beam?")
        canvas.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"{doc.page}")
        canvas.restoreState()

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.6 * cm, title="Problem 1.10 — sample, instrument or beam?",
                            author="distinguish-real-feature team")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--pdf", type=Path, default=PROJECT_ROOT / "reports" / "Problem_1.10_report.pdf")
    args = parser.parse_args()
    figdir = args.out_dir / "report_figures"
    figdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.out_dir / "decisions.csv")
    df["label"] = df["label"].fillna("")
    with open(args.out_dir / "details.pkl", "rb") as fh:
        details = pickle.load(fh)
    with open(args.out_dir / "validation.json") as fh:
        val = json.load(fh)
    with open(args.out_dir / "dev_metrics.json") as fh:
        metrics = json.load(fh)
    rows_by_case = {r["case"]: r for r in load_manifest(args.data_dir)}

    paths = {
        "gallery": fig_gallery(args.data_dir, rows_by_case, details, figdir / "fig1_gallery.png"),
        "nuisance": fig_nuisance(df, details, figdir / "fig2_nuisance.png"),
        "flow": fig_flowchart(figdir / "fig_flowchart.png"),
        "rules": fig_rules(df, figdir / "fig3_rules.png"),
        "conf": fig_confusions(val, figdir / "fig4_confusion.png"),
        "sens": fig_sensitivity(val, figdir / "fig5_sensitivity.png"),
        "frames": fig_frames(val, df, figdir / "fig6_frames.png"),
        "test": fig_test_counts(df, figdir / "fig7_test.png"),
    }
    build_pdf(paths, df, val, metrics, args.pdf)
    print(f"wrote {args.pdf}")


if __name__ == "__main__":
    main()
