"""Interpretable evidence extracted from one TEM series (five frames in the challenge, any number >= 2 here).

The questions a microscopist asks, in order:

1. *Detector*: are full-scale clipped pixels, hot pixels, or a gain column fixed on the detector while the specimen
   moves with the stage?  (``detector_defects``)
2. *Stage*: after undoing the logged stage moves, is there any motion left?  (``registration``)
3. *Specimen vs optics*: once two frames are aligned on their common field of view, are they the same image?
   If not, did the lattice contrast (Bragg power), the Thon rings (defocus/astigmatism) or the real-space structure
   change, and did the change happen once (a knob) or keep going (dose)?  (``compare_all``, ``step_or_trend``,
   ``neighbour_step``, ``progressive_index``)

A nuisance present in every class is also measured: some frames are directionally blurred (the power spectrum
becomes anisotropic and loses high frequencies) and the blur stops abruptly. ``frame_blur`` reports where that
happens so the rules can avoid calling it a focus step.

Every function returns plain numbers so that the rules in ``classify.py`` stay readable.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

from .dataset import load_series
from .imaging import (
    bragg_mask,
    correlation_map,
    fourier_shift,
    freq_grid,
    local_median_repair,
    normalized,
    peak_shift,
    power_spectrum,
    robust_sigma,
)

STAGE_READOUT_NM = 0.02  # README: "the readout has ~0.02 nm of error"
HOT_Z = 10.0  # residual z-score of a single hot pixel
COLUMN_Z = 12.0  # residual z-score of a column-mean outlier
N_SECTORS = 4  # angular sectors for astigmatism (Friedel symmetry folds 180 degrees)
DRIFT_MISFIT_NM = 0.05  # pairwise registrations must agree this well before an unlogged move is believed
SATURATION_LEVEL = float(np.iinfo(np.uint16).max)  # challenge frames are stored as 16-bit detector counts


def pairs(K: int) -> list[tuple[int, int]]:
    return [(j, k) for j in range(K) for k in range(j + 1, K)]


@dataclass
class Series:
    case: str
    specimen: str
    kV: float
    pixel_A: float
    dose_rate: float
    counts: float
    raw: np.ndarray
    stage_px: np.ndarray
    split: str = ""
    frame_interval_s: float = 2.0

    @property
    def nm_per_px(self) -> float:
        return self.pixel_A / 10.0

    @property
    def frame_dose(self) -> np.ndarray:
        """Accumulated dose (e/A^2) at the end of each frame, counting from the first frame of the series."""
        return self.dose_rate * self.frame_interval_s * np.arange(1, len(self.raw) + 1)


def load_case(data_dir: str | Path, row: dict[str, str]) -> Series:
    frames, stage_nm = load_series(data_dir, row)
    pixel_A = float(row["pixel_A"])
    return Series(
        case=row["case"],
        specimen=row["specimen"],
        kV=float(row["kV"]),
        pixel_A=pixel_A,
        dose_rate=float(row["dose_e_per_A2_per_s"]),
        counts=float(row["counts_per_px"]),
        raw=frames.astype(np.float64),
        stage_px=stage_nm * 10.0 / pixel_A,
        split=row.get("split", ""),
        frame_interval_s=float(row.get("frame_interval_s") or 2.0),
    )


# ----------------------------------------------------------------------------------------------------------------
# 1. detector defects
# ----------------------------------------------------------------------------------------------------------------


def _predict_from_others(f: np.ndarray, stage_px: np.ndarray, k: int) -> np.ndarray:
    """Median of the other frames moved into frame k's detector coordinates using the stage log.

    Content moves opposite to the stage, so frame j is moved by ``stage_j - stage_k``. Pixels that would come from
    outside a source frame are left out instead of extrapolated.
    """
    stack = []
    for j in range(len(f)):
        if j == k:
            continue
        d = stage_px[j] - stage_px[k]
        stack.append(nd_shift(f[j], (d[1], d[0]), order=1, mode="constant", cval=np.nan))
    stack = np.array(stack)
    valid = np.isfinite(stack).sum(0) >= min(2, len(stack))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pred = np.nanmedian(stack, axis=0)
    pred[~valid] = np.nan
    return pred


def detector_defects(
    f: np.ndarray, stage_px: np.ndarray, saturated_mask: np.ndarray | None = None
) -> dict:
    """Find clipping, hot pixels, and gain columns that stay put in the detector frame.

    Exact full-scale values can be passed through ``saturated_mask`` before per-frame normalization. Repeated pixel
    coordinates are tracked separately. Each normalized frame is also compared with the median of the other frames
    registered to it via the stage log. Specimen structure cancels; anything fixed on the detector does not, because
    in the other frames it sits at a different place relative to the specimen.
    """
    K, n, _ = f.shape
    if saturated_mask is None:
        saturated_mask = f >= SATURATION_LEVEL
    saturated_mask = np.asarray(saturated_mask, dtype=bool)
    if saturated_mask.shape != f.shape:
        raise ValueError(f"Expected saturation mask with shape {f.shape}, got {saturated_mask.shape}")

    # A full-scale pixel is a different signal from a merely bright atom column. Require several exact
    # full-scale coordinates to repeat in multiple frames before treating clipping as a detector defect.
    saturated_per_frame = saturated_mask.sum((1, 2))
    saturated_persistent = int((saturated_mask.sum(0) >= 2).sum())
    saturated_fixed_ratio = float(saturated_persistent / max(int(saturated_per_frame.max()), 1))
    saturated_frames = int(np.count_nonzero(saturated_per_frame))
    if saturated_persistent >= 3 and saturated_fixed_ratio >= 0.5:
        affected = saturated_per_frame >= 3
        saturated_onset = int(np.argmax(affected)) if affected.any() else -1
    else:
        saturated_onset = -1

    hot_z = np.zeros((K, n, n))
    col_z = np.zeros((K, n))
    for k in range(K):
        r = f[k] - _predict_from_others(f, stage_px, k)
        ok = np.isfinite(r)
        hot_z[k][ok] = (r[ok] - np.median(r[ok])) / robust_sigma(r[ok])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col = np.nanmean(np.where(ok, r, np.nan), axis=0)
        good = np.isfinite(col)
        col_z[k][good] = (col[good] - np.median(col[good])) / robust_sigma(col[good])

    # a detector hot pixel is one pixel sharp: it must also clearly beat its eight neighbours in the residual
    neighbour_max = np.stack(
        [np.roll(np.roll(hot_z, dy, 1), dx, 2) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    ).max(0)
    hot = (hot_z > HOT_Z) & (hot_z > 2.0 * neighbour_max)
    hot_per_frame = hot.sum((1, 2))
    hot_persistent = int((hot.sum(0) >= 2).sum())
    # a defective detector shows the same pixels frame after frame; single-pixel-sharp atom columns that are
    # slightly misregistered also give outliers, but a different set in every frame
    active = hot_per_frame[hot_per_frame >= 3]
    hot_consistency = float(hot_persistent / np.median(active)) if active.size else 0.0

    col_abs = np.abs(col_z)
    second = np.sort(col_abs, axis=0)[-2]  # each column's second-strongest frame
    strong = col_abs.max(0) > COLUMN_Z
    col_persistent = float(second[strong].max()) if strong.any() else 0.0
    col_frames = (col_abs > COLUMN_Z).sum(1)

    # onset: first frame with hot pixels, else first frame where the strongest column has the defect's sign
    # (frames without the defect show a weaker ghost of opposite sign, from the other frames' median)
    if (hot_per_frame >= 3).any():
        onset = int(np.argmax(hot_per_frame >= 3))
    elif strong.any():
        x = int(np.argmax(col_abs.max(0)))
        sign = np.sign(col_z[np.argmax(col_abs[:, x]), x])
        onset = int(np.argmax(sign * col_z[:, x] > COLUMN_Z))
    else:
        onset = -1
    return {
        "saturated_mask": saturated_mask,
        "saturated_per_frame": saturated_per_frame,
        "saturated_persistent": saturated_persistent,
        "saturated_fixed_ratio": saturated_fixed_ratio,
        "saturated_frames": saturated_frames,
        "saturated_onset": saturated_onset,
        "hot_per_frame": hot_per_frame,
        "hot_persistent": hot_persistent,
        "hot_consistency": hot_consistency,
        "col_z_max": float(col_abs.max()),
        "col_z_last": float(col_abs[-1].max()),
        "col_persistent": col_persistent,
        "col_frames": col_frames,
        "defect_onset": onset,
        "hot_mask": hot_z > HOT_Z,
        "col_mask": col_abs > 8.0,
    }


def repair(f: np.ndarray, defects: dict) -> np.ndarray:
    """Replace flagged pixels and columns so that later steps see only specimen and optics."""
    out = f.copy()
    for k in range(len(f)):
        bad_pixels = defects["hot_mask"][k] | defects["saturated_mask"][k]
        a = local_median_repair(out[k], bad_pixels)
        bad_cols = np.flatnonzero(defects["col_mask"][k])
        for x in bad_cols:
            neighbours = [c for c in (x - 2, x - 1, x + 1, x + 2) if 0 <= c < a.shape[1] and c not in bad_cols]
            if neighbours:
                a[:, x] = a[:, neighbours].mean(1)
        out[k] = a
    return out


# ----------------------------------------------------------------------------------------------------------------
# 2. registration against the stage log
# ----------------------------------------------------------------------------------------------------------------


def registration(f: np.ndarray, stage_px: np.ndarray, nm_per_px: float) -> dict:
    """Measure the shift between every pair of frames and compare it with the stage log.

    The global search uses a Bragg-suppressed correlation, so a crystal is registered by its non-periodic content.
    When that peak is weak and far from the logged move, a local search (within ~0.2 nm of the logged move) on the
    full correlation decides. The ten pairwise residuals are then solved for one unlogged position per frame by
    least squares; the misfit tells whether the measurements agree with each other (a real drift does, a lattice
    ambiguity does not).
    """
    K = len(f)
    mask = bragg_mask(np.mean([power_spectrum(a) for a in f], 0))
    local_radius = max(1.5, 10 * STAGE_READOUT_NM / nm_per_px)  # ~0.2 nm

    def measure(j: int, k: int):
        expected = stage_px[j] - stage_px[k]
        mx, my, q = peak_shift(correlation_map(f[j], f[k], mask))
        if np.hypot(mx - expected[0], my - expected[1]) > local_radius and q < 15.0:
            mx, my, q = peak_shift(correlation_map(f[j], f[k], None), center=tuple(expected), radius=local_radius)
        return (np.array([mx, my]) - expected) * nm_per_px, q

    meas = {pair: measure(*pair) for pair in pairs(K)}
    rows, rhs = [], []
    for (j, k), (r, _) in meas.items():
        row = np.zeros(K)
        row[k], row[j] = 1.0, -1.0
        rows.append(row)
        rhs.append(r)
    rows.append(np.eye(K)[0])
    rhs.append(np.zeros(2))
    A, b = np.array(rows), np.array(rhs)
    pos, *_ = np.linalg.lstsq(A, b, rcond=None)  # unlogged position of each frame (nm), frame 0 = 0
    misfit = np.hypot(*(A[:-1] @ pos - b[:-1]).T)
    steps = np.hypot(*np.diff(pos, axis=0).T)
    velocity = np.polyfit(np.arange(K), pos, 1)[0]
    pair_res = np.array([meas[(k - 1, k)][0] for k in range(1, K)])
    return {
        "position_nm": pos,
        "pair_residual_nm": pair_res,
        "misfit_nm": misfit,
        "pair_quality": np.array([meas[(k - 1, k)][1] for k in range(1, K)]),
        "drift_step_max_nm": float(steps.max()),
        "drift_step_at": int(np.argmax(steps) + 1),
        # frames that moved by at least half of the largest step: one = a jump, several = steady drift
        "drift_moving_steps": int((steps >= 0.5 * steps.max()).sum()),
        "drift_onset": int(np.argmax(steps >= 0.5 * steps.max()) + 1),
        "drift_velocity_nm": float(np.hypot(*velocity)),
        "drift_net_nm": float(np.hypot(*pos[-1])),
        "drift_misfit_nm": float(np.sqrt(np.mean(misfit ** 2))),
        "drift_pair_max_nm": float(np.hypot(*pair_res.T).max()),
        "reg_quality_min": float(min(meas[(k - 1, k)][1] for k in range(1, K))),
        "bragg_pixels": int(mask.sum()),
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. per-frame blur (nuisance) and pairwise comparison on the common field of view
# ----------------------------------------------------------------------------------------------------------------


def _sectors(n: int) -> np.ndarray:
    kx, ky, _ = freq_grid(n)
    theta = np.arctan2(ky, kx) % np.pi
    return np.floor((theta + np.pi / (2 * N_SECTORS)) / (np.pi / N_SECTORS)).astype(int) % N_SECTORS


def frame_blur(f: np.ndarray) -> dict:
    """Directional blur per frame: spread across angular sectors of the log power at |q| = 0.2-0.45 cycles/px."""
    n = f.shape[1]
    _, _, kr = freq_grid(n)
    sec = _sectors(n)
    mask = bragg_mask(np.mean([power_spectrum(a) for a in f], 0))
    band = (kr > 0.2) & (kr < 0.45) & ~mask
    aniso = []
    for a in f:
        P = power_spectrum(a)
        aniso.append(float(np.std([np.log(P[band & (sec == s)].mean()) for s in range(N_SECTORS)])))
    aniso = np.array(aniso)
    # a blur boundary: anisotropy changes by more than a factor of two between neighbouring frames
    ratio = np.maximum(aniso[1:], 1e-3) / np.maximum(aniso[:-1], 1e-3)
    boundaries = [k + 1 for k, r in enumerate(ratio) if (r < 0.5 or r > 2.0) and max(aniso[k], aniso[k + 1]) > 0.3]
    return {"aniso": aniso, "blur_boundaries": boundaries}


def _ring_sector_logpower(P: np.ndarray, mask: np.ndarray, radii: np.ndarray, sec: np.ndarray, rb: np.ndarray):
    L = np.full((N_SECTORS, len(radii)), np.nan)
    N = np.zeros((N_SECTORS, len(radii)))
    for s in range(N_SECTORS):
        for i, r in enumerate(radii):
            sel = (sec == s) & (rb == r) & ~mask
            N[s, i] = sel.sum()
            if N[s, i] >= 3:
                L[s, i] = np.log(P[sel].mean())
    return L, N


def compare_pair(a: np.ndarray, b: np.ndarray, expected: np.ndarray, search_px: float) -> dict:
    """Compare frame b with frame a on their common field of view.

    ``expected`` is the content shift of b relative to a predicted by the stage log; it is refined within
    ``search_px``. Returns real-space similarity, the change of Bragg (lattice) power, of diffuse power, of the
    high-frequency envelope, and the oscillating (Thon-ring) part of the spectral change.
    """
    n = a.shape[0]
    c = correlation_map(a, b, None, lo=0.01, hi=0.45, whiten=0.0)
    mx, my, _ = peak_shift(c, center=tuple(expected), radius=search_px)
    bb = fourier_shift(b, -mx, -my)
    t = int(np.ceil(max(abs(mx), abs(my)))) + 3
    A, B = a[t:n - t, t:n - t], bb[t:n - t, t:n - t]
    m = A.shape[0]

    hp = lambda x: (x / x.mean() - 1) - gaussian_filter(x / x.mean() - 1, 6.0, mode="reflect")
    sim = float(np.corrcoef(hp(A).ravel(), hp(B).ravel())[0, 1])

    PA, PB = power_spectrum(A), power_spectrum(B)
    mask = bragg_mask(0.5 * (PA + PB))
    _, _, kr = freq_grid(m)
    band = (kr > 0.02) & (kr < 0.45)
    bragg = mask & band
    if bragg.sum() >= 4:
        bragg_lr = float(np.log(PB[bragg].sum() / PA[bragg].sum()))
        bragg_frac = (float(PA[bragg].sum() / PA[band].sum()), float(PB[bragg].sum() / PB[band].sum()))
    else:
        bragg_lr, bragg_frac = 0.0, (0.0, 0.0)
    mid = band & ~mask & (kr > 0.1) & (kr < 0.4)
    diffuse_lr = float(np.log(PB[mid].sum() / PA[mid].sum()))

    # Thon rings: per-sector log-power difference minus a straight line in |q|
    rb = np.round(kr * m).astype(int)
    radii = np.arange(max(3, int(0.06 * m)), int(0.42 * m))
    sec = _sectors(m)
    LA, N = _ring_sector_logpower(PA, mask, radii, sec, rb)
    LB, _ = _ring_sector_logpower(PB, mask, radii, sec, rb)
    q = radii / m
    res, slopes = [], []
    for s in range(N_SECTORS):
        d = LB[s] - LA[s]
        ok = np.isfinite(d)
        if ok.sum() < 6:
            continue
        coef = np.polyfit(q[ok], d[ok], 1, w=np.sqrt(N[s, ok]))
        res.append((d[ok] - np.polyval(coef, q[ok])) * np.sqrt(N[s, ok] / 2.0))
        slopes.append(coef[0])
    thon = float(np.sqrt(np.mean(np.concatenate(res) ** 2))) if res else 0.0
    return {
        "sim": sim,
        "bragg_lr": bragg_lr,
        "bragg_frac_a": bragg_frac[0],
        "bragg_frac_b": bragg_frac[1],
        "diffuse_lr": diffuse_lr,
        "thon": thon,
        "env_slope": float(np.mean(slopes)) if slopes else 0.0,
        "env_aniso": float(np.std(slopes)) if slopes else 0.0,
        "shift_px": (mx, my),
    }


def compare_all(f: np.ndarray, stage_px: np.ndarray, nm_per_px: float, drift_nm: np.ndarray | None = None) -> dict:
    """Run ``compare_pair`` on every frame pair; return symmetric/antisymmetric 5x5 matrices.

    Frames are aligned with the logged stage move plus the unlogged drift found by ``registration`` (when it is
    self-consistent), so that a drift is reported once, by the stage check, and not again as a structural change.
    """
    K = len(f)
    search = max(2.0, 4 * STAGE_READOUT_NM / nm_per_px)
    content = stage_px.copy()
    if drift_nm is not None:
        content = content - drift_nm / nm_per_px  # an unlogged move adds to the content shift like a stage move
    keys = ("sim", "bragg_lr", "diffuse_lr", "thon", "env_slope", "env_aniso")
    M = {key: np.zeros((K, K)) for key in keys}
    for key in ("sim",):
        np.fill_diagonal(M[key], 1.0)
    bragg_frac = np.zeros(K)
    for j, k in pairs(K):
        r = compare_pair(f[j], f[k], content[j] - content[k], search)
        for key in keys:
            M[key][j, k] = r[key]
            sign = -1.0 if key in ("bragg_lr", "diffuse_lr", "env_slope") else 1.0
            M[key][k, j] = sign * r[key]
        if k == j + 1:
            bragg_frac[j] = r["bragg_frac_a"]
            bragg_frac[k] = r["bragg_frac_b"]
    M["bragg_frac"] = bragg_frac
    return M


# ----------------------------------------------------------------------------------------------------------------
# 4. temporal pattern of a change
# ----------------------------------------------------------------------------------------------------------------


def cumulative(M: np.ndarray) -> np.ndarray:
    """Position of each frame along a signed quantity measured pairwise (e.g. log Bragg power), frame 0 = 0.

    Least-squares solution of x_k - x_j = M[j, k] over all pairs: uses all ten comparisons, not just neighbours.
    """
    K = len(M)
    rows, rhs = [], []
    for j, k in pairs(K):
        r = np.zeros(K)
        r[k], r[j] = 1.0, -1.0
        rows.append(r)
        rhs.append(M[j, k])
    rows.append(np.eye(K)[0])
    rhs.append(0.0)
    x, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return x


def step_or_trend(x: np.ndarray, exclude: tuple[int, ...] = ()) -> dict:
    """Describe a per-frame trajectory ``x``: total change, largest single jump, and whether it keeps going."""
    jumps = np.diff(x)
    allowed = [k for k in range(len(jumps)) if (k + 1) not in exclude]
    total = float(x[-1] - x[0])
    span = float(x.max() - x.min())
    if not allowed:
        return {"total": total, "span": span, "jump": 0.0, "jump_at": -1, "jump_frac": 0.0, "monotonic": 0.0}
    big = max(allowed, key=lambda k: abs(jumps[k]))
    same_sign = np.sign(jumps) == np.sign(total) if total != 0 else np.zeros_like(jumps, bool)
    return {
        "total": total,
        "span": span,
        "jump": float(jumps[big]),
        "jump_at": int(big + 1),
        "jump_frac": float(abs(jumps[big]) / (np.abs(jumps).sum() + 1e-12)),
        "monotonic": float(np.mean(same_sign)),
    }


def neighbour_step(D: np.ndarray, exclude: tuple[int, ...] = ()) -> dict:
    """For a symmetric distance matrix: the worst neighbour pair (outside ``exclude``) against the other ones."""
    nb = np.array([D[k - 1, k] for k in range(1, len(D))])
    allowed = [k for k in range(1, len(D)) if k not in exclude]
    worst = max(allowed, key=lambda k: nb[k - 1]) if allowed else int(np.argmax(nb)) + 1
    others = [nb[k - 1] for k in range(1, len(D)) if k != worst] or [nb[worst - 1]]
    return {"worst": float(nb[worst - 1]), "worst_at": int(worst), "others": float(np.median(others)), "nb": nb}


def transitivity_deficit(S: np.ndarray) -> float:
    """Mean over frame triples j<k<l of (S_jk + S_kl)/2 - S_jl.

    Zero when nothing changes; positive for any change, because frames on different sides of it agree less with
    each other than with their neighbours. ``progressive_index`` tells a step from a change that keeps going.
    """
    K = len(S)
    vals = [(S[j, k] + S[k, l]) / 2 - S[j, l] for j in range(K) for k in range(j + 1, K) for l in range(k + 1, K)]
    return float(np.mean(vals)) if vals else 0.0


def progressive_index(S: np.ndarray) -> float:
    """Mean dissimilarity of frames two or more apart divided by the largest neighbour dissimilarity.

    Dissimilarity is measured above the noise floor, taken as the best neighbour similarity. A single step gives
    <= 1 (frames far apart are no more different than the two frames across the step); a change that keeps
    accumulating gives clearly > 1.
    """
    K = len(S)
    ref = max(S[k - 1, k] for k in range(1, K))
    d = lambda j, k: max(0.0, 1.0 - S[j, k] / ref)
    near = max(d(k - 1, k) for k in range(1, K))
    far_pairs = [d(j, k) for j in range(K) for k in range(j + 2, K)]
    if not far_pairs:
        return 0.0
    far = np.mean(far_pairs)
    return float(far / max(near, 1e-3))


def contrast_fade(f: np.ndarray, stage_px: np.ndarray) -> np.ndarray:
    """Low-pass contrast (std after a 2-px Gaussian) of each frame on the common field of view, relative to frame 0."""
    pos = -(stage_px - stage_px[0])
    t = int(np.ceil(np.abs(pos).max())) + 3
    n = f.shape[1]
    vals = []
    for a, p in zip(f, pos):
        r = fourier_shift(a / a.mean(), -p[0], -p[1])[t:n - t, t:n - t]
        vals.append(gaussian_filter(r, 2.0).std())
    vals = np.array(vals)
    return vals / vals[0]


# ----------------------------------------------------------------------------------------------------------------
# all evidence for one case
# ----------------------------------------------------------------------------------------------------------------


def extract(series: Series, n_frames: int | None = None) -> dict:
    """All evidence for one series; ``n_frames`` keeps only the first frames (for the sample-efficiency study)."""
    if n_frames is not None:
        series = Series(**{**series.__dict__, "raw": series.raw[:n_frames], "stage_px": series.stage_px[:n_frames]})
    f0 = normalized(series.raw)
    defects = detector_defects(
        f0, series.stage_px, saturated_mask=series.raw >= SATURATION_LEVEL
    )
    f = repair(f0, defects)
    reg = registration(f, series.stage_px, series.nm_per_px)
    blur = frame_blur(f)
    drift_ok = reg["drift_misfit_nm"] < DRIFT_MISFIT_NM
    M = compare_all(f, series.stage_px, series.nm_per_px, reg["position_nm"] if drift_ok else None)
    nuisance = tuple(blur["blur_boundaries"])

    bragg_x = cumulative(M["bragg_lr"])
    diffuse_x = cumulative(M["diffuse_lr"])
    env_x = cumulative(M["env_slope"])
    bragg_p = step_or_trend(bragg_x, exclude=nuisance)
    env_p = step_or_trend(env_x, exclude=nuisance)
    sim_step = neighbour_step(1.0 - M["sim"], exclude=nuisance)
    sim_step_all = neighbour_step(1.0 - M["sim"])
    thon_step = neighbour_step(M["thon"], exclude=nuisance)
    fade = contrast_fade(f, series.stage_px)
    # damage onset: first frame by which a third of the final loss is visible, on the specimen's own damage
    # signature (high-frequency loss for graphene, crystallinity for MOF, low-pass contrast for soft matter)
    trajectory = {"gr": -env_x, "mof": -bragg_x, "bio": 1.0 - fade}.get(series.specimen, -bragg_x)
    final = trajectory[-1]
    damage_onset = int(np.argmax(trajectory >= final / 3.0)) if final > 0 else -1

    feats = {
        "case": series.case,
        "specimen": series.specimen,
        "kV": series.kV,
        "pixel_A": series.pixel_A,
        "dose_rate": series.dose_rate,
        "total_dose": float(series.frame_dose[-1]),
        "counts": series.counts,
        # detector
        "saturated_persistent": defects["saturated_persistent"],
        "saturated_fixed_ratio": defects["saturated_fixed_ratio"],
        "saturated_frames": defects["saturated_frames"],
        "saturated_onset": defects["saturated_onset"],
        "hot_persistent": defects["hot_persistent"],
        "hot_consistency": defects["hot_consistency"],
        "hot_max": int(defects["hot_per_frame"].max()),
        "hot_last": int(defects["hot_per_frame"][-1]),
        "col_z_max": defects["col_z_max"],
        "col_z_last": defects["col_z_last"],
        "col_persistent": defects["col_persistent"],
        "defect_onset": defects["defect_onset"],
        # stage
        "drift_step_max_nm": reg["drift_step_max_nm"],
        "drift_step_at": reg["drift_step_at"],
        "drift_onset": reg["drift_onset"],
        "drift_moving_steps": reg["drift_moving_steps"],
        "drift_velocity_nm": reg["drift_velocity_nm"],
        "drift_net_nm": reg["drift_net_nm"],
        "drift_misfit_nm": reg["drift_misfit_nm"],
        "drift_pair_max_nm": reg["drift_pair_max_nm"],
        "reg_quality_min": reg["reg_quality_min"],
        # blur nuisance
        "blur_boundaries": ",".join(map(str, nuisance)),
        "aniso_max": float(blur["aniso"].max()),
        # real-space similarity of registered neighbours
        "sim_nb_worst": 1.0 - sim_step["worst"],
        "sim_nb_worst_at": sim_step["worst_at"],
        "sim_nb_others": 1.0 - sim_step["others"],
        "sim_nb_worst_any": 1.0 - sim_step_all["worst"],
        "sim_first_last": float(M["sim"][0, -1]),
        "sim_deficit": transitivity_deficit(M["sim"]),
        "sim_deficit_late": float((M["sim"][2, 3] + M["sim"][3, 4]) / 2 - M["sim"][2, 4]) if len(f) >= 5 else 0.0,
        "sim_progressive": progressive_index(M["sim"]),
        # optics
        "thon_nb_worst": thon_step["worst"],
        "thon_nb_worst_at": thon_step["worst_at"],
        "thon_nb_others": thon_step["others"],
        "env_total": env_p["total"],
        "env_jump": env_p["jump"],
        "env_jump_at": env_p["jump_at"],
        # crystalline (Bragg) power on the common field of view
        "bragg_frac_first": float(M["bragg_frac"][0]),
        "bragg_total": bragg_p["total"],
        "bragg_span": bragg_p["span"],
        "bragg_jump": bragg_p["jump"],
        "bragg_jump_at": bragg_p["jump_at"],
        "bragg_jump_frac": bragg_p["jump_frac"],
        "bragg_monotonic": bragg_p["monotonic"],
        "diffuse_total": float(diffuse_x[-1]),
        # low-pass contrast fade (radiolysis of soft matter)
        "fade_last": float(fade[-1]),
        "fade_late": float(fade[-1] / fade[min(2, len(fade) - 1)]),
        "damage_onset": damage_onset,
    }
    detail = {
        "defects": defects,
        "registration": reg,
        "blur": blur,
        "matrices": M,
        "bragg_x": bragg_x,
        "diffuse_x": diffuse_x,
        "env_x": env_x,
        "fade": fade,
        "sim_step": sim_step,
        "thon_step": thon_step,
    }
    return {"features": feats, "detail": detail}
