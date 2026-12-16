"""Image-processing primitives shared by the feature extractors.

Everything here is deliberately small and explicit: Fourier shifts, windowed power spectra, a Bragg-peak mask and a
phase-correlation registration that ignores the periodic lattice. The conventions follow the challenge data: the
image content moves *opposite* to the logged stage move, and ``stage_px = stage_nm * 10 / pixel_A``.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, shift as nd_shift


def freq_grid(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(kx, ky, kr)`` in cycles per pixel for an ``n x n`` FFT."""
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    return kx, ky, np.hypot(kx, ky)


def hann2d(n: int) -> np.ndarray:
    return np.outer(np.hanning(n), np.hanning(n))


def fourier_shift(a: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Move ``a`` by ``(dx, dy)`` pixels with sub-pixel accuracy (periodic boundary)."""
    kx, ky, _ = freq_grid(a.shape[0])
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def linear_shift(a: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Bilinear shift with edge replication; no ringing around single bright pixels."""
    return nd_shift(a, (dy, dx), order=1, mode="nearest")


def robust_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    return float(1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12)


def normalized(frames: np.ndarray) -> np.ndarray:
    """Divide each frame by its mean so that dose/count differences between frames do not matter."""
    f = np.asarray(frames, dtype=np.float64)
    return f / f.mean(axis=(1, 2), keepdims=True)


def power_spectrum(a: np.ndarray) -> np.ndarray:
    """Windowed power spectrum of a mean-normalized frame."""
    n = a.shape[0]
    b = a / a.mean() - 1.0
    return np.abs(np.fft.fft2(b * hann2d(n))) ** 2


def radial_index(n: int) -> np.ndarray:
    _, _, kr = freq_grid(n)
    return np.round(kr * n).astype(int)


def bragg_mask(power: np.ndarray, ratio: float = 8.0) -> np.ndarray:
    """Pixels of the (mean) power spectrum standing far above the diffuse ring background.

    Crystalline specimens put most of their power into a few Bragg peaks. Masking them leaves the non-periodic
    content (amorphous film, boundaries, defects) that registers a crystal without lattice ambiguity, and it lets
    Thon rings be measured on a crystal-on-film image.
    """
    rb = radial_index(power.shape[0])
    med = np.zeros(rb.max() + 1)
    for r in range(rb.max() + 1):
        med[r] = np.median(power[rb == r])
    mask = power > ratio * (med[rb] + 1e-30)
    mask[0, 0] = True
    # grow by one pixel: peak tails would otherwise leak through
    grown = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return grown


def _parabolic(cm: float, c0: float, cp: float) -> float:
    d = cm - 2 * c0 + cp
    return 0.0 if d == 0 else float(np.clip(0.5 * (cm - cp) / d, -0.5, 0.5))


def correlation_map(
    a: np.ndarray, b: np.ndarray, mask: np.ndarray | None, lo: float = 0.02, hi: float = 0.3, whiten: float = 0.5
) -> np.ndarray:
    """Band-passed, partially whitened cross-correlation of ``b`` against ``a`` (peak at the shift of b)."""
    n = a.shape[0]
    _, _, kr = freq_grid(n)
    w = hann2d(n)
    A = np.fft.fft2((a / a.mean() - 1) * w)
    B = np.fft.fft2((b / b.mean() - 1) * w)
    keep = (kr > lo) & (kr < hi)
    if mask is not None:
        keep &= ~mask
    R = np.conj(A) * B * keep
    R = R / (np.abs(R) ** whiten + 1e-30)
    return np.fft.ifft2(R).real


def peak_shift(c: np.ndarray, center: tuple[float, float] | None = None, radius: float | None = None):
    """Sub-pixel location ``(dx, dy)`` and contrast of the highest peak, optionally inside a search disc."""
    n = c.shape[0]
    idx = np.arange(n)
    wrap = (idx + n // 2) % n - n // 2
    X, Y = np.meshgrid(wrap, wrap)
    if center is not None and radius is not None:
        dist = np.hypot(X - center[0], Y - center[1])
        cc = np.where(dist <= radius, c, -np.inf)
    else:
        cc = c
    y, x = np.unravel_index(np.argmax(cc), c.shape)
    dy = _parabolic(c[(y - 1) % n, x], c[y, x], c[(y + 1) % n, x])
    dx = _parabolic(c[y, (x - 1) % n], c[y, x], c[y, (x + 1) % n])
    contrast = float((c[y, x] - c.mean()) / (c.std() + 1e-30))
    return float(wrap[x] + dx), float(wrap[y] + dy), contrast


def local_median_repair(a: np.ndarray, bad: np.ndarray) -> np.ndarray:
    if not bad.any():
        return a
    out = a.copy()
    out[bad] = median_filter(a, 3)[bad]
    return out
