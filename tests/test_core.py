"""Synthetic checks of the conventions the method relies on (no challenge data needed)."""

from __future__ import annotations

import numpy as np
import pytest

from sample_instrument_beam.evaluate import challenge_score, macro_f1
from sample_instrument_beam.features import detector_defects, registration
from sample_instrument_beam.imaging import fourier_shift, normalized

N = 112


def amorphous(seed: int = 0, n: int = 160) -> np.ndarray:
    """A smooth random 'specimen' larger than the field of view."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n)
    KX, KY = np.meshgrid(k, k)
    spectrum = np.exp(-(KX ** 2 + KY ** 2) / (2 * 0.08 ** 2)) * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    img = np.fft.ifft2(spectrum).real
    return 1.0 + 0.3 * img / img.std()


def acquire(specimen: np.ndarray, stage_px: np.ndarray, drift_px: np.ndarray, counts: float = 4000.0, seed: int = 1):
    """Frames of the specimen seen through a moving stage (content moves opposite to the stage)."""
    rng = np.random.default_rng(seed)
    frames = []
    for s, d in zip(stage_px, drift_px):
        moved = fourier_shift(specimen, -(s[0] + d[0]), -(s[1] + d[1]))
        frames.append(rng.poisson(counts * np.clip(moved[:N, :N], 0.05, None)).astype(float))
    return np.array(frames)


def test_fourier_shift_moves_content_forward():
    a = np.zeros((N, N))
    a[50, 40] = 1.0
    b = fourier_shift(a, 3, -2)
    assert np.unravel_index(np.argmax(b), b.shape) == (48, 43)


def test_registration_finds_unlogged_drift_only():
    spec = amorphous()
    stage = np.array([[0, 0], [4, -3], [7, 2], [3, 6], [-2, 5]], float)
    nm_per_px = 0.1
    calm = registration(normalized(acquire(spec, stage, np.zeros_like(stage))), stage, nm_per_px)
    assert calm["drift_step_max_nm"] < 0.05
    drift = np.array([[0, 0], [0, 0], [0, 0], [2.5, 0], [5.0, 0]])  # 0.25 nm jumps from frame 3 on
    moving = registration(normalized(acquire(spec, stage, drift)), stage, nm_per_px)
    assert moving["drift_step_max_nm"] == pytest.approx(0.25, abs=0.05)
    assert moving["drift_misfit_nm"] < 0.05


def test_detector_column_is_found_and_dated():
    spec = amorphous(3)
    stage = np.array([[0, 0], [5, 1], [9, -4], [2, 7], [-6, 3]], float)
    frames = acquire(spec, stage, np.zeros_like(stage))
    frames[2:, :, 70] *= 1.5  # a column of higher gain appears at frame 2 and stays
    out = detector_defects(normalized(frames), stage)
    assert out["col_persistent"] > 12
    assert out["defect_onset"] == 2
    clean = detector_defects(normalized(acquire(spec, stage, np.zeros_like(stage))), stage)
    assert clean["col_persistent"] == 0.0 and clean["hot_persistent"] == 0


def test_score_matches_official_definition():
    truth = ["sample", "instrument", "beam", "beam", "sample", "instrument"]
    pred = ["sample", "beam", "beam", "beam", "instrument", "instrument"]
    spec = ["au", "gr", "gr", "bio", "bio", "si"]
    # per-class F1: sample 2/3, instrument 1/2, beam 4/5
    assert macro_f1(truth, pred) == pytest.approx(100 * (2 / 3 + 1 / 2 + 4 / 5) / 3)
    s = challenge_score(truth, pred, spec)
    assert s["final"] == round((s["all"] + s["contested"]) / 2, 1)
