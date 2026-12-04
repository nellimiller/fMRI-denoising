from __future__ import annotations

import numpy as np
import pytest

from evaluation.baselines import acompcor, bandpass, gaussian, noisy


def _data(timepoints: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    brain = np.ones((11, 11, 11), dtype=bool)
    brain[0, 0, 0] = False
    wm = np.zeros_like(brain)
    csf = np.zeros_like(brain)
    wm[2:6, 2:6, 2:6] = True
    csf[6:9, 6:9, 6:9] = True
    native = rng.normal(100.0, 2.0, (*brain.shape, timepoints)).astype(np.float32)
    return native, brain, wm, csf


@pytest.mark.parametrize("timepoints", [240, 480])
def test_noisy_preserves_native_input_and_zero_noise(timepoints: int) -> None:
    native, brain, _, _ = _data(timepoints)

    result = noisy(native, brain)

    assert result.clean.shape[-1] == timepoints
    assert np.array_equal(result.clean, native * brain[..., None])
    assert not np.any(result.noise)


@pytest.mark.parametrize("timepoints", [240, 480])
def test_acompcor_returns_removed_fit_on_full_run(timepoints: int) -> None:
    native, brain, wm, csf = _data(timepoints)

    result = acompcor(native, brain, wm, csf, n_comp=3)

    assert result.clean.shape == native.shape
    assert np.allclose(result.clean[brain] + result.noise[brain], native[brain])
    assert np.all(result.clean[~brain] == 0)
    assert np.all(result.noise[~brain] == 0)


@pytest.mark.parametrize("timepoints", [240, 480])
def test_bandpass_uses_true_one_second_tr(timepoints: int) -> None:
    native, brain, _, _ = _data(timepoints)

    result = bandpass(native, brain, tr=1.0)

    assert result.clean.shape[-1] == timepoints
    assert np.allclose(result.clean[brain] + result.noise[brain], native[brain], atol=1e-5)
    assert np.isfinite(result.clean).all()


@pytest.mark.parametrize("timepoints", [240, 480])
def test_gaussian_smoothing_uses_masked_3d_normalization(timepoints: int) -> None:
    native, brain, _, _ = _data(timepoints)

    result = gaussian(native, brain, voxel_zooms=(1.8, 1.8, 1.8), fwhm_mm=3.6)

    assert result.clean.shape[-1] == timepoints
    assert np.all(result.clean[~brain] == 0)
    assert np.allclose(result.clean[brain] + result.noise[brain], native[brain], atol=1e-5)
