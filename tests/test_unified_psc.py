from __future__ import annotations

import numpy as np
import pytest

from evaluation.psc import PSCTransform


@pytest.mark.parametrize("timepoints", [240, 480])
def test_psc_transform_is_reversible_and_uses_floored_denominator(timepoints: int) -> None:
    rng = np.random.default_rng(12)
    brain = np.ones((3, 2, 2), dtype=bool)
    brain[0, 0, 0] = False
    baseline = np.full((3, 2, 2), 100.0, dtype=np.float32)
    baseline[1, 0, 0] = 1.0
    t = np.arange(timepoints, dtype=np.float32) - (timepoints - 1) / 2.0
    native = baseline[..., None] + 0.02 * t + rng.normal(0, 0.3, (*baseline.shape, timepoints))
    transform = PSCTransform.fit(native, brain, floor_fraction=0.25)

    psc = transform.to_psc(native)
    restored = transform.to_native_window(psc)

    assert psc.dtype == np.float32
    assert psc[..., 0].shape == brain.shape
    assert np.all(psc[~brain] == 0)
    assert transform.denominator[1, 0, 0, 0] == pytest.approx(25.0, abs=0.01)
    assert np.allclose(restored, transform.fitted_trend + transform.denominator * psc / 100.0)
    assert np.isfinite(restored).all()


def test_psc_window_uses_absolute_run_position() -> None:
    native = np.arange(240, dtype=np.float32)[None, None, None, :].repeat(2, axis=0)
    native = native.repeat(2, axis=1).repeat(2, axis=2) + 100.0
    brain = np.ones(native.shape[:3], dtype=bool)
    transform = PSCTransform.fit(native, brain)

    psc, static = transform.transform_window(native[..., 80:120], start=80)

    assert psc.shape[-1] == 40
    assert static.shape == brain.shape
    assert np.max(np.abs(psc.mean(axis=-1))) < 1e-5
