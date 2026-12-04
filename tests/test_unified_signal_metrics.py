from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics_signal import compute_signal_metrics


@pytest.mark.parametrize("timepoints", [240, 480])
def test_signal_metrics_preserves_noncollapsed_input(timepoints: int) -> None:
    brain = np.ones((4, 4, 4), dtype=bool)
    t = np.arange(timepoints, dtype=np.float32)
    signal = np.sin(2 * np.pi * 0.05 * t)
    observed = np.broadcast_to(signal, (*brain.shape, timepoints)).copy()
    noise = np.zeros_like(observed)

    metrics = compute_signal_metrics(
        observed, observed.copy(), noise, brain, method="noisy", tr=1.0
    )

    assert metrics["r2_gm"] == pytest.approx(1.0)
    assert metrics["clean_var_frac"] == pytest.approx(1.0)
    assert not metrics["is_collapsed"]
    assert 0.99 <= metrics["bold_band_power_frac"] <= 1.0


def test_single_output_baseline_has_nan_variance_decomposition() -> None:
    shape = (3, 3, 3, 240)
    observed = np.random.default_rng(1).normal(0, 1, shape).astype(np.float32)
    clean = observed * 0.8

    metrics = compute_signal_metrics(
        observed, clean, None, np.ones(shape[:3], bool), method="bandpass"
    )

    assert np.isnan(metrics["noise_var_frac"])
    assert np.isnan(metrics["resid_var_frac"])
    assert np.isnan(metrics["removed_var_frac"])


def test_collapse_guard_reports_variance_and_visual_failures() -> None:
    shape = (3, 3, 3, 240)
    observed = np.random.default_rng(2).normal(0, 1, shape).astype(np.float32)
    clean = np.zeros_like(observed)
    roi = np.ones(shape[:3], dtype=bool)

    metrics = compute_signal_metrics(
        observed,
        clean,
        np.zeros_like(clean),
        roi,
        visual_roi=roi,
        visual_t_map=np.zeros(shape[:3]),
        method="noisy",
    )

    assert metrics["is_collapsed"]
    assert set(metrics["collapse_flags"]) >= {
        "clean_variance_collapsed",
        "gm_sd_ratio_collapsed",
        "zero_active_visual_voxels",
    }
