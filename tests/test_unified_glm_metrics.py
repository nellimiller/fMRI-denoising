from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics_glm import (
    condition_map_reliability,
    fit_voxelwise_glm,
    glm_activation_metrics,
    matched_run_correlation,
)


def test_vectorized_glm_recovers_known_betas_and_t() -> None:
    rng = np.random.default_rng(7)
    x = np.column_stack((np.ones(80), rng.normal(size=80)))
    beta = np.arange(2 * 3 * 3 * 3, dtype=np.float32).reshape(2, 3, 3, 3)
    data = np.einsum("tp,pxyz->xyzt", x, beta)
    mask = np.ones((3, 3, 3), dtype=bool)

    fit = fit_voxelwise_glm(data, x, mask=mask)

    assert np.allclose(fit.beta, beta, atol=1e-4)
    assert fit.mse.shape == mask.shape
    assert fit.t_map.shape == beta.shape


def test_glm_activation_anatomical_metrics() -> None:
    x = np.column_stack((np.ones(50), np.tile([0.0, 1.0], 25)))
    beta = np.ones((2, 4, 4, 4), dtype=np.float32)
    beta[1] += np.arange(64).reshape(4, 4, 4) * 0.1
    data = np.einsum("tp,pxyz->xyzt", x, beta)
    data[..., 2] += 0.1
    roi = np.zeros((4, 4, 4), bool)
    roi[1:3, 1:3, 1:3] = True
    wm_csf = ~roi
    fit = fit_voxelwise_glm(data, x, mask=np.ones_like(roi))

    metrics = glm_activation_metrics(fit, roi, roi, wm_csf, np.zeros_like(roi), task_index=1)

    assert metrics["visual_t_peak"] > 0
    assert np.isfinite(metrics["functional_cnr"])
    assert np.isfinite(metrics["anatomical_specificity_ratio"])


def test_reliability_measures_correlated_condition_maps() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(5, 5, 5))
    betas = np.stack([base * (1 + index / 10) + index * 0.01 for index in range(6)])
    mask = np.ones(base.shape, dtype=bool)

    assert condition_map_reliability(betas, mask) > 0.99
    assert matched_run_correlation(betas, betas, mask) == pytest.approx(1.0)
