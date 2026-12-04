"""Voxelwise OLS, GLM sensitivity metrics, and spatial reliability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GLMFit:
    beta: np.ndarray
    t_map: np.ndarray
    mse: np.ndarray
    design: np.ndarray
    residual: np.ndarray | None = None


def fit_voxelwise_glm(
    data: np.ndarray,
    design: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    contrast: np.ndarray | None = None,
    keep_residual: bool = False,
) -> GLMFit:
    """Vectorized OLS for ``[X,Y,Z,T]`` data."""
    y_volume = np.asarray(data, dtype=np.float32)
    x = np.asarray(design, dtype=np.float64)
    if y_volume.ndim != 4 or y_volume.shape[-1] != x.shape[0]:
        raise ValueError(
            f"data/design time mismatch: data {y_volume.shape}, design {x.shape}"
        )
    spatial = y_volume.shape[:3]
    flat = y_volume.reshape(-1, y_volume.shape[-1]).T
    if mask is None:
        selected = np.ones(spatial, dtype=bool)
    else:
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != spatial:
            raise ValueError("GLM mask does not match data spatial shape")
    indices = np.flatnonzero(selected.reshape(-1))
    if not indices.size:
        raise ValueError("GLM mask is empty")
    y = flat[:, indices].astype(np.float64)
    pinv = np.linalg.pinv(x)
    beta = pinv @ y
    residual = y - x @ beta
    dof = int(x.shape[0] - np.linalg.matrix_rank(x))
    if dof <= 0:
        raise ValueError(f"GLM has no residual degrees of freedom ({dof})")
    mse_vector = np.square(residual).sum(axis=0) / dof
    covariance_diagonal = np.diag(pinv @ pinv.T)
    standard_error = np.sqrt(mse_vector[None, :] * covariance_diagonal[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / np.where(standard_error > 1e-12, standard_error, np.nan)
    if contrast is not None:
        c = np.asarray(contrast, dtype=np.float64).reshape(-1)
        if c.shape[0] != beta.shape[0]:
            raise ValueError("Contrast length does not match design columns")
        estimate = c @ beta
        variance = np.sqrt(mse_vector) * np.sqrt(float(c @ (pinv @ pinv.T) @ c))
        t = np.divide(
            estimate,
            np.where(variance > 1e-12, variance, np.nan),
        )[None, :]
        beta = estimate[None, :]
    beta_maps = np.full((beta.shape[0], *spatial), np.nan, dtype=np.float32)
    t_maps = np.full((t.shape[0], *spatial), np.nan, dtype=np.float32)
    mse_map = np.full(spatial, np.nan, dtype=np.float32)
    beta_maps.reshape(beta.shape[0], -1)[:, indices] = beta.astype(np.float32)
    t_maps.reshape(t.shape[0], -1)[:, indices] = t.astype(np.float32)
    mse_map.reshape(-1)[indices] = mse_vector.astype(np.float32)
    residual_volume = None
    if keep_residual:
        residual_flat = np.zeros(flat.shape, dtype=np.float32)
        residual_flat[:, indices] = residual.astype(np.float32)
        residual_volume = residual_flat.T.reshape((*spatial, x.shape[0]))
    return GLMFit(
        beta=beta_maps,
        t_map=t_maps,
        mse=mse_map,
        design=x,
        residual=residual_volume,
    )


def spatial_correlation(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    if left.shape != right.shape or left.shape != mask.shape:
        raise ValueError("Correlation map/mask shapes must match")
    x = np.asarray(left, dtype=np.float64)[mask]
    y = np.asarray(right, dtype=np.float64)[mask]
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def condition_map_reliability(betas: np.ndarray, mask: np.ndarray) -> float:
    """Mean pairwise correlation across six target condition beta maps."""
    if betas.ndim != 4:
        raise ValueError("Condition betas must have shape [N_cond,X,Y,Z]")
    correlations = [
        spatial_correlation(betas[first], betas[second], mask)
        for first in range(betas.shape[0])
        for second in range(first + 1, betas.shape[0])
    ]
    finite = np.asarray(correlations)[np.isfinite(correlations)]
    return float(finite.mean()) if finite.size else float("nan")


def glm_activation_metrics(
    activation_fit: GLMFit,
    visual_roi: np.ndarray,
    gm_mask: np.ndarray,
    wm_mask: np.ndarray,
    csf_mask: np.ndarray,
    *,
    task_index: int = 0,
) -> dict[str, Any]:
    """Visual peak/mean t, CNR, and GM-to-nuisance anatomical specificity."""
    roi = np.asarray(visual_roi, dtype=bool) & np.asarray(gm_mask, dtype=bool)
    if not roi.any():
        raise ValueError("Visual ROI intersected with GM is empty")
    t_values = np.asarray(activation_fit.t_map)[task_index][roi]
    beta = np.asarray(activation_fit.beta)[task_index]
    mse = np.asarray(activation_fit.mse)
    with np.errstate(divide="ignore", invalid="ignore"):
        cnr = beta / np.sqrt(np.where(mse > 0, mse, np.nan))
    wm_csf = np.asarray(wm_mask, dtype=bool) | np.asarray(csf_mask, dtype=bool)

    def median_finite(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else float("nan")

    task_cnr_gm = median_finite(cnr[gm_mask])
    nuisance_cnr = median_finite(np.abs(cnr[wm_csf]))
    specificity = (
        task_cnr_gm / nuisance_cnr
        if np.isfinite(nuisance_cnr) and nuisance_cnr > 0
        else float("nan")
    )
    finite_t = t_values[np.isfinite(t_values)]
    return {
        "visual_t_peak": float(np.max(finite_t)) if finite_t.size else float("nan"),
        "visual_t_mean": float(np.mean(finite_t)) if finite_t.size else float("nan"),
        "functional_cnr": task_cnr_gm,
        "anatomical_specificity_ratio": specificity,
    }


def split_half_reliability(
    first: GLMFit, second: GLMFit, visual_roi: np.ndarray
) -> float:
    correlations = [
        spatial_correlation(a, b, visual_roi)
        for a, b in zip(first.beta, second.beta)
    ]
    finite = np.asarray(correlations)[np.isfinite(correlations)]
    return float(finite.mean()) if finite.size else float("nan")


def matched_run_correlation(
    first_betas: np.ndarray,
    second_betas: np.ndarray,
    visual_roi: np.ndarray,
) -> float:
    if first_betas.shape != second_betas.shape:
        raise ValueError("Matched runs must have identical condition beta-map shape")
    correlations = [
        spatial_correlation(first, second, visual_roi)
        for first, second in zip(first_betas, second_betas)
    ]
    finite = np.asarray(correlations)[np.isfinite(correlations)]
    return float(finite.mean()) if finite.size else float("nan")


def silver_standard_correlations(
    condition_fits: list[GLMFit],
    official_betas: np.ndarray,
    visual_roi: np.ndarray,
) -> list[float]:
    """Correlate fitted trial/condition maps with provided official beta volumes."""
    reference = np.asarray(official_betas)
    maps = np.concatenate([fit.beta for fit in condition_fits], axis=0)
    if reference.ndim != 4:
        raise ValueError("NSD official betas must be [X,Y,Z,720]")
    if reference.shape[-1] != 720 or reference.shape[:3] != visual_roi.shape:
        raise ValueError("Official NSD beta file must have shape [X,Y,Z,720]")
    reference = reference.transpose(3, 0, 1, 2)
    count = min(maps.shape[0], reference.shape[0])
    return [
        spatial_correlation(maps[index], reference[index], visual_roi)
        for index in range(count)
    ]
