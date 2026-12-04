"""Part-2 signal-retention and collapse diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

try:
    from ..utils.temporal_metrics import dynamic_metrics
except ImportError:
    from utils.temporal_metrics import dynamic_metrics


def _transpose_xyz_t(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 4:
        raise ValueError(f"Expected [X,Y,Z,T], got {value.shape}")
    return np.transpose(value, (3, 0, 1, 2))


def _spectral_fractions(series: np.ndarray, tr: float) -> dict[str, float]:
    data = np.asarray(series, dtype=np.float64)
    data = data - data.mean(axis=0, keepdims=True)
    if not data.size or data.shape[0] < 2:
        return {"low": float("nan"), "bold": float("nan"), "high": float("nan")}
    power = np.abs(np.fft.rfft(data, axis=0)) ** 2
    freqs = np.fft.rfftfreq(data.shape[0], d=tr)
    total = power[1:].sum(axis=0)
    valid = total > 1e-12
    output: dict[str, float] = {}
    for name, select in (
        ("low", (freqs > 0) & (freqs < 0.01)),
        ("bold", (freqs >= 0.01) & (freqs <= 0.15)),
        ("high", (freqs > 0) & (freqs > 0.15)),
    ):
        values = power[select].sum(axis=0) / np.where(valid, total, np.nan)
        finite = values[np.isfinite(values)]
        output[name] = float(np.median(finite)) if finite.size else float("nan")
    return output


def compute_signal_metrics(
    observed_psc: np.ndarray,
    clean_psc: np.ndarray,
    noise_psc: np.ndarray | None,
    gm_mask: np.ndarray,
    *,
    tr: float = 1.0,
    wm_mask: np.ndarray | None = None,
    csf_mask: np.ndarray | None = None,
    visual_roi: np.ndarray | None = None,
    visual_t_map: np.ndarray | None = None,
    method: str | None = None,
    denominator: np.ndarray | None = None,
) -> dict[str, Any]:
    """Export strict Part-2 signal metrics from PSC runs in ``[X,Y,Z,T]`` format."""
    if tr <= 0:
        raise ValueError("tr must be positive")
    observed = np.asarray(observed_psc, dtype=np.float32)
    clean = np.asarray(clean_psc, dtype=np.float32)
    if observed.shape != clean.shape:
        raise ValueError(f"observed and clean shapes differ: {observed.shape}, {clean.shape}")
    gm = np.asarray(gm_mask, dtype=bool)
    if gm.shape != observed.shape[:3] or not gm.any():
        raise ValueError("GM mask must be non-empty and match spatial shape")
    finite_output = bool(np.isfinite(clean).all())
    safe_clean = np.where(np.isfinite(clean), clean, 0.0)
    decomposition_available = noise_psc is not None
    noise = (
        np.asarray(noise_psc, dtype=np.float32)
        if decomposition_available
        else np.zeros_like(observed)
    )
    if noise.shape != observed.shape:
        raise ValueError(f"noise shape differs: {noise.shape}, {observed.shape}")
    dynamic = dynamic_metrics(
        torch.from_numpy(_transpose_xyz_t(observed)),
        torch.from_numpy(_transpose_xyz_t(safe_clean)),
        torch.from_numpy(_transpose_xyz_t(noise)),
        torch.from_numpy(gm),
        tr=tr,
        wm_mask=None if wm_mask is None else torch.from_numpy(wm_mask),
        csf_mask=None if csf_mask is None else torch.from_numpy(csf_mask),
    )

    residual = observed - safe_clean - noise
    observed_gm = observed[gm]
    clean_gm = safe_clean[gm]
    noise_gm = noise[gm]
    residual_gm = residual[gm]
    total_var = float(np.square(observed_gm - observed_gm.mean(axis=1, keepdims=True)).sum())

    def var(array: np.ndarray) -> float:
        return float(np.square(array - array.mean(axis=1, keepdims=True)).sum())

    safe_total = max(total_var, np.finfo(np.float64).eps)
    clean_frac = var(clean_gm) / safe_total
    noise_frac = var(noise_gm) / safe_total
    resid_frac = var(residual_gm) / safe_total
    single_output = method in {"bandpass", "gaussian"} or not decomposition_available
    clean_spectral = _spectral_fractions(clean_gm.T, tr)
    output: dict[str, Any] = {
        "r2_gm": dynamic["r2_gm"],
        "clean_var_frac": clean_frac,
        "noise_var_frac": float("nan") if single_output else noise_frac,
        "resid_var_frac": float("nan") if single_output else resid_frac,
        "removed_var_frac": (
            float("nan")
            if single_output
            else var(observed_gm - clean_gm) / safe_total
        ),
        "gm_corr_clean_input_median": dynamic["gm_corr_clean_input_median"],
        "bold_band_power_frac": clean_spectral["bold"],
        "high_frequency_power_frac": clean_spectral["high"],
        "low_frequency_power_frac": clean_spectral["low"],
        "gm_tsnr": dynamic["gm_tsnr_clean_median"],
        "gm_tsnr_input": dynamic["gm_tsnr_input_median"],
        "gm_sd_ratio": clean_frac**0.5 if np.isfinite(clean_frac) else float("nan"),
    }
    if denominator is not None:
        floor_scale = np.asarray(denominator, dtype=np.float32)
        if floor_scale.shape == (*gm.shape, 1):
            floor_scale = floor_scale[..., 0]
        if floor_scale.shape != gm.shape:
            raise ValueError("denominator must match the spatial mask")
        clean_sd = safe_clean[gm].std(axis=1)
        denominator_values = floor_scale[gm]
        with np.errstate(divide="ignore", invalid="ignore"):
            tsnr = denominator_values / np.maximum(clean_sd * denominator_values / 100.0, 1e-8)
        output["gm_tsnr"] = float(np.median(tsnr[np.isfinite(tsnr)]))

    active_visual_voxels = float("nan")
    if visual_t_map is not None and visual_roi is not None:
        roi = np.asarray(visual_roi, dtype=bool)
        if roi.shape != np.asarray(visual_t_map).shape:
            raise ValueError("visual ROI and t-map shapes must match")
        active_visual_voxels = int(((np.asarray(visual_t_map) > 3.1) & roi).sum())
    flags: list[str] = []
    if not finite_output:
        flags.append("non_finite_output")
    if clean_frac < 0.01:
        flags.append("clean_variance_collapsed")
    gm_sd_ratio = float(output["gm_sd_ratio"])
    if not np.isfinite(gm_sd_ratio) or gm_sd_ratio < 0.10:
        flags.append("gm_sd_ratio_collapsed")
    if np.isfinite(active_visual_voxels) and active_visual_voxels == 0:
        flags.append("zero_active_visual_voxels")
    output["active_visual_voxels_t_gt_3_1"] = active_visual_voxels
    output["collapse_flags"] = flags
    output["is_collapsed"] = bool(flags)
    return output


def tissue_time_courses(
    psc: np.ndarray, gm: np.ndarray, wm: np.ndarray, csf: np.ndarray
) -> dict[str, np.ndarray]:
    """Mean GM/WM/CSF native traces for reporting and plotting."""
    output: dict[str, np.ndarray] = {}
    for name, mask in (("gm", gm), ("wm", wm), ("csf", csf)):
        mask = np.asarray(mask, dtype=bool)
        if mask.any():
            output[name] = np.asarray(psc, dtype=np.float32)[mask].mean(axis=0)
        else:
            output[name] = np.full(psc.shape[-1], np.nan, dtype=np.float32)
    return output
