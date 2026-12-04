"""Native-space baseline methods evaluated before shared PSC conversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.signal import butter, sosfiltfilt

try:
    from ..utils.tissue import erode_mask
except ImportError:
    from utils.tissue import erode_mask


@dataclass(frozen=True)
class BaselineResult:
    """A clean native-space run and the nuisance component removed from it."""

    clean: np.ndarray
    noise: np.ndarray


def _validate(native: np.ndarray, brain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    native = np.asarray(native, dtype=np.float32)
    brain = np.asarray(brain, dtype=bool)
    if native.ndim != 4 or brain.shape != native.shape[:3]:
        raise ValueError(
            f"Expected native [X, Y, Z, T] and matching brain, got {native.shape}, {brain.shape}"
        )
    if not brain.any():
        raise ValueError("Brain mask is empty")
    return native, brain


def noisy(native: np.ndarray, brain: np.ndarray) -> BaselineResult:
    """Identity baseline in native intensity space."""
    data, mask = _validate(native, brain)
    clean = data * mask[..., None]
    return BaselineResult(clean.astype(np.float32), np.zeros_like(clean))


def _standardized_pcs(data: np.ndarray, n_comp: int) -> np.ndarray:
    if n_comp < 0:
        raise ValueError("n_comp must be non-negative")
    if n_comp == 0:
        return np.empty((data.shape[-1], 0), dtype=np.float32)
    centered = data - data.mean(axis=-1, keepdims=True)
    variance = centered.var(axis=-1)
    usable = variance > np.finfo(np.float32).eps
    matrix = centered[usable] / np.sqrt(variance[usable])[:, None]
    if matrix.size == 0:
        return np.zeros((data.shape[-1], n_comp), dtype=np.float32)
    u, singular, _ = np.linalg.svd(matrix.T, full_matrices=False)
    count = min(n_comp, u.shape[1])
    components = u[:, :count]
    for index in range(count):
        if singular[index] == 0:
            components[:, index] = 0
        elif components[:, index].sum() < 0:
            components[:, index] *= -1
    result = np.zeros((data.shape[-1], n_comp), dtype=np.float32)
    result[:, :count] = components
    return result


def acompcor(
    native: np.ndarray,
    brain: np.ndarray,
    wm: np.ndarray,
    csf: np.ndarray,
    *,
    n_comp: int = 3,
    erosion_iterations: int = 1,
) -> BaselineResult:
    """Regress WM/CSF means and top aCompCor PCs estimated over the full run."""
    data, brain = _validate(native, brain)
    wm = np.asarray(wm, dtype=bool) & brain
    csf = np.asarray(csf, dtype=bool) & brain
    wm_e = erode_mask(torch.from_numpy(wm)[None, None], erosion_iterations)[0, 0].numpy()
    csf_e = erode_mask(torch.from_numpy(csf)[None, None], erosion_iterations)[0, 0].numpy()
    traces = []
    for region in (wm_e, csf_e):
        if not region.any():
            traces.append(np.zeros(data.shape[-1], dtype=np.float32))
        else:
            traces.append(data[region].mean(axis=0))
    union = wm_e | csf_e
    if not union.any() and n_comp:
        raise ValueError("Eroded WM/CSF masks are empty; cannot estimate aCompCor components")
    traces.extend(_standardized_pcs(data[union], n_comp).T)
    design = np.stack(traces, axis=1).astype(np.float64)
    design -= design.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(design, axis=0)
    design[:, norms > 0] /= norms[norms > 0]

    noise = np.zeros_like(data)
    flat = data[brain]
    design_float = design.astype(np.float32)
    inverse = np.linalg.pinv(design_float).astype(np.float32)
    nuisance = np.empty_like(flat)
    chunk = 4096
    for start in range(0, flat.shape[0], chunk):
        stop = min(start + chunk, flat.shape[0])
        nuisance[start:stop] = (design_float @ (inverse @ flat[start:stop].T)).T
    noise[brain] = nuisance
    clean = (data - noise) * brain[..., None]
    return BaselineResult(clean.astype(np.float32), (noise * brain[..., None]).astype(np.float32))


def bandpass(
    native: np.ndarray,
    brain: np.ndarray,
    tr: float,
    *,
    low_hz: float = 0.01,
    high_hz: float = 0.15,
) -> BaselineResult:
    """Fourth-order zero-phase Butterworth band-pass in native intensity space."""
    data, mask = _validate(native, brain)
    nyquist = 0.5 / float(tr)
    if tr <= 0 or not 0 < low_hz < high_hz < nyquist:
        raise ValueError(f"Frequencies require 0 < low < high < Nyquist ({nyquist:g} Hz)")
    sos = butter(4, (low_hz, high_hz), btype="bandpass", fs=1.0 / tr, output="sos")
    clean = np.zeros_like(data)
    clean[mask] = sosfiltfilt(sos, data[mask], axis=-1).astype(np.float32)
    return BaselineResult(clean, (data * mask[..., None] - clean).astype(np.float32))


def gaussian(
    native: np.ndarray,
    brain: np.ndarray,
    voxel_zooms: tuple[float, float, float],
    *,
    fwhm_mm: float = 3.6,
) -> BaselineResult:
    """Masked 3D Gaussian smoothing at an isotropic physical FWHM."""
    data, mask = _validate(native, brain)
    if len(voxel_zooms) != 3 or np.any(np.asarray(voxel_zooms) <= 0):
        raise ValueError("voxel_zooms must contain three positive values")
    if fwhm_mm <= 0:
        raise ValueError("fwhm_mm must be positive")
    sigma = np.asarray(fwhm_mm, dtype=float) / (2.0 * np.sqrt(2.0 * np.log(2.0))) / np.asarray(
        voxel_zooms, dtype=float
    )
    numerator = np.stack(
        [
            ndi.gaussian_filter(
                data[..., frame] * mask, sigma=tuple(sigma), mode="nearest"
            )
            for frame in range(data.shape[-1])
        ],
        axis=-1,
    )
    denominator = ndi.gaussian_filter(mask.astype(np.float32), sigma=tuple(sigma), mode="nearest")
    normalized = np.divide(
        numerator,
        denominator[..., None],
        out=np.zeros_like(numerator, dtype=np.float32),
        where=denominator[..., None] > 1e-8,
    )
    clean = (normalized * mask[..., None]).astype(np.float32)
    return BaselineResult(clean, (data * mask[..., None] - clean).astype(np.float32))


def apply_baseline(
    name: str,
    native: np.ndarray,
    brain: np.ndarray,
    *,
    tr: float,
    voxel_zooms: tuple[float, float, float],
    wm: np.ndarray | None = None,
    csf: np.ndarray | None = None,
    n_comp: int = 3,
    low_hz: float = 0.01,
    high_hz: float = 0.15,
    fwhm_mm: float = 3.6,
) -> BaselineResult:
    """Dispatch a locked native-space baseline by name."""
    if name == "noisy":
        return noisy(native, brain)
    if name == "acompcor":
        if wm is None or csf is None:
            raise ValueError("aCompCor requires WM and CSF masks")
        return acompcor(native, brain, wm, csf, n_comp=n_comp)
    if name == "bandpass":
        return bandpass(native, brain, tr, low_hz=low_hz, high_hz=high_hz)
    if name == "gaussian":
        return gaussian(native, brain, voxel_zooms, fwhm_mm=fwhm_mm)
    raise ValueError(f"Unsupported baseline: {name}")
