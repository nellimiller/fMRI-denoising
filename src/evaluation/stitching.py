"""Window generation and seamless full-run stitching."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def window_starts(
    timepoints: int, window_length: int = 40, stride: int = 20
) -> list[int]:
    """Return regular starts plus a forced final full-length window."""
    if window_length <= 0 or stride <= 0:
        raise ValueError("window_length and stride must be positive")
    if timepoints < window_length:
        raise ValueError(f"Run has {timepoints} volumes, fewer than window_length={window_length}")
    starts = list(range(0, timepoints - window_length + 1, stride))
    tail = timepoints - window_length
    if not starts or starts[-1] != tail:
        starts.append(tail)
    return starts


def hann_weights(window_length: int, *, edge_floor: float = 1e-3) -> np.ndarray:
    """Periodic-Hann-style interpolation weights with non-zero run boundaries."""
    if window_length <= 0:
        raise ValueError("window_length must be positive")
    weights = np.hanning(window_length).astype(np.float32)
    if weights.size == 1:
        weights.fill(1.0)
    return np.maximum(weights, edge_floor * float(weights.max()))


def remove_run_mean_and_trend(psc: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Remove residual run-level mean and linear trend in PSC space."""
    data = np.asarray(psc, dtype=np.float32)
    mask = np.asarray(brain, dtype=bool)
    if data.ndim != 4 or mask.shape != data.shape[:3]:
        raise ValueError(
            f"Expected PSC [X, Y, Z, T] and matching 3D brain mask, got {data.shape}, {mask.shape}"
        )
    if data.shape[-1] == 0:
        raise ValueError("PSC run must contain at least one volume")
    t = np.arange(data.shape[-1], dtype=np.float32)
    t -= (data.shape[-1] - 1) / 2.0
    centered = data - data.mean(axis=-1, keepdims=True)
    denominator = float(np.square(t).sum())
    if denominator > 0:
        slope = (centered * t).sum(axis=-1, keepdims=True) / denominator
        centered = centered - slope * t
    return (centered * mask[..., None]).astype(np.float32)


def stitch_windows(
    windows: Sequence[np.ndarray],
    starts: Sequence[int],
    timepoints: int,
    brain: np.ndarray,
    *,
    window_length: int | None = None,
    weights: np.ndarray | None = None,
    detrend: bool = True,
) -> np.ndarray:
    """Hann-overlap-add model windows into a complete masked PSC run."""
    if len(windows) != len(starts) or not windows:
        raise ValueError("windows and starts must have the same non-zero length")
    spatial_shape = tuple(np.asarray(brain).shape)
    length = int(window_length or np.asarray(windows[0]).shape[-1])
    taper = hann_weights(length) if weights is None else np.asarray(weights, dtype=np.float32)
    if taper.shape != (length,):
        raise ValueError(f"weights must have shape ({length},), got {taper.shape}")
    if np.any(taper < 0) or not np.any(taper > 0):
        raise ValueError("weights must be non-negative with at least one positive value")

    output = np.zeros((*spatial_shape, timepoints), dtype=np.float64)
    coverage = np.zeros(timepoints, dtype=np.float64)
    for raw, raw_start in zip(windows, starts):
        window = np.asarray(raw, dtype=np.float32)
        start = int(raw_start)
        stop = start + length
        if window.shape != (*spatial_shape, length):
            raise ValueError(
                f"Window at {start} has shape {window.shape}, expected {(*spatial_shape, length)}"
            )
        if start < 0 or stop > timepoints:
            raise ValueError(f"Window [{start}, {stop}) lies outside [0, {timepoints})")
        output[..., start:stop] += window.astype(np.float64) * taper
        coverage[start:stop] += taper
    if np.any(coverage == 0):
        missing = np.flatnonzero(coverage == 0)
        raise ValueError(f"Window coverage is incomplete at frames {missing.tolist()}")
    output /= coverage[None, None, None]
    stitched = output.astype(np.float32)
    return remove_run_mean_and_trend(stitched, brain) if detrend else stitched * np.asarray(brain)[..., None]


def stitch_run(
    transform: object,
    native: np.ndarray,
    brain: np.ndarray,
    denoise_window: Callable[[np.ndarray], np.ndarray],
    *,
    window_length: int = 40,
    stride: int = 20,
) -> np.ndarray:
    """Transform, denoise, and stitch all windows of one native-space run."""
    starts = window_starts(native.shape[-1], window_length, stride)
    predictions = [
        np.asarray(denoise_window(transform.transform_window(native[..., start : start + window_length], start)[0]))
        for start in starts
    ]
    return stitch_windows(
        predictions,
        starts,
        native.shape[-1],
        brain,
        window_length=window_length,
    )
