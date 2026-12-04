"""Canonical, reversible full-run percent-signal-change conversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from ..data.nsd_dataset import compute_psc_window, linear_detrend_coefficients
except ImportError:
    from data.nsd_dataset import compute_psc_window, linear_detrend_coefficients


def _validate(native: np.ndarray, brain: np.ndarray) -> None:
    if native.ndim != 4:
        raise ValueError(f"Expected native [X, Y, Z, T], got shape {native.shape}")
    if brain.shape != native.shape[:3]:
        raise ValueError(f"Brain mask shape {brain.shape} != native shape {native.shape[:3]}")
    if not np.asarray(brain, dtype=bool).any():
        raise ValueError("Brain mask is empty")


@dataclass
class PSCTransform:
    """Fitted PSC parameters which exactly invert canonical window conversion."""

    brain: np.ndarray
    baseline: np.ndarray
    slope: np.ndarray
    fitted_trend: np.ndarray
    denominator: np.ndarray
    floor_fraction: float = 0.25

    @classmethod
    def fit(
        cls,
        native: np.ndarray,
        brain: np.ndarray,
        floor_fraction: float = 0.25,
    ) -> "PSCTransform":
        _validate(native, brain)
        if floor_fraction < 0:
            raise ValueError("floor_fraction must be non-negative")
        native = np.asarray(native, dtype=np.float32)
        brain = np.asarray(brain, dtype=bool)
        baseline, slope = linear_detrend_coefficients(native)
        t = np.arange(native.shape[-1], dtype=np.float32) - (native.shape[-1] - 1) / 2.0
        fitted_trend = baseline[..., None] + slope[..., None] * t
        floor = floor_fraction * float(np.median(baseline[brain]))
        denominator = np.maximum(baseline, max(floor, 1e-6))[..., None]
        return cls(
            brain=brain,
            baseline=baseline,
            slope=slope,
            fitted_trend=fitted_trend.astype(np.float32),
            denominator=denominator.astype(np.float32),
            floor_fraction=float(floor_fraction),
        )

    def transform_window(
        self, window: np.ndarray, start: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return canonical PSC and static-anatomy representations for a window."""
        if window.shape[:3] != self.brain.shape:
            raise ValueError(f"Window spatial shape {window.shape[:3]} != {self.brain.shape}")
        stop = start + window.shape[-1]
        if start < 0 or stop > self.fitted_trend.shape[-1]:
            raise ValueError(f"Window [{start}, {stop}) lies outside fitted run")
        dyn, static = compute_psc_window(
            np.asarray(window, dtype=np.float32),
            self.brain,
            self.baseline,
            self.fitted_trend[..., start:stop],
            floor_fraction=self.floor_fraction,
        )
        return dyn, static

    def to_psc(self, native: np.ndarray) -> np.ndarray:
        """Convert a complete fitted run to PSC, retaining exact native-space provenance."""
        psc, _ = self.transform_window(native)
        return psc

    def to_native_window(self, psc: np.ndarray, start: int = 0) -> np.ndarray:
        """Invert PSC conversion, including all floor-clamped denominator behavior."""
        psc = np.asarray(psc, dtype=np.float32)
        stop = start + psc.shape[-1]
        if start < 0 or stop > self.fitted_trend.shape[-1]:
            raise ValueError(f"Window [{start}, {stop}) lies outside fitted run")
        if psc.shape[:3] != self.brain.shape:
            raise ValueError(f"PSC spatial shape {psc.shape[:3]} != {self.brain.shape}")
        return self.fitted_trend[..., start:stop] + self.denominator * psc / 100.0
