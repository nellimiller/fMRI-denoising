"""Canonical HRF-convolved GLM design construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nilearn.glm.first_level import spm_hrf
from scipy.io import loadmat

from .events import (
    EventDesign,
    activation_boxcars,
    condition_boxcars,
    single_trial_boxcars,
)


@dataclass(frozen=True)
class DesignMatrix:
    """A GLM design matrix with names and provenance."""

    matrix: np.ndarray
    names: tuple[str, ...]
    boxcars: np.ndarray
    tr: float
    provenance: str


def convolve_hrf(boxcars: np.ndarray, tr: float = 1.0) -> np.ndarray:
    """Convolve 1 s boxcars with the SPM canonical double-gamma HRF."""
    boxcars = np.asarray(boxcars, dtype=np.float32)
    if boxcars.ndim == 1:
        boxcars = boxcars[:, None]
    if tr <= 0:
        raise ValueError("tr must be positive")
    impulse = np.asarray(spm_hrf(tr, oversampling=1), dtype=np.float32)
    if impulse.ndim == 2:
        impulse = impulse[:, 0]
    return np.stack(
        [np.convolve(boxcars[:, column], impulse, mode="full")[: boxcars.shape[0]] for column in range(boxcars.shape[1])],
        axis=1,
    ).astype(np.float32)


def dct_drift(timepoints: int, tr: float = 1.0, cutoff_hz: float = 0.01) -> np.ndarray:
    """DCT-II high-pass drift basis with intercept handled separately."""
    if timepoints < 1 or tr <= 0 or cutoff_hz < 0:
        raise ValueError("Invalid DCT drift parameters")
    count = int(np.floor(2.0 * timepoints * tr * cutoff_hz))
    if count == 0:
        return np.empty((timepoints, 0), dtype=np.float32)
    n = np.arange(timepoints, dtype=np.float64) + 0.5
    k = np.arange(1, count + 1, dtype=np.float64)
    return np.cos(np.pi * n[:, None] * k[None, :] / timepoints).astype(np.float32)


def design_from_boxcars(
    boxcars: np.ndarray,
    names: list[str],
    *,
    tr: float = 1.0,
    cutoff_hz: float = 0.01,
    provenance: str = "constructed",
) -> DesignMatrix:
    boxcars = np.asarray(boxcars, dtype=np.float32)
    if boxcars.ndim == 1:
        boxcars = boxcars[:, None]
    if boxcars.shape[1] != len(names):
        raise ValueError("Boxcar column count does not match names")
    drifts = dct_drift(boxcars.shape[0], tr, cutoff_hz)
    regressors = convolve_hrf(boxcars, tr)
    intercept = np.ones((boxcars.shape[0], 1), dtype=np.float32)
    matrix = np.column_stack((regressors, intercept, drifts))
    drift_names = [f"drift_{index + 1}" for index in range(drifts.shape[1])]
    return DesignMatrix(
        matrix,
        tuple(names + ["intercept"] + drift_names),
        boxcars,
        float(tr),
        provenance,
    )


def activation_design(events: EventDesign, *, tr: float = 1.0) -> DesignMatrix:
    task = activation_boxcars(events)
    return design_from_boxcars(
        np.column_stack(list(task.values())),
        list(task),
        tr=tr,
        provenance=events.provenance,
    )


def condition_design(events: EventDesign, *, tr: float = 1.0) -> DesignMatrix:
    boxcars, names = condition_boxcars(events)
    return design_from_boxcars(boxcars, names, tr=tr, provenance=events.provenance)


def trial_split_designs(events: EventDesign, *, tr: float = 1.0) -> tuple[DesignMatrix, DesignMatrix]:
    """Build odd/even repeat designs for split-half reliability."""
    conditions, names = condition_boxcars(events)
    halves = [np.zeros_like(conditions) for _ in range(2)]
    for index, column in enumerate(conditions.T):
        edges = np.flatnonzero(np.diff(np.r_[0, column > 0, 0]))
        starts, stops = edges[::2], edges[1::2]
        for repeat, (start, stop) in enumerate(zip(starts, stops)):
            halves[repeat % 2][start:stop, index] = 1
    return tuple(
        design_from_boxcars(half, names, tr=tr, provenance=events.provenance)
        for half in halves
    )  # type: ignore[return-value]


def glmsingle_run_design(path: Path | str, run_index: int, *, tr: float = 1.0) -> np.ndarray:
    """Extract and HRF-convolve the official GLMsingle matrix for one run."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing GLMsingle design matrix: {source}")
    payload = loadmat(source, squeeze_me=True)
    stimulus = np.asarray(payload["stimulus"], dtype=object)
    if not 0 <= run_index < stimulus.size:
        raise IndexError(f"GLMsingle run index {run_index} is outside 0..{stimulus.size - 1}")
    boxcars = np.asarray(stimulus.reshape(-1)[run_index], dtype=np.float32)
    return convolve_hrf(boxcars, tr)


def glmsingle_design_with_nuisance(
    path: Path | str, run_index: int, *, tr: float = 1.0
) -> DesignMatrix:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing GLMsingle design matrix: {source}")
    payload = loadmat(source, squeeze_me=True)
    stimulus = np.asarray(payload["stimulus"], dtype=object)
    boxcars = np.asarray(stimulus.reshape(-1)[run_index], dtype=np.float32)
    names = [f"trial_{index + 1}" for index in range(boxcars.shape[1])]
    return design_from_boxcars(
        boxcars, names, tr=tr, provenance=f"official_mat:{source.name}"
    )


def run_single_trial_design(events: EventDesign, *, tr: float = 1.0) -> DesignMatrix:
    boxcars = single_trial_boxcars(events)
    names = [f"trial_{index + 1}" for index in range(boxcars.shape[1])]
    return design_from_boxcars(boxcars, names, tr=tr, provenance=events.provenance)
