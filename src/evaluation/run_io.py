"""I/O for the canonical twelve-run NSD-Imagery protocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
import torch

try:
    from ..data.brain_mask import build_brain_mask
    from ..data_preprocessing.nsd.preprocess import CSF_LABELS, GM_LABELS, WM_LABELS
    from ..utils.tissue import erode_mask
except ImportError:
    from data.brain_mask import build_brain_mask
    from data_preprocessing.nsd.preprocess import CSF_LABELS, GM_LABELS, WM_LABELS
    from utils.tissue import erode_mask

from .config import RUN_SPECS, EvaluationConfig, RunSpec

if TYPE_CHECKING:
    from .psc import PSCTransform


@dataclass
class RunData:
    """Native-space data and aligned masks for one NSD-Imagery run."""

    subject: str
    spec: RunSpec
    path: Path
    bold: np.ndarray
    affine: np.ndarray
    zooms: tuple[float, float, float]
    tr: float
    brain_mask: np.ndarray
    visual_roi: np.ndarray
    gm_mask: np.ndarray
    wm_mask: np.ndarray
    csf_mask: np.ndarray
    wm_eroded: np.ndarray
    csf_eroded: np.ndarray
    psc: "PSCTransform | None" = None

    @property
    def timepoints(self) -> int:
        return int(self.bold.shape[3])

    @property
    def task_type(self) -> str:
        return self.spec.task_type

    def to_psc(self, floor_fraction: float = 0.25) -> "PSCTransform":
        if self.psc is None:
            from .psc import PSCTransform

            self.psc = PSCTransform.fit(self.bold, self.brain_mask, floor_fraction)
        return self.psc


def _load_mask(path: Path, shape: tuple[int, ...], affine: np.ndarray, name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}: {path}")
    image = nib.load(str(path))
    if image.ndim != 3:
        raise ValueError(f"{name} must be 3D, got shape {image.shape}")
    if tuple(image.shape[:3]) != tuple(shape[:3]):
        raise ValueError(f"{name} shape {image.shape[:3]} does not match BOLD shape {shape[:3]}")
    if not np.allclose(image.affine, affine, atol=1e-4):
        raise ValueError(f"{name} affine does not match BOLD affine")
    return np.asarray(image.dataobj) > 0


def load_run(
    raw_root: Path | str,
    subject: str,
    run: int | RunSpec,
    *,
    floor_fraction: float = 0.25,
) -> RunData:
    """Load one run and its shared anatomy, validity, and visual masks."""
    root = Path(raw_root)
    if isinstance(run, int):
        if not 1 <= run <= len(RUN_SPECS):
            raise ValueError(f"run must be between 1 and {len(RUN_SPECS)}, got {run}")
        spec = RUN_SPECS[run - 1]
    else:
        spec = run
    if spec not in RUN_SPECS:
        raise ValueError("run must be one of the canonical NSD-Imagery RunSpec values")

    timeseries = root / "timeseries" / subject / "func1pt8mm" / "timeseries" / spec.filename
    if not timeseries.is_file():
        raise FileNotFoundError(f"Missing NSD-Imagery run: {timeseries}")
    bold_image = nib.load(str(timeseries))
    if bold_image.ndim != 4:
        raise ValueError(f"BOLD run must be 4D, got shape {bold_image.shape}: {timeseries}")
    zooms = tuple(float(value) for value in bold_image.header.get_zooms())
    if len(zooms) < 4 or not np.isfinite(zooms[3]) or zooms[3] <= 0:
        raise ValueError(f"BOLD run has invalid TR in pixdim[4]: {timeseries}")
    bold = np.asarray(bold_image.dataobj, dtype=np.float32)
    if bold.shape[3] != spec.expected_volumes:
        raise ValueError(
            f"{spec.filename} has {bold.shape[3]} volumes; expected {spec.expected_volumes} "
            f"for {spec.task_type}"
        )

    subject_root = root / "ppdata" / subject / "func1pt8mm"
    aseg_path = subject_root / "aseg.nii.gz"
    head_path = subject_root / "brainmask.nii.gz"
    aseg = nib.load(str(aseg_path)) if aseg_path.is_file() else None
    if aseg is None:
        raise FileNotFoundError(f"Missing segmentation: {aseg_path}")
    head = _load_mask(head_path, bold.shape, bold_image.affine, "whole-head brain mask")
    labels = np.rint(np.asarray(aseg.dataobj)).astype(np.int32)
    if labels.shape != bold.shape[:3]:
        raise ValueError(f"aseg shape {labels.shape} does not match BOLD shape {bold.shape[:3]}")
    if not np.allclose(aseg.affine, bold_image.affine, atol=1e-4):
        raise ValueError("aseg affine does not match BOLD affine")

    gm = np.isin(labels, list(GM_LABELS)) & head
    wm = np.isin(labels, list(WM_LABELS)) & head
    csf = np.isin(labels, list(CSF_LABELS)) & head
    brain = build_brain_mask(gm | wm | csf, head_mask=head, closing_iterations=3, connectivity=2)
    valid_path = subject_root / "valid_nsdimagery.nii.gz"
    if valid_path.is_file():
        brain &= _load_mask(valid_path, bold.shape, bold_image.affine, "NSD-Imagery validity mask")
    if not brain.any():
        raise ValueError(f"Parenchymal mask is empty for {subject}")
    gm, wm, csf = (mask & brain for mask in (gm, wm, csf))

    roi_path = subject_root / "roi" / "nsdgeneral.nii.gz"
    visual_roi = _load_mask(roi_path, bold.shape, bold_image.affine, "visual ROI") & brain
    wm_tensor = torch.from_numpy(wm)[None, None]
    csf_tensor = torch.from_numpy(csf)[None, None]
    wm_eroded = erode_mask(wm_tensor, 1)[0, 0].numpy()
    csf_eroded = erode_mask(csf_tensor, 1)[0, 0].numpy()

    result = RunData(
        subject=subject,
        spec=spec,
        path=timeseries,
        bold=bold,
        affine=bold_image.affine.copy(),
        zooms=zooms[:3],
        tr=zooms[3],
        brain_mask=brain,
        visual_roi=visual_roi,
        gm_mask=gm,
        wm_mask=wm,
        csf_mask=csf,
        wm_eroded=wm_eroded,
        csf_eroded=csf_eroded,
    )
    result.to_psc(floor_fraction)
    return result


def load_subject(
    raw_root: Path | str,
    subject: str = "subj08",
    *,
    floor_fraction: float = 0.25,
) -> list[RunData]:
    """Load all twelve NSD-Imagery runs in their true protocol order.

    Full arrays are substantial; command-line evaluation should consume
    :func:`iter_subject` when runs can be processed sequentially.
    """
    return [load_run(raw_root, subject, spec, floor_fraction=floor_fraction) for spec in RUN_SPECS]


def iter_subject(
    raw_root: Path | str,
    subject: str = "subj08",
    *,
    floor_fraction: float = 0.25,
):
    """Yield the twelve protocol runs lazily in canonical order."""
    for spec in RUN_SPECS:
        yield load_run(raw_root, subject, spec, floor_fraction=floor_fraction)


def load_configured_subject(config: EvaluationConfig) -> list[RunData]:
    """Load a subject according to an :class:`EvaluationConfig`."""
    return load_subject(config.raw_root, config.subject, floor_fraction=config.floor_fraction)
