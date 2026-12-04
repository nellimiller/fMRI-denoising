"""NIfTI and design-matrix persistence for unified evaluation."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from .design import DesignMatrix


def save_nifti(
    path: Path | str,
    data: np.ndarray,
    affine: np.ndarray,
    *,
    reference_header: object | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_header.copy() if reference_header is not None else None
    image = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine, header)
    image.set_data_dtype(np.float32)
    nib.save(image, str(path))
    return path


def save_design(path: Path | str, design: DesignMatrix) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(design.matrix, columns=design.names).to_csv(path, index=False)
    return path


def save_map_series(
    directory: Path | str,
    stem: str,
    values: np.ndarray,
    affine: np.ndarray,
) -> Path:
    """Save ``[N,X,Y,Z]`` GLM maps as 4D ``[X,Y,Z,N]``."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 4:
        raise ValueError(f"Expected [N,X,Y,Z] map series, got {values.shape}")
    return save_nifti(Path(directory) / f"{stem}.nii.gz", values.transpose(1, 2, 3, 0), affine)
