"""Compact diagnostic plots for unified NSD-Imagery reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _orthogonal_slices(volume: np.ndarray) -> tuple[np.ndarray, ...]:
    return (
        volume[:, :, volume.shape[2] // 2].T,
        volume[:, volume.shape[1] // 2, :].T,
    )


def plot_glm_t_map(
    t_map: np.ndarray, path: Path | str, *, title: str
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    slices = _orthogonal_slices(np.asarray(t_map))
    limit = max(
        3.1,
        float(np.nanpercentile(np.abs(np.asarray(t_map)[np.isfinite(t_map)]), 98))
        if np.isfinite(t_map).any()
        else 3.1,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, image, label in zip(axes, slices, ("Axial", "Sagittal")):
        shown = axis.imshow(image, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_title(label)
        axis.axis("off")
    fig.colorbar(shown, ax=axes, label="t")
    fig.suptitle(title)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_psd(
    psc: np.ndarray,
    mask: np.ndarray,
    path: Path | str,
    *,
    tr: float = 1.0,
    title: str = "GM power spectral density",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series = np.asarray(psc, dtype=np.float32)[np.asarray(mask, dtype=bool)]
    if not series.size:
        raise ValueError("PSD mask is empty")
    spectrum = np.fft.rfft(series - series.mean(axis=1, keepdims=True), axis=1)
    psd = np.median(np.abs(spectrum) ** 2, axis=0)
    frequencies = np.fft.rfftfreq(series.shape[1], d=tr)
    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    axis.axvspan(0.01, 0.15, color="tab:orange", alpha=0.2, label="BOLD 0.01-0.15 Hz")
    valid = frequencies > 0
    axis.semilogy(frequencies[valid], np.maximum(psd[valid], 1e-12), label="Median GM PSD")
    axis.set(xlabel="Frequency (Hz)", ylabel="Power", title=title, xlim=(0, min(0.5 / tr, 0.3)))
    axis.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_tissue_traces(
    traces: dict[str, np.ndarray],
    path: Path | str,
    *,
    tr: float = 1.0,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for name, trace in traces.items():
        times = np.arange(len(trace), dtype=float) * tr
        axis.plot(times, trace, linewidth=0.8, label=name.upper())
    axis.set(xlabel="Time (s)", ylabel="PSC", title="Tissue mean time courses")
    axis.legend(ncols=3)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
