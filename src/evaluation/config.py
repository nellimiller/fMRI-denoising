"""Locked NSD-Imagery evaluation configuration."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class RunSpec:
    """One run in the canonical twelve-run NSD-Imagery sequence."""

    number: int
    task_type: str
    duration_seconds: int
    expected_volumes: int
    trials: int = 48
    blank_trials: int = 12

    @property
    def filename(self) -> str:
        return f"timeseries_nsdimagery_run{self.number:02d}.nii.gz"

    @property
    def run_id(self) -> str:
        return f"run{self.number:02d}"


RUN_SPECS = (
    RunSpec(1, "visA", 240, 240),
    RunSpec(2, "attA", 480, 480),
    RunSpec(3, "imgA_1", 240, 240),
    RunSpec(4, "visB", 240, 240),
    RunSpec(5, "attB", 480, 480),
    RunSpec(6, "imgB_1", 240, 240),
    RunSpec(7, "visC", 240, 240),
    RunSpec(8, "attC", 480, 480),
    RunSpec(9, "imgC_1", 240, 240),
    RunSpec(10, "imgA_2", 240, 240),
    RunSpec(11, "imgB_2", 240, 240),
    RunSpec(12, "imgC_2", 240, 240),
)

LOCAL_RAW_ROOT = Path(r"C:\fMRI Denoising\NSD_complete\nsd_data")
CLUSTER_RAW_ROOT = Path("/hpc/faststorage/miller/fMRI-denoising/nsd_data")
DEFAULT_V2_CHECKPOINT = Path(
    r"C:\fMRI Denoising\Evaluation"
    r"\nsd_swift_T40_P14_E96_w1.0-1.0-1.0-0.1_s1234_20261123"
    r"\checkpoints\best.ckpt"
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration shared by all evaluation entry points."""

    raw_root: Path = LOCAL_RAW_ROOT
    subject: str = "subj08"
    window_length: int = 40
    stride: int = 20
    max_windows: int | None = None
    floor_fraction: float = 0.25
    device: str = "cpu"
    checkpoint: Path = DEFAULT_V2_CHECKPOINT
    model_adapter: str = "v2"
    inference_mode: str = "kpass"
    K: int = 4
    seed: int = 1234
    acomppcor_components: int = 3
    bandpass_low: float = 0.01
    bandpass_high: float = 0.15
    gaussian_fwhm_mm: float = 3.6

    def __post_init__(self) -> None:
        if self.window_length <= 0 or self.stride <= 0:
            raise ValueError("window_length and stride must be positive")
        if self.max_windows is not None and self.max_windows <= 0:
            raise ValueError("max_windows must be positive when provided")
        if self.inference_mode not in {"kpass", "single_masked", "unmasked"}:
            raise ValueError(f"Unsupported inference mode: {self.inference_mode}")
        if self.K < 2 and self.inference_mode == "kpass":
            raise ValueError("K must be at least 2 for kpass inference")
        if self.model_adapter not in {"v2", "v3"}:
            raise ValueError(f"Unsupported model adapter: {self.model_adapter}")
        if not 0.0 < self.bandpass_low < self.bandpass_high:
            raise ValueError("Bandpass frequencies must satisfy 0 < low < high")

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> "EvaluationConfig":
        values = {
            field.name: getattr(args, field.name)
            for field in fields(cls)
            if hasattr(args, field.name)
        }
        return cls(**values)

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--raw-root", type=Path, default=LOCAL_RAW_ROOT)
        parser.add_argument("--subject", default="subj08")
        parser.add_argument("--window-length", type=int, default=40)
        parser.add_argument("--stride", type=int, default=20)
        parser.add_argument("--max-windows", type=int, default=None)
        parser.add_argument("--floor-fraction", type=float, default=0.25)
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--checkpoint", type=Path, default=DEFAULT_V2_CHECKPOINT)
        parser.add_argument("--model-adapter", choices=("v2", "v3"), default="v2")
        parser.add_argument(
            "--inference-mode",
            choices=("kpass", "single_masked", "unmasked"),
            default="kpass",
        )
        parser.add_argument("--K", type=int, default=4)
        parser.add_argument("--seed", type=int, default=1234)
        parser.add_argument("--acomppcor-components", type=int, default=3)
        parser.add_argument("--bandpass-low", type=float, default=0.01)
        parser.add_argument("--bandpass-high", type=float, default=0.15)
        parser.add_argument("--gaussian-fwhm-mm", type=float, default=3.6)
