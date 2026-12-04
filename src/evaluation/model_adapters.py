"""Inference adapters for frozen denoising checkpoints."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

try:
    from ..data.channels import BRAIN, CSF, DYN, GM, NUM_CHANNELS, STATIC, WM
except ImportError:
    from data.channels import BRAIN, CSF, DYN, GM, NUM_CHANNELS, STATIC, WM

if TYPE_CHECKING:
    from .run_io import RunData


class ModelAdapter(ABC):
    """Common interface for window-level PSC denoising adapters."""

    name: str
    training_tr: float

    @abstractmethod
    def denoise_window(
        self,
        sample: np.ndarray | torch.Tensor,
        *,
        K: int = 4,
        inference_mode: str = "kpass",
        seed: int = 0,
    ) -> dict[str, np.ndarray | torch.Tensor]:
        """Return ``clean`` and ``noise`` in the same channel convention as the input."""

    def __call__(self, sample: np.ndarray | torch.Tensor, **kwargs: Any):
        return self.denoise_window(sample, **kwargs)


def checkpoint_training_tr(checkpoint: Path | str) -> float:
    """Read the TR recorded by training, preferring ``hparams.json``."""
    checkpoint = Path(checkpoint)
    candidates = (checkpoint.parent / "hparams.json", checkpoint.parent.parent / "hparams.json")
    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for container in (payload.get("args", {}), payload.get("model_hparams", {}), payload.get("dataset", {})):
            if "tr" in container:
                return float(container["tr"])
            tr_seconds = container.get("tr_seconds")
            if tr_seconds:
                return float(tr_seconds[0])
        if "tr" in payload:
            return float(payload["tr"])
    try:
        checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Cannot determine training TR for checkpoint {checkpoint}") from exc
    hyperparameters = checkpoint_payload.get("hyper_parameters", {})
    if "tr" not in hyperparameters:
        raise ValueError(f"Checkpoint and hparams.json do not record a training TR: {checkpoint}")
    return float(hyperparameters["tr"])


class V2SwinMAEAdapter(ModelAdapter):
    """Adapter for the frozen V2 lightning checkpoint."""

    name = "v2"

    def __init__(
        self,
        checkpoint: Path | str,
        *,
        device: str | torch.device = "cpu",
        model: torch.nn.Module | None = None,
        training_tr: float | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.training_tr = (
            float(training_tr)
            if training_tr is not None
            else checkpoint_training_tr(self.checkpoint)
        )
        if model is None:
            from models.lightning_model import fMRIDenoisingLightning

            model = fMRIDenoisingLightning.load_from_checkpoint(
                str(self.checkpoint), map_location=self.device
            )
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def denoise_window(
        self,
        sample: np.ndarray | torch.Tensor,
        *,
        K: int = 4,
        inference_mode: str = "kpass",
        seed: int = 0,
    ) -> dict[str, np.ndarray | torch.Tensor]:
        numpy_input = isinstance(sample, np.ndarray)
        tensor = (
            torch.from_numpy(np.asarray(sample, dtype=np.float32).copy())
            if numpy_input
            else sample
        ).to(self.device)
        if tensor.ndim == 5:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 6:
            raise ValueError(f"Expected sample [C, T, X, Y, Z] or [B, C, T, X, Y, Z], got {tensor.shape}")
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        if inference_mode == "kpass":
            result = self.model.denoise_complementary(
                tensor, self.training_tr, K=K, generator=generator
            )
        elif inference_mode in {"single_masked", "unmasked"}:
            result = self.model.denoise_single(
                tensor,
                self.training_tr,
                mask_ratio=0.0 if inference_mode == "unmasked" else None,
                generator=generator,
            )
        else:
            raise ValueError(f"Unsupported inference mode: {inference_mode}")
        clean = result["clean"]
        noise = result["noise"]
        if numpy_input:
            return {
                "clean": clean[0, 0].cpu().numpy(),
                "noise": noise[0, 0].cpu().numpy(),
            }
        return {"clean": clean, "noise": noise}


V3Factory = Callable[[Path, str | torch.device], torch.nn.Module]
_V3_FACTORY: V3Factory | None = None


def register_v3_factory(factory: V3Factory) -> None:
    """Register a project-specific V3 loader without changing the shared harness."""
    global _V3_FACTORY
    _V3_FACTORY = factory


class V3SwinMAEAdapter(V2SwinMAEAdapter):
    """Plug-in V3 adapter sharing the stable window-level inference contract."""

    name = "v3"

    def __init__(
        self,
        checkpoint: Path | str,
        *,
        device: str | torch.device = "cpu",
        model: torch.nn.Module | None = None,
        model_factory: V3Factory | None = None,
        training_tr: float | None = None,
    ) -> None:
        factory = model_factory or _V3_FACTORY
        if model is None and factory is None:
            raise ValueError(
                "V3 requires a model_factory/registered V3 factory or an explicit model"
            )
        if model is not None:
            loaded = model
        else:
            assert factory is not None
            loaded = factory(Path(checkpoint), torch.device(device))
        super().__init__(
            checkpoint,
            device=device,
            model=loaded,
            training_tr=training_tr if training_tr is not None else checkpoint_training_tr(checkpoint),
        )


def create_model_adapter(
    name: str,
    checkpoint: Path | str,
    *,
    device: str | torch.device = "cpu",
    model: torch.nn.Module | None = None,
    model_factory: V3Factory | None = None,
) -> ModelAdapter:
    if name == "v2":
        return V2SwinMAEAdapter(checkpoint, device=device, model=model)
    if name == "v3":
        return V3SwinMAEAdapter(
            checkpoint, device=device, model=model, model_factory=model_factory
        )
    raise ValueError(f"Unsupported model adapter: {name}")


def build_model_window(
    run: "RunData", start: int, window_length: int = 40
) -> np.ndarray:
    """Build the frozen model's six-channel ``[C, T, X, Y, Z]`` input."""
    stop = start + window_length
    if start < 0 or stop > run.timepoints:
        raise ValueError(f"Window [{start}, {stop}) lies outside run with {run.timepoints} volumes")
    transform = run.to_psc()
    dynamic, static = transform.transform_window(run.bold[..., start:stop], start)
    sample = np.zeros((NUM_CHANNELS, window_length, *run.brain_mask.shape), dtype=np.float32)
    sample[DYN] = dynamic.transpose(3, 0, 1, 2)
    sample[STATIC] = static[None]
    for channel, mask in (
        (GM, run.gm_mask),
        (WM, run.wm_mask),
        (CSF, run.csf_mask),
        (BRAIN, run.brain_mask),
    ):
        sample[channel] = mask[None].astype(np.float32)
    return sample


def stitch_model_run(
    adapter: ModelAdapter,
    run: "RunData",
    *,
    window_length: int = 40,
    stride: int = 20,
    K: int = 4,
    inference_mode: str = "kpass",
    seed: int = 0,
    max_windows: int | None = None,
) -> dict[str, np.ndarray]:
    """Denoise every model window and stitch clean/noise into PSC run space."""
    from .stitching import stitch_windows, window_starts

    starts = window_starts(
        run.timepoints, window_length, stride, max_windows=max_windows
    )
    clean_windows: list[np.ndarray] = []
    noise_windows: list[np.ndarray] = []
    for index, start in enumerate(starts):
        result = adapter.denoise_window(
            build_model_window(run, start, window_length),
            K=K,
            inference_mode=inference_mode,
            seed=seed + index,
        )
        clean_windows.append(np.asarray(result["clean"]).transpose(1, 2, 3, 0))
        noise_windows.append(np.asarray(result["noise"]).transpose(1, 2, 3, 0))
    common = {
        "timepoints": run.timepoints,
        "brain": run.brain_mask,
        "window_length": window_length,
    }
    return {
        "clean": stitch_windows(
            clean_windows,
            starts,
            **common,
            allow_incomplete=max_windows is not None,
            fill_values=run.to_psc().to_psc(run.bold),
        ),
        "noise": stitch_windows(
            noise_windows,
            starts,
            **common,
            allow_incomplete=max_windows is not None,
            fill_values=np.zeros((*run.brain_mask.shape, run.timepoints), dtype=np.float32),
        ),
    }
