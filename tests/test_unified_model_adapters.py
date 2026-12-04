from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation.model_adapters import (
    V2SwinMAEAdapter,
    V3SwinMAEAdapter,
    checkpoint_training_tr,
)


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls: list[tuple[str, float, int]] = []

    def denoise_complementary(self, x, tr, K=4, generator=None):
        self.calls.append(("kpass", float(tr), K))
        dyn = x[:, 0:1]
        return {"clean": dyn + 1.0, "noise": dyn * 0.0 - 1.0}

    def denoise_single(self, x, tr, mask_ratio=None, generator=None):
        mode = "unmasked" if mask_ratio == 0.0 else "single_masked"
        self.calls.append((mode, float(tr), 1))
        dyn = x[:, 0:1]
        return {"clean": dyn + 2.0, "noise": dyn * 0.0 - 2.0}


@pytest.mark.parametrize("timepoints", [240, 480])
@pytest.mark.parametrize("K", [2, 4, 8])
def test_v2_adapter_reads_window_without_changing_timepoints(
    timepoints: int, K: int
) -> None:
    model = FakeModel()
    adapter = V2SwinMAEAdapter(
        Path("unused.ckpt"), model=model, training_tr=1.333
    )
    sample = np.zeros((6, 40, 2, 2, 2), dtype=np.float32)
    sample[0] = np.arange(40, dtype=np.float32)[:, None, None, None]

    result = adapter.denoise_window(sample, K=K, seed=timepoints)

    assert result["clean"].shape == (40, 2, 2, 2)
    assert result["noise"].shape == (40, 2, 2, 2)
    assert model.calls == [("kpass", 1.333, K)]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("single_masked", "single_masked"), ("unmasked", "unmasked")],
)
def test_v2_adapter_supports_ablation_modes(mode: str, expected: str) -> None:
    model = FakeModel()
    adapter = V2SwinMAEAdapter(
        Path("unused.ckpt"), model=model, training_tr=1.333
    )

    adapter.denoise_window(torch.zeros(1, 6, 40, 2, 2, 2), inference_mode=mode)

    assert model.calls[0][0] == expected


def test_checkpoint_tr_uses_hparams_provenance(tmp_path: Path) -> None:
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.touch()
    (tmp_path / "hparams.json").write_text(
        '{"args": {"tr": 1.333}, "dataset": {"tr_seconds": [1.333]}}',
        encoding="utf-8",
    )

    assert checkpoint_training_tr(checkpoint) == 1.333


def test_v3_is_pluggable_without_hardcoded_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "v3.ckpt"
    model = FakeModel()
    adapter = V3SwinMAEAdapter(
        checkpoint,
        model=model,
        training_tr=1.0,
    )

    result = adapter.denoise_window(np.zeros((6, 40, 2, 2, 2), dtype=np.float32))

    assert np.isfinite(result["clean"]).all()
    assert model.calls[0][1] == 1.0
