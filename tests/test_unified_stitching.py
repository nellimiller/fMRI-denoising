from __future__ import annotations

import numpy as np
import pytest

from evaluation.stitching import (
    remove_run_mean_and_trend,
    stitch_windows,
    window_starts,
)


@pytest.mark.parametrize("timepoints", [240, 480])
def test_window_schedule_covers_full_run_and_forces_tail(timepoints: int) -> None:
    starts = window_starts(timepoints, window_length=40, stride=27)

    assert starts[0] == 0
    assert starts[-1] == timepoints - 40
    assert all(start + 40 <= timepoints for start in starts)
    assert len(starts) == len(range(0, starts[-1] + 1, 27)) + 1 if starts[-1] % 27 else len(starts) == len(range(0, starts[-1] + 1, 27))


@pytest.mark.parametrize("timepoints", [240, 480])
def test_stitching_recovers_signal_without_edge_gaps(timepoints: int) -> None:
    brain = np.ones((2, 2, 2), dtype=bool)
    starts = window_starts(timepoints)
    signal = np.sin(2 * np.pi * 0.04 * np.arange(timepoints, dtype=np.float32))
    run = np.broadcast_to(signal, (*brain.shape, timepoints)).copy()
    windows = [run[..., start : start + 40] for start in starts]

    stitched = stitch_windows(windows, starts, timepoints, brain, detrend=False)

    assert stitched.shape == (*brain.shape, timepoints)
    assert np.allclose(stitched, run, atol=2e-5)
    assert np.isfinite(stitched).all()


def test_max_windows_uses_input_fill_for_uncovered_frames() -> None:
    brain = np.ones((2, 2, 2), dtype=bool)
    starts = window_starts(240, max_windows=1)
    run = np.ones((*brain.shape, 240), dtype=np.float32) * 7.0

    stitched = stitch_windows(
        [run[..., :40]],
        starts,
        240,
        brain,
        detrend=False,
        allow_incomplete=True,
        fill_values=run,
    )

    assert starts == [0]
    assert np.allclose(stitched, run)


def test_run_postprocessing_masks_and_detrends() -> None:
    brain = np.array([[[True]], [[False]]])
    t = np.arange(50, dtype=np.float32)
    psc = np.stack([np.broadcast_to(10.0 + 0.5 * t, (2, 1, 50))], axis=1)

    cleaned = remove_run_mean_and_trend(psc, brain)

    assert np.all(cleaned[~brain] == 0)
    assert np.max(np.abs(cleaned[brain].mean(axis=-1))) < 1e-5
