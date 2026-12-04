from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from evaluation.config import RUN_SPECS
from evaluation.design import activation_design, condition_design, trial_split_designs
from evaluation.events import activation_boxcars, condition_boxcars, load_events


@pytest.mark.parametrize("timepoints", [240, 480])
def test_missing_mat_uses_labelled_synthetic_fallback(tmp_path: Path, timepoints: int) -> None:
    spec = RUN_SPECS[0] if timepoints == 240 else RUN_SPECS[1]

    events = load_events(tmp_path, spec)
    design = activation_design(events)

    assert events.provenance == "synthetic_fallback"
    assert events.dm.shape[0] == timepoints
    assert design.matrix.shape[0] == timepoints
    assert np.isfinite(design.matrix).all()


def test_design_parses_official_visual_status_columns(tmp_path: Path) -> None:
    root = tmp_path / "experiments" / "nsdimagery"
    root.mkdir(parents=True)
    dm = np.zeros((240, 12), dtype=np.uint8)
    labels = [[letter, status] for status in ("1", "0") for letter in "EHLPRV"]
    dm[10:13] = np.eye(12, dtype=np.uint8)[0]
    savemat(root / "visA_dm.mat", {"dm": dm, "condit_list": np.asarray(labels, dtype=object)})

    events = load_events(tmp_path, RUN_SPECS[0])
    task = activation_boxcars(events)
    condition, names = condition_boxcars(events)

    assert events.provenance == "official_mat"
    assert task["task_vision"].sum() == 3
    assert names == list("EHLPRV")
    assert condition.shape == (240, 6)
    assert condition_design(events).matrix.shape[1] == 11


def test_attention_activation_separates_cues_and_detection(tmp_path: Path) -> None:
    events = load_events(tmp_path, RUN_SPECS[1])

    task = activation_boxcars(events)
    cue_design, det_design = task["task_att_cue"], task["task_att_det"]
    first, second = trial_split_designs(events)

    assert cue_design.any() and det_design.any()
    assert not np.any(cue_design[det_design > 0])
    assert first.matrix.shape == second.matrix.shape
