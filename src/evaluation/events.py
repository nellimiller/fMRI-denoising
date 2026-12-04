"""NSD-Imagery event loading from the official 1 s boxcar design matrices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from .config import RUN_SPECS, RunSpec


@dataclass
class EventDesign:
    """Raw boxcars and provenance for one canonical NSD-Imagery run."""

    spec: RunSpec
    dm: np.ndarray
    labels: np.ndarray
    statuses: np.ndarray
    provenance: str
    source: Path | None

    @property
    def task_group(self) -> str:
        return self.spec.task_type[:3]


def _text(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return _text(value.reshape(-1)[0])
        return str(value)
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def condition_rows(values: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return target letters and status strings from MATLAB condition metadata."""
    rows = np.asarray(values, dtype=object)
    if rows.ndim == 1:
        rows = rows.reshape(-1, 1)
    rows = rows.squeeze() if rows.ndim > 2 else rows
    labels = np.asarray([_text(row[0]) for row in rows], dtype=str)
    statuses = np.asarray(
        [_text(row[1]) if len(row) > 1 else "" for row in rows], dtype=str
    )
    return labels, statuses


def _fallback(spec: RunSpec) -> EventDesign:
    if spec.task_type.startswith("att"):
        count = 18
        labels = np.tile(np.asarray(list("EHLPRV"), dtype=str), 3)
        statuses = np.asarray(["1"] * 6 + ["0"] * 6 + ["nan"] * 6)
        dm = np.zeros((spec.expected_volumes, count), dtype=np.float32)
        for column in range(count):
            offset = 20 if column < 12 else 4
            starts = np.arange(offset + column % 6, spec.expected_volumes - 3, 30)
            for start in starts[:8]:
                dm[start : start + 3, column] = 1
    elif spec.task_type.startswith("vis"):
        labels = np.tile(np.asarray(list("EHLPRV"), dtype=str), 2)
        statuses = np.asarray(["1"] * 6 + ["0"] * 6)
        dm = np.zeros((spec.expected_volumes, 12), dtype=np.float32)
        for column in range(12):
            starts = np.arange(8 + column, spec.expected_volumes - 3, 26)
            for start in starts[:8]:
                dm[start : start + 3, column] = 1
    else:
        labels = np.asarray(list("EHLPRV"), dtype=str)
        statuses = np.asarray([""] * 6)
        dm = np.zeros((spec.expected_volumes, 6), dtype=np.float32)
        for column in range(6):
            starts = np.arange(8 + column * 2, spec.expected_volumes - 3, 30)
            for start in starts[:8]:
                dm[start : start + 3, column] = 1
    return EventDesign(spec, dm, labels, statuses, "synthetic_fallback", None)


def load_events(
    raw_root: Path | str,
    spec: RunSpec,
    *,
    allow_fallback: bool = True,
) -> EventDesign:
    """Load ``{task_type}_dm.mat`` or an explicitly labelled synthetic fallback."""
    path = Path(raw_root) / "experiments" / "nsdimagery" / f"{spec.task_type}_dm.mat"
    if not path.is_file():
        if allow_fallback:
            return _fallback(spec)
        raise FileNotFoundError(f"Missing NSD-Imagery design matrix: {path}")
    payload = loadmat(path)
    if "dm" not in payload or "condit_list" not in payload:
        raise ValueError(f"{path} must contain dm and condit_list")
    dm = np.asarray(payload["dm"], dtype=np.float32)
    labels, statuses = condition_rows(payload["condit_list"])
    if dm.ndim != 2 or dm.shape[1] != len(labels):
        raise ValueError(
            f"Design/condition mismatch in {path}: {dm.shape} and {labels.shape}"
        )
    return EventDesign(spec, dm, labels, statuses, "official_mat", path)


def load_all_events(
    raw_root: Path | str, *, allow_fallback: bool = True
) -> list[EventDesign]:
    return [load_events(raw_root, spec, allow_fallback=allow_fallback) for spec in RUN_SPECS]


def activation_boxcars(events: EventDesign) -> dict[str, np.ndarray]:
    """Construct the task-stratified activation boxcars from official columns."""
    dm = events.dm.astype(np.float32)
    statuses = np.char.lower(events.statuses)
    if events.task_group == "vis":
        if dm.shape[1] != 12:
            raise ValueError(f"Visual run {events.spec.task_type} must have 12 conditions")
        return {"task_vision": dm.sum(axis=1)}
    if events.task_group == "img":
        if dm.shape[1] != 6:
            raise ValueError(f"Imagery run {events.spec.task_type} must have 6 conditions")
        return {"task_imagery": dm.sum(axis=1)}
    if events.task_group == "att":
        cue = np.asarray([status in {"nan", "nann", ""} for status in statuses])
        detection = ~cue
        if cue.sum() != 6 or detection.sum() != 12:
            raise ValueError(f"Attention run {events.spec.task_type} has invalid cue/detection labels")
        return {
            "task_att_cue": dm[:, cue].sum(axis=1),
            "task_att_det": dm[:, detection].sum(axis=1),
        }
    raise ValueError(f"Unknown task group: {events.task_group}")


def condition_boxcars(events: EventDesign) -> tuple[np.ndarray, list[str]]:
    """Group visual statuses and retain imagery conditions as six target regressors."""
    if events.task_group == "vis":
        names = [letter for letter in "EHLPRV" if letter in set(events.labels)]
        columns = [events.dm[:, events.labels == letter].sum(axis=1) for letter in names]
    elif events.task_group == "img":
        names = list(events.labels)
        columns = [events.dm[:, index] for index in range(events.dm.shape[1])]
    else:
        cue = np.asarray([status in {"nan", "nann", ""} for status in np.char.lower(events.statuses)])
        names = list(events.labels[cue])
        columns = [events.dm[:, index] for index in np.flatnonzero(cue)]
    return np.stack(columns, axis=1).astype(np.float32), names


def single_trial_boxcars(events: EventDesign) -> np.ndarray:
    """Split every target boxcar into alternating repeat-specific columns."""
    conditions, _ = condition_boxcars(events)
    trials: list[np.ndarray] = []
    for column in conditions.T:
        edges = np.flatnonzero(np.diff(np.r_[0, column > 0, 0]))
        starts, stops = edges[::2], edges[1::2]
        for start, stop in zip(starts, stops):
            trial = np.zeros_like(column)
            trial[start:stop] = 1
            trials.append(trial)
    return np.stack(trials, axis=1) if trials else np.empty((events.dm.shape[0], 0))
