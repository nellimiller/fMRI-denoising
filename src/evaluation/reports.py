"""Strict machine-readable and thesis-ready unified evaluation reports."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


NUMERIC_PREFIXES = (
    "visual_",
    "functional_",
    "anatomical_",
    "condition_",
    "split_half_",
    "matched_",
    "silver_",
    "r2_",
    "clean_",
    "noise_",
    "resid_",
    "removed_",
    "gm_",
    "bold_",
    "high_",
    "low_",
    "active_",
)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np_integer):
        return int(value)
    if isinstance(value, np_floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


try:
    import numpy as np

    np_floating = np.floating
    np_integer = np.integer
except ImportError:  # pragma: no cover
    np_floating = float
    np_integer = int


def aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    output: list[dict[str, Any]] = []
    for group, members in sorted(grouped.items()):
        item = dict(zip(keys, group))
        item["num_runs"] = len(members)
        for column in sorted({key for row in members for key in row}):
            if column in keys or column in {"collapse_flags", "is_collapsed"}:
                continue
            values = [
                float(row[column])
                for row in members
                if isinstance(row.get(column), (int, float))
                and math.isfinite(float(row[column]))
            ]
            if values and column.startswith(NUMERIC_PREFIXES):
                item[column] = float(np.mean(values))
        item["is_collapsed"] = any(bool(row.get("is_collapsed")) for row in members)
        item["collapsed_runs"] = sum(bool(row.get("is_collapsed")) for row in members)
        output.append(item)
    return output


def write_csv(path: Path | str, rows: Iterable[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [json_safe(dict(row)) for row in rows]
    pd.DataFrame(records).to_csv(path, index=False, na_rep="NaN")
    return path


def write_json(path: Path | str, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), indent=2, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _latex_number(value: Any) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "---"
    return f"{float(value):.3f}"


def latex_rows(rows: list[dict[str, Any]]) -> str:
    lines = []
    for row in rows:
        method = str(row.get("method", "")).replace("_", r"\_")
        prefix = r"\textdagger " if row.get("is_collapsed") else ""
        lines.append(
            " & ".join(
                [
                    prefix + method,
                    _latex_number(row.get("r2_gm")),
                    _latex_number(row.get("visual_t_mean")),
                    _latex_number(row.get("functional_cnr")),
                    _latex_number(row.get("gm_tsnr")),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def write_latex_tables(output_root: Path | str, method_rows: list[dict[str, Any]]) -> None:
    output_root = Path(output_root) / "latex"
    output_root.mkdir(parents=True, exist_ok=True)
    model_rows = [
        row for row in method_rows if str(row.get("method", "")).startswith("v2_")
    ]
    baseline_rows = [
        row for row in method_rows if not str(row.get("method", "")).startswith("v2_")
    ]
    (output_root / "section_5_2_model_rows.tex").write_text(
        latex_rows(model_rows), encoding="utf-8"
    )
    (output_root / "section_5_4_baseline_rows.tex").write_text(
        latex_rows(baseline_rows), encoding="utf-8"
    )


def write_reports(
    output_root: Path | str,
    run_rows: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    by_task = aggregate(run_rows, ("task_group", "method"))
    by_method = aggregate(run_rows, ("method",))
    write_csv(output_root / "metrics_by_run.csv", run_rows)
    write_csv(output_root / "metrics_by_task_group.csv", by_task)
    write_csv(output_root / "metrics_by_method.csv", by_method)
    write_json(output_root / "diagnostics.json", diagnostics)
    summary = {
        "protocol": "NSD-Imagery",
        "subject": run_rows[0]["subject"] if run_rows else None,
        "num_runs": len({row["run"] for row in run_rows}),
        "methods": sorted({row["method"] for row in run_rows}),
        "by_task_group": by_task,
        "by_method": by_method,
        "collapsed_rows": sum(bool(row.get("is_collapsed")) for row in run_rows),
        "failed_methods": diagnostics.get("failed_methods", {}),
    }
    write_json(output_root / "summary.json", summary)
    write_latex_tables(output_root, by_method)
    return summary
