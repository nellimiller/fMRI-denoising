"""Unified NSD-Imagery benchmark CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    from .evaluation.baselines import apply_baseline
    from .evaluation.config import DEFAULT_V2_CHECKPOINT, LOCAL_RAW_ROOT
    from .evaluation.design import (
        activation_design,
        condition_design,
        glmsingle_design_with_nuisance,
        trial_split_designs,
    )
    from .evaluation.events import load_events
    from .evaluation.metrics_glm import (
        condition_map_reliability,
        fit_voxelwise_glm,
        glm_activation_metrics,
        matched_run_correlation,
        silver_standard_correlations,
        split_half_reliability,
    )
    from .evaluation.metrics_signal import compute_signal_metrics, tissue_time_courses
    from .evaluation.model_adapters import create_model_adapter, stitch_model_run
    from .evaluation.nifti_io import save_design, save_map_series, save_nifti
    from .evaluation.plotting import plot_glm_t_map, plot_psd, plot_tissue_traces
    from .evaluation.reports import write_reports
    from .evaluation.run_io import load_run
except ImportError:
    from evaluation.baselines import apply_baseline
    from evaluation.config import DEFAULT_V2_CHECKPOINT, LOCAL_RAW_ROOT
    from evaluation.design import (
        activation_design,
        condition_design,
        glmsingle_design_with_nuisance,
        trial_split_designs,
    )
    from evaluation.events import load_events
    from evaluation.metrics_glm import (
        condition_map_reliability,
        fit_voxelwise_glm,
        glm_activation_metrics,
        matched_run_correlation,
        silver_standard_correlations,
        split_half_reliability,
    )
    from evaluation.metrics_signal import compute_signal_metrics, tissue_time_courses
    from evaluation.model_adapters import create_model_adapter, stitch_model_run
    from evaluation.nifti_io import save_design, save_map_series, save_nifti
    from evaluation.plotting import plot_glm_t_map, plot_psd, plot_tissue_traces
    from evaluation.reports import write_reports
    from evaluation.run_io import load_run


METHODS = ("noisy", "acompcor", "bandpass", "gaussian", "v2")
V2_MODES = ("kpass", "single_masked", "unmasked")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=LOCAL_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject", default="subj08")
    parser.add_argument("--runs", type=int, nargs="+", default=list(range(1, 13)))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_V2_CHECKPOINT)
    parser.add_argument("--model-adapter", choices=("v2", "v3"), default="v2")
    parser.add_argument("--v2-modes", nargs="+", choices=V2_MODES, default=["kpass"])
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--window-length", type=int, default=40)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Smoke-test only: evaluate the first N model windows and fill uncovered frames.",
    )
    parser.add_argument("--floor-fraction", type=float, default=0.25)
    parser.add_argument("--no-native-export", action="store_true")
    parser.add_argument("--nsd-betas", type=Path)
    return parser.parse_args(argv)


def _method_specs(args: argparse.Namespace) -> list[tuple[str, str, str | None]]:
    specs = []
    for method in args.methods:
        if method == "v2":
            specs.extend((f"{args.model_adapter}_{mode}", "model", mode) for mode in args.v2_modes)
        else:
            specs.append((method, "baseline", None))
    return specs


def _paired_imagery_correlations(
    rows: list[dict[str, Any]],
    condition_betas: dict[tuple[str, str], np.ndarray],
) -> None:
    pairs = (("imgA_1", "imgA_2"), ("imgB_1", "imgB_2"), ("imgC_1", "imgC_2"))
    for row in rows:
        for first, second in pairs:
            if row["task_type"] != second:
                continue
            first_map = condition_betas.get((row["method"], first))
            second_map = condition_betas.get((row["method"], second))
            if first_map is not None and second_map is not None:
                row["matched_imagery_spatial_corr"] = matched_run_correlation(
                    first_map, second_map, np.asarray(row.pop("_visual_roi"))
                )
    for row in rows:
        row.pop("_visual_roi", None)


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if any(run < 1 or run > 12 for run in args.runs):
        raise ValueError("--runs must contain values from 1 through 12")
    if args.K < 2:
        raise ValueError("--K must be at least 2")
    max_windows = getattr(args, "max_windows", None)
    if max_windows is not None and max_windows <= 0:
        raise ValueError("--max-windows must be positive when provided")
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    specs = _method_specs(args)
    adapter = None
    adapter_error: str | None = None
    official_betas = (
        np.asanyarray(nib.load(str(args.nsd_betas)).dataobj, dtype=np.float32)
        if args.nsd_betas is not None
        else None
    )
    if official_betas is not None and official_betas.shape[-1] != 720:
        raise ValueError(f"--nsd-betas must have 720 volumes, got {official_betas.shape}")

    rows: list[dict[str, Any]] = []
    condition_betas: dict[tuple[str, str], np.ndarray] = {}
    diagnostics: dict[str, Any] = {
        "subject": args.subject,
        "requested_runs": args.runs,
        "max_windows": max_windows,
        "methods": [name for name, _, _ in specs],
        "design": {},
        "checkpoint_training_tr": None,
        "silver_reference": str(args.nsd_betas) if args.nsd_betas else None,
        "failed_methods": {},
    }
    silver_fits: dict[str, list[Any]] = {name: [] for name, _, _ in specs}

    for run_number in sorted(dict.fromkeys(args.runs)):
        run = load_run(
            args.raw_root,
            args.subject,
            run_number,
            floor_fraction=args.floor_fraction,
        )
        events = load_events(args.raw_root, run.spec)
        activation = activation_design(events, tr=run.tr)
        conditions = condition_design(events, tr=run.tr)
        diagnostics["design"][run.spec.run_id] = {
            "task_type": run.task_type,
            "provenance": events.provenance,
            "source": str(events.source) if events.source else None,
            "tr": run.tr,
            "volumes": run.timepoints,
            "activation_columns": list(activation.names),
            "condition_columns": list(conditions.names),
        }
        observed_psc = run.to_psc(args.floor_fraction).to_psc(run.bold)
        run_root = output_root / args.subject / run.spec.run_id
        save_design(run_root / "activation_X.csv", activation)
        save_design(run_root / "condition_X.csv", conditions)

        for method, kind, mode in specs:
            method_root = run_root / method
            if kind == "baseline":
                result = apply_baseline(
                    method,
                    run.bold,
                    run.brain_mask,
                    tr=run.tr,
                    voxel_zooms=run.zooms,
                    wm=run.wm_mask,
                    csf=run.csf_mask,
                )
                clean_psc = run.to_psc(args.floor_fraction).to_psc(result.clean)
                noise_psc = (
                    None
                    if method in {"bandpass", "gaussian"}
                    else observed_psc - clean_psc
                )
            else:
                if adapter is None and adapter_error is None:
                    try:
                        adapter = create_model_adapter(
                            args.model_adapter, args.checkpoint, device=args.device
                        )
                        diagnostics["checkpoint_training_tr"] = adapter.training_tr
                    except (EOFError, OSError, RuntimeError, ValueError) as exc:
                        adapter_error = f"{type(exc).__name__}: {exc}"
                        diagnostics["failed_methods"].update(
                            {
                                f"{args.model_adapter}_{candidate}": adapter_error
                                for candidate in args.v2_modes
                            }
                        )
                if adapter is None:
                    continue
                stitched = stitch_model_run(
                    adapter,
                    run,
                    window_length=args.window_length,
                    stride=args.stride,
                    K=args.K,
                    inference_mode=mode or "kpass",
                    seed=args.seed + run_number,
                    max_windows=max_windows,
                )
                clean_psc, noise_psc = stitched["clean"], stitched["noise"]

            save_nifti(method_root / "denoised_psc.nii.gz", clean_psc, run.affine)
            if not args.no_native_export:
                save_nifti(
                    method_root / "denoised_native.nii.gz",
                    run.to_psc().to_native_window(clean_psc),
                    run.affine,
                )

            activation_fit = fit_voxelwise_glm(
                clean_psc, activation.matrix, mask=run.brain_mask
            )
            condition_fit = fit_voxelwise_glm(
                clean_psc, conditions.matrix, mask=run.brain_mask
            )
            condition_maps = condition_fit.beta[: len(conditions.boxcars[0])]
            condition_betas[(method, run.task_type)] = condition_maps
            save_map_series(
                method_root, "activation_betas", activation_fit.beta, run.affine
            )
            save_map_series(
                method_root, "activation_t", activation_fit.t_map, run.affine
            )
            save_map_series(method_root, "condition_betas", condition_fit.beta, run.affine)
            save_map_series(method_root, "condition_t", condition_fit.t_map, run.affine)

            row: dict[str, Any] = {
                "subject": args.subject,
                "run": run.spec.run_id,
                "run_number": run_number,
                "task_type": run.task_type,
                "task_group": events.task_group,
                "method": method,
                "tr": run.tr,
                "volumes": run.timepoints,
            }
            row.update(
                glm_activation_metrics(
                    activation_fit,
                    run.visual_roi,
                    run.gm_mask,
                    run.wm_mask,
                    run.csf_mask,
                )
            )
            if events.task_group in {"vis", "img"}:
                halves = trial_split_designs(events, tr=run.tr)
                split_fits = [
                    fit_voxelwise_glm(clean_psc, half.matrix, mask=run.brain_mask)
                    for half in halves
                ]
                row["condition_beta_map_corr"] = condition_map_reliability(
                    condition_maps, run.visual_roi
                )
                row["split_half_trial_reliability"] = split_half_reliability(
                    split_fits[0], split_fits[1], run.visual_roi
                )
            row.update(
                compute_signal_metrics(
                    observed_psc,
                    clean_psc,
                    noise_psc,
                    run.gm_mask,
                    tr=run.tr,
                    wm_mask=run.wm_eroded,
                    csf_mask=run.csf_eroded,
                    visual_roi=run.visual_roi,
                    visual_t_map=activation_fit.t_map[0],
                    method=method,
                    denominator=run.to_psc().denominator,
                )
            )
            row["_visual_roi"] = run.visual_roi
            rows.append(row)

            plot_glm_t_map(
                activation_fit.t_map[0],
                method_root / "plots" / "activation_t_axial_sagittal.png",
                title=f"{args.subject} {run.task_type} {method}",
            )
            plot_psd(
                clean_psc,
                run.gm_mask,
                method_root / "plots" / "gm_psd.png",
                tr=run.tr,
            )
            plot_tissue_traces(
                tissue_time_courses(
                    clean_psc, run.gm_mask, run.wm_eroded, run.csf_eroded
                ),
                method_root / "plots" / "tissue_traces.png",
                tr=run.tr,
            )

            if official_betas is not None:
                glm_single_path = (
                    args.raw_root
                    / "experiments"
                    / "nsdimagery"
                    / "designmatrixGLMsingle.mat"
                )
                single_design = glmsingle_design_with_nuisance(
                    glm_single_path, run_number - 1, tr=run.tr
                )
                single_fit = fit_voxelwise_glm(
                    clean_psc, single_design.matrix, mask=run.brain_mask
                )
                silver_fits[method].append(single_fit)
                correlations = silver_standard_correlations(
                    silver_fits[method], official_betas, run.visual_roi
                )
                row["silver_standard_corr"] = (
                    float(np.nanmean(correlations))
                    if np.isfinite(correlations).any()
                    else float("nan")
                )

    _paired_imagery_correlations(rows, condition_betas)
    diagnostics["design_fallback_runs"] = [
        run_id
        for run_id, details in diagnostics["design"].items()
        if details["provenance"] == "synthetic_fallback"
    ]
    return write_reports(output_root, rows, diagnostics)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run_evaluation(args)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
