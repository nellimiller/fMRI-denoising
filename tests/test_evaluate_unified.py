from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np

import evaluate_unified
from evaluation.config import RUN_SPECS
from evaluation.psc import PSCTransform
from evaluation.run_io import RunData


def test_parser_accepts_one_run_smoke_configuration(tmp_path: Path) -> None:
    args = evaluate_unified.parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--runs",
            "1",
            "--methods",
            "noisy",
            "bandpass",
            "v2",
            "--v2-modes",
            "kpass",
            "single_masked",
            "unmasked",
            "--max-windows",
            "1",
        ]
    )

    assert args.runs == [1]
    assert args.max_windows == 1
    assert evaluate_unified._method_specs(args) == [
        ("noisy", "baseline", None),
        ("bandpass", "baseline", None),
        ("v2_kpass", "model", "kpass"),
        ("v2_single_masked", "model", "single_masked"),
        ("v2_unmasked", "model", "unmasked"),
    ]


def test_one_run_report_integration_with_synthetic_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    shape = (5, 5, 5)
    time = 240
    t = np.arange(time, dtype=np.float32)
    bold = 100 + np.broadcast_to(np.sin(2 * np.pi * 0.05 * t), (*shape, time))
    bold = np.asarray(bold, dtype=np.float32)
    brain = np.ones(shape, dtype=bool)
    gm = brain.copy()
    wm = np.zeros(shape, bool)
    wm[1:4, 1:4, 1:4] = True
    csf = np.zeros(shape, bool)
    csf[0, 0, 0] = True
    run = RunData(
        subject="subj08",
        spec=RUN_SPECS[0],
        path=tmp_path / "run.nii.gz",
        bold=bold,
        affine=np.eye(4),
        zooms=(1.8, 1.8, 1.8),
        tr=1.0,
        brain_mask=brain,
        visual_roi=brain,
        gm_mask=gm,
        wm_mask=wm,
        csf_mask=csf,
        wm_eroded=wm,
        csf_eroded=csf,
        psc=PSCTransform.fit(bold, brain),
    )
    monkeypatch.setattr(evaluate_unified, "load_run", lambda *args, **kwargs: run)
    output = tmp_path / "output"
    args = Namespace(
        raw_root=tmp_path,
        output_dir=output,
        subject="subj08",
        runs=[1],
        methods=["noisy"],
        checkpoint=tmp_path / "unused.ckpt",
        model_adapter="v2",
        v2_modes=["kpass"],
        K=4,
        seed=1,
        device="cpu",
        window_length=40,
        stride=20,
        floor_fraction=0.25,
        max_windows=None,
        no_native_export=False,
        nsd_betas=None,
    )

    summary = evaluate_unified.run_evaluation(args)

    assert summary["num_runs"] == 1
    assert summary["methods"] == ["noisy"]
    assert (output / "summary.json").is_file()
    assert (output / "metrics_by_run.csv").is_file()
    assert (output / "metrics_by_task_group.csv").is_file()
    assert (output / "metrics_by_method.csv").is_file()
    assert (output / "diagnostics.json").is_file()
    assert (output / "latex" / "section_5_4_baseline_rows.tex").is_file()
