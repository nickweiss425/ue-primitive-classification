#!/usr/bin/env python3
"""
run_cnn_decode_pipeline_300hz.py

run the full windowed cnn decode pipeline with final evaluation on the original
300 hz engineered.csv timeline.

runs, in order:
  1) infer_windows.py
  2) smooth_inferences.py
  3) hysteresis.py
  4) min_duration_filter_cnn.py
  5) gap_merge_cnn.py
  6) decode_eval_300hz.py
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List


SCRIPT_ORDER = [
    "infer_windows.py",
    "smooth_inferences.py",
    "hysteresis.py",
    "min_duration_filter_cnn.py",
    "gap_merge_cnn.py",
    "decode_eval_300hz.py",
]


def default_script_dir() -> Path:
    """use the folder containing this wrapper as the default script folder."""
    return Path(__file__).resolve().parent


def resolve_script(scripts_dir: Path, name: str) -> Path:
    """resolve one decode step script and fail early if it is missing."""
    path = scripts_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Required script not found: {path}")
    return path


def validate_required_scripts(scripts_dir: Path) -> None:
    """check that every script used by this wrapper is present."""
    missing = [str(scripts_dir / name) for name in SCRIPT_ORDER if not (scripts_dir / name).exists()]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Missing required scripts:\n"
            f"  - {joined}\n"
            "Use --scripts_dir to point to the folder containing the decode scripts."
        )


def build_mode_args(args: argparse.Namespace) -> List[str]:
    """build the shared single-pid or all-folds arguments."""
    if args.all_folds:
        return ["--all_folds", "--folds_root", args.folds_root]
    if args.pid:
        return ["--pid", args.pid]
    raise ValueError("Provide either --pid or --all_folds.")


def run_cmd(cmd: List[str], dry_run: bool = False) -> None:
    """print and optionally run one pipeline command."""
    pretty = " ".join(shlex.quote(x) for x in cmd)
    print(f"\n[RUN] {pretty}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pid", type=str, default=None)
    mode.add_argument("--all_folds", action="store_true")

    ap.add_argument("--scripts_dir", type=str, default=None)

    ap.add_argument("--data_root", type=str, default="../../../data/")
    ap.add_argument("--folds_root", type=str, default="../../../runs/window_folds/")
    ap.add_argument("--models_root", type=str, default="../../../runs/training_results/cnn_lopo/")
    ap.add_argument("--decode_root", type=str, default="../../../decoded/cnn_decoded/")

    ap.add_argument("--model_dir_pattern", type=str, default="cnn_fold_{pid}")
    ap.add_argument("--model_filename", type=str, default="best.keras")

    ap.add_argument("--out_tag", type=str, default="cnn")

    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--p_switch", type=float, default=0.45)

    ap.add_argument("--default_min_dur_s", type=float, default=0.0)
    ap.add_argument("--min_dur_thresholds_s", type=str, default="")

    ap.add_argument("--default_gap_dur_s", type=float, default=0.0)
    ap.add_argument("--gap_thresholds_s", type=str, default="")

    ap.add_argument(
        "--metrics_json",
        type=str,
        default=None,
        help="Defaults to <decode_root>/metrics_results_300hz.json",
    )
    ap.add_argument("--print_per_pid", action="store_true")
    ap.add_argument("--overwrite_metrics", action="store_true")
    ap.add_argument("--dry_run", action="store_true")

    args = ap.parse_args()

    scripts_dir = Path(args.scripts_dir).resolve() if args.scripts_dir else default_script_dir()
    validate_required_scripts(scripts_dir)

    decode_root = os.path.abspath(args.decode_root)
    os.makedirs(decode_root, exist_ok=True)

    metrics_json = args.metrics_json
    if metrics_json is None:
        metrics_json = os.path.join(decode_root, "metrics_results_300hz.json")

    mode_args = build_mode_args(args)

    # step 1: windowed inference
    cmd1 = [
        sys.executable,
        str(resolve_script(scripts_dir, "infer_windows.py")),
        *mode_args,
        "--data_root", args.data_root,
        "--folds_root", args.folds_root,
        "--models_root", args.models_root,
        "--model_dir_pattern", args.model_dir_pattern,
        "--model_filename", args.model_filename,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
    ]

    # step 2: ema smoothing
    cmd2 = [
        sys.executable,
        str(resolve_script(scripts_dir, "smooth_inferences.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--predictions_root", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
        "--alpha", str(args.alpha),
    ]

    # step 3: hysteresis
    cmd3 = [
        sys.executable,
        str(resolve_script(scripts_dir, "hysteresis.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--in_dir", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
        "--K", str(args.K),
        "--p_switch", str(args.p_switch),
    ]

    # step 4: minimum-duration filtering
    cmd4 = [
        sys.executable,
        str(resolve_script(scripts_dir, "min_duration_filter_cnn.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--in_dir", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
        "--default_min_dur_s", str(args.default_min_dur_s),
    ]
    if args.min_dur_thresholds_s.strip():
        cmd4.extend(["--class_thresholds_s", args.min_dur_thresholds_s])

    # step 5: gap merge
    cmd5 = [
        sys.executable,
        str(resolve_script(scripts_dir, "gap_merge_cnn.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--in_dir", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
        "--default_gap_dur_s", str(args.default_gap_dur_s),
    ]
    if args.gap_thresholds_s.strip():
        cmd5.extend(["--class_gap_thresholds_s", args.gap_thresholds_s])

    # step 6: final 300 hz evaluation
    cmd6 = [
        sys.executable,
        str(resolve_script(scripts_dir, "decode_eval_300hz.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--data_root", args.data_root,
        "--decoded_root", decode_root,
        "--out_tag", args.out_tag,
        "--out_json", metrics_json,
    ]
    if args.print_per_pid:
        cmd6.append("--print_per_pid")
    if args.overwrite_metrics:
        cmd6.append("--overwrite")

    for cmd in [cmd1, cmd2, cmd3, cmd4, cmd5, cmd6]:
        run_cmd(cmd, dry_run=args.dry_run)

    print("\n[DONE] 300 Hz windowed decode pipeline finished.", flush=True)
    print(f"[DECODE ROOT] {decode_root}", flush=True)
    print(f"[METRICS JSON] {metrics_json}", flush=True)


if __name__ == "__main__":
    main()
