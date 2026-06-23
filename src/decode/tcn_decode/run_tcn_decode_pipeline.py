#!/usr/bin/env python3
"""
run the full noncausal tcn decoding and evaluation pipeline.

runs, in order:
  1) infer_fullseq_tcn.py
  2) smooth_inferences_tcn.py
  3) hysteresis_tcn.py
  4) min_duration_filter_tcn.py
  5) gap_merge_tcn.py
  6) segment_primitives_tcn.py
  7) decode_eval_tcn.py

this wrapper keeps the per-participant npz files in one decode directory and
passes the main smoothing, hysteresis, duration, and gap settings through to the
individual scripts.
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
    "infer_fullseq_tcn.py",
    "smooth_inferences_tcn.py",
    "hysteresis_tcn.py",
    "min_duration_filter_tcn.py",
    "gap_merge_tcn.py",
    "segment_primitives_tcn.py",
    "decode_eval_tcn.py",
]


def default_script_dir() -> Path:
    """use the folder containing this wrapper as the default script folder."""
    return Path(__file__).resolve().parent


def resolve_scripts_dir(scripts_dir_arg: str | None) -> Path:
    """resolve the script folder used for all pipeline steps."""
    if scripts_dir_arg is None:
        return default_script_dir()
    return Path(scripts_dir_arg).resolve()


def validate_scripts(scripts_dir: Path) -> None:
    """check that every script used by this wrapper is present."""
    missing = [str(scripts_dir / name) for name in SCRIPT_ORDER if not (scripts_dir / name).exists()]
    if missing:
        msg = "Missing required scripts:\n  - " + "\n  - ".join(missing)
        msg += "\nUse --scripts_dir to point to the folder containing the TCN decode scripts."
        raise FileNotFoundError(msg)


def resolve_script(scripts_dir: Path, name: str) -> Path:
    """resolve one decode step script and fail early if it is missing."""
    path = scripts_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Required script not found: {path}")
    return path


def build_mode_args(args: argparse.Namespace) -> List[str]:
    """build the shared single-pid or all-folds arguments."""
    if args.all_folds:
        return ["--all_folds", "--folds_root", args.folds_root]
    if args.pid:
        return ["--pid", args.pid]
    raise ValueError("Provide either --pid or --all_folds.")


def parse_class_thresholds(spec: str) -> str:
    """trim the class-threshold argument before passing it to step scripts."""
    return spec.strip()


def run_cmd(cmd: List[str], dry_run: bool = False) -> None:
    """print and optionally run one pipeline command."""
    pretty = " ".join(shlex.quote(x) for x in cmd)
    print(f"\n[RUN] {pretty}")
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pid", type=str, default=None,
                      help="Single participant ID, e.g. P22")
    mode.add_argument("--all_folds", action="store_true",
                      help="Run the full pipeline for every fold_* under --folds_root")

    # utility options
    ap.add_argument("--scripts_dir", type=str, default=None,
                    help="Folder containing the TCN decode scripts. Defaults to the wrapper's folder.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Print commands without executing them")

    # shared input and output locations
    ap.add_argument("--data_root", type=str, default="../../../data/")
    ap.add_argument("--folds_root", type=str, default="../../../runs/full_sequence_folds/")
    ap.add_argument("--models_root", type=str,
                    default="../../../runs/training_results/tcn_fullseq_noncausal_lopo/")
    ap.add_argument("--decode_root", type=str,
                    default="../../../decoded/noncausal_tcn_decoded/",
                    help="Single shared directory where all per-pid decode .npz files live")

    # trained model naming
    ap.add_argument("--model_dir_pattern", type=str,
                    default="tcn_fullseq_noncausal_fold_{pid}")
    ap.add_argument("--model_filename", type=str, default="best.keras")

    # decode output naming
    ap.add_argument("--out_tag", type=str, default="tcn")

    # base decode hyperparameters
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="EMA smoothing alpha")
    ap.add_argument("--K", type=int, default=30,
                    help="Hysteresis persistence length")
    ap.add_argument("--p_switch", type=float, default=0.6,
                    help="Hysteresis confidence threshold for switching")

    # minimum-duration filtering
    ap.add_argument("--default_min_dur_s", type=float, default=0.0,
                    help="Default minimum allowed segment duration in seconds")
    ap.add_argument("--min_dur_thresholds_s", type=str, default="",
                    help='Optional class-specific overrides, e.g. "Reach=0.30,Reposition=0.45,Stabilize=0.20"')

    # gap merging
    ap.add_argument("--default_gap_dur_s", type=float, default=0.0,
                    help="Default maximum A-B-A gap duration in seconds to merge")
    ap.add_argument("--gap_thresholds_s", type=str, default="",
                    help='Optional class-specific overrides, e.g. "Idle=0.10,Reach=0.20,Reposition=0.20"')

    # evaluation output
    ap.add_argument("--metrics_json", type=str, default=None,
                    help="Optional explicit path for final metrics JSON. Defaults to <decode_root>/metrics_results.json")
    ap.add_argument("--print_per_pid", action="store_true")
    ap.add_argument("--print_segment_summary", action="store_true")
    ap.add_argument("--overwrite_metrics", action="store_true")

    args = ap.parse_args()

    scripts_dir = resolve_scripts_dir(args.scripts_dir)
    validate_scripts(scripts_dir)

    decode_root = os.path.abspath(args.decode_root)
    os.makedirs(decode_root, exist_ok=True)

    metrics_json = args.metrics_json
    if metrics_json is None:
        metrics_json = os.path.join(decode_root, "metrics_results.json")

    mode_args = build_mode_args(args)

    # step 1: full-sequence inference
    cmd1 = [
        sys.executable,
        str(resolve_script(scripts_dir, "infer_fullseq_tcn.py")),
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
        str(resolve_script(scripts_dir, "smooth_inferences_tcn.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--predictions_root", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
        "--alpha", str(args.alpha),
    ]

    # step 3: hysteresis decoding
    cmd3 = [
        sys.executable,
        str(resolve_script(scripts_dir, "hysteresis_tcn.py")),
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
        str(resolve_script(scripts_dir, "min_duration_filter_tcn.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--in_dir", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
        "--default_min_dur_s", str(args.default_min_dur_s),
    ]
    if args.min_dur_thresholds_s.strip():
        cmd4.extend(["--class_thresholds_s", parse_class_thresholds(args.min_dur_thresholds_s)])

    # step 5: gap merging
    cmd5 = [
        sys.executable,
        str(resolve_script(scripts_dir, "gap_merge_tcn.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--in_dir", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
        "--default_gap_dur_s", str(args.default_gap_dur_s),
    ]
    if args.gap_thresholds_s.strip():
        cmd5.extend(["--class_gap_thresholds_s", parse_class_thresholds(args.gap_thresholds_s)])

    # step 6: segment extraction
    cmd6 = [
        sys.executable,
        str(resolve_script(scripts_dir, "segment_primitives_tcn.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--in_dir", decode_root,
        "--out_dir", decode_root,
        "--out_tag", args.out_tag,
    ]
    if args.print_segment_summary:
        cmd6.append("--print_summary")

    # step 7: evaluation
    cmd7 = [
        sys.executable,
        str(resolve_script(scripts_dir, "decode_eval_tcn.py")),
        *mode_args,
        "--folds_root", args.folds_root,
        "--decoded_root", decode_root,
        "--segment_root", decode_root,
        "--out_tag", args.out_tag,
        "--out_json", metrics_json,
    ]
    if args.print_per_pid:
        cmd7.append("--print_per_pid")
    if args.overwrite_metrics:
        cmd7.append("--overwrite")

    for cmd in [cmd1, cmd2, cmd3, cmd4, cmd5, cmd6, cmd7]:
        run_cmd(cmd, dry_run=args.dry_run)

    print("\n[DONE] TCN decode pipeline finished.")
    print(f"[SCRIPTS DIR] {scripts_dir}")
    print(f"[DECODE ROOT] {decode_root}")
    print(f"[METRICS JSON] {metrics_json}")


if __name__ == "__main__":
    main()
