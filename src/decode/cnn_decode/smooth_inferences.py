"""
smooth the raw cnn window probabilities with an exponential moving average.

this is the second decode step after window inference. it keeps the same window
timeline but makes the probability sequence less jumpy before hysteresis.
"""

import os
import argparse
import numpy as np


def list_pids_from_folds(folds_root):
    """collect participant ids from fold directories."""
    pids = []
    for name in sorted(os.listdir(folds_root)):
        if name.startswith("fold_"):
            pid = name.split("fold_", 1)[-1]
            if pid:
                pids.append(pid)
    return pids


def ema_smooth(probs_raw, alpha):
    """apply ema smoothing along the window axis."""
    if probs_raw.shape[0] == 0:
        return np.zeros_like(probs_raw, dtype=np.float32)

    probs_raw = probs_raw.astype(np.float32)
    probs_smooth = np.zeros_like(probs_raw, dtype=np.float32)
    probs_smooth[0] = probs_raw[0]

    for i in range(1, probs_raw.shape[0]):
        probs_smooth[i] = alpha * probs_smooth[i - 1] + (1.0 - alpha) * probs_raw[i]

    return probs_smooth


def run_one(pid, args):
    # load the raw per-window probabilities
    pid_in_dir = os.path.join(args.predictions_root, pid)
    in_path = os.path.join(pid_in_dir, f"{args.out_tag}_window_probs_raw.npz")

    data = np.load(in_path, allow_pickle=True)
    raw_probs = data["probs"].astype(np.float32)

    # smooth the probability sequence before taking the next argmax
    smooth_probs = ema_smooth(raw_probs, args.alpha)

    # keep raw and smoothed argmax labels for quick sanity checks
    y_pred_raw = np.argmax(raw_probs, axis=1).astype(np.int32) if raw_probs.shape[0] else np.zeros((0,), dtype=np.int32)
    y_pred_smooth = np.argmax(smooth_probs, axis=1).astype(np.int32) if smooth_probs.shape[0] else np.zeros((0,), dtype=np.int32)

    # save the smoothed probabilities for hysteresis
    pid_out_dir = os.path.join(args.out_dir, pid)
    os.makedirs(pid_out_dir, exist_ok=True)
    out_path = os.path.join(pid_out_dir, f"{args.out_tag}_window_probs_ema.npz")

    np.savez(
        out_path,
        t_center=data["t_center"],
        probs_raw=raw_probs,
        probs_smooth=smooth_probs,
        y_pred_raw=y_pred_raw,
        y_pred_smooth=y_pred_smooth,
        class_list=data["class_list"],
        y_true=data["y_true"],
        win=data.get("win", None),
        stride=data.get("stride", None),
        alpha=args.alpha,
    )

    print(f"[OK] pid={pid} | saved={out_path} | windows={raw_probs.shape[0]}")


def main():
    ap = argparse.ArgumentParser()

    # single-participant or batch mode
    ap.add_argument("--pid", default=None, help="Single participant ID, e.g., P40")
    ap.add_argument("--all_folds", action="store_true", help="Run for every fold_* under folds_root")

    # fold root is only used to list pids in batch mode
    ap.add_argument("--folds_root", default="../../../runs/window_folds/")

    # input and output folders for this decode step
    ap.add_argument("--predictions_root", default="../../../decoded/cnn_decoded/")
    ap.add_argument("--out_dir", default="../../../decoded/cnn_decoded/")

    # shared output prefix and smoothing strength
    ap.add_argument("--out_tag", default="cnn", help="Matches inference out_tag (folder file prefix)")
    ap.add_argument("--alpha", type=float, default=0.35)

    args = ap.parse_args()

    if not args.all_folds and not args.pid:
        raise SystemExit("Provide --pid or --all_folds")

    pids = [args.pid] if args.pid else []
    if args.all_folds:
        pids = list_pids_from_folds(args.folds_root)

    n_ok = 0
    for pid in pids:
        try:
            run_one(pid, args)
            n_ok += 1
        except Exception as e:
            print(f"[ERROR] pid={pid}: {e}")

    print(f"[DONE] Successfully processed {n_ok}/{len(pids)} participants.")


if __name__ == "__main__":
    main()
