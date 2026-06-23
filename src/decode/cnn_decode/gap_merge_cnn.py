#!/usr/bin/env python3
"""
merge short gaps in the cnn window-level decoded sequence.

this looks for a-b-a patterns and replaces the short middle segment with the
surrounding label when it is below the chosen class-specific gap threshold.
"""

import os
import argparse
import numpy as np


def list_pids_from_folds(folds_root: str):
    """collect participant ids from fold directories."""
    pids = []
    for name in sorted(os.listdir(folds_root)):
        if name.startswith("fold_"):
            pid = name.split("fold_", 1)[-1]
            if pid:
                pids.append(pid)
    return pids


def parse_class_thresholds(spec: str, class_list: list[str], default_s: float) -> np.ndarray:
    """
    parse class-specific gap thresholds and align them to class_list.
    """
    out = {str(c): float(default_s) for c in class_list}
    spec = (spec or "").strip()
    if spec:
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Bad class threshold spec: {item}")
            k, v = item.split("=", 1)
            k = k.strip()
            if k not in out:
                raise ValueError(f"Unknown class in threshold spec: {k}")
            out[k] = float(v)
    return np.array([out[str(c)] for c in class_list], dtype=np.float32)


def labels_to_segments(y: np.ndarray):
    """
    convert window labels into inclusive contiguous segments.
    """
    T = len(y)
    if T == 0:
        return []

    segs = []
    start = 0
    cur = int(y[0])
    for i in range(1, T):
        lab = int(y[i])
        if lab != cur:
            segs.append({"label": cur, "start": start, "end": i - 1})
            start = i
            cur = lab
    segs.append({"label": cur, "start": start, "end": T - 1})
    return segs


def estimate_dt(t_center: np.ndarray) -> float:
    """estimate the typical spacing between window centers."""
    if len(t_center) < 2:
        return 0.0
    dt = np.diff(t_center.astype(np.float32))
    dt = dt[dt > 0]
    if len(dt) == 0:
        return 0.0
    return float(np.median(dt))


def segment_duration_s(seg, t_center: np.ndarray, dt_default: float) -> float:
    """
    estimate the duration of an inclusive window-label segment.

    single-window segments use the typical step size so one-window gaps can still
    be compared to the threshold.
    """
    if seg["end"] < seg["start"]:
        return 0.0
    if seg["end"] == seg["start"]:
        return dt_default
    return float(max(dt_default, t_center[seg["end"]] - t_center[seg["start"]]))


def apply_gap_merge(t_center: np.ndarray, y_in: np.ndarray, gap_thresholds_s: np.ndarray):
    """
    merge short a-b-a gaps until no more changes are possible.
    """
    y = np.asarray(y_in, dtype=np.int32).copy()
    if len(y) == 0:
        return y, 0

    dt_default = estimate_dt(t_center)
    changes = 0

    while True:
        segs = labels_to_segments(y)
        changed_this_pass = 0

        for idx in range(1, len(segs) - 1):
            left = segs[idx - 1]
            mid = segs[idx]
            right = segs[idx + 1]

            if left["label"] != right["label"]:
                continue

            mid_lab = int(mid["label"])
            gap_dur_s = segment_duration_s(mid, t_center, dt_default)
            thr_s = float(gap_thresholds_s[mid_lab]) if 0 <= mid_lab < len(gap_thresholds_s) else 0.0

            if gap_dur_s <= thr_s:
                repl = int(left["label"])
                if repl != mid_lab:
                    y[mid["start"]:mid["end"] + 1] = repl
                    changed_this_pass += 1

        changes += changed_this_pass
        if changed_this_pass == 0:
            break

    return y, changes


def run_one(pid, args):
    pid_in_dir = os.path.join(args.in_dir, pid)
    in_path = os.path.join(pid_in_dir, f"{args.out_tag}_window_mindur_filtered.npz")
    d = np.load(in_path, allow_pickle=True)

    t_center = d["t_center"].astype(np.float32)
    y_filtered = d["y_mindur_filtered"].astype(np.int32)
    class_list = [str(x) for x in d["class_list"].tolist()]

    thresholds_s = parse_class_thresholds(args.class_gap_thresholds_s, class_list, args.default_gap_dur_s)
    y_gap_merged, n_changes = apply_gap_merge(t_center, y_filtered, thresholds_s)

    pid_out_dir = os.path.join(args.out_dir, pid)
    os.makedirs(pid_out_dir, exist_ok=True)
    out_path = os.path.join(pid_out_dir, f"{args.out_tag}_window_gap_merged.npz")

    frac_changed = float(np.mean(y_gap_merged != y_filtered)) if len(y_filtered) else 0.0

    np.savez(
        out_path,
        t_center=t_center,
        y_decoded=d["y_decoded"],
        y_mindur_filtered=y_filtered,
        y_gap_merged=y_gap_merged,
        y_true=d["y_true"],
        class_list=d["class_list"],
        probs_smooth=d["probs_smooth"],
        y_pred_smooth=d["y_pred_smooth"],
        y_pred_raw=d["y_pred_raw"],
        alpha=d["alpha"],
        K=d["K"],
        p_switch=d["p_switch"],
        win=d.get("win", None),
        stride=d.get("stride", None),
        default_min_dur_s=d.get("default_min_dur_s", None),
        class_thresholds_s=d.get("class_thresholds_s", None),
        default_gap_dur_s=float(args.default_gap_dur_s),
        class_gap_thresholds_s=thresholds_s,
        class_gap_threshold_names=np.array(class_list, dtype=object),
        n_gap_merges=int(n_changes),
    )

    print(
        f"[OK] pid={pid} | saved={out_path} | windows={len(y_gap_merged)} "
        f"| frac_changed={frac_changed:.4f} | gap_merges={n_changes}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default=None, help="Single participant ID, e.g., P40")
    ap.add_argument("--all_folds", action="store_true", help="Run for every fold_* under folds_root")

    ap.add_argument("--folds_root", default="../../../runs/window_folds/")
    ap.add_argument("--in_dir", default="../../../decoded/cnn_decoded/")
    ap.add_argument("--out_dir", default="../../../decoded/cnn_decoded/")
    ap.add_argument("--out_tag", default="cnn")

    ap.add_argument("--default_gap_dur_s", type=float, default=0.0)
    ap.add_argument("--class_gap_thresholds_s", type=str, default="")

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
