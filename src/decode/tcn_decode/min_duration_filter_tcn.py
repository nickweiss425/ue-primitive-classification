#!/usr/bin/env python3
"""
remove tcn decoded segments shorter than the chosen duration threshold.

short segments are merged into a neighboring class. this is optional because the
default threshold is zero unless thresholds are supplied.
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


def parse_class_thresholds(spec: str, class_list: list[str], default_s: float):
    """
    parse class-specific minimum-duration thresholds and align them to class_list.
    """
    out = {str(c): float(default_s) for c in class_list}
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
    """convert labels into half-open contiguous segments."""
    segs = []
    n = len(y)
    if n == 0:
        return segs
    start = 0
    cur = int(y[0])
    for i in range(1, n):
        lab = int(y[i])
        if lab != cur:
            segs.append({"label": cur, "start": start, "end": i})  # half-open segment
            start = i
            cur = lab
    segs.append({"label": cur, "start": start, "end": n})
    return segs


def choose_replacement_label(segs, idx: int):
    """
    choose the neighbor label used to replace a short segment.
    """
    left = segs[idx - 1] if idx > 0 else None
    right = segs[idx + 1] if idx < len(segs) - 1 else None

    if left is None and right is None:
        return segs[idx]["label"]
    if left is None:
        return right["label"]
    if right is None:
        return left["label"]
    if left["label"] == right["label"]:
        return left["label"]

    len_left = left["end"] - left["start"]
    len_right = right["end"] - right["start"]
    return left["label"] if len_left >= len_right else right["label"]


def apply_min_duration_filter(t: np.ndarray, y: np.ndarray, class_thresholds_s: np.ndarray):
    """iteratively replace decoded segments that are too short."""
    y_out = y.astype(np.int32).copy()
    if len(y_out) == 0:
        return y_out, 0

    changes = 0
    while True:
        segs = labels_to_segments(y_out)
        changed_this_pass = 0
        for idx, seg in enumerate(segs):
            lab = int(seg["label"])
            s, e = int(seg["start"]), int(seg["end"])
            dur_s = float(t[e - 1] - t[s]) if e - s >= 1 else 0.0
            min_dur_s = float(class_thresholds_s[lab]) if 0 <= lab < len(class_thresholds_s) else 0.0
            if dur_s < min_dur_s:
                repl = choose_replacement_label(segs, idx)
                if repl != lab:
                    y_out[s:e] = repl
                    changed_this_pass += 1
        changes += changed_this_pass
        if changed_this_pass == 0:
            break
    return y_out, changes


def run_one(pid: str, args):
    in_path = os.path.join(args.in_dir, pid, f"{args.out_tag}_hysteresis_decoded.npz")
    d = np.load(in_path, allow_pickle=True)

    t = d["t"].astype(np.float32)
    y_in = d["y_decoded"].astype(np.int32)
    class_list = [str(x) for x in d["class_list"].tolist()]

    thresholds_s = parse_class_thresholds(args.class_thresholds_s, class_list, args.default_min_dur_s)
    y_out, n_changes = apply_min_duration_filter(t, y_in, thresholds_s)

    out_dir = os.path.join(args.out_dir, pid)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.out_tag}_mindur_filtered.npz")

    np.savez(
        out_path,
        t=t,
        y_filtered=y_out,
        y_decoded_in=y_in,
        y_true=d["y_true"],
        probs_smooth=d["probs_smooth"],
        class_list=d["class_list"],
        alpha=d["alpha"],
        K=d["K"],
        p_switch=d["p_switch"],
        default_min_dur_s=float(args.default_min_dur_s),
        class_thresholds_s=thresholds_s,
        class_threshold_names=np.array(class_list, dtype=object),
        n_segment_changes=int(n_changes),
    )

    frac_changed = float(np.mean(y_out != y_in)) if len(y_in) else 0.0
    print(f"[OK] pid={pid} | saved={out_path} | frac_changed={frac_changed:.4f} | segment_changes={n_changes}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default=None)
    ap.add_argument("--all_folds", action="store_true")
    ap.add_argument("--folds_root", default="../../../runs/full_sequence_folds/")
    ap.add_argument("--in_dir", default="../../../decoded/noncausal_tcn_decoded/")
    ap.add_argument("--out_dir", default="../../../decoded/noncausal_tcn_decoded/")
    ap.add_argument("--out_tag", default="tcn")
    ap.add_argument("--default_min_dur_s", type=float, default=0.0,
                    help="Default minimum duration in seconds for all classes.")
    ap.add_argument("--class_thresholds_s", default="",
                    help="Optional overrides like 'Reach=0.30,Reposition=0.45,Stabilize=0.20'.")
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
