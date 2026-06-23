#!/usr/bin/env python3
"""
merge short gaps in the full-sequence tcn decoded labels.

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


def parse_class_thresholds(spec: str, class_list: list[str], default_s: float):
    """parse class-specific gap thresholds and align them to class_list."""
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
            segs.append({"label": cur, "start": start, "end": i})
            start = i
            cur = lab
    segs.append({"label": cur, "start": start, "end": n})
    return segs


def apply_gap_merge(t: np.ndarray, y: np.ndarray, gap_thresholds_s: np.ndarray):
    """merge short a-b-a gaps until no more changes are possible."""
    y_out = y.astype(np.int32).copy()
    if len(y_out) == 0:
        return y_out, 0

    changes = 0
    while True:
        segs = labels_to_segments(y_out)
        changed_this_pass = 0
        for idx in range(1, len(segs) - 1):
            left = segs[idx - 1]
            mid = segs[idx]
            right = segs[idx + 1]
            if left["label"] != right["label"]:
                continue
            mid_lab = int(mid["label"])
            s, e = int(mid["start"]), int(mid["end"])
            gap_dur_s = float(t[e - 1] - t[s]) if e - s >= 1 else 0.0
            thr_s = float(gap_thresholds_s[mid_lab]) if 0 <= mid_lab < len(gap_thresholds_s) else 0.0
            if gap_dur_s <= thr_s:
                repl = int(left["label"])
                if repl != mid_lab:
                    y_out[s:e] = repl
                    changed_this_pass += 1
        changes += changed_this_pass
        if changed_this_pass == 0:
            break
    return y_out, changes


def run_one(pid: str, args):
    in_path = os.path.join(args.in_dir, pid, f"{args.out_tag}_mindur_filtered.npz")
    d = np.load(in_path, allow_pickle=True)

    t = d["t"].astype(np.float32)
    y_in = d["y_filtered"].astype(np.int32)
    class_list = [str(x) for x in d["class_list"].tolist()]

    thresholds_s = parse_class_thresholds(args.class_gap_thresholds_s, class_list, args.default_gap_dur_s)
    y_out, n_changes = apply_gap_merge(t, y_in, thresholds_s)

    out_dir = os.path.join(args.out_dir, pid)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.out_tag}_gap_merged.npz")

    np.savez(
        out_path,
        t=t,
        y_gap_merged=y_out,
        y_filtered_in=y_in,
        y_true=d["y_true"],
        probs_smooth=d["probs_smooth"],
        class_list=d["class_list"],
        alpha=d["alpha"],
        K=d["K"],
        p_switch=d["p_switch"],
        default_gap_dur_s=float(args.default_gap_dur_s),
        class_gap_thresholds_s=thresholds_s,
        class_gap_threshold_names=np.array(class_list, dtype=object),
        n_gap_merges=int(n_changes),
    )

    frac_changed = float(np.mean(y_out != y_in)) if len(y_in) else 0.0
    print(f"[OK] pid={pid} | saved={out_path} | frac_changed={frac_changed:.4f} | gap_merges={n_changes}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default=None)
    ap.add_argument("--all_folds", action="store_true")
    ap.add_argument("--folds_root", default="../../../runs/full_sequence_folds/")
    ap.add_argument("--in_dir", default="../../../decoded/noncausal_tcn_decoded/")
    ap.add_argument("--out_dir", default="../../../decoded/noncausal_tcn_decoded/")
    ap.add_argument("--out_tag", default="tcn")
    ap.add_argument("--default_gap_dur_s", type=float, default=0.0,
                    help="Default short-gap duration threshold in seconds for all classes.")
    ap.add_argument("--class_gap_thresholds_s", default="",
                    help="Optional overrides like 'Idle=0.20,Reach=0.10,Reposition=0.20'.")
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
