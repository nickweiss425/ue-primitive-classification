#!/usr/bin/env python3
"""
evaluate final rf windowed decoded labels on the original 300 hz timeline.

this expands window-center predictions back onto engineered.csv timestamps and
writes one json file with participant-level metrics and an across-fold summary.
"""

import os
import json
import argparse
from datetime import datetime

import numpy as np
import pandas as pd


TIME_COL = "Time (s)"
LABEL_COL = "Primitive"
UNKNOWN_LABEL = "Unknown"


def list_pids_from_folds(folds_root):
    """collect participant ids from fold directories."""
    pids = []
    for name in sorted(os.listdir(folds_root)):
        if name.startswith("fold_"):
            pid = name.split("fold_", 1)[-1]
            if pid:
                pids.append(pid)
    return pids


def sanitize_col(name):
    """make a class name safe to use as a json key."""
    return str(name).strip().replace(" ", "_")


def safe_float_or_none(x):
    """convert nan metric values to none for cleaner json output."""
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else x


def fmt_metric(x):
    """format optional metric values for console output."""
    return "nan" if x is None else f"{float(x):.4f}"


def labels_to_int(labels, class_list):
    """map primitive strings to integer labels, using -1 for unknown labels."""
    mapping = {str(c): i for i, c in enumerate(class_list)}
    y = np.full(len(labels), -1, dtype=np.int32)

    for i, lab in enumerate(labels):
        lab = str(lab).strip()
        if lab in mapping:
            y[i] = mapping[lab]
        else:
            y[i] = -1

    return y


def estimate_sample_dt(t):
    """
    estimate the raw sample interval on the evaluated 300 hz timeline.

    this lets segment durations include the final sample interval.
    """
    t = np.asarray(t, dtype=np.float32)
    t = t[np.isfinite(t)]

    if len(t) < 2:
        return 0.0

    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]

    if len(dt) == 0:
        return 0.0

    return float(np.median(dt))


def upsample_window_labels_to_raw_time(t_raw, t_center, y_window):
    """
    expand window-center labels to raw timestamps with midpoint boundaries.
    """
    t_raw = np.asarray(t_raw, dtype=np.float32)
    t_center = np.asarray(t_center, dtype=np.float32)
    y_window = np.asarray(y_window, dtype=np.int32)

    if len(t_center) == 0:
        return np.full(len(t_raw), -1, dtype=np.int32)

    if len(t_center) == 1:
        return np.full(len(t_raw), int(y_window[0]), dtype=np.int32)

    boundaries = (t_center[:-1] + t_center[1:]) / 2.0

    # find the window-center interval for each raw timestamp
    idx = np.searchsorted(boundaries, t_raw, side="right")
    idx = np.clip(idx, 0, len(y_window) - 1)

    return y_window[idx].astype(np.int32)


def labels_to_segments(t, y):
    """
    convert sample-level labels into segments, ignoring -1 labels.

    segment end times are the timestamps of the last included samples, so the
    caller adds one sample interval when computing durations.
    """
    t = np.asarray(t, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)

    keep = np.isfinite(t) & (y >= 0)
    t = t[keep]
    y = y[keep]

    if len(y) == 0:
        return []

    segs = []
    start_i = 0
    cur = int(y[0])

    for i in range(1, len(y)):
        lab = int(y[i])
        if lab != cur:
            segs.append((cur, float(t[start_i]), float(t[i - 1])))
            start_i = i
            cur = lab

    segs.append((cur, float(t[start_i]), float(t[-1])))
    return segs


def counts_and_durations(segs, n_classes, sample_dt_s):
    """
    count segments and sum per-class durations.

    one sample interval is added so a segment with n samples has duration close
    to n times the sample interval.
    """
    counts = np.zeros(n_classes, dtype=np.int32)
    durs = np.zeros(n_classes, dtype=np.float32)

    sample_dt_s = float(sample_dt_s)

    for lab, t0, t1 in segs:
        if 0 <= lab < n_classes:
            counts[lab] += 1
            durs[lab] += max(0.0, (float(t1) - float(t0)) + sample_dt_s)

    return counts, durs


def time_weighted_accuracy_300hz(y_true, y_pred, valid_mask):
    """compute accuracy on valid 300 hz samples."""
    valid = valid_mask & (y_true >= 0) & (y_pred >= 0)

    if not np.any(valid):
        return np.nan

    return float(np.mean(y_true[valid] == y_pred[valid]))


def class_iou(y_true, y_pred, n_classes, valid_mask):
    """compute per-class temporal iou on valid samples."""
    ious = np.full(n_classes, np.nan, dtype=np.float32)

    valid = valid_mask & (y_true >= 0) & (y_pred >= 0)
    yt = y_true[valid]
    yp = y_pred[valid]

    for k in range(n_classes):
        true_k = yt == k
        pred_k = yp == k
        union = np.sum(true_k | pred_k)
        if union > 0:
            inter = np.sum(true_k & pred_k)
            ious[k] = inter / union

    return ious


def macro_relative_error(pred_vals, gt_vals):
    """compute macro relative error, skipping classes absent in ground truth."""
    pred_vals = np.asarray(pred_vals, dtype=np.float32)
    gt_vals = np.asarray(gt_vals, dtype=np.float32)

    rel = np.full(gt_vals.shape, np.nan, dtype=np.float32)
    valid = gt_vals > 0
    rel[valid] = np.abs(pred_vals[valid] - gt_vals[valid]) / gt_vals[valid]

    return float(np.nanmean(rel)) if np.any(valid) else np.nan, rel


def run_one(pid, args):
    """evaluate one participant and return its metric row."""
    dec_path = os.path.join(
        args.decoded_root,
        pid,
        f"{args.out_tag}_window_gap_merged.npz"
    )

    d = np.load(dec_path, allow_pickle=True)

    t_center = d["t_center"].astype(np.float32)
    y_window = d["y_gap_merged"].astype(np.int32)
    class_list = [str(x) for x in d["class_list"].tolist()]
    n_classes = len(class_list)

    csv_path = os.path.join(args.data_root, pid, "engineered.csv")
    df = pd.read_csv(csv_path)

    t_raw = pd.to_numeric(df[TIME_COL], errors="coerce").to_numpy(np.float32)
    label_raw = df[LABEL_COL].astype(str).str.strip().to_numpy()

    y_true_raw = labels_to_int(label_raw, class_list)
    y_pred_raw = upsample_window_labels_to_raw_time(t_raw, t_center, y_window)

    valid_mask = np.isfinite(t_raw) & (label_raw != UNKNOWN_LABEL)

    # restrict evaluation to the time span covered by decoded windows
    if len(t_center) > 1:
        stride_est = float(np.median(np.diff(t_center)))
        t_min = float(t_center[0] - stride_est / 2.0)
        t_max = float(t_center[-1] + stride_est / 2.0)
        valid_mask = valid_mask & (t_raw >= t_min) & (t_raw <= t_max)

    twa = time_weighted_accuracy_300hz(y_true_raw, y_pred_raw, valid_mask)

    t_eval = t_raw[valid_mask]
    y_true_eval = y_true_raw[valid_mask]
    y_pred_eval = y_pred_raw[valid_mask]

    raw_dt_s = estimate_sample_dt(t_eval)

    gt_segs = labels_to_segments(t_eval, y_true_eval)
    pred_segs = labels_to_segments(t_eval, y_pred_eval)

    gt_counts, gt_durs = counts_and_durations(
        gt_segs,
        n_classes,
        sample_dt_s=raw_dt_s,
    )
    pred_counts, pred_durs = counts_and_durations(
        pred_segs,
        n_classes,
        sample_dt_s=raw_dt_s,
    )

    count_err = pred_counts - gt_counts
    dur_err = pred_durs - gt_durs

    mae_count = float(np.mean(np.abs(count_err))) if len(count_err) else np.nan
    mae_dur = float(np.mean(np.abs(dur_err))) if len(dur_err) else np.nan

    rel_count_err_macro, rel_count_err_per_class = macro_relative_error(pred_counts, gt_counts)
    rel_dur_err_macro, rel_dur_err_per_class = macro_relative_error(pred_durs, gt_durs)

    iou_per_class = class_iou(y_true_raw, y_pred_raw, n_classes, valid_mask)
    mean_iou = float(np.nanmean(iou_per_class)) if np.any(~np.isnan(iou_per_class)) else np.nan

    row = {
        "pid": pid,
        "eval_grid": "raw_engineered_csv_300hz",
        "n_raw_samples": int(len(t_raw)),
        "n_eval_samples": int(np.sum(valid_mask)),
        "n_window_predictions": int(len(t_center)),
        "raw_dt_s": float(raw_dt_s),
        "twa": safe_float_or_none(twa),
        "rel_count_err": safe_float_or_none(rel_count_err_macro),
        "rel_dur_err": safe_float_or_none(rel_dur_err_macro),
        "mean_iou": safe_float_or_none(mean_iou),
        "mae_count": safe_float_or_none(mae_count),
        "mae_dur_s": safe_float_or_none(mae_dur),
        "per_class": {},
    }

    for i, name in enumerate(class_list):
        col = sanitize_col(name)
        row["per_class"][col] = {
            "name": name,
            "gt_count": int(gt_counts[i]),
            "pred_count": int(pred_counts[i]),
            "count_err": int(count_err[i]),
            "rel_count_err": safe_float_or_none(rel_count_err_per_class[i]),
            "gt_dur_s": float(gt_durs[i]),
            "pred_dur_s": float(pred_durs[i]),
            "dur_err_s": float(dur_err[i]),
            "rel_dur_err": safe_float_or_none(rel_dur_err_per_class[i]),
            "iou": safe_float_or_none(iou_per_class[i]),
        }

    return row, class_list


def summarize_rows(rows, class_list):
    """summarize participant metric rows across folds."""
    def arr_float(key):
        vals = []
        for r in rows:
            v = r.get(key)
            vals.append(np.nan if v is None else float(v))
        return np.array(vals, dtype=np.float32)

    def mean_std(a, require_non_nan=False):
        if a.size == 0:
            return {"mean": None, "std": None}
        if require_non_nan and not np.any(~np.isnan(a)):
            return {"mean": None, "std": None}
        return {
            "mean": float(np.nanmean(a)),
            "std": float(np.nanstd(a)),
        }

    summary = {}

    for key in ["twa", "rel_count_err", "rel_dur_err", "mean_iou", "mae_count", "mae_dur_s"]:
        a = arr_float(key)
        summary[key] = mean_std(a, require_non_nan=True)

    per_class = {}

    for name in class_list:
        col = sanitize_col(name)

        count_errs = []
        rel_count_errs = []
        dur_errs = []
        rel_dur_errs = []
        ious = []

        for r in rows:
            pc = r.get("per_class", {}).get(col)
            if pc is None:
                count_errs.append(np.nan)
                rel_count_errs.append(np.nan)
                dur_errs.append(np.nan)
                rel_dur_errs.append(np.nan)
                ious.append(np.nan)
            else:
                count_errs.append(float(pc["count_err"]))
                rel_count_errs.append(np.nan if pc["rel_count_err"] is None else float(pc["rel_count_err"]))
                dur_errs.append(float(pc["dur_err_s"]))
                rel_dur_errs.append(np.nan if pc["rel_dur_err"] is None else float(pc["rel_dur_err"]))
                ious.append(np.nan if pc["iou"] is None else float(pc["iou"]))

        ce = np.array(count_errs, dtype=np.float32)
        rce = np.array(rel_count_errs, dtype=np.float32)
        de = np.array(dur_errs, dtype=np.float32)
        rde = np.array(rel_dur_errs, dtype=np.float32)
        iou = np.array(ious, dtype=np.float32)

        per_class[col] = {
            "name": name,
            "count_err_mean": float(np.nanmean(ce)) if ce.size else None,
            "count_err_std": float(np.nanstd(ce)) if ce.size else None,
            "rel_count_err_mean": float(np.nanmean(rce)) if np.any(~np.isnan(rce)) else None,
            "rel_count_err_std": float(np.nanstd(rce)) if np.any(~np.isnan(rce)) else None,
            "dur_err_mean_s": float(np.nanmean(de)) if de.size else None,
            "dur_err_std_s": float(np.nanstd(de)) if de.size else None,
            "rel_dur_err_mean": float(np.nanmean(rde)) if np.any(~np.isnan(rde)) else None,
            "rel_dur_err_std": float(np.nanstd(rde)) if np.any(~np.isnan(rde)) else None,
            "iou_mean": float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else None,
            "iou_std": float(np.nanstd(iou)) if np.any(~np.isnan(iou)) else None,
        }

    summary["per_class"] = per_class
    return summary


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--pid", default=None)
    ap.add_argument("--all_folds", action="store_true")
    ap.add_argument("--folds_root", required=True)

    ap.add_argument("--data_root", required=True)
    ap.add_argument("--decoded_root", required=True)
    ap.add_argument("--out_tag", required=True)
    ap.add_argument("--out_json", required=True)

    ap.add_argument("--print_per_pid", action="store_true")
    ap.add_argument("--overwrite", action="store_true")

    args = ap.parse_args()

    if not args.all_folds and not args.pid:
        raise SystemExit("Provide --pid or --all_folds")

    pids = [args.pid] if args.pid else list_pids_from_folds(args.folds_root)

    if args.overwrite and os.path.exists(args.out_json):
        os.remove(args.out_json)

    participants = {}
    rows = []
    class_list_ref = None
    failed = []

    for pid in pids:
        try:
            row, class_list = run_one(pid, args)

            if class_list_ref is None:
                class_list_ref = class_list

            participants[pid] = row
            rows.append(row)

            if args.print_per_pid:
                print(
                    f"[EVAL-300HZ] pid={pid} | "
                    f"twa={fmt_metric(row['twa'])} | "
                    f"rel_count_err={fmt_metric(row['rel_count_err'])} | "
                    f"rel_dur_err={fmt_metric(row['rel_dur_err'])} | "
                    f"mean_iou={fmt_metric(row['mean_iou'])}"
                )

        except Exception as e:
            print(f"[ERROR] pid={pid}: {e}")
            participants[pid] = {"pid": pid, "error": str(e)}
            failed.append(pid)

    summary = summarize_rows(rows, class_list_ref) if rows and class_list_ref else None

    out = {
        "meta": {
            "generated_at_utc": datetime.utcnow().isoformat() + "Z",
            "eval_grid": "raw_engineered_csv_300hz",
            "n_requested": len(pids),
            "n_success": len(rows),
            "n_failed": len(failed),
            "failed_pids": failed,
            "note": (
                "Windowed decoded labels were expanded from window centers to raw "
                "timestamps using nearest-neighbor midpoint assignment. Segment "
                "durations are computed as t_end - t_start + median_raw_dt so that "
                "a segment containing N raw samples has duration approximately N*dt."
            ),
        },
        "class_list": class_list_ref if class_list_ref else [],
        "participants": participants,
        "summary": summary,
    }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"[DONE] Successfully evaluated {len(rows)}/{len(pids)} participants.")
    print(f"[SAVED JSON] {args.out_json}")


if __name__ == "__main__":
    main()
