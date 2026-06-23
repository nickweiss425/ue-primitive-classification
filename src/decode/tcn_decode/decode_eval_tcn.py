#!/usr/bin/env python3
"""
evaluate the final full-sequence tcn decoded labels.

this reads the gap-merged decoded sequence and the extracted predicted segments,
then writes one json file with participant-level metrics and an across-fold
summary.
"""

import os
import argparse
import numpy as np
import json
from datetime import datetime


def labels_to_segments(t: np.ndarray, y: np.ndarray):
    """convert per-sample labels into temporal segments."""
    T = len(y)
    if T == 0:
        return []

    segs = []
    start_i = 0
    cur = int(y[0])

    for i in range(1, T):
        lab = int(y[i])
        if lab != cur:
            segs.append((int(cur), float(t[start_i]), float(t[i - 1])))
            start_i = i
            cur = lab

    segs.append((int(cur), float(t[start_i]), float(t[T - 1])))
    return segs


def counts_and_durations(segs, n_classes: int):
    """compute per-class segment counts and total durations."""
    counts = np.zeros(n_classes, dtype=np.int32)
    durs = np.zeros(n_classes, dtype=np.float32)

    for lab, t0, t1 in segs:
        if 0 <= int(lab) < n_classes:
            counts[int(lab)] += 1
            durs[int(lab)] += max(0.0, (t1 - t0))

    return counts, durs


def time_weighted_accuracy(y_true, y_pred, t):
    """
    compute time-weighted accuracy on the per-sample timeline.

    this uses the median dt as a uniform weight, so it behaves like sample
    accuracy when sampling is nearly constant.
    """
    if len(y_true) == 0 or len(y_pred) == 0:
        return np.nan
    if len(y_true) != len(y_pred):
        return np.nan

    dt = np.diff(t)
    if len(dt) == 0:
        return np.nan

    dt_med = float(np.median(dt))
    weights = np.full_like(y_true, dt_med, dtype=np.float32)
    correct = (y_true == y_pred).astype(np.float32)
    return float((correct * weights).sum() / weights.sum())


def relative_error(pred_vals, gt_vals):
    """
    compute per-class relative error and skip classes absent in ground truth.
    """
    pred_vals = np.asarray(pred_vals, dtype=np.float32)
    gt_vals = np.asarray(gt_vals, dtype=np.float32)

    out = np.full(pred_vals.shape, np.nan, dtype=np.float32)
    mask = gt_vals > 0
    out[mask] = np.abs(pred_vals[mask] - gt_vals[mask]) / gt_vals[mask]
    return out


def temporal_iou_per_class(y_true, y_pred, n_classes: int):
    """
    compute per-class temporal iou from the per-sample labels.

    classes absent from both ground truth and prediction return nan.
    """
    ious = np.full((n_classes,), np.nan, dtype=np.float32)

    for k in range(n_classes):
        gt_k = (y_true == k)
        pred_k = (y_pred == k)
        union = np.logical_or(gt_k, pred_k).sum()
        if union == 0:
            continue
        inter = np.logical_and(gt_k, pred_k).sum()
        ious[k] = float(inter / union)

    return ious


def sanitize_col(name: str) -> str:
    """make a class name safe to use as a json key."""
    return str(name).strip().replace(" ", "_")


def run_one(pid: str, args):
    """
    evaluate one participant and return its metric row.
    """
    # load predicted segments from the final post-processed labels
    seg_path = os.path.join(args.segment_root, pid, f"{args.out_tag}_segments.npz")
    pred = np.load(seg_path, allow_pickle=True)

    class_list = [str(x) for x in pred["class_list"].tolist()]
    pred_counts = pred["counts"].astype(np.int32)
    pred_durs = pred["durations"].astype(np.float32)

    # load final decoded labels and ground truth
    dec_path = os.path.join(args.decoded_root, pid, f"{args.out_tag}_gap_merged.npz")
    decoded = np.load(dec_path, allow_pickle=True)

    t = decoded["t"].astype(np.float32)
    y_true = decoded["y_true"].astype(np.int32)
    y_pred_dec = decoded["y_gap_merged"].astype(np.int32)

    # build ground-truth segments on the same timeline
    gt_segs = labels_to_segments(t, y_true)
    gt_counts, gt_durs = counts_and_durations(gt_segs, n_classes=len(class_list))

    # compute the decode metrics used in the thesis tables
    twa = time_weighted_accuracy(y_true, y_pred_dec, t)

    count_err = pred_counts - gt_counts
    dur_err = pred_durs - gt_durs

    rel_count_err = relative_error(pred_counts, gt_counts)
    rel_dur_err = relative_error(pred_durs, gt_durs)
    iou_per_class = temporal_iou_per_class(y_true, y_pred_dec, n_classes=len(class_list))

    macro_rel_count_err = float(np.nanmean(rel_count_err)) if rel_count_err.size else np.nan
    macro_rel_dur_err = float(np.nanmean(rel_dur_err)) if rel_dur_err.size else np.nan
    mean_iou = float(np.nanmean(iou_per_class)) if iou_per_class.size else np.nan

    row = {
        "pid": pid,
        "twa": float(twa) if not np.isnan(twa) else None,
        "rel_count_err": float(macro_rel_count_err) if not np.isnan(macro_rel_count_err) else None,
        "rel_dur_err": float(macro_rel_dur_err) if not np.isnan(macro_rel_dur_err) else None,
        "mean_iou": float(mean_iou) if not np.isnan(mean_iou) else None,
        # keep legacy fields so older result readers still work
        "mae_count": float(np.mean(np.abs(count_err))) if len(count_err) else None,
        "mae_dur_s": float(np.mean(np.abs(dur_err))) if len(dur_err) else None,
        "per_class": {}
    }

    for i, name in enumerate(class_list):
        col = sanitize_col(name)
        row["per_class"][col] = {
            "name": name,
            "gt_count": int(gt_counts[i]),
            "pred_count": int(pred_counts[i]),
            "count_err": int(count_err[i]),
            "rel_count_err": float(rel_count_err[i]) if not np.isnan(rel_count_err[i]) else None,
            "gt_dur_s": float(gt_durs[i]),
            "pred_dur_s": float(pred_durs[i]),
            "dur_err_s": float(dur_err[i]),
            "rel_dur_err": float(rel_dur_err[i]) if not np.isnan(rel_dur_err[i]) else None,
            "iou": float(iou_per_class[i]) if not np.isnan(iou_per_class[i]) else None,
        }

    return row, class_list


def list_pids_from_folds(folds_root):
    """collect participant ids from fold directories."""
    pids = []
    if not os.path.isdir(folds_root):
        return pids

    for name in sorted(os.listdir(folds_root)):
        if name.startswith("fold_"):
            pid = name.split("fold_", 1)[-1]
            if pid:
                pids.append(pid)

    return pids


def summarize_rows(rows: list[dict], class_list: list):
    """compute mean and std across participants for core metrics."""

    def arr_float(key):
        vals = []
        for r in rows:
            v = r.get(key)
            vals.append(np.nan if v is None else float(v))
        return np.array(vals, dtype=np.float32)

    summary = {}

    for k in ["twa", "rel_count_err", "rel_dur_err", "mean_iou", "mae_count", "mae_dur_s"]:
        a = arr_float(k)
        summary[k] = {
            "mean": float(np.nanmean(a)) if a.size > 0 else None,
            "std": float(np.nanstd(a)) if a.size > 0 else None,
        }

    per_class = {}
    for name in class_list:
        col = sanitize_col(name)

        count_errs = []
        rel_count_errs = []
        dur_errs = []
        rel_dur_errs = []
        ious = []

        for r in rows:
            p = r.get("per_class", {})
            if col in p:
                count_errs.append(float(p[col]["count_err"]))
                rel_count_errs.append(
                    np.nan if p[col]["rel_count_err"] is None else float(p[col]["rel_count_err"])
                )
                dur_errs.append(float(p[col]["dur_err_s"]))
                rel_dur_errs.append(
                    np.nan if p[col]["rel_dur_err"] is None else float(p[col]["rel_dur_err"])
                )
                ious.append(
                    np.nan if p[col]["iou"] is None else float(p[col]["iou"])
                )
            else:
                count_errs.append(np.nan)
                rel_count_errs.append(np.nan)
                dur_errs.append(np.nan)
                rel_dur_errs.append(np.nan)
                ious.append(np.nan)

        ce = np.array(count_errs, dtype=np.float32)
        rce = np.array(rel_count_errs, dtype=np.float32)
        de = np.array(dur_errs, dtype=np.float32)
        rde = np.array(rel_dur_errs, dtype=np.float32)
        io = np.array(ious, dtype=np.float32)

        per_class[col] = {
            "name": name,
            "count_err_mean": float(np.nanmean(ce)) if ce.size > 0 else None,
            "count_err_std": float(np.nanstd(ce)) if ce.size > 0 else None,
            "rel_count_err_mean": float(np.nanmean(rce)) if rce.size > 0 else None,
            "rel_count_err_std": float(np.nanstd(rce)) if rce.size > 0 else None,
            "dur_err_mean_s": float(np.nanmean(de)) if de.size > 0 else None,
            "dur_err_std_s": float(np.nanstd(de)) if de.size > 0 else None,
            "rel_dur_err_mean": float(np.nanmean(rde)) if rde.size > 0 else None,
            "rel_dur_err_std": float(np.nanstd(rde)) if rde.size > 0 else None,
            "iou_mean": float(np.nanmean(io)) if io.size > 0 else None,
            "iou_std": float(np.nanstd(io)) if io.size > 0 else None,
        }

    summary["per_class"] = per_class
    return summary


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--pid", default=None)
    ap.add_argument("--all_folds", action="store_true")
    ap.add_argument("--folds_root", default="../../../runs/full_sequence_folds/")

    ap.add_argument("--decoded_root", default="../../../decoded/noncausal_tcn_decoded/")
    ap.add_argument("--segment_root", default="../../../decoded/noncausal_tcn_decoded/")
    ap.add_argument("--out_tag", default="tcn")

    ap.add_argument("--out_json", default="../../../decoded/noncausal_tcn_decoded/metrics_results.json")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--print_per_pid", action="store_true")

    args = ap.parse_args()

    if not args.all_folds and not args.pid:
        raise SystemExit("Provide --pid or --all_folds")

    pids = [args.pid] if args.pid else []
    if args.all_folds:
        pids = list_pids_from_folds(args.folds_root)

    if args.overwrite and os.path.exists(args.out_json):
        os.remove(args.out_json)

    participants = {}
    rows_for_summary = []
    class_list_ref = None
    failed = []
    n_ok = 0

    for pid in pids:
        try:
            row, class_list = run_one(pid, args)

            if class_list_ref is None:
                class_list_ref = class_list

            participants[pid] = row
            rows_for_summary.append(row)
            n_ok += 1

            if args.print_per_pid:
                twa_str = f"{row['twa']:.4f}" if row["twa"] is not None else "nan"
                rce_str = f"{100.0 * row['rel_count_err']:.2f}%" if row["rel_count_err"] is not None else "nan"
                rde_str = f"{100.0 * row['rel_dur_err']:.2f}%" if row["rel_dur_err"] is not None else "nan"
                miou_str = f"{row['mean_iou']:.4f}" if row["mean_iou"] is not None else "nan"
                print(
                    f"[EVAL] pid={pid} | twa={twa_str} | "
                    f"rel_count_err={rce_str} | rel_dur_err={rde_str} | mean_iou={miou_str}"
                )

        except Exception as e:
            print(f"[ERROR] pid={pid}: {e}")
            participants[pid] = {"pid": pid, "error": str(e)}
            failed.append(pid)

    summary = None
    if rows_for_summary and class_list_ref:
        summary = summarize_rows(rows_for_summary, class_list_ref)

    out_struct = {
        "meta": {
            "generated_at_utc": datetime.utcnow().isoformat() + "Z",
            "n_requested": len(pids),
            "n_success": n_ok,
            "n_failed": len(failed),
            "failed_pids": failed,
        },
        "class_list": class_list_ref if class_list_ref is not None else [],
        "participants": participants,
        "summary": summary,
    }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_struct, f, indent=2)

    print(f"[DONE] Successfully evaluated {n_ok}/{len(pids)} participants.")
    print(f"[SAVED JSON] {args.out_json}")


if __name__ == "__main__":
    main()
