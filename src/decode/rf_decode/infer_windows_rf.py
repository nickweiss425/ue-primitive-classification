#!/usr/bin/env python3
"""
run windowed inference for the trained random forest models.

this uses the same window construction as the cnn pipeline, scales the windows
with the fold scaler by default, flattens each window, and saves per-window class
probabilities for the later decode steps.
"""

import os
import json
import argparse

import joblib
import numpy as np
import pandas as pd


TIME_COL = "Time (s)"
LABEL_COL = "Primitive"


def list_pids_from_folds(folds_root):
    """
    collect participant ids from fold directories.
    """
    pids = []
    for name in sorted(os.listdir(folds_root)):
        if name.startswith("fold_"):
            pid = name.split("fold_", 1)[-1]
            if pid:
                pids.append(pid)
    return pids


def make_windows(df, feature_cols, win, stride, drop_label="Unknown"):
    """
    build overlapping windows and keep the center label for each window.

    this mirrors the cnn window representation before flattening for rf.
    """
    X = df[feature_cols].to_numpy(np.float32)
    t = pd.to_numeric(df[TIME_COL], errors="coerce").to_numpy(np.float32)

    y = df[LABEL_COL].astype(str).str.strip().to_numpy() if LABEL_COL in df.columns else None

    X_list = []
    t_list = []
    y_list = []

    n = len(df)

    for start in range(0, n - win + 1, stride):
        center = start + win // 2

        if y is not None:
            center_label = str(y[center]).strip()
            if center_label == drop_label:
                continue
            y_list.append(center_label)

        X_list.append(X[start:start + win])
        t_list.append(float(t[center]))

    if len(X_list) == 0:
        C = X.shape[1]
        return (
            np.zeros((0, win, C), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.array([], dtype=object) if y is not None else None,
        )

    return (
        np.stack(X_list).astype(np.float32),
        np.array(t_list, dtype=np.float32),
        np.array(y_list, dtype=object) if y is not None else None,
    )


def y_to_int(y_str, class_list):
    """
    map class names to integer labels using the saved class order.

    labels that are not in class_list are kept as -1.
    """
    mapping = {str(c): i for i, c in enumerate(class_list)}
    y = np.full(len(y_str), -1, dtype=np.int32)

    for i, lab in enumerate(y_str):
        lab = str(lab).strip()
        if lab in mapping:
            y[i] = mapping[lab]

    return y


def flatten_windows(Xw):
    """
    flatten a window tensor into the 2d shape expected by rf.
    """
    if Xw.ndim == 3:
        return Xw.reshape(Xw.shape[0], -1)
    if Xw.ndim == 2:
        return Xw
    raise ValueError(f"Expected Xw to be 2D or 3D, got shape {Xw.shape}")


def align_predict_proba_to_class_list(clf, probs_model, n_classes):
    """
    align sklearn probability columns back to the saved class order.

    this protects against folds where a class might be missing from clf.classes_.
    """
    probs_model = np.asarray(probs_model, dtype=np.float32)

    if not hasattr(clf, "classes_"):
        raise ValueError("RF classifier does not have classes_; was it fitted?")

    classes = np.asarray(clf.classes_, dtype=np.int32)

    probs_full = np.zeros((probs_model.shape[0], n_classes), dtype=np.float32)

    for j, cls_idx in enumerate(classes):
        cls_idx = int(cls_idx)
        if 0 <= cls_idx < n_classes:
            probs_full[:, cls_idx] = probs_model[:, j]

    # fall back to uniform probabilities if a row has no assigned class mass
    row_sums = probs_full.sum(axis=1, keepdims=True)
    bad = row_sums.squeeze() <= 0
    if np.any(bad):
        probs_full[bad, :] = 1.0 / float(n_classes)
        row_sums = probs_full.sum(axis=1, keepdims=True)

    probs_full = probs_full / np.maximum(row_sums, 1e-12)
    return probs_full.astype(np.float32)


def run_one(pid, args):
    """
    run rf windowed inference for one participant.
    """
    # load the engineered full sequence for this participant
    engineered_csv = os.path.join(args.data_root, pid, "engineered.csv")
    df = pd.read_csv(engineered_csv)

    # load the fold metadata used to create the training windows
    fold_dir = os.path.join(args.folds_root, f"fold_{pid}")

    with open(os.path.join(fold_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols = meta["feature_cols"]
    emg_env_cols = meta.get("emg_env_cols", [])
    class_list = [str(x) for x in meta["class_list"]]
    win = int(meta["win_samples"])
    stride = int(meta["stride_samples"])

    # apply the same emg p95 scaling used when the fold arrays were created
    if emg_env_cols:
        p95_path = os.path.join(fold_dir, "p95_median_train.npy")
        if os.path.exists(p95_path):
            p95 = np.load(p95_path).astype(np.float32)
            df.loc[:, emg_env_cols] = df[emg_env_cols].to_numpy(np.float32) / p95
        else:
            print(f"[WARN] pid={pid} | emg_env_cols found but missing p95 file: {p95_path}")

    # rebuild the windowed inference set from the continuous file
    Xw_raw, t_center, y_center_str = make_windows(
        df,
        feature_cols,
        win,
        stride,
        drop_label=args.drop_label,
    )

    # match the scaled fold arrays that train_rf.py uses during training
    Xw = Xw_raw

    if args.use_scaler:
        scaler_path = os.path.join(fold_dir, "scaler.joblib")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"--use_scaler was passed but scaler not found: {scaler_path}")

        scaler = joblib.load(scaler_path)
        n, w, c = Xw.shape
        Xw = scaler.transform(Xw.reshape(-1, c)).reshape(n, w, c).astype(np.float32)

    # set up output and handle the empty-window case
    pid_out_dir = os.path.join(args.out_dir, pid)
    os.makedirs(pid_out_dir, exist_ok=True)

    out_npz = os.path.join(pid_out_dir, f"{args.out_tag}_window_probs_raw.npz")

    if Xw.shape[0] == 0:
        np.savez(
            out_npz,
            t_center=t_center,
            probs=np.zeros((0, len(class_list)), dtype=np.float32),
            y_pred=np.zeros((0,), dtype=np.int32),
            y_true=np.zeros((0,), dtype=np.int32),
            class_list=np.array(class_list, dtype=object),
            feature_cols=np.array(feature_cols, dtype=object),
            win=win,
            stride=stride,
        )

        print(f"[OK] pid={pid} | windows=0 | saved={out_npz}")
        return

    # load the random forest trained with this participant held out
    model_dir = os.path.join(
        args.models_root,
        args.model_dir_pattern.format(pid=pid),
    )
    model_path = os.path.join(model_dir, args.model_filename)

    clf = joblib.load(model_path)

    # flatten windows and run rf probability prediction
    Xw_flat = flatten_windows(Xw).astype(np.float32)

    if hasattr(clf, "predict_proba"):
        probs_model = clf.predict_proba(Xw_flat)
        probs = align_predict_proba_to_class_list(
            clf,
            probs_model,
            n_classes=len(class_list),
        )
    else:
        # fallback for classifiers that only expose predict
        y_hat = clf.predict(Xw_flat).astype(np.int32)
        probs = np.zeros((len(y_hat), len(class_list)), dtype=np.float32)
        valid = (y_hat >= 0) & (y_hat < len(class_list))
        probs[np.arange(len(y_hat))[valid], y_hat[valid]] = 1.0

    y_pred = np.argmax(probs, axis=1).astype(np.int32)

    # keep center labels when they are available for quick checks
    y_true = np.array([], dtype=np.int32)
    if y_center_str is not None:
        y_true = y_to_int(y_center_str, class_list)

    # save results in the same windowed format used by the cnn decode stages
    np.savez(
        out_npz,
        t_center=t_center,
        probs=probs,
        y_pred=y_pred,
        y_true=y_true,
        class_list=np.array(class_list, dtype=object),
        feature_cols=np.array(feature_cols, dtype=object),
        win=win,
        stride=stride,
    )

    print(
        f"[OK] pid={pid} | saved={out_npz} | windows={len(t_center)} | "
        f"Xw={Xw.shape} | Xw_flat={Xw_flat.shape} | probs={probs.shape} | "
        f"has_y_true={len(y_true) > 0}"
    )


def main():
    ap = argparse.ArgumentParser()

    # single-participant or batch mode
    ap.add_argument("--pid", default=None, help="Single participant ID, e.g., P40")
    ap.add_argument("--all_folds", action="store_true", help="Run inference for every fold_* directory")

    # data and fold locations
    ap.add_argument("--data_root", default="../../../data/")
    ap.add_argument("--folds_root", default="../../../runs/window_folds/")

    # trained model locations
    ap.add_argument("--models_root", default="../../../runs/training_results/rf_lopo/")
    ap.add_argument("--model_dir_pattern", default="rf_fold_{pid}")
    ap.add_argument("--model_filename", default="best.joblib")

    # decode output location
    ap.add_argument("--out_dir", default="../../../decoded/rf_decoded/")
    ap.add_argument("--out_tag", default="rf")

    # label handling
    ap.add_argument("--drop_label", default="Unknown")

    # preprocessing choice for rf inference
    scaler_group = ap.add_mutually_exclusive_group()
    scaler_group.add_argument(
        "--use_scaler",
        dest="use_scaler",
        action="store_true",
        help=(
            "Apply fold_dir/scaler.joblib to window features before flattening. "
            "This is the default because train_rf.py trains on scaled fold arrays."
        ),
    )
    scaler_group.add_argument(
        "--no_scaler",
        dest="use_scaler",
        action="store_false",
        help="Skip scaler.joblib before flattening windows. Use only for intentionally unscaled RF models.",
    )
    ap.set_defaults(use_scaler=True)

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
