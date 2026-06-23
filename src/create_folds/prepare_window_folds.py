#!/usr/bin/env python3
"""
build fixed-window leave-one-participant-out folds.

this script reads participant-level engineered.csv files, converts the
continuous time series into overlapping windows, and writes scaled numpy arrays
for train, validation, and test splits. the held-out participant is used as the
test split, and one participant from the remaining pool is used for validation.

emg envelope features are p95-scaled before windowing when they are included.
then a standard scaler is fit only on training windows and applied to all
splits. arrays are written with numpy memmaps so the fold builder can handle
large numbers of windows without holding everything in memory at once.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
from numpy.lib.format import open_memmap

TIME_COL = "Time (s)"
LABEL_COL = "Primitive"
PID_COL = "participant_id"


# ---------- io ----------
def list_pids(data_root):
    """return participant folders that already have engineered.csv files."""
    pids = []
    for d in sorted(os.listdir(data_root)):
        pdir = os.path.join(data_root, d)
        if not os.path.isdir(pdir):
            continue
        if os.path.exists(os.path.join(pdir, "engineered.csv")):
            pids.append(d)
    return pids


def load_engineered(data_root, pid):
    """load one participant's engineered csv and add the participant id column."""
    path = os.path.join(data_root, pid, "engineered.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing engineered.csv for {pid}: {path}")
    df = pd.read_csv(path)
    df[PID_COL] = pid
    return df


def estimate_fs(df):
    """estimate the sampling rate from the median positive time step."""
    t = pd.to_numeric(df[TIME_COL], errors="coerce").to_numpy(float)
    t = t[~np.isnan(t)]
    dt = np.diff(t)
    dt = dt[dt > 0]
    if len(dt) == 0:
        raise ValueError("Could not estimate sampling rate; no positive time differences found.")
    return float(1.0 / np.median(dt))


# ---------- feature selection ----------
def get_feature_cols(df, feature_set="all"):
    """select numeric feature columns for the requested feature set."""
    excl = {TIME_COL, LABEL_COL, PID_COL}
    cols = [c for c in df.columns if c not in excl]
    cols = [c for c in cols if np.issubdtype(df[c].dtype, np.number)]

    if feature_set == "all":
        return sorted(cols)

    # group engineered columns by sensor feature type
    accel_dyn = [c for c in cols if "_Accel" in c and c.endswith("_DYN") and "_AccelMag_DYN" not in c]
    accel_mag_dyn = [c for c in cols if c.endswith("_AccelMag_DYN")]
    accel_denoised = [c for c in cols if "_Accel" in c and c.endswith("_DENOISED") and "_AccelMag" not in c]

    gyro_denoised = [c for c in cols if "_Gyro" in c and c.endswith("_DENOISED") and "_GyroMag" not in c]
    gyro_dyn = [c for c in cols if "_Gyro" in c and c.endswith("_DYN") and "_GyroMag_DYN" not in c]
    gyro_mag_dyn = [c for c in cols if c.endswith("_GyroMag_DYN")]

    mag_cols = [
        c for c in cols
        if c.endswith("_MagX_DENOISED")
        or c.endswith("_MagY_DENOISED")
        or c.endswith("_MagZ_DENOISED")
        or c.endswith("_MagMag_DENOISED")
    ]

    emg_filtered = [c for c in cols if "_EMG" in c and c.endswith("_FILTERED")]
    emg_env = [c for c in cols if "_EMG" in c and c.endswith("_ENV")]

    if feature_set == "set_a":
        selected = accel_dyn + accel_mag_dyn + accel_denoised + gyro_denoised + gyro_dyn + gyro_mag_dyn + mag_cols
    elif feature_set == "set_b":
        selected = accel_dyn + accel_mag_dyn + accel_denoised + gyro_denoised + gyro_dyn + gyro_mag_dyn
    elif feature_set == "set_c":
        selected = accel_dyn + accel_mag_dyn + gyro_denoised + gyro_mag_dyn + mag_cols
    elif feature_set == "set_d":
        selected = accel_dyn + accel_mag_dyn + gyro_denoised + gyro_mag_dyn
    elif feature_set == "imu_only":
        selected = accel_dyn + accel_mag_dyn + accel_denoised + gyro_denoised + gyro_dyn + gyro_mag_dyn
    elif feature_set == "imu_emg":
        selected = accel_dyn + accel_mag_dyn + accel_denoised + gyro_denoised + gyro_dyn + gyro_mag_dyn + emg_filtered + emg_env
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    return sorted(selected)


def get_emg_env_cols(feature_cols):
    """return only the emg envelope columns from the selected features."""
    return [c for c in feature_cols if ("_EMG" in c and c.endswith("_ENV"))]


# ---------- windowing ----------
def get_window_label(y_window, mode="center", drop_label="Unknown", min_majority_frac=0.5):
    """
    choose the training label for one window.

    center mode uses the label at the middle sample. majority mode uses the
    most common non-drop label, but only if it covers enough of the full window.
    returning none means the window should be skipped.
    """
    if len(y_window) == 0:
        return None

    if mode == "center":
        center_lab = y_window[len(y_window) // 2]
        if center_lab == drop_label:
            return None
        return center_lab

    if mode == "majority":
        valid = y_window[y_window != drop_label]
        if len(valid) == 0:
            return None

        vals, counts = np.unique(valid, return_counts=True)
        best_idx = np.argmax(counts)
        best_lab = vals[best_idx]
        best_count = counts[best_idx]

        frac = best_count / len(y_window)
        if frac < min_majority_frac:
            return None

        return best_lab

    raise ValueError(f"Unknown label mode: {mode}")


def make_windows(
    df,
    feature_cols,
    win,
    stride,
    drop_label="Unknown",
    label_mode="center",
    min_majority_frac=0.5,
):
    """build all labeled windows for one dataframe in memory."""
    X = df[feature_cols].to_numpy(np.float32)
    y = df[LABEL_COL].astype(str).to_numpy()

    X_list, y_list = [], []
    n = len(df)
    for start in range(0, n - win + 1, stride):
        y_window = y[start:start + win]
        lab = get_window_label(
            y_window,
            mode=label_mode,
            drop_label=drop_label,
            min_majority_frac=min_majority_frac,
        )
        if lab is None:
            continue

        X_list.append(X[start:start + win])
        y_list.append(lab)

    if not X_list:
        return np.zeros((0, win, len(feature_cols)), np.float32), np.array([], dtype=object)

    return np.stack(X_list), np.array(y_list, dtype=object)


def iter_window_batches(
    df,
    feature_cols,
    win,
    stride,
    drop_label="Unknown",
    batch_windows=2048,
    label_mode="center",
    min_majority_frac=0.5,
):
    """
    yield batches of labeled windows from one participant dataframe.

    this is used during fold creation so scaling and writing can happen in
    chunks instead of building the entire split in ram first.
    """
    X = df[feature_cols].to_numpy(np.float32)
    y = df[LABEL_COL].astype(str).to_numpy()

    X_list, y_list = [], []
    n = len(df)

    for start in range(0, n - win + 1, stride):
        y_window = y[start:start + win]
        lab = get_window_label(
            y_window,
            mode=label_mode,
            drop_label=drop_label,
            min_majority_frac=min_majority_frac,
        )
        if lab is None:
            continue

        X_list.append(X[start:start + win])
        y_list.append(lab)

        if len(X_list) >= batch_windows:
            yield np.stack(X_list), np.array(y_list, dtype=object)
            X_list, y_list = [], []

    if X_list:
        yield np.stack(X_list), np.array(y_list, dtype=object)


def count_windows_for_pid(
    df,
    win,
    stride,
    drop_label="Unknown",
    label_mode="center",
    min_majority_frac=0.5,
):
    """count how many usable windows a participant will contribute."""
    y = df[LABEL_COL].astype(str).to_numpy()
    n = len(df)
    count = 0
    for start in range(0, n - win + 1, stride):
        y_window = y[start:start + win]
        lab = get_window_label(
            y_window,
            mode=label_mode,
            drop_label=drop_label,
            min_majority_frac=min_majority_frac,
        )
        if lab is not None:
            count += 1
    return count


# ---------- normalization ----------
def compute_p95_from_dfs(dfs, emg_env_cols, pids, drop_label="Unknown", min_p95=1e-6):
    """
    compute per-participant emg envelope p95 values from non-drop rows.

    returns a dict from participant id to a p95 vector, one value per emg
    envelope feature.
    """
    if len(emg_env_cols) == 0:
        return {}

    out = {}
    for pid in pids:
        df = dfs[pid]

        mask = df[LABEL_COL].astype(str).to_numpy() != drop_label
        if not np.any(mask):
            continue

        emg = df.loc[mask, emg_env_cols].to_numpy(np.float32)
        if emg.size == 0:
            continue

        p95 = np.percentile(emg, 95, axis=0)
        p95 = np.maximum(p95, min_p95).astype(np.float32)
        out[pid] = p95
    return out


def apply_p95_to_df(df, emg_env_cols, p95_vec):
    """return a copy of the dataframe with emg envelope columns p95-scaled."""
    df2 = df.copy()
    if len(emg_env_cols) == 0:
        return df2

    df2.loc[:, emg_env_cols] = df2.loc[:, emg_env_cols].to_numpy(np.float32) / p95_vec
    return df2


def fit_scaler_on_training_pids(
    dfs_p95,
    pid_list,
    feature_cols,
    win,
    stride,
    drop_label="Unknown",
    batch_windows=2048,
    label_mode="center",
    min_majority_frac=0.5,
):
    """
    fit the global standard scaler incrementally on training windows only.

    each window is flattened over time so the scaler learns one mean and scale
    per feature channel.
    """
    scaler = StandardScaler()
    seen_any = False

    for pid in pid_list:
        for Xb, _ in iter_window_batches(
            dfs_p95[pid],
            feature_cols,
            win,
            stride,
            drop_label=drop_label,
            batch_windows=batch_windows,
            label_mode=label_mode,
            min_majority_frac=min_majority_frac,
        ):
            flat = Xb.reshape(-1, Xb.shape[-1])
            scaler.partial_fit(flat)
            seen_any = True

    if not seen_any:
        raise RuntimeError("No training windows found for scaler fitting.")

    return scaler


def write_split_memmap(
    dfs_p95,
    pid_list,
    feature_cols,
    win,
    stride,
    scaler,
    class_list,
    x_path,
    y_path,
    drop_label="Unknown",
    batch_windows=2048,
    label_mode="center",
    min_majority_frac=0.5,
):
    """
    write one split directly to x and y .npy files.

    the function first counts the windows so the memmap has the right shape,
    then streams through batches, scales them, converts labels to ints, and
    writes them to disk.
    """
    total = sum(
        count_windows_for_pid(
            dfs_p95[pid],
            win,
            stride,
            drop_label=drop_label,
            label_mode=label_mode,
            min_majority_frac=min_majority_frac,
        )
        for pid in pid_list
    )

    C = len(feature_cols)
    X_mm = open_memmap(x_path, mode="w+", dtype=np.float32, shape=(total, win, C))
    y_mm = open_memmap(y_path, mode="w+", dtype=np.int32, shape=(total,))

    cursor = 0
    for pid in pid_list:
        for Xb, yb in iter_window_batches(
            dfs_p95[pid],
            feature_cols,
            win,
            stride,
            drop_label=drop_label,
            batch_windows=batch_windows,
            label_mode=label_mode,
            min_majority_frac=min_majority_frac,
        ):
            n_b = Xb.shape[0]
            flat = Xb.reshape(-1, C)
            flat_scaled = scaler.transform(flat)
            X_scaled = flat_scaled.reshape(n_b, win, C).astype(np.float32)
            y_int = y_to_int(yb, class_list)

            X_mm[cursor:cursor + n_b] = X_scaled
            y_mm[cursor:cursor + n_b] = y_int
            cursor += n_b

    del X_mm
    del y_mm
    return total


# ---------- labels ----------
def build_class_list(dfs):
    """build the class list from all participants, excluding unknown."""
    classes = set()
    for df in dfs.values():
        classes.update(df[LABEL_COL].astype(str).unique().tolist())
    classes.discard("Unknown")
    return sorted(classes)


def y_to_int(y, class_list):
    """map class-name labels to integer ids using the saved class order."""
    m = {c: i for i, c in enumerate(class_list)}
    return np.array([m[v] for v in y], dtype=np.int32)


# ---------- fold assembly ----------
def prepare_fold(
    data_root,
    out_root,
    held_out_pid,
    win_s=1.0,
    stride_s=0.05,
    feature_set="all",
    batch_windows=2048,
    label_mode="center",
    min_majority_frac=0.5,
):
    """create and save one windowed fold for a held-out participant."""
    pids = list_pids(data_root)
    if held_out_pid not in pids:
        raise ValueError(f"held_out_pid {held_out_pid} not found in dataset.")

    # load every participant so splits share the same feature and class setup
    dfs = {pid: load_engineered(data_root, pid) for pid in pids}

    # convert window and stride sizes from seconds to samples
    fs_used = float(np.median([estimate_fs(dfs[pid]) for pid in pids]))
    win = int(round(win_s * fs_used))
    stride = int(round(stride_s * fs_used))
    if win <= 0 or stride <= 0:
        raise ValueError(f"Invalid win/stride in samples: win={win}, stride={stride}")

    # choose the feature columns and class order used by this fold
    feature_cols = get_feature_cols(dfs[pids[0]], feature_set=feature_set)
    emg_env_cols = get_emg_env_cols(feature_cols)
    class_list = build_class_list(dfs)

    # make the lopo split and rotate one training participant into validation
    train_pids = [p for p in pids if p != held_out_pid]
    val_idx = pids.index(held_out_pid) % len(train_pids)
    val_pid = train_pids[val_idx]
    print(f"[INFO] Participant {val_pid} being used for validation for held out participant split {held_out_pid}")
    print(f"[INFO] Using feature set: {feature_set} ({len(feature_cols)} features)")
    print(f"[INFO] Window: {win_s:.3f}s ({win} samples), Stride: {stride_s:.3f}s ({stride} samples)")
    print(f"[INFO] Label mode: {label_mode}" + (f", min_majority_frac={min_majority_frac:.3f}" if label_mode == "majority" else ""))

    val_pids = [val_pid]
    train_for_model = [p for p in train_pids if p != val_pid]
    test_pids = [held_out_pid]

    # compute emg scaling before windowing
    p95_by_pid = compute_p95_from_dfs(dfs, emg_env_cols, train_pids, drop_label="Unknown")

    if len(emg_env_cols) > 0:
        train_pids_order = [pid for pid in train_pids if pid in p95_by_pid]
        if len(train_pids_order) == 0:
            raise RuntimeError("No training participants had any non-Unknown rows for EMG p95 computation.")

        p95_mat = np.stack([p95_by_pid[pid] for pid in train_pids_order], axis=0)
        p95_median = np.median(p95_mat, axis=0).astype(np.float32)

        def p95_for(pid):
            return p95_by_pid.get(pid, p95_median)

        dfs_p95 = {pid: apply_p95_to_df(dfs[pid], emg_env_cols, p95_for(pid)) for pid in pids}
        emg_norm_desc = "per-training-participant p95 computed from dfs excluding Unknown rows; held-out uses median(training p95)"
    else:
        train_pids_order = []
        p95_median = np.array([], dtype=np.float32)
        dfs_p95 = dfs
        emg_norm_desc = "none (no EMG envelope features in selected feature set)"

    # fit the standard scaler only on model-training participants
    scaler = fit_scaler_on_training_pids(
        dfs_p95=dfs_p95,
        pid_list=train_for_model,
        feature_cols=feature_cols,
        win=win,
        stride=stride,
        drop_label="Unknown",
        batch_windows=batch_windows,
        label_mode=label_mode,
        min_majority_frac=min_majority_frac,
    )

    # save all files for this fold in one folder
    fold_dir = os.path.join(out_root, f"fold_{held_out_pid}")
    os.makedirs(fold_dir, exist_ok=True)

    meta = {
        "held_out_pid": held_out_pid,
        "train_pids": train_for_model,
        "val_pids": val_pids,
        "test_pids": test_pids,
        "fs_used": fs_used,
        "win_s": win_s,
        "stride_s": stride_s,
        "win_samples": win,
        "stride_samples": stride,
        "feature_set": feature_set,
        "feature_cols": feature_cols,
        "emg_env_cols": emg_env_cols,
        "class_list": class_list,
        "batch_windows_for_fold_creation": batch_windows,
        "labeling": {
            "label_mode": label_mode,
            "min_majority_frac": min_majority_frac,
        },
        "normalization": {
            "emg_env": emg_norm_desc,
            "global": "StandardScaler fit incrementally on training windows after p95 scaling"
        }
    }
    with open(os.path.join(fold_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # save the emg p95 values used for this fold
    if len(train_pids_order) > 0:
        np.save(
            os.path.join(fold_dir, "p95_train_by_pid.npy"),
            np.stack([p95_by_pid[pid] for pid in train_pids_order], axis=0)
        )
    else:
        np.save(
            os.path.join(fold_dir, "p95_train_by_pid.npy"),
            np.empty((0, len(emg_env_cols)), dtype=np.float32)
        )

    with open(os.path.join(fold_dir, "train_pids_order.json"), "w") as f:
        json.dump(train_pids_order, f, indent=2)
    np.save(os.path.join(fold_dir, "p95_median_train.npy"), p95_median)

    # save the global scaler used after p95 scaling
    joblib.dump(scaler, os.path.join(fold_dir, "scaler.joblib"))

    # stream each split to disk as scaled numpy arrays
    n_train = write_split_memmap(
        dfs_p95=dfs_p95,
        pid_list=train_for_model,
        feature_cols=feature_cols,
        win=win,
        stride=stride,
        scaler=scaler,
        class_list=class_list,
        x_path=os.path.join(fold_dir, "X_train.npy"),
        y_path=os.path.join(fold_dir, "y_train.npy"),
        drop_label="Unknown",
        batch_windows=batch_windows,
        label_mode=label_mode,
        min_majority_frac=min_majority_frac,
    )

    n_val = write_split_memmap(
        dfs_p95=dfs_p95,
        pid_list=val_pids,
        feature_cols=feature_cols,
        win=win,
        stride=stride,
        scaler=scaler,
        class_list=class_list,
        x_path=os.path.join(fold_dir, "X_val.npy"),
        y_path=os.path.join(fold_dir, "y_val.npy"),
        drop_label="Unknown",
        batch_windows=batch_windows,
        label_mode=label_mode,
        min_majority_frac=min_majority_frac,
    )

    n_test = write_split_memmap(
        dfs_p95=dfs_p95,
        pid_list=test_pids,
        feature_cols=feature_cols,
        win=win,
        stride=stride,
        scaler=scaler,
        class_list=class_list,
        x_path=os.path.join(fold_dir, "X_test.npy"),
        y_path=os.path.join(fold_dir, "y_test.npy"),
        drop_label="Unknown",
        batch_windows=batch_windows,
        label_mode=label_mode,
        min_majority_frac=min_majority_frac,
    )

    print(
        f"[DONE] fold {held_out_pid}: "
        f"train_windows={n_train}, val_windows={n_val}, test_windows={n_test} "
        f"saved to {fold_dir}"
    )


def prepare_all_lopo(
    data_root,
    out_root,
    win_s=1.0,
    stride_s=0.10,
    skip_existing=True,
    feature_set="all",
    batch_windows=2048,
    label_mode="center",
    min_majority_frac=0.5,
):
    """create windowed folds for every participant in the data root."""
    pids = list_pids(data_root)
    print(f"[INFO] Found {len(pids)} participants: {pids}")

    for held_out_pid in pids:
        fold_dir = os.path.join(out_root, f"fold_{held_out_pid}")
        if skip_existing and os.path.exists(os.path.join(fold_dir, "meta.json")):
            print(f"[SKIP] fold {held_out_pid} already exists at {fold_dir}")
            continue

        prepare_fold(
            data_root=data_root,
            out_root=out_root,
            held_out_pid=held_out_pid,
            win_s=win_s,
            stride_s=stride_s,
            feature_set=feature_set,
            batch_windows=batch_windows,
            label_mode=label_mode,
            min_majority_frac=min_majority_frac,
        )


def main():
    """parse command line arguments and run one fold or all lopo folds."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_root", default="../../runs/window_folds/")

    # choose either one held-out participant or the full lopo run
    ap.add_argument("--held_out", default=None, help="Participant ID to hold out, e.g., P40")
    ap.add_argument("--all_lopo", action="store_true", help="Run LOPO over all participants")

    ap.add_argument("--win_s", type=float, default=1.5)
    ap.add_argument("--stride_s", type=float, default=0.10)
    ap.add_argument("--skip_existing", action="store_true", help="Skip folds that already exist")
    ap.add_argument(
        "--batch_windows",
        type=int,
        default=2048,
        help="Number of windows to process per chunk during scaler fitting / disk writing.",
    )

    ap.add_argument(
        "--feature_set",
        default="all",
        choices=["all", "set_a", "set_b", "set_c", "set_d", "imu_only", "imu_emg"],
        help=(
            "Feature set to use. "
            "set_a = all kinematics + magnetometer, "
            "set_b = all kinematics no magnetometer, "
            "set_c = reduced kinematics + magnetometer, "
            "set_d = reduced kinematics no magnetometer, "
            "imu_only = final IMU-only set (Set B), "
            "imu_emg = final IMU-only set + EMG"
        ),
    )

    ap.add_argument(
        "--label_mode",
        type=str,
        default="center",
        choices=["center", "majority"],
        help="How to assign a label to each window.",
    )
    ap.add_argument(
        "--min_majority_frac",
        type=float,
        default=0.5,
        help="For majority labeling, minimum fraction of the full window that the winning label must occupy.",
    )

    args = ap.parse_args()

    if args.all_lopo:
        prepare_all_lopo(
            data_root=args.data_root,
            out_root=args.out_root,
            win_s=args.win_s,
            stride_s=args.stride_s,
            skip_existing=args.skip_existing,
            feature_set=args.feature_set,
            batch_windows=args.batch_windows,
            label_mode=args.label_mode,
            min_majority_frac=args.min_majority_frac,
        )
    else:
        if args.held_out is None:
            raise SystemExit("Provide --held_out PXX or use --all_lopo")
        prepare_fold(
            data_root=args.data_root,
            out_root=args.out_root,
            held_out_pid=args.held_out,
            win_s=args.win_s,
            stride_s=args.stride_s,
            feature_set=args.feature_set,
            batch_windows=args.batch_windows,
            label_mode=args.label_mode,
            min_majority_frac=args.min_majority_frac,
        )


if __name__ == "__main__":
    main()
