#!/usr/bin/env python3
"""
build full-sequence leave-one-participant-out folds.

this script reads each participant's engineered.csv file and saves one variable
length sequence per participant. the sequence is not padded here, so the tcn
training scripts can load it as an object array and train with batch size 1.

unknown/station-change samples stay in the sequence, but they are given label
-1 and mask value 0 so the training loss can ignore them.

normalization is fit without using the held-out test participant. emg envelope
features are divided by a participant p95 value when possible, and the held-out
participant uses the median p95 from the training pool. after that, a standard
scaler is fit on all supervised training timesteps and applied to train, val,
and test sequences.
"""

import os, json, argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

TIME_COL  = "Time (s)"
LABEL_COL = "Primitive"
PID_COL   = "participant_id"

UNKNOWN_LABEL = "Unknown"
UNKNOWN_ID    = -1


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
    if len(t) < 3:
        return 0.0
    dt = np.diff(t)
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else 0.0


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


# ---------- labels ----------
def build_class_list(dfs):
    """build the class list from all participants, excluding the unknown label."""
    classes = set()
    for df in dfs.values():
        classes.update(df[LABEL_COL].astype(str).unique().tolist())
    classes.discard(UNKNOWN_LABEL)
    return sorted(classes)


def make_label_map(class_list):
    """map class names to integer ids using the saved class order."""
    return {c: i for i, c in enumerate(class_list)}


def labels_to_int_and_mask(label_str_arr, label_map):
    """
    convert string labels to integer labels plus a supervised mask.

    labels in the class map get their class id and mask 1. labels outside the
    map, mainly the unknown label, get unknown_id and mask 0.
    """
    T = len(label_str_arr)
    y_int = np.full((T,), UNKNOWN_ID, dtype=np.int32)
    mask = np.zeros((T,), dtype=np.float32)
    for i, s in enumerate(label_str_arr):
        if s in label_map:
            y_int[i] = label_map[s]
            mask[i] = 1.0
        else:
            y_int[i] = UNKNOWN_ID
            mask[i] = 0.0
    return y_int, mask


# ---------- normalization ----------
def compute_p95_from_dfs(dfs, emg_env_cols, pids, min_p95=1e-6):
    """
    compute per-participant emg envelope p95 values from non-unknown rows.

    returns a dict from participant id to a p95 vector, one value per emg
    envelope feature.
    """
    out = {}
    for pid in pids:
        df = dfs[pid]
        keep = df[LABEL_COL].astype(str).to_numpy() != UNKNOWN_LABEL
        if not np.any(keep):
            continue
        emg = df.loc[keep, emg_env_cols].to_numpy(np.float32)
        if emg.size == 0:
            continue
        p95 = np.percentile(emg, 95, axis=0)
        p95 = np.maximum(p95, min_p95).astype(np.float32)
        out[pid] = p95
    return out


def apply_p95_to_df(df, emg_env_cols, p95_vec):
    """return a copy of the dataframe with emg envelope columns p95-scaled."""
    df2 = df.copy()
    if len(emg_env_cols) > 0:
        df2.loc[:, emg_env_cols] = df2.loc[:, emg_env_cols].to_numpy(np.float32) / p95_vec
    return df2


def fit_scaler_on_training_seqs(X_train_list):
    """
    fit the global standard scaler on concatenated training timesteps.

    each item in the training list is one participant sequence with shape (t_i, c).
    """
    if len(X_train_list) == 0:
        raise RuntimeError("No training sequences provided to fit scaler.")
    flat = np.concatenate(X_train_list, axis=0)  # all training timesteps by feature
    scaler = StandardScaler()
    scaler.fit(flat)
    return scaler


def transform_seqs_with_scaler(X_list, scaler):
    """apply the fitted scaler to each variable-length sequence."""
    out = []
    for X in X_list:
        out.append(scaler.transform(X).astype(np.float32))
    return out


# ---------- sequence extraction ----------
def df_to_sequence(df, feature_cols, label_map):
    """
    turn one participant dataframe into x, y, and mask arrays.

    unknown samples are kept in x so time stays continuous, but their labels are
    set to -1 and their mask values are set to 0.
    """
    X = df[feature_cols].to_numpy(np.float32)  # full timeline by feature
    y_str = df[LABEL_COL].astype(str).to_numpy()
    y_int, mask = labels_to_int_and_mask(y_str, label_map)
    return X, y_int, mask


def save_object_array(path, seq_list):
    """
    save a list of variable-length numpy arrays as an object array.

    these files need pickle loading enabled when they are loaded later.
    """
    arr = np.empty((len(seq_list),), dtype=object)
    for i, x in enumerate(seq_list):
        arr[i] = x
    np.save(path, arr)


# ---------- fold assembly ----------
def prepare_fold(data_root, out_root, held_out_pid, feature_set="all"):
    """create and save one full-sequence fold for a held-out participant."""
    pids = list_pids(data_root)
    if held_out_pid not in pids:
        raise ValueError(f"held_out_pid {held_out_pid} not found. Available: {pids}")

    dfs = {pid: load_engineered(data_root, pid) for pid in pids}

    # estimate the typical sampling rate for metadata only
    fs_list = [estimate_fs(dfs[pid]) for pid in pids]
    fs_list = [f for f in fs_list if f > 0]
    fs_used = float(np.median(fs_list)) if len(fs_list) else None

    feature_cols = get_feature_cols(dfs[pids[0]], feature_set=feature_set)
    emg_env_cols = get_emg_env_cols(feature_cols)
    class_list = build_class_list(dfs)
    label_map = make_label_map(class_list)

    # make the lopo split and rotate one training participant into validation
    train_pids = [p for p in pids if p != held_out_pid]
    val_idx = pids.index(held_out_pid) % len(train_pids)
    val_pid = train_pids[val_idx]
    print(f"[INFO] Participant {val_pid} being used for validation for held out participant split {held_out_pid}")
    print(f"[INFO] Using feature set: {feature_set} ({len(feature_cols)} features)")

    val_pids = [val_pid]
    train_for_model = [p for p in train_pids if p != val_pid]
    test_pids = [held_out_pid]

    # compute emg scaling before extracting sequences
    p95_by_pid = compute_p95_from_dfs(dfs, emg_env_cols, train_pids)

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

    # extract one unpadded sequence per participant in each split
    def extract(pid_list):
        X_list, y_list, m_list, lens = [], [], [], []
        for pid in pid_list:
            X, y, m = df_to_sequence(dfs_p95[pid], feature_cols, label_map)
            X_list.append(X)
            y_list.append(y)
            m_list.append(m)
            lens.append(int(X.shape[0]))
        return X_list, y_list, m_list, np.array(lens, dtype=np.int32)

    X_train_list, y_train_list, m_train_list, lens_train = extract(train_for_model)
    X_val_list,   y_val_list,   m_val_list,   lens_val   = extract(val_pids)
    X_test_list,  y_test_list,  m_test_list,  lens_test  = extract(test_pids)

    # fit the standard scaler on model-training participants only
    scaler = fit_scaler_on_training_seqs(X_train_list)
    X_train_list = transform_seqs_with_scaler(X_train_list, scaler)
    X_val_list   = transform_seqs_with_scaler(X_val_list, scaler)
    X_test_list  = transform_seqs_with_scaler(X_test_list, scaler)

    # save all files for this fold in one folder
    fold_dir = os.path.join(out_root, f"fold_{held_out_pid}")
    os.makedirs(fold_dir, exist_ok=True)

    meta = {
        "held_out_pid": held_out_pid,
        "train_pids": train_for_model,
        "val_pids": val_pids,
        "test_pids": test_pids,
        "fs_used": fs_used,
        "feature_set": feature_set,
        "feature_cols": feature_cols,
        "emg_env_cols": emg_env_cols,
        "class_list": class_list,
        "unknown_label": UNKNOWN_LABEL,
        "unknown_id": UNKNOWN_ID,
        "note": "Full-sequence folds saved as object arrays (variable length). Intended for batch_size=1 training.",
        "normalization": {
            "emg_env": emg_norm_desc,
            "global": "StandardScaler fit on ALL training timesteps after p95 scaling (concatenated across training sequences)"
        },
        "mask_meaning": "mask==1 => supervised timestep; mask==0 => ignore (Unknown).",
        "counts": {
            "n_train_seqs": int(len(X_train_list)),
            "n_val_seqs": int(len(X_val_list)),
            "n_test_seqs": int(len(X_test_list)),
            "train_seq_lens": {
                "min": int(lens_train.min()) if len(lens_train) else 0,
                "max": int(lens_train.max()) if len(lens_train) else 0,
                "sum": int(lens_train.sum()) if len(lens_train) else 0
            },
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

    # save each split as object arrays plus sequence length files
    save_object_array(os.path.join(fold_dir, "X_train.npy"), X_train_list)
    save_object_array(os.path.join(fold_dir, "y_train.npy"), y_train_list)
    save_object_array(os.path.join(fold_dir, "mask_train.npy"), m_train_list)
    np.save(os.path.join(fold_dir, "seq_lens_train.npy"), lens_train)

    save_object_array(os.path.join(fold_dir, "X_val.npy"), X_val_list)
    save_object_array(os.path.join(fold_dir, "y_val.npy"), y_val_list)
    save_object_array(os.path.join(fold_dir, "mask_val.npy"), m_val_list)
    np.save(os.path.join(fold_dir, "seq_lens_val.npy"), lens_val)

    save_object_array(os.path.join(fold_dir, "X_test.npy"), X_test_list)
    save_object_array(os.path.join(fold_dir, "y_test.npy"), y_test_list)
    save_object_array(os.path.join(fold_dir, "mask_test.npy"), m_test_list)
    np.save(os.path.join(fold_dir, "seq_lens_test.npy"), lens_test)

    print(
        f"[DONE] full-seq fold {held_out_pid}: "
        f"train_seqs={len(X_train_list)}, val_seqs={len(X_val_list)}, test_seqs={len(X_test_list)} "
        f"saved to {fold_dir}"
    )


def prepare_all_lopo(data_root, out_root, skip_existing=True, feature_set="all"):
    """create full-sequence folds for every participant in the data root."""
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
            feature_set=feature_set,
        )


def main():
    """parse command line arguments and run one fold or all lopo folds."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_root", default="../../runs/full_sequence_folds")

    ap.add_argument("--held_out", default=None, help="Participant ID to hold out, e.g., P40")
    ap.add_argument("--all_lopo", action="store_true", help="Run LOPO over all participants")
    ap.add_argument("--skip_existing", action="store_true", help="Skip folds that already exist")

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
            "imu_only = final IMU-only set (Set A), "
            "imu_emg = final IMU-only set + EMG"
        ),
    )

    args = ap.parse_args()

    if args.all_lopo:
        prepare_all_lopo(
            data_root=args.data_root,
            out_root=args.out_root,
            skip_existing=args.skip_existing,
            feature_set=args.feature_set,
        )
    else:
        if args.held_out is None:
            raise SystemExit("Provide --held_out PXX or use --all_lopo")
        prepare_fold(
            data_root=args.data_root,
            out_root=args.out_root,
            held_out_pid=args.held_out,
            feature_set=args.feature_set,
        )


if __name__ == "__main__":
    main()
