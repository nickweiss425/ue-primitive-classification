"""
build engineered signal features from the labeled continuous sensor file.

this adds filtered emg envelopes, denoised and dynamic imu channels, magnitude
features, and participant metadata for later fold creation.
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, filtfilt, iirnotch

def estimate_fs_from_time(df, time_col="Time (s)"):
    """estimate sampling rate from the time column."""
    t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(float)
    t = t[~np.isnan(t)]
    dt = np.diff(t)
    dt = dt[dt > 0]
    if len(dt) == 0:
        raise ValueError("Cannot estimate sampling rate.")
    return float(1.0 / np.median(dt))


def dropout_report(df, time_col="Time (s)"):
    """summarize time gaps in the sampled data."""
    t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(float)
    t = t[~np.isnan(t)]
    dt = np.diff(t)
    dt = dt[dt > 0]
    med = np.median(dt)
    return {
        "median_dt": med,
        "p95_dt": np.percentile(dt, 95),
        "gap_frac_gt2x": np.mean(dt > 2 * med),
    }


def interpolate_small_gaps(series, limit=10):
    """linearly interpolate short missing runs in one signal."""
    x = pd.to_numeric(series, errors="coerce").astype(float)
    x = x.interpolate("linear", limit=limit, limit_direction="both")
    x = x.ffill().bfill()
    return x.to_numpy()


def lowpass(x, fs, cutoff, order=4):
    """apply a lowpass filter when the cutoff is valid."""
    nyq = 0.5 * fs
    if cutoff >= 0.99 * nyq:
        return x
    sos = butter(order, cutoff / nyq, btype="lowpass", output="sos")
    return sosfiltfilt(sos, x)


def bandpass(x, fs, low, high, order=4):
    """apply a bandpass filter when the requested band is valid."""
    nyq = 0.5 * fs
    high = min(high, 0.99 * nyq)
    if low >= high:
        return x
    sos = butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x)


def notch(x, fs, freq, q=35):
    """apply a notch filter if the frequency is below nyquist."""
    nyq = 0.5 * fs
    if freq >= nyq:
        return x
    b, a = iirnotch(freq / nyq, q)
    return filtfilt(b, a, x)


def canonicalize_left_arm_axes(df, sensor_ids, is_left_arm):
    """
    flip selected raw imu axes for left-arm recordings.

    this is applied before feature engineering so derived imu features inherit
    the same anatomical sign convention as the right-arm recordings.
    """
    if not is_left_arm:
        return df

    out = df.copy()

    for sid in sensor_ids:
        flip_cols = [
            f"{sid}_AccelX",
            f"{sid}_GyroY",
            f"{sid}_GyroZ",
        ]

        for col in flip_cols:
            if col in out.columns:
                out[col] = -pd.to_numeric(out[col], errors="coerce")

    return out


def add_emg_features(df, sensor_ids, fs, interp_limit=10):
    """add filtered emg and emg envelope features."""
    out = df.copy()
    nyq = 0.5 * fs
    bp_high = 0.95 * nyq  # keep the bandpass high cutoff below nyquist

    for sid in sensor_ids:
        for ch in ["EMG1", "EMG2"]:
            col = f"{sid}_{ch}"
            if col not in out.columns:
                continue

            x = interpolate_small_gaps(out[col], interp_limit)

            # remove powerline noise
            x = notch(x, fs, 60)
            x = notch(x, fs, 120)

            # bandpass emg before rectifying
            x_bp = bandpass(x, fs, low=20.0, high=bp_high, order=4)

            # lowpass the rectified signal to get the envelope
            env = lowpass(np.abs(x_bp), fs, cutoff=5.0, order=4)

            out[f"{col}_FILTERED"] = x_bp.astype(np.float32)
            out[f"{col}_ENV"] = env.astype(np.float32)

    return out


def add_accel_features(df, sensor_ids, fs, interp_limit=10):
    """add denoised acceleration, dynamic acceleration, and magnitude features."""
    out = df.copy()

    for sid in sensor_ids:
        ax, ay, az = f"{sid}_AccelX", f"{sid}_AccelY", f"{sid}_AccelZ"
        if not all(c in out.columns for c in [ax, ay, az]):
            continue

        for col in [ax, ay, az]:
            x = interpolate_small_gaps(out[col], interp_limit)
            x_dn = lowpass(x, fs, 20.0, 4)
            x_grav = lowpass(x_dn, fs, 0.5, 2)
            x_dyn = x_dn - x_grav

            out[f"{col}_DENOISED"] = x_dn.astype(np.float32)
            out[f"{col}_DYN"] = x_dyn.astype(np.float32)

        out[f"{sid}_AccelMag_DYN"] = np.sqrt(
            out[f"{ax}_DYN"]**2 +
            out[f"{ay}_DYN"]**2 +
            out[f"{az}_DYN"]**2
        ).astype(np.float32)

    return out


def add_gyro_features(df, sensor_ids, fs, interp_limit=10):
    """add denoised gyroscope, dynamic gyroscope, and magnitude features."""
    out = df.copy()

    for sid in sensor_ids:
        gx, gy, gz = f"{sid}_GyroX", f"{sid}_GyroY", f"{sid}_GyroZ"
        if not all(c in out.columns for c in [gx, gy, gz]):
            continue

        for col in [gx, gy, gz]:
            x = interpolate_small_gaps(out[col], interp_limit)
            x_dn = lowpass(x, fs, 20.0, 4)
            x_bias = lowpass(x_dn, fs, 0.2, 2)
            x_dyn = x_dn - x_bias

            out[f"{col}_DENOISED"] = x_dn.astype(np.float32)
            out[f"{col}_DYN"] = x_dyn.astype(np.float32)

        out[f"{sid}_GyroMag_DYN"] = np.sqrt(
            out[f"{gx}_DYN"]**2 +
            out[f"{gy}_DYN"]**2 +
            out[f"{gz}_DYN"]**2
        ).astype(np.float32)

    return out


def add_mag_features(df, sensor_ids, fs, interp_limit=10):
    """add denoised magnetometer and magnitude features."""
    out = df.copy()

    for sid in sensor_ids:
        mx, my, mz = f"{sid}_MagX", f"{sid}_MagY", f"{sid}_MagZ"
        if not all(c in out.columns for c in [mx, my, mz]):
            continue

        for col in [mx, my, mz]:
            x = interpolate_small_gaps(out[col], interp_limit)
            x_dn = lowpass(x, fs, 20.0, 4)
            out[f"{col}_DENOISED"] = x_dn.astype(np.float32)

        out[f"{sid}_MagMag_DENOISED"] = np.sqrt(
            out[f"{mx}_DENOISED"]**2 +
            out[f"{my}_DENOISED"]**2 +
            out[f"{mz}_DENOISED"]**2
        ).astype(np.float32)

    return out


def process_participant(
    pdir: str,
    pid: str,
    sensor_ids: list[str],
    left_arm_participants: set[str],
):
    """
    run feature engineering for one participant directory.
    """
    in_csv = os.path.join(pdir, "labeled.csv")
    out_csv = os.path.join(pdir, "engineered.csv")

    if not os.path.exists(in_csv):
        print(f"[SKIP] {pid}: labeled.csv not found")
        return

    df = pd.read_csv(in_csv)

    if "Event_Marker" in df.columns:
        df = df.drop(columns=["Event_Marker"])

    is_left_arm = pid in left_arm_participants
    if is_left_arm:
        print(f"[INFO] {pid}: applying left-arm axis canonicalization (AccelX, GyroY, GyroZ)")
        df = canonicalize_left_arm_axes(df, sensor_ids, is_left_arm=True)

    fs = estimate_fs_from_time(df)
    rep = dropout_report(df)

    print(
        f"[INFO] {pid}: fs~{fs:.2f} Hz | "
        f"median_dt={rep['median_dt']:.6f}s | "
        f"gap_frac>2x={rep['gap_frac_gt2x']:.2%}"
    )

    df["participant_id"] = pid

    df = add_emg_features(df, sensor_ids, fs)
    df = add_accel_features(df, sensor_ids, fs)
    df = add_gyro_features(df, sensor_ids, fs)
    df = add_mag_features(df, sensor_ids, fs)

    # keep only engineered features and metadata
    keep_cols = ["Time (s)", "Primitive", "participant_id"]
    keep_cols += [
        c for c in df.columns
        if any(
            c.endswith(suf) for suf in (
                "_FILTERED", "_ENV",
                "_DENOISED", "_DYN",
                "_AccelMag_DYN", "_GyroMag_DYN", "_MagMag_DENOISED"
            )
        )
    ]

    df[keep_cols].to_csv(out_csv, index=False)
    print(f"[DONE] {pid}: wrote engineered.csv ({len(keep_cols)} cols)")


def main(
    data_root: str,
    participant: str | None,
    sensor_ids: list[str],
    left_arm_participants: set[str],
):
    """run feature engineering for one participant or the whole data root."""
    # single-participant mode
    if participant is not None:
        pdir = os.path.join(data_root, participant)
        if not os.path.isdir(pdir):
            raise FileNotFoundError(f"Participant folder not found: {pdir}")
        process_participant(pdir, participant, sensor_ids, left_arm_participants)
        return

    # batch mode
    for pid in sorted(os.listdir(data_root)):
        pdir = os.path.join(data_root, pid)
        if not os.path.isdir(pdir):
            continue
        process_participant(pdir, pid, sensor_ids, left_arm_participants)

    print("All participants processed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument(
        "--participant",
        type=str,
        default=None,
        help="Optional participant ID (e.g., P32). If omitted, processes all participants.",
    )
    parser.add_argument(
        "--sensors",
        nargs="+",
        default=["A5F2", "A19E"],
        help="Sensor IDs to engineer (e.g., A5F2 A19E).",
    )
    parser.add_argument(
        "--left_arm_participants",
        nargs="*",
        default=["P07", "P28"],
        help="Participant IDs recorded on the left arm; applies axis canonicalization.",
    )
    args = parser.parse_args()

    left_arm_participants = set(args.left_arm_participants)

    main(
        data_root=args.data_root,
        participant=args.participant,
        sensor_ids=args.sensors,
        left_arm_participants=left_arm_participants,
    )
