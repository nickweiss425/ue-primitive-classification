#!/usr/bin/env python3
"""compare candidate imu channels between left- and right-arm trials.

this is a visual qc helper for checking whether selected left-arm imu axes
should be sign-flipped to match the right-arm convention used in feature
engineering.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TIME_COL = "Time (s)"
LABEL_COL = "Primitive"
EXCLUDE_PREFIXES = {"Event_Marker", TIME_COL, LABEL_COL}
DEFAULT_MODALITIES = ("Accel", "Gyro")
DEFAULT_AXES = ("X", "Y", "Z")


def parse_args() -> argparse.Namespace:
    """parse command line arguments for the comparison plotter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left_csv", required=True, help="CSV from left-arm / left-handed participant")
    parser.add_argument("--right_csv", required=True, help="CSV from right-arm / right-handed participant")
    parser.add_argument("--primitive", default="Reach", help="Primitive label to compare")
    parser.add_argument("--left_label", default="left", help="Legend label for left trial")
    parser.add_argument("--right_label", default="right", help="Legend label for right trial")
    parser.add_argument("--left_sensor", default=None, help="Sensor prefix to use from left CSV")
    parser.add_argument("--right_sensor", default=None, help="Sensor prefix to use from right CSV")
    parser.add_argument("--resample_points", type=int, default=100, help="Points per normalized segment")
    parser.add_argument("--n_segments", type=int, default=100, help="How many segments to compare from each trial")
    parser.add_argument("--min_samples", type=int, default=8, help="Minimum samples for a segment to be kept")
    parser.add_argument(
        "--channel_modes",
        nargs="+",
        default=["Accel", "Gyro", "Mag"],
        choices=["Accel", "Gyro", "Mag", "EMG"],
        help="Which channel types to compare",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Z-normalize each segment before plotting to compare shape rather than absolute scale",
    )
    parser.add_argument(
        "--selection",
        default="median_duration",
        choices=["first", "median_duration"],
        help="How to choose representative primitive segments",
    )
    parser.add_argument("--out_dir", required=True, help="Directory for plots and summary CSV")
    return parser.parse_args()


def find_sensor_prefixes(columns: Sequence[str]) -> List[str]:
    """find sensor id prefixes from raw column names."""
    prefixes = []
    for col in columns:
        if col in EXCLUDE_PREFIXES:
            continue
        if "_" not in col:
            continue
        prefix = col.split("_", 1)[0]
        if prefix not in prefixes:
            prefixes.append(prefix)
    return prefixes


def pick_sensor(columns: Sequence[str], requested: str | None) -> str:
    """choose the requested sensor or fall back to the first detected one."""
    prefixes = find_sensor_prefixes(columns)
    if not prefixes:
        raise ValueError("No sensor prefixes found in CSV columns.")
    if requested is None:
        if len(prefixes) > 1:
            print(f"[INFO] Multiple sensors found: {prefixes}. Using first: {prefixes[0]}")
        return prefixes[0]
    if requested not in prefixes:
        raise ValueError(f"Requested sensor '{requested}' not found. Available: {prefixes}")
    return requested


def build_channel_list(df: pd.DataFrame, sensor: str, modes: Sequence[str]) -> List[str]:
    """build the list of channels to compare for one sensor."""
    channels: List[str] = []
    for mode in modes:
        if mode in {"Accel", "Gyro", "Mag"}:
            for axis in DEFAULT_AXES:
                col = f"{sensor}_{mode}{axis}"
                if col in df.columns:
                    channels.append(col)
        elif mode == "EMG":
            for idx in (1, 2):
                col = f"{sensor}_EMG{idx}"
                if col in df.columns:
                    channels.append(col)
    if not channels:
        raise ValueError(f"No requested channels found for sensor '{sensor}'.")
    return channels


def find_segments(labels: Sequence[str], target: str, min_samples: int) -> List[Tuple[int, int]]:
    """find contiguous segments for one primitive label."""
    target_mask = pd.Series(labels).astype(str).eq(target).to_numpy()
    segments: List[Tuple[int, int]] = []
    start: int | None = None
    for i, is_target in enumerate(target_mask):
        if is_target and start is None:
            start = i
        elif not is_target and start is not None:
            if i - start >= min_samples:
                segments.append((start, i))
            start = None
    if start is not None and len(target_mask) - start >= min_samples:
        segments.append((start, len(target_mask)))
    return segments


def choose_segments(
    df: pd.DataFrame,
    segments: Sequence[Tuple[int, int]],
    n_segments: int,
    selection: str,
) -> List[Tuple[int, int]]:
    """choose a smaller representative set of primitive segments."""
    if not segments:
        return []
    if len(segments) <= n_segments:
        return list(segments)

    if selection == "first":
        return list(segments[:n_segments])

    durations = []
    for s, e in segments:
        t0 = float(df[TIME_COL].iloc[s])
        t1 = float(df[TIME_COL].iloc[e - 1])
        durations.append(max(t1 - t0, 0.0))
    durations = np.asarray(durations)
    median_duration = float(np.median(durations))
    order = np.argsort(np.abs(durations - median_duration))
    chosen = [segments[int(i)] for i in order[:n_segments]]
    chosen.sort(key=lambda x: x[0])
    return chosen


def resample_segment(values: np.ndarray, n_points: int) -> np.ndarray:
    """resample one segment to a normalized time base."""
    if values.ndim != 1:
        raise ValueError("Expected 1D values to resample.")
    if len(values) == 1:
        return np.full(n_points, values[0], dtype=float)
    x_old = np.linspace(0.0, 1.0, num=len(values), dtype=float)
    x_new = np.linspace(0.0, 1.0, num=n_points, dtype=float)
    return np.interp(x_new, x_old, values)


def maybe_normalize(arr: np.ndarray) -> np.ndarray:
    """z-normalize one segment unless it is nearly constant."""
    mu = float(arr.mean())
    sigma = float(arr.std())
    if sigma < 1e-8:
        return arr - mu
    return (arr - mu) / sigma


def collect_profiles(
    df: pd.DataFrame,
    segments: Sequence[Tuple[int, int]],
    channels: Sequence[str],
    n_points: int,
    normalize: bool,
) -> Dict[str, np.ndarray]:
    """collect resampled segment profiles for each channel."""
    out: Dict[str, List[np.ndarray]] = {ch: [] for ch in channels}
    for s, e in segments:
        for ch in channels:
            vals = df[ch].iloc[s:e].to_numpy(dtype=float)
            profile = resample_segment(vals, n_points)
            if normalize:
                profile = maybe_normalize(profile)
            out[ch].append(profile)
    return {ch: np.vstack(profiles) for ch, profiles in out.items() if profiles}


def mean_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """compare the mean segment shape for two channel profiles."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Expected matrices of shape [n_segments, n_points].")

    a_mean = np.nanmean(a, axis=0)
    b_mean = np.nanmean(b, axis=0)

    valid = np.isfinite(a_mean) & np.isfinite(b_mean)
    if valid.sum() < 2:
        return 0.0

    a_mean = a_mean[valid]
    b_mean = b_mean[valid]

    if np.std(a_mean) < 1e-8 or np.std(b_mean) < 1e-8:
        return 0.0

    corr = np.corrcoef(a_mean, b_mean)[0, 1]
    if not np.isfinite(corr):
        return 0.0

    return float(corr)


def suggest_flip(left_profiles: np.ndarray, right_profiles: np.ndarray) -> Tuple[str, float, float]:
    """compare kept and sign-flipped correlations for one channel."""
    corr_keep = mean_correlation(left_profiles, right_profiles)
    corr_flip = mean_correlation(-left_profiles, right_profiles)
    suggestion = "flip left sign" if corr_flip > corr_keep else "keep sign"
    return suggestion, corr_keep, corr_flip


def pretty_name(channel: str, sensor: str) -> str:
    """remove the sensor prefix from a plotted channel name."""
    return channel.replace(f"{sensor}_", "")


def plot_overlay_grid(
    left_profiles: Dict[str, np.ndarray],
    right_profiles: Dict[str, np.ndarray],
    left_sensor: str,
    right_sensor: str,
    left_label: str,
    right_label: str,
    primitive: str,
    out_path: Path,
) -> pd.DataFrame:
    """plot left/right channel overlays and return a flip summary table."""
    common = [ch for ch in left_profiles.keys() if ch.replace(left_sensor, "") in {c.replace(right_sensor, "") for c in right_profiles.keys()}]
    if not common:
        raise ValueError("No matching channels between left and right profiles.")

    summary_rows = []
    n = len(common)
    ncols = 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.5 * ncols, 3.8 * nrows), squeeze=False)
    x = np.linspace(0.0, 100.0, num=next(iter(left_profiles.values())).shape[1])

    right_lookup = {c.replace(right_sensor, ""): c for c in right_profiles.keys()}

    for ax, left_ch in zip(axes.flat, common):
        suffix = left_ch.replace(left_sensor, "")
        right_ch = right_lookup[suffix]
        lp = left_profiles[left_ch]
        rp = right_profiles[right_ch]
        suggestion, corr_keep, corr_flip = suggest_flip(lp, rp)

        for row in lp:
            ax.plot(x, row, color="tab:orange", alpha=0.15, linewidth=1.0)
        for row in rp:
            ax.plot(x, row, color="tab:blue", alpha=0.15, linewidth=1.0)

        ax.plot(x, lp.mean(axis=0), color="tab:orange", linewidth=2.4, label=left_label)
        ax.plot(x, rp.mean(axis=0), color="tab:blue", linewidth=2.4, label=right_label)
        ax.plot(x, -lp.mean(axis=0), color="tab:green", linewidth=1.6, linestyle="--", label=f"-{left_label} mean")

        ax.set_title(f"{pretty_name(left_ch, left_sensor)}\n{suggestion} | corr keep={corr_keep:.2f}, flip={corr_flip:.2f}")
        ax.set_xlabel("Normalized primitive time (%)")
        ax.set_ylabel("Signal")
        ax.grid(alpha=0.25)

        summary_rows.append(
            {
                "channel": pretty_name(left_ch, left_sensor),
                "suggestion": suggestion,
                "corr_keep": corr_keep,
                "corr_flip": corr_flip,
            }
        )

    for ax in axes.flat[n:]:
        ax.axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle(f"Primitive comparison: {primitive}", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return pd.DataFrame(summary_rows).sort_values(["suggestion", "corr_flip"], ascending=[True, False])


def main() -> None:
    """run the left/right imu comparison and save plots and csv summaries."""
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    left_df = pd.read_csv(args.left_csv)
    right_df = pd.read_csv(args.right_csv)

    for name, df in (("left", left_df), ("right", right_df)):
        if TIME_COL not in df.columns or LABEL_COL not in df.columns:
            raise ValueError(f"{name} CSV must contain '{TIME_COL}' and '{LABEL_COL}'.")

    left_sensor = pick_sensor(left_df.columns, args.left_sensor)
    right_sensor = pick_sensor(right_df.columns, args.right_sensor)

    left_channels = build_channel_list(left_df, left_sensor, args.channel_modes)
    right_channels = build_channel_list(right_df, right_sensor, args.channel_modes)

    left_segments_all = find_segments(left_df[LABEL_COL], args.primitive, args.min_samples)
    right_segments_all = find_segments(right_df[LABEL_COL], args.primitive, args.min_samples)
    if not left_segments_all:
        raise ValueError(f"No '{args.primitive}' segments found in left CSV.")
    if not right_segments_all:
        raise ValueError(f"No '{args.primitive}' segments found in right CSV.")

    left_segments = choose_segments(left_df, left_segments_all, args.n_segments, args.selection)
    right_segments = choose_segments(right_df, right_segments_all, args.n_segments, args.selection)

    left_profiles = collect_profiles(left_df, left_segments, left_channels, args.resample_points, args.normalize)
    right_profiles = collect_profiles(right_df, right_segments, right_channels, args.resample_points, args.normalize)

    plot_path = out_dir / f"{args.primitive.lower()}_overlay.png"
    summary = plot_overlay_grid(
        left_profiles=left_profiles,
        right_profiles=right_profiles,
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        left_label=args.left_label,
        right_label=args.right_label,
        primitive=args.primitive,
        out_path=plot_path,
    )

    summary_path = out_dir / f"{args.primitive.lower()}_flip_summary.csv"
    summary.to_csv(summary_path, index=False)

    seg_info = pd.DataFrame(
        {
            "side": ["left"] * len(left_segments) + ["right"] * len(right_segments),
            "start_idx": [s for s, _ in left_segments] + [s for s, _ in right_segments],
            "end_idx": [e for _, e in left_segments] + [e for _, e in right_segments],
            "start_time_s": [float(left_df[TIME_COL].iloc[s]) for s, _ in left_segments]
            + [float(right_df[TIME_COL].iloc[s]) for s, _ in right_segments],
            "end_time_s": [float(left_df[TIME_COL].iloc[e - 1]) for _, e in left_segments]
            + [float(right_df[TIME_COL].iloc[e - 1]) for _, e in right_segments],
        }
    )
    seg_info["duration_s"] = seg_info["end_time_s"] - seg_info["start_time_s"]
    seg_info.to_csv(out_dir / f"{args.primitive.lower()}_segments_used.csv", index=False)

    print(f"[SAVED] Plot: {plot_path}")
    print(f"[SAVED] Summary: {summary_path}")
    print(f"[SAVED] Segment info: {out_dir / f'{args.primitive.lower()}_segments_used.csv'}")
    print("\nTop channels where sign flip helped most:")
    print(summary.sort_values("corr_flip", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
