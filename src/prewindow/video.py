"""
small video helper used by the prewindow sync scripts.

the duration from ffprobe is used to line up sensor data with the trimmed video.
"""

import os
import subprocess

def get_video_length(trial_path: str, video_name: str) -> float:
    """
    return video duration in seconds using ffprobe.

    this assumes ffprobe is installed and available on path.
    """
    video_path = os.path.join(trial_path, video_name)

    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]

    out = subprocess.check_output(cmd, universal_newlines=True)
    return float(out.strip())
