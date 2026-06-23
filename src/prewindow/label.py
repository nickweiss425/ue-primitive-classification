"""
apply label studio primitive annotations to one synced participant csv.

this creates labeled.csv from trimmed_synced.csv and leaves unlabeled time ranges
as missing values so they can be checked before modeling.
"""

import numpy as np
import pandas as pd
import json
import os

def label_data(trial_folder: str, participant_id: str, fps: float=120.0):
    """
    apply label studio timeline annotations to synchronized sensor data.

    frame ranges from labels.json are converted into seconds using the video fps,
    then assigned to rows in trimmed_synced.csv using the time column.
    """
    
    json_path = os.path.join(trial_folder, "labels.json")
    df = pd.read_csv(os.path.join(trial_folder, "trimmed_synced.csv"))

    # load json labels
    with open(json_path, "r") as f:
        data = json.load(f)

    # collect start/end frames per annotation
    annotations_list = []
    for task in data:
        
        video_path = task["data"]["video"]

        # only use annotations for this participant
        if participant_id not in video_path:
            continue
        for annotation in task.get("annotations", []):
            for result in annotation.get("result", []):
                label = result["value"]["timelinelabels"][0]
                start = result["value"]["ranges"][0]["start"]
                end = result["value"]["ranges"][0]["end"]

                annotations_list.append({
                    "label": label,
                    "start_frame": start,
                    "end_frame": end
                })


    for item in annotations_list:
        label = item['label']
        start_time = (item['start_frame'] - 1) / fps
        end_time = (item['end_frame'] - 1) / fps
        df.loc[(df["Time (s)"] >= start_time) & (df["Time (s)"] < end_time), "Primitive"] = label

    # quick sanity check to detect any overlap in the labels json
    annotations_list.sort(key=lambda x: x["start_frame"])
    for i in range(1, len(annotations_list)):
        prev = annotations_list[i - 1]
        cur = annotations_list[i]
        if cur["start_frame"] < prev["end_frame"]:
            print(
                f"WARNING: overlapping labels detected: "
                f"{prev['label']} [{prev['start_frame']},{prev['end_frame']}) and "
                f"{cur['label']} [{cur['start_frame']},{cur['end_frame']})"
            )

    
    df.to_csv(os.path.join(trial_folder, "labeled.csv"), index=False)   



