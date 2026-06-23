# Automated Upper Extremity Primitive Classification Pipeline

This repository contains the source code used to process wearable sensor data,
align it with video annotations, train primitive classification models, and run
post-processed decoding. The code under `src/` is organized as an end-to-end
pipeline, but most steps can also be run individually while checking or
debugging one participant.

The examples below assume commands are run from the repository root unless a
section says otherwise.

## Table of Contents

- [Source Layout](#source-layout)
- [Inputs and Dependencies](#inputs-and-dependencies)
- [Video Trimming and Labeling](#video-trimming-and-labeling)
- [Sensor Synchronization, Labeling, and Pre-Windowing](#sensor-synchronization-labeling-and-pre-windowing)
- [Fold Creation](#fold-creation)
- [Model Training](#model-training)
- [Decoding and Evaluation](#decoding-and-evaluation)

## Source Layout

```text
src/
  prewindow/          merge raw sensors, sync to video, apply labels, and build engineered.csv
  create_folds/       create LOPO windowed folds and full-sequence folds
  models/             train CNN, RF, CNN-BiLSTM, and noncausal TCN models
  decode/
    cnn_decode/       windowed CNN inference, smoothing, post-processing, and evaluation
    rf_decode/        windowed RF inference, smoothing, post-processing, and evaluation
    tcn_decode/       full-sequence TCN inference, post-processing, segmentation, and evaluation
```

The main data artifacts produced by the pipeline are:

- `labeled.csv`: synchronized continuous sensor data with primitive labels
- `engineered.csv`: filtered and engineered time series used for fold creation
- `runs/window_folds/fold_PXX/`: windowed LOPO arrays for CNN/RF-style models
- `runs/full_sequence_folds/fold_PXX/`: variable-length sequence folds for TCN models
- `runs/training_results/...`: trained model checkpoints and fold summaries
- `decoded/...`: decoded predictions, post-processed predictions, segments, and metrics

## Inputs and Dependencies

Expected participant folders look like this:

```text
data/
  P32/
    A5F2.csv
    A19E.csv
    trimmed_stage1.mp4
    trimmed_stage2.mp4
    labels.json
```

The sensor CSV files are Shimmer exports. The default scripts expect two sensor
IDs, usually `A5F2` and `A19E`, but they can be passed with `--sensors`.

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The video preparation and duration checks also use `ffmpeg` / `ffprobe`, which
should be installed separately and available on your `PATH`.

## Video Trimming and Labeling

Video trimming is done before running the Python pipeline. The goal is to create
a stable video time base for Label Studio and then use the same trimmed video
lengths to align sensor data.

1. Identify the first frame where the event marker is active in the raw video.

```bash
ffplay -hide_banner -stats untrimmed.mp4
```

2. Trim the raw video to the full experiment window.

```bash
ffmpeg -ss <T_start> -to <T_end> -i untrimmed.mp4 -c copy trimmed_stage1.mp4
```

3. Remove the setup time before task activity begins.

```bash
ffmpeg -ss <setup_buffer_s> -i trimmed_stage1.mp4 -c copy trimmed_stage2.mp4
```

4. Create the constant-frame-rate labeling video.

```bash
ffmpeg -i trimmed_stage2.mp4 -vf "fps=120" -vsync cfr -pix_fmt yuv420p -an labeling_master_CFR120.mp4
```

5. Check the frame count and frame rate.

```bash
ffprobe -count_frames -select_streams v:0 -show_entries stream=nb_read_frames,avg_frame_rate,duration -of default=noprint_wrappers=1 labeling_master_CFR120.mp4
```

Upload the 120 fps labeling video to Label Studio. The exported annotation file
should be saved in the participant folder as `labels.json`. The labeling code
uses frame ranges from `labels.json` and converts them to seconds with
`fps=120.0`.

## Sensor Synchronization, Labeling, and Pre-Windowing

The pre-windowing code builds the continuous participant-level files that later
become training folds.

For a single participant, run the wrapper from inside `src/prewindow` because it
calls the sibling step scripts by filename:

```bash
cd src/prewindow
python prewindow_pipeline.py --data_root ../../data --participant P32 --sensors A5F2 A19E
cd ../..
```

This runs:

1. `sync_and_label.py`
   - merges the two raw Shimmer CSV files into `merged.csv`
   - uses the event marker and `trimmed_stage1.mp4` duration to create `synced.csv`
   - removes the setup buffer based on the difference between `trimmed_stage1.mp4` and `trimmed_stage2.mp4`
   - applies Label Studio labels from `labels.json` to create `labeled.csv`

2. `check_missing_labels.py`
   - checks whether `Primitive` contains missing values in `labeled.csv`

3. `feature_engineer.py`
   - estimates sampling rate from `Time (s)`
   - interpolates short gaps
   - builds filtered EMG, EMG envelope, denoised IMU, dynamic IMU, and magnitude features
   - applies left-arm axis canonicalization for participants listed in `--left_arm_participants`
   - writes `engineered.csv`

The QC and feature engineering scripts also support batch mode:

```bash
cd src/prewindow
python check_missing_labels.py --data_root ../../data
python feature_engineer.py --data_root ../../data --sensors A5F2 A19E
cd ../..
```

`compare_left_right_imu.py` is an optional plotting utility for comparing
left-arm and right-arm IMU feature conventions.

## Fold Creation

The fold creation scripts use participant-level leave-one-participant-out
(LOPO) splits. The held-out participant is the test participant, and one of the
remaining participants is used as validation.

### Windowed Folds

Windowed folds are used by the CNN, CNN-BiLSTM, and RF models.

```bash
python src/create_folds/prepare_window_folds.py --data_root data --out_root runs/window_folds --all_lopo --win_s 1.5 --stride_s 0.10 --feature_set all
```

Each `fold_PXX` directory contains:

- `X_train.npy`, `y_train.npy`
- `X_val.npy`, `y_val.npy`
- `X_test.npy`, `y_test.npy`
- `scaler.joblib`
- `p95_train_by_pid.npy`, `p95_median_train.npy`
- `train_pids_order.json`
- `meta.json`

Important details:

- windows are built from `engineered.csv`
- labels can be assigned by center sample or majority vote
- `Unknown` windows are dropped
- EMG envelope columns are p95-scaled before windowing when included
- the final `StandardScaler` is fit only on training windows

Available feature sets are `all`, `set_a`, `set_b`, `set_c`, `set_d`,
`imu_only`, and `imu_emg`.

### Full-Sequence Folds

Full-sequence folds are used by the noncausal TCN models.

```bash
python src/create_folds/prepare_fullseq_folds.py --data_root data --out_root runs/full_sequence_folds --all_lopo --feature_set all
```

Each `fold_PXX` directory contains variable-length object arrays:

- `X_train.npy`, `y_train.npy`, `mask_train.npy`, `seq_lens_train.npy`
- `X_val.npy`, `y_val.npy`, `mask_val.npy`, `seq_lens_val.npy`
- `X_test.npy`, `y_test.npy`, `mask_test.npy`, `seq_lens_test.npy`
- `scaler.joblib`
- `p95_train_by_pid.npy`, `p95_median_train.npy`
- `meta.json`

The TCN folds keep the full timeline. `Unknown` samples are assigned label `-1`
and mask value `0`, so the model can ignore them during training and metrics.

## Model Training

Training scripts write one output folder per held-out participant plus a
`summary.json` file at the output root.

### Windowed CNN

```bash
python src/models/train_cnn.py --all_folds --folds_root runs/window_folds --out_root runs/training_results/cnn_lopo
```

Output model folders are named `cnn_fold_PXX` and contain `best.keras`,
`final.keras`, and `results.json`.

### Random Forest Baseline

```bash
python src/models/train_rf.py --all_folds --folds_root runs/window_folds --out_root runs/training_results/rf_lopo
```

Output model folders are named `rf_fold_PXX` and contain `best.joblib` and
`results.json`. The RF model is trained on flattened, already-scaled window
arrays from the fold builder.

### Class-Weighted Noncausal TCN

```bash
python src/models/train_noncausal_tcn_class_weights.py --all_folds --folds_root runs/full_sequence_folds --out_root runs/training_results/tcn_fullseq_noncausal_lopo
```

Output model folders are named `tcn_fullseq_noncausal_fold_PXX` and contain
`best.keras`, `final.keras`, and `results.json`.

This trainer uses the full-sequence masks to ignore unknown timesteps and
applies inverse-frequency class weights to supervised training timesteps.
Validation and test metrics are still computed with masking only.

### CNN-BiLSTM Windowed Model

```bash
python src/models/train_cnn_bilstm_windowed.py --all_folds --folds_root runs/window_folds --out_root runs/training_results/cnn_bilstm_windowed_lopo --use_class_weights
```

This is an additional windowed neural model. It saves partial summaries while
running so long LOPO experiments can be inspected even if a fold fails.

## Decoding and Evaluation

The decode wrappers run inference and then apply the same style of temporal
post-processing:

1. model inference
2. exponential moving average smoothing
3. hysteresis decoding
4. minimum-duration filtering
5. gap merging
6. evaluation

CNN and RF decoding evaluate window predictions after mapping them back onto the
original `engineered.csv` timeline. TCN decoding works directly on the
full-sequence timeline and also writes predicted primitive segments.

### CNN Decode Pipeline

```bash
python src/decode/cnn_decode/run_cnn_decode_pipeline_300hz.py --all_folds --data_root data --folds_root runs/window_folds --models_root runs/training_results/cnn_lopo --decode_root decoded/cnn_decoded --overwrite_metrics
```

Main outputs are saved under `decoded/cnn_decoded/PXX/`, ending with
`cnn_window_gap_merged.npz`. Aggregate metrics are written to
`decoded/cnn_decoded/metrics_results_300hz.json`.

### RF Decode Pipeline

```bash
python src/decode/rf_decode/run_rf_decode_pipeline_300hz.py --all_folds --data_root data --folds_root runs/window_folds --models_root runs/training_results/rf_lopo --decode_root decoded/rf_decoded --overwrite_metrics
```

Main outputs are saved under `decoded/rf_decoded/PXX/`, ending with
`rf_window_gap_merged.npz`. RF inference uses the saved fold scaler by default,
matching the scaled arrays used during RF training.

### TCN Decode Pipeline

```bash
python src/decode/tcn_decode/run_tcn_decode_pipeline.py --all_folds --data_root data --folds_root runs/full_sequence_folds --models_root runs/training_results/tcn_fullseq_noncausal_lopo --decode_root decoded/noncausal_tcn_decoded --overwrite_metrics
```

Main outputs are saved under `decoded/noncausal_tcn_decoded/PXX/`, ending with
`tcn_gap_merged.npz` and `tcn_segments.npz`. Aggregate metrics are written to
`decoded/noncausal_tcn_decoded/metrics_results.json`.

For a single participant, replace `--all_folds` with `--pid P32` in any decode
wrapper.

## Notes

- Generated data, folds, trained models, decoded outputs, and Python bytecode
  files should generally stay out of the cleaned GitHub upload.
- Most scripts expose additional hyperparameters through command-line flags.
  Run a script with `--help` for the full list.
- The code assumes participant IDs are folder names such as `P32` and that each
  participant folder contains the files needed for the stage being run.


## Dataset

The dataset is available through Google Drive:

[Access the dataset folder](https://drive.google.com/drive/folders/1sUWEK5WgCZTFMjOwe2pV5NqWabAfwXlW?usp=sharing)

## Citation

If referencing this work, please cite the thesis:

Nicholas Weiss. *Practical Multimodal Wearable Sensing for Functional Upper Extremity Primitive Classification With Application to Stroke Rehabilitation*. Master's thesis, California Polytechnic State University, San Luis Obispo, 2026. Available at: [Cal Poly Digital Commons](https://digitalcommons.calpoly.edu/theses/3317/).
