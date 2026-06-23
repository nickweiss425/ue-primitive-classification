#!/usr/bin/env python3
"""
sweep-friendly cnn trainer for windowed classification folds.

this trains one fold or all lopo folds from the windowed fold files. validation
macro-f1 is computed each epoch and used for checkpointing and early stopping.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Sequence, Tuple

# disable xla / jit before importing tensorflow for better colab stability
os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false",
)
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf

try:
    tf.config.optimizer.set_jit(False)
except Exception:
    pass


def load_fold(fold_dir: str):
    """load one windowed fold and its metadata."""
    X_train = np.load(os.path.join(fold_dir, "X_train.npy"))
    y_train = np.load(os.path.join(fold_dir, "y_train.npy"))
    X_val = np.load(os.path.join(fold_dir, "X_val.npy"))
    y_val = np.load(os.path.join(fold_dir, "y_val.npy"))
    X_test = np.load(os.path.join(fold_dir, "X_test.npy"))
    y_test = np.load(os.path.join(fold_dir, "y_test.npy"))

    with open(os.path.join(fold_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    class_list = meta["class_list"]
    return X_train, y_train, X_val, y_val, X_test, y_test, class_list, meta


def list_fold_dirs(folds_root: str) -> List[str]:
    """collect fold directories that contain metadata."""
    fold_dirs = []
    for name in sorted(os.listdir(folds_root)):
        if not name.startswith("fold_"):
            continue
        path = os.path.join(folds_root, name)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "meta.json")):
            fold_dirs.append(path)
    return fold_dirs


def make_tf_dataset(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    """wrap numpy arrays in a batched tf.data dataset."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(y), 20000), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def compute_class_weights(y: np.ndarray, num_classes: int) -> dict:
    """compute inverse-frequency class weights for sparse labels."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    total = counts.sum()
    counts = np.maximum(counts, 1.0)
    weights = total / (num_classes * counts)
    return {i: float(weights[i]) for i in range(num_classes)}


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """build a simple numpy confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def macro_f1_from_cm(cm: np.ndarray) -> Tuple[float, List[float]]:
    """compute macro-f1 and per-class f1 values from a confusion matrix."""
    f1s = []
    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        f1s.append(float(f1))
    return float(np.mean(f1s)), f1s


def macro_f1_score_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """compute macro-f1 directly from true and predicted labels."""
    cm = confusion_matrix_np(y_true, y_pred, num_classes)
    macro_f1, _ = macro_f1_from_cm(cm)
    return macro_f1


def parse_int_list(text: str, expected_len: int | None = None) -> List[int]:
    """parse a comma-separated list of integers from the cli."""
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if expected_len is not None and len(values) != expected_len:
        raise argparse.ArgumentTypeError(
            f"Expected {expected_len} comma-separated integers, got {len(values)} from: {text}"
        )
    return values


def parse_float_list(text: str, expected_len: int | None = None) -> List[float]:
    """parse a comma-separated list of floats from the cli."""
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if expected_len is not None and len(values) != expected_len:
        raise argparse.ArgumentTypeError(
            f"Expected {expected_len} comma-separated floats, got {len(values)} from: {text}"
        )
    return values


def build_cnn(
    input_shape: Sequence[int],
    num_classes: int,
    filters: Sequence[int],
    kernel_sizes: Sequence[int],
    dropouts: Sequence[float],
    dense_units: int,
    pool_size: int,
) -> tf.keras.Model:
    """build the windowed cnn classifier used for one-label-per-window training."""
    if not (len(filters) == len(kernel_sizes) == len(dropouts)):
        raise ValueError("filters, kernel_sizes, and dropouts must have the same length")

    inp = tf.keras.Input(shape=input_shape)
    x = inp

    n_blocks = len(filters)
    for i, (n_filters, k, p_drop) in enumerate(zip(filters, kernel_sizes, dropouts)):
        x = tf.keras.layers.Conv1D(n_filters, kernel_size=k, padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)

        if i < n_blocks - 1:
            x = tf.keras.layers.MaxPool1D(pool_size=pool_size)(x)

        if p_drop > 0.0:
            x = tf.keras.layers.Dropout(p_drop)(x)

    x = tf.keras.layers.GlobalAveragePooling1D()(x)

    if dense_units > 0:
        x = tf.keras.layers.Dense(dense_units, activation="relu")(x)
        final_dropout = dropouts[-1]
        if final_dropout > 0.0:
            x = tf.keras.layers.Dropout(final_dropout)(x)

    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out)


class ValMacroF1Callback(tf.keras.callbacks.Callback):
    """compute validation macro-f1 at the end of each epoch."""
    def __init__(self, val_ds: tf.data.Dataset, y_val: np.ndarray, num_classes: int):
        super().__init__()
        self.val_ds = val_ds
        self.y_val = y_val
        self.num_classes = num_classes
        self.history: List[float] = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_prob = self.model.predict(self.val_ds, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)
        val_macro_f1 = macro_f1_score_np(self.y_val, y_pred, self.num_classes)
        logs["val_macro_f1"] = float(val_macro_f1)
        self.history.append(float(val_macro_f1))
        print(f" - val_macro_f1: {val_macro_f1:.4f}")


def train_one_fold(fold_dir: str, out_dir: str, args) -> dict:
    """train and evaluate one held-out participant fold."""
    os.makedirs(out_dir, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, class_list, meta = load_fold(fold_dir)
    num_classes = len(class_list)

    train_ds = make_tf_dataset(X_train, y_train, batch_size=args.batch_size, shuffle=True)
    val_ds = make_tf_dataset(X_val, y_val, batch_size=args.batch_size, shuffle=False)
    test_ds = make_tf_dataset(X_test, y_test, batch_size=args.batch_size, shuffle=False)

    model = build_cnn(
        input_shape=X_train.shape[1:],
        num_classes=num_classes,
        filters=args.filters,
        kernel_sizes=args.kernel_sizes,
        dropouts=args.dropouts,
        dense_units=args.dense_units,
        pool_size=args.pool_size,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
        jit_compile=False,
    )

    class_weight = compute_class_weights(y_train, num_classes)
    val_f1_cb = ValMacroF1Callback(val_ds=val_ds, y_val=y_val, num_classes=num_classes)

    callbacks = [
        val_f1_cb,
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(out_dir, "best.keras"),
            monitor="val_macro_f1",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            patience=args.patience,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(out_dir, "training_log.csv")),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    val_prob = model.predict(val_ds, verbose=0)
    val_pred = np.argmax(val_prob, axis=1)
    val_cm = confusion_matrix_np(y_val, val_pred, num_classes)
    val_macro_f1, val_f1_per_class = macro_f1_from_cm(val_cm)

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    test_prob = model.predict(test_ds, verbose=0)
    test_pred = np.argmax(test_prob, axis=1)
    test_cm = confusion_matrix_np(y_test, test_pred, num_classes)
    test_macro_f1, test_f1_per_class = macro_f1_from_cm(test_cm)

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    history_dict["val_macro_f1"] = [float(v) for v in val_f1_cb.history]

    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history_dict, f, indent=2)

    results = {
        "fold_dir": fold_dir,
        "out_dir": out_dir,
        "held_out_pid": meta.get("held_out_pid"),
        "classes": class_list,
        "val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "val_macro_f1": float(val_macro_f1),
        "val_f1_per_class": {class_list[i]: float(val_f1_per_class[i]) for i in range(num_classes)},
        "val_confusion_matrix": val_cm.tolist(),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "test_macro_f1": float(test_macro_f1),
        "test_f1_per_class": {class_list[i]: float(test_f1_per_class[i]) for i in range(num_classes)},
        "test_confusion_matrix": test_cm.tolist(),
        "config": {
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "filters": list(args.filters),
            "kernel_sizes": list(args.kernel_sizes),
            "dropouts": list(args.dropouts),
            "dense_units": int(args.dense_units),
            "pool_size": int(args.pool_size),
            "seed": int(args.seed),
            "class_weights": class_weight,
            "xla_disabled": True,
        },
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    model.save(os.path.join(out_dir, "final.keras"))
    return results


def aggregate_results(all_results: List[dict]) -> dict:
    """summarize metrics across all lopo folds."""
    val_accs = np.array([r["val_acc"] for r in all_results], dtype=np.float32)
    val_f1s = np.array([r["val_macro_f1"] for r in all_results], dtype=np.float32)
    test_accs = np.array([r["test_acc"] for r in all_results], dtype=np.float32)
    test_f1s = np.array([r["test_macro_f1"] for r in all_results], dtype=np.float32)

    val_cms = [np.array(r["val_confusion_matrix"], dtype=np.int64) for r in all_results]
    test_cms = [np.array(r["test_confusion_matrix"], dtype=np.int64) for r in all_results]

    summary = {
        "n_folds": int(len(all_results)),
        "val_acc_mean": float(val_accs.mean()),
        "val_acc_std": float(val_accs.std(ddof=1)) if len(val_accs) > 1 else 0.0,
        "val_macro_f1_mean": float(val_f1s.mean()),
        "val_macro_f1_std": float(val_f1s.std(ddof=1)) if len(val_f1s) > 1 else 0.0,
        "test_acc_mean": float(test_accs.mean()),
        "test_acc_std": float(test_accs.std(ddof=1)) if len(test_accs) > 1 else 0.0,
        "test_macro_f1_mean": float(test_f1s.mean()),
        "test_macro_f1_std": float(test_f1s.std(ddof=1)) if len(test_f1s) > 1 else 0.0,
        "val_confusion_matrix_sum": np.sum(val_cms, axis=0).tolist(),
        "test_confusion_matrix_sum": np.sum(test_cms, axis=0).tolist(),
        "per_fold": [
            {
                "held_out_pid": r.get("held_out_pid"),
                "val_acc": r["val_acc"],
                "val_macro_f1": r["val_macro_f1"],
                "test_acc": r["test_acc"],
                "test_macro_f1": r["test_macro_f1"],
                "out_dir": r["out_dir"],
            }
            for r in all_results
        ],
    }
    return summary


def main():
    """parse arguments and run either one fold or all folds."""
    ap = argparse.ArgumentParser()

    ap.add_argument("--fold_dir", type=str, default=None, help="Path to one fold dir")
    ap.add_argument("--out_dir", type=str, default=None, help="Output dir for one fold run")
    ap.add_argument("--all_folds", action="store_true", help="Train/eval on every fold_* under --folds_root")
    ap.add_argument("--folds_root", type=str, default="runs/prep", help="Directory containing fold_* folders")
    ap.add_argument("--out_root", type=str, default="runs/models/cnn_lopo", help="Root output directory for LOPO runs")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--filters", type=lambda s: parse_int_list(s), default=[64, 128, 256])
    ap.add_argument("--kernel_sizes", type=lambda s: parse_int_list(s), default=[7, 5, 3])
    ap.add_argument("--dropouts", type=lambda s: parse_float_list(s), default=[0.2, 0.25, 0.3])
    ap.add_argument("--dense_units", type=int, default=128)
    ap.add_argument("--pool_size", type=int, default=2)

    args = ap.parse_args()

    if not (len(args.filters) == len(args.kernel_sizes) == len(args.dropouts)):
        raise SystemExit("--filters, --kernel_sizes, and --dropouts must have the same number of entries.")

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    if args.all_folds:
        fold_dirs = list_fold_dirs(args.folds_root)
        if len(fold_dirs) == 0:
            raise SystemExit(f"No fold_* directories found in: {args.folds_root}")

        os.makedirs(args.out_root, exist_ok=True)

        all_results = []
        for fold_dir in fold_dirs:
            held_out = os.path.basename(fold_dir).replace("fold_", "")
            out_dir = os.path.join(args.out_root, f"cnn_fold_{held_out}")

            print(f"\n[RUN] {fold_dir} -> {out_dir}")
            result = train_one_fold(fold_dir, out_dir, args)
            all_results.append(result)
            tf.keras.backend.clear_session()

        summary = aggregate_results(all_results)
        with open(os.path.join(args.out_root, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print("\n[LOPO SUMMARY]")
        print(f"  folds: {summary['n_folds']}")
        print(f"  val_acc: {summary['val_acc_mean']:.4f} +/- {summary['val_acc_std']:.4f}")
        print(f"  val_f1:  {summary['val_macro_f1_mean']:.4f} +/- {summary['val_macro_f1_std']:.4f}")
        print(f"  test_acc:{summary['test_acc_mean']:.4f} +/- {summary['test_acc_std']:.4f}")
        print(f"  test_f1: {summary['test_macro_f1_mean']:.4f} +/- {summary['test_macro_f1_std']:.4f}")
        print(f"\n[SAVED] {os.path.join(args.out_root, 'summary.json')}")
        return

    if args.fold_dir is None:
        raise SystemExit("Provide --fold_dir for a single-fold run, or use --all_folds.")
    if args.out_dir is None:
        raise SystemExit("Provide --out_dir for a single-fold run.")

    train_one_fold(args.fold_dir, args.out_dir, args)


if __name__ == "__main__":
    main()
