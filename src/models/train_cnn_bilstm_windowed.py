#!/usr/bin/env python3
"""
train a windowed cnn-bilstm model for many-to-one classification.

this uses the windowed fold files where each example is one fixed-length window
with one label. validation macro-f1 is the checkpoint and early-stopping metric.
"""

import os
import gc
import json
import math
import argparse
import traceback
import numpy as np
import tensorflow as tf


def load_windowed_fold(fold_dir: str):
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


def list_fold_dirs(folds_root: str):
    """collect fold directories that contain metadata."""
    fold_dirs = []
    for name in sorted(os.listdir(folds_root)):
        if name.startswith("fold_"):
            p = os.path.join(folds_root, name)
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "meta.json")):
                fold_dirs.append(p)
    return fold_dirs


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    """build a simple numpy confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def macro_f1_from_cm(cm: np.ndarray):
    """compute macro-f1 and per-class f1 values from a confusion matrix."""
    num_classes = cm.shape[0]
    f1s = []
    for k in range(num_classes):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        denom = (2 * tp + fp + fn)
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)), [float(x) for x in f1s]


def predict_classes(model, X: np.ndarray, batch_size: int):
    """run model prediction and convert probabilities to class ids."""
    prob = model.predict(X, batch_size=batch_size, verbose=0)
    return np.argmax(prob, axis=-1).astype(np.int32)


def compute_macro_f1_from_arrays(model, X, y, num_classes: int, batch_size: int = 256):
    """compute macro-f1 for one set of windowed arrays."""
    y_pred = predict_classes(model, X, batch_size=batch_size)
    y_true = y.astype(np.int32)
    cm = confusion_matrix_np(y_true, y_pred, num_classes)
    macro_f1, f1_per_class = macro_f1_from_cm(cm)
    return macro_f1, f1_per_class, cm


class ValMacroF1Callback(tf.keras.callbacks.Callback):
    """compute validation macro-f1 at the end of each epoch."""
    def __init__(self, X_val, y_val, num_classes: int, batch_size: int):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.num_classes = num_classes
        self.batch_size = batch_size

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        macro_f1, _, _ = compute_macro_f1_from_arrays(
            self.model,
            self.X_val,
            self.y_val,
            self.num_classes,
            batch_size=self.batch_size,
        )
        logs["val_macro_f1"] = float(macro_f1)
        print(f"\nEpoch {epoch + 1}: val_macro_f1 = {macro_f1:.4f}", flush=True)


class BatchProgressCallback(tf.keras.callbacks.Callback):
    """print occasional batch progress during long training runs."""
    def __init__(self, print_every: int = 50):
        super().__init__()
        self.print_every = print_every

    def on_train_batch_end(self, batch, logs=None):
        if self.print_every > 0 and (batch + 1) % self.print_every == 0:
            logs = logs or {}
            loss = logs.get("loss", None)
            acc = logs.get("acc", None)
            if loss is not None and acc is not None:
                print(f"  batch {batch + 1}: loss={loss:.4f}, acc={acc:.4f}", flush=True)
            elif loss is not None:
                print(f"  batch {batch + 1}: loss={loss:.4f}", flush=True)
            else:
                print(f"  batch {batch + 1} done", flush=True)


def make_windowed_dataset(X, y, batch_size: int, shuffle: bool, seed: int):
    """
    build a generator-backed dataset for the window arrays.

    this avoids staging very large folds as tensorflow constants before training.
    """
    n = len(X)
    indices = np.arange(n, dtype=np.int32)
    rng = np.random.RandomState(seed)

    def gen():
        while True:
            idxs = indices.copy()
            if shuffle:
                rng.shuffle(idxs)
            for i in idxs:
                yield X[i].astype(np.float32), np.int32(y[i])

    output_signature = (
        tf.TensorSpec(shape=X.shape[1:], dtype=tf.float32),  # window by channels
        tf.TensorSpec(shape=(), dtype=tf.int32),             # scalar label
    )

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def compute_class_weights(y: np.ndarray, num_classes: int):
    """compute inverse-frequency class weights for sparse labels."""
    counts = np.bincount(y.astype(np.int32), minlength=num_classes).astype(np.float64)
    total = counts.sum()
    weights = {}
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = float(total / (num_classes * counts[c]))
        else:
            weights[c] = 1.0
    return weights


def norm_layer(use_layernorm: bool, name: str):
    """choose layer normalization or batch normalization."""
    if use_layernorm:
        return tf.keras.layers.LayerNormalization(name=name)
    return tf.keras.layers.BatchNormalization(name=name)


def build_windowed_cnn_bilstm(
    window_len: int,
    num_channels: int,
    num_classes: int,
    conv_filters: int,
    conv_kernel_size: int,
    conv_layers: int,
    conv_dropout: float,
    use_layernorm: bool,
    bilstm_units: int,
    bilstm_layers: int,
    lstm_dropout: float,
    recurrent_dropout: float,
    dense_units: int,
    dense_dropout: float,
):
    """
    build a cnn-bilstm model that outputs one label per window.
    """
    inp = tf.keras.Input(shape=(window_len, num_channels), name="input")
    x = inp

    # cnn front-end for local temporal patterns inside the window
    for i in range(conv_layers):
        x = tf.keras.layers.Conv1D(
            filters=conv_filters,
            kernel_size=conv_kernel_size,
            padding="same",
            use_bias=False,
            name=f"conv{i + 1}",
        )(x)
        x = norm_layer(use_layernorm, name=f"conv{i + 1}_norm")(x)
        x = tf.keras.layers.Activation("relu", name=f"conv{i + 1}_relu")(x)
        x = tf.keras.layers.Dropout(conv_dropout, name=f"conv{i + 1}_drop")(x)

    # bidirectional lstm layers model temporal structure within the window
    for i in range(bilstm_layers):
        return_sequences = (i < bilstm_layers - 1)
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                units=bilstm_units,
                return_sequences=return_sequences,
                dropout=lstm_dropout,
                recurrent_dropout=recurrent_dropout,
                name=f"lstm{i + 1}",
            ),
            merge_mode="concat",
            name=f"bilstm{i + 1}",
        )(x)

    # fallback if bilstm_layers is set to 0
    if len(x.shape) == 3:
        x = tf.keras.layers.GlobalAveragePooling1D(name="gap")(x)

    if dense_units > 0:
        x = tf.keras.layers.Dense(dense_units, activation="relu", name="dense1")(x)
        x = tf.keras.layers.Dropout(dense_dropout, name="dense1_drop")(x)

    logits = tf.keras.layers.Dense(num_classes, name="classifier")(x)
    out = tf.keras.layers.Activation("softmax", name="softmax")(logits)
    return tf.keras.Model(inp, out, name="cnn_bilstm_windowed")


def train_one_fold(fold_dir: str, out_dir: str, args):
    """train and evaluate one held-out participant fold."""
    os.makedirs(out_dir, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, class_list, meta = load_windowed_fold(fold_dir)

    num_classes = len(class_list)

    if X_train.ndim != 3:
        raise ValueError(f"Expected X_train shape (N,W,C), got {X_train.shape}")
    if y_train.ndim != 1:
        raise ValueError(f"Expected y_train shape (N,), got {y_train.shape}")

    window_len = int(X_train.shape[1])
    num_channels = int(X_train.shape[2])

    print(f"Train windows: {X_train.shape}", flush=True)
    print(f"Val windows:   {X_val.shape}", flush=True)
    print(f"Test windows:  {X_test.shape}", flush=True)

    train_ds = make_windowed_dataset(X_train, y_train, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_ds = make_windowed_dataset(X_val, y_val, batch_size=args.eval_batch_size, shuffle=False, seed=args.seed)
    test_ds = make_windowed_dataset(X_test, y_test, batch_size=args.eval_batch_size, shuffle=False, seed=args.seed)

    steps_per_epoch = int(math.ceil(len(X_train) / args.batch_size))
    validation_steps = int(math.ceil(len(X_val) / args.eval_batch_size))
    test_steps = int(math.ceil(len(X_test) / args.eval_batch_size))

    model = build_windowed_cnn_bilstm(
        window_len=window_len,
        num_channels=num_channels,
        num_classes=num_classes,
        conv_filters=args.conv_filters,
        conv_kernel_size=args.conv_kernel_size,
        conv_layers=args.conv_layers,
        conv_dropout=args.conv_dropout,
        use_layernorm=args.use_layernorm,
        bilstm_units=args.bilstm_units,
        bilstm_layers=args.bilstm_layers,
        lstm_dropout=args.lstm_dropout,
        recurrent_dropout=args.recurrent_dropout,
        dense_units=args.dense_units,
        dense_dropout=args.dense_dropout,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    val_f1_cb = ValMacroF1Callback(
        X_val=X_val,
        y_val=y_val,
        num_classes=num_classes,
        batch_size=args.eval_batch_size,
    )

    callbacks = [
        BatchProgressCallback(print_every=args.print_every),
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

    fit_kwargs = {}
    if args.use_class_weights:
        fit_kwargs["class_weight"] = compute_class_weights(y_train, num_classes)
        print(f"Class weights: {fit_kwargs['class_weight']}", flush=True)

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1,
        **fit_kwargs,
    )

    test_loss, test_acc = model.evaluate(test_ds, steps=test_steps, verbose=0)

    val_macro_f1, val_f1_per_class, val_cm = compute_macro_f1_from_arrays(
        model, X_val, y_val, num_classes, batch_size=args.eval_batch_size
    )
    test_macro_f1, test_f1_per_class, test_cm = compute_macro_f1_from_arrays(
        model, X_test, y_test, num_classes, batch_size=args.eval_batch_size
    )

    results = {
        "fold_dir": fold_dir,
        "out_dir": out_dir,
        "held_out_pid": meta.get("held_out_pid", None),
        "classes": class_list,
        "val_macro_f1": float(val_macro_f1),
        "val_f1_per_class": {class_list[i]: float(val_f1_per_class[i]) for i in range(num_classes)},
        "val_confusion_matrix": val_cm.tolist(),
        "test_acc": float(test_acc),
        "test_macro_f1": float(test_macro_f1),
        "test_f1_per_class": {class_list[i]: float(test_f1_per_class[i]) for i in range(num_classes)},
        "test_confusion_matrix": test_cm.tolist(),
        "cnn_bilstm_config": {
            "input_mode": "windowed",
            "label_mode": "many_to_one",
            "window_len": int(window_len),
            "num_channels": int(num_channels),
            "conv_filters": int(args.conv_filters),
            "conv_kernel_size": int(args.conv_kernel_size),
            "conv_layers": int(args.conv_layers),
            "conv_dropout": float(args.conv_dropout),
            "normalization": "LayerNorm" if args.use_layernorm else "BatchNorm",
            "bilstm_units": int(args.bilstm_units),
            "bilstm_layers": int(args.bilstm_layers),
            "lstm_dropout": float(args.lstm_dropout),
            "recurrent_dropout": float(args.recurrent_dropout),
            "dense_units": int(args.dense_units),
            "dense_dropout": float(args.dense_dropout),
            "bidirectional": True,
        },
        "train_config": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "lr": float(args.lr),
            "seed": int(args.seed),
            "selection_metric": "val_macro_f1",
            "use_class_weights": bool(args.use_class_weights),
        },
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    model.save(os.path.join(out_dir, "final.keras"))
    return results


def aggregate_results(all_results):
    """summarize metrics across completed lopo folds."""
    accs = np.array([r["test_acc"] for r in all_results], dtype=np.float32)
    f1s = np.array([r["test_macro_f1"] for r in all_results], dtype=np.float32)
    val_f1s = np.array([r["val_macro_f1"] for r in all_results], dtype=np.float32)

    cms = [np.array(r["test_confusion_matrix"], dtype=np.int64) for r in all_results]
    cm_sum = np.sum(cms, axis=0)

    summary = {
        "n_folds": int(len(all_results)),
        "val_macro_f1_mean": float(val_f1s.mean()),
        "val_macro_f1_std": float(val_f1s.std(ddof=1)) if len(val_f1s) > 1 else 0.0,
        "test_acc_mean": float(accs.mean()),
        "test_acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "test_macro_f1_mean": float(f1s.mean()),
        "test_macro_f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "confusion_matrix_sum": cm_sum.tolist(),
        "per_fold": [
            {
                "held_out_pid": r.get("held_out_pid"),
                "val_macro_f1": r["val_macro_f1"],
                "test_acc": r["test_acc"],
                "test_macro_f1": r["test_macro_f1"],
                "out_dir": r["out_dir"],
            }
            for r in all_results
        ],
    }
    return summary


def save_partial_summary(out_root: str, all_results):
    """write a partial summary after each completed fold."""
    if len(all_results) == 0:
        payload = {"n_folds_completed": 0, "per_fold": []}
    else:
        payload = aggregate_results(all_results)
        payload["n_folds_completed"] = len(all_results)

    path = os.path.join(out_root, "partial_summary.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    """parse arguments and run either one fold or all folds."""
    ap = argparse.ArgumentParser()

    ap.add_argument("--fold_dir", type=str, default=None,
                    help="Path to a single fold dir")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="Output dir for a single-fold run")
    ap.add_argument("--all_folds", action="store_true",
                    help="Train/eval on every fold_* directory under --folds_root")
    ap.add_argument("--folds_root", type=str, default="../../runs/windowed_folds",
                    help="Directory containing fold_* folders created by the windowed fold script")
    ap.add_argument("--out_root", type=str, default="../../runs/training_results/cnn_bilstm_windowed_lopo",
                    help="Root output directory for LOPO runs")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--print_every", type=int, default=1000)

    ap.add_argument("--conv_filters", type=int, default=64)
    ap.add_argument("--conv_kernel_size", type=int, default=5)
    ap.add_argument("--conv_layers", type=int, default=2)
    ap.add_argument("--conv_dropout", type=float, default=0.2)

    ap.add_argument("--bilstm_units", type=int, default=64)
    ap.add_argument("--bilstm_layers", type=int, default=1)
    ap.add_argument("--lstm_dropout", type=float, default=0.2)
    ap.add_argument("--recurrent_dropout", type=float, default=0.0)

    ap.add_argument("--dense_units", type=int, default=64)
    ap.add_argument("--dense_dropout", type=float, default=0.2)

    ap.add_argument("--use_batchnorm", action="store_true",
                    help="Use BatchNorm instead of LayerNorm in the CNN front-end.")
    ap.add_argument("--use_class_weights", action="store_true",
                    help="Apply inverse-frequency class weights during training.")

    args = ap.parse_args()
    args.use_layernorm = not args.use_batchnorm

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass

    if args.all_folds:
        fold_dirs = list_fold_dirs(args.folds_root)
        if len(fold_dirs) == 0:
            raise SystemExit(f"No fold_* directories found in: {args.folds_root}")

        os.makedirs(args.out_root, exist_ok=True)
        all_results = []
        failed_folds = []

        for fold_dir in fold_dirs:
            held_out = os.path.basename(fold_dir).replace("fold_", "")
            out_dir = os.path.join(args.out_root, f"cnn_bilstm_windowed_fold_{held_out}")

            print(f"\n[RUN] {fold_dir} -> {out_dir}", flush=True)
            try:
                r = train_one_fold(fold_dir, out_dir, args)
                all_results.append(r)
                save_partial_summary(args.out_root, all_results)
            except Exception as e:
                failed_folds.append({
                    "held_out_pid": held_out,
                    "fold_dir": fold_dir,
                    "out_dir": out_dir,
                    "error": repr(e),
                    "traceback": traceback.format_exc(),
                })
                with open(os.path.join(args.out_root, "failed_folds.json"), "w") as f:
                    json.dump(failed_folds, f, indent=2)
                print(f"[FAILED] fold {held_out}: {e}", flush=True)
            finally:
                tf.keras.backend.clear_session()
                gc.collect()

        if len(all_results) == 0:
            raise SystemExit("All folds failed. See failed_folds.json for details.")

        summary = aggregate_results(all_results)
        summary["failed_folds"] = failed_folds
        with open(os.path.join(args.out_root, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print("\n[LOPO SUMMARY]", flush=True)
        print(f"  completed folds: {summary['n_folds']}", flush=True)
        print(f"  failed folds:    {len(failed_folds)}", flush=True)
        print(f"  val macro f1:    {summary['val_macro_f1_mean']:.4f} +/- {summary['val_macro_f1_std']:.4f}", flush=True)
        print(f"  test acc:        {summary['test_acc_mean']:.4f} +/- {summary['test_acc_std']:.4f}", flush=True)
        print(f"  test macro f1:   {summary['test_macro_f1_mean']:.4f} +/- {summary['test_macro_f1_std']:.4f}", flush=True)
        print(f"\n[SAVED] {os.path.join(args.out_root, 'summary.json')}", flush=True)
        return

    if args.fold_dir is None:
        raise SystemExit("Provide --fold_dir for a single-fold run, or use --all_folds.")
    if args.out_dir is None:
        raise SystemExit("Provide --out_dir for a single-fold run.")

    try:
        train_one_fold(args.fold_dir, args.out_dir, args)
    finally:
        tf.keras.backend.clear_session()
        gc.collect()


if __name__ == "__main__":
    main()
