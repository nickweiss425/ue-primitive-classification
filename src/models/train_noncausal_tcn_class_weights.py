#!/usr/bin/env python3
"""
train the noncausal full-sequence tcn with class-weighted sample weights.

this variant keeps the same full-sequence masking setup as the regular tcn
trainer, but multiplies supervised training timesteps by inverse-frequency class
weights.
"""

import os
import json
import argparse
import numpy as np
import tensorflow as tf


def load_fullseq_fold(fold_dir: str):
    """load one full-sequence fold and its masks."""
    def load_obj(name):
        return np.load(os.path.join(fold_dir, name), allow_pickle=True)

    X_train = load_obj("X_train.npy")
    y_train = load_obj("y_train.npy")
    m_train = load_obj("mask_train.npy")

    X_val = load_obj("X_val.npy")
    y_val = load_obj("y_val.npy")
    m_val = load_obj("mask_val.npy")

    X_test = load_obj("X_test.npy")
    y_test = load_obj("y_test.npy")
    m_test = load_obj("mask_test.npy")

    with open(os.path.join(fold_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    return (
        X_train, y_train, m_train,
        X_val, y_val, m_val,
        X_test, y_test, m_test,
        meta["class_list"], meta
    )


def list_fold_dirs(folds_root: str):
    """collect fold directories that contain metadata."""
    return [
        os.path.join(folds_root, name)
        for name in sorted(os.listdir(folds_root))
        if name.startswith("fold_")
        and os.path.isdir(os.path.join(folds_root, name))
        and os.path.exists(os.path.join(folds_root, name, "meta.json"))
    ]


def compute_class_weights_fullseq(y_obj, m_obj, num_classes):
    """compute class weights from supervised timesteps only."""
    counts = np.zeros(num_classes, dtype=np.float64)

    for y, m in zip(y_obj, m_obj):
        y = y.astype(np.int32)
        m = m.astype(np.float32)
        keep = (m > 0.5) & (y >= 0)
        if np.any(keep):
            counts += np.bincount(y[keep], minlength=num_classes)

    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights.astype(np.float32), counts.astype(np.int64)


def confusion_matrix_np(y_true, y_pred, num_classes):
    """build a simple numpy confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def macro_f1_from_cm(cm):
    """compute macro-f1 and per-class f1 values from a confusion matrix."""
    f1s = []
    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(float(2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)), f1s


def masked_time_weighted_accuracy(y_true_list, y_pred_list, mask_list):
    """compute sample accuracy only on supervised timesteps."""
    correct, total = 0.0, 0.0
    for yt, yp, m in zip(y_true_list, y_pred_list, mask_list):
        keep = m > 0.5
        if np.any(keep):
            correct += float(np.sum(yt[keep] == yp[keep]))
            total += float(np.sum(keep))
    return float(correct / total) if total > 0 else 0.0


def compute_masked_macro_f1(model, X_obj, y_obj, m_obj, num_classes):
    """compute macro-f1 after flattening all supervised timesteps."""
    y_true_flat, y_pred_flat = [], []

    for X_i, y_i, m_i in zip(X_obj, y_obj, m_obj):
        prob = model.predict(X_i.astype(np.float32)[None, ...], verbose=0)[0]
        y_pred = np.argmax(prob, axis=-1).astype(np.int32)

        keep = (m_i.astype(np.float32) > 0.5) & (y_i.astype(np.int32) >= 0)
        if np.any(keep):
            y_true_flat.append(y_i[keep].astype(np.int32))
            y_pred_flat.append(y_pred[keep].astype(np.int32))

    if not y_true_flat:
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        return 0.0, [0.0] * num_classes, cm

    y_true_flat = np.concatenate(y_true_flat)
    y_pred_flat = np.concatenate(y_pred_flat)
    cm = confusion_matrix_np(y_true_flat, y_pred_flat, num_classes)
    macro_f1, f1_per_class = macro_f1_from_cm(cm)
    return macro_f1, f1_per_class, cm


class ValMacroF1Callback(tf.keras.callbacks.Callback):
    """compute masked validation macro-f1 at the end of each epoch."""
    def __init__(self, X_val, y_val, m_val, num_classes):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.m_val = m_val
        self.num_classes = num_classes

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        macro_f1, _, _ = compute_masked_macro_f1(
            self.model, self.X_val, self.y_val, self.m_val, self.num_classes
        )
        logs["val_macro_f1"] = float(macro_f1)
        print(f"\nEpoch {epoch + 1}: val_macro_f1 = {macro_f1:.4f}")


def make_fullseq_dataset(X_obj, y_obj, m_obj, shuffle, seed, class_weights=None):
    """build an infinite full-sequence dataset with optional class weights."""
    n = len(X_obj)
    indices = np.arange(n, dtype=np.int32)
    rng = np.random.RandomState(seed)

    def gen():
        while True:
            idxs = indices.copy()
            if shuffle:
                rng.shuffle(idxs)

            for i in idxs:
                X = X_obj[i].astype(np.float32)
                y = y_obj[i].astype(np.int32)
                m = m_obj[i].astype(np.float32)

                y_fixed = np.where(y < 0, 0, y).astype(np.int32)

                sample_weight = m.copy()
                if class_weights is not None:
                    sample_weight = sample_weight * class_weights[y_fixed]

                yield X, y_fixed, sample_weight.astype(np.float32)

    output_signature = (
        tf.TensorSpec(shape=(None, None), dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.int32),
        tf.TensorSpec(shape=(None,), dtype=tf.float32),
    )

    return tf.data.Dataset.from_generator(
        gen, output_signature=output_signature
    ).batch(1).prefetch(tf.data.AUTOTUNE)


def tcn_residual_block(x, filters, kernel_size, dilation, dropout, use_layernorm, name):
    """build one noncausal residual tcn block."""
    in_ch = x.shape[-1]

    def norm_layer(nm):
        return tf.keras.layers.LayerNormalization(name=nm) if use_layernorm else tf.keras.layers.BatchNormalization(name=nm)

    y = tf.keras.layers.Conv1D(filters, kernel_size, dilation_rate=dilation, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    y = norm_layer(f"{name}_norm1")(y)
    y = tf.keras.layers.Activation("relu", name=f"{name}_relu1")(y)
    y = tf.keras.layers.Dropout(dropout, name=f"{name}_drop1")(y)

    y = tf.keras.layers.Conv1D(filters, kernel_size, dilation_rate=dilation, padding="same", use_bias=False, name=f"{name}_conv2")(y)
    y = norm_layer(f"{name}_norm2")(y)
    y = tf.keras.layers.Activation("relu", name=f"{name}_relu2")(y)
    y = tf.keras.layers.Dropout(dropout, name=f"{name}_drop2")(y)

    if in_ch != filters:
        shortcut = tf.keras.layers.Conv1D(filters, 1, padding="same", use_bias=False, name=f"{name}_proj")(x)
        shortcut = norm_layer(f"{name}_proj_norm")(shortcut)
    else:
        shortcut = x

    out = tf.keras.layers.Add(name=f"{name}_add")([shortcut, y])
    return tf.keras.layers.Activation("relu", name=f"{name}_out_relu")(out)


def build_noncausal_dense_tcn(num_channels, num_classes, filters, kernel_size, n_blocks, dropout, use_layernorm):
    """build the full noncausal dense tcn model."""
    inp = tf.keras.Input(shape=(None, num_channels), name="input")
    x = inp

    for i in range(n_blocks):
        x = tcn_residual_block(
            x,
            filters=filters,
            kernel_size=kernel_size,
            dilation=2 ** i,
            dropout=dropout,
            use_layernorm=use_layernorm,
            name=f"tcn_b{i + 1}_d{2 ** i}",
        )

    logits = tf.keras.layers.Conv1D(num_classes, 1, padding="same", name="logits_1x1")(x)
    out = tf.keras.layers.Activation("softmax", name="softmax")(logits)
    return tf.keras.Model(inp, out, name="noncausal_dense_tcn")


def infer_num_channels(X_obj):
    """infer the feature count from the first nonempty sequence."""
    for x in X_obj:
        if x is not None and len(x) > 0:
            return int(x.shape[1])
    raise RuntimeError("Could not infer num_channels.")


def train_one_fold(fold_dir, out_dir, args):
    """train and evaluate one held-out participant fold."""
    os.makedirs(out_dir, exist_ok=True)

    (
        X_train, y_train, m_train,
        X_val, y_val, m_val,
        X_test, y_test, m_test,
        class_list, meta
    ) = load_fullseq_fold(fold_dir)

    num_classes = len(class_list)
    num_channels = infer_num_channels(X_train)

    class_weights, class_counts = compute_class_weights_fullseq(y_train, m_train, num_classes)

    print("Class counts:", {class_list[i]: int(class_counts[i]) for i in range(num_classes)})
    print("Class weights:", {class_list[i]: float(class_weights[i]) for i in range(num_classes)})

    train_ds = make_fullseq_dataset(
        X_train, y_train, m_train,
        shuffle=True,
        seed=args.seed,
        class_weights=class_weights,
    )

    # validation and test use only the mask, not class weights
    val_ds = make_fullseq_dataset(
        X_val, y_val, m_val,
        shuffle=False,
        seed=args.seed,
        class_weights=None,
    )
    test_ds = make_fullseq_dataset(
        X_test, y_test, m_test,
        shuffle=False,
        seed=args.seed,
        class_weights=None,
    )

    steps_per_epoch = max(1, len(X_train))
    validation_steps = max(1, len(X_val))
    test_steps = max(1, len(X_test))

    model = build_noncausal_dense_tcn(
        num_channels=num_channels,
        num_classes=num_classes,
        filters=args.filters,
        kernel_size=args.kernel_size,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
        use_layernorm=args.use_layernorm,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    val_f1_cb = ValMacroF1Callback(X_val, y_val, m_val, num_classes)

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

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(test_ds, steps=test_steps, verbose=0)

    y_pred_list = []
    for X_i in X_test:
        prob = model.predict(X_i.astype(np.float32)[None, ...], verbose=0)[0]
        y_pred_list.append(np.argmax(prob, axis=-1).astype(np.int32))

    y_true_flat, y_pred_flat = [], []
    for yt, yp, m in zip(y_test, y_pred_list, m_test):
        keep = (m.astype(np.float32) > 0.5) & (yt.astype(np.int32) >= 0)
        if np.any(keep):
            y_true_flat.append(yt[keep].astype(np.int32))
            y_pred_flat.append(yp[keep].astype(np.int32))

    if y_true_flat:
        y_true_flat = np.concatenate(y_true_flat)
        y_pred_flat = np.concatenate(y_pred_flat)
        cm = confusion_matrix_np(y_true_flat, y_pred_flat, num_classes)
        macro_f1, f1_per_class = macro_f1_from_cm(cm)
        masked_acc = masked_time_weighted_accuracy(y_test, y_pred_list, m_test)
    else:
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        macro_f1 = 0.0
        f1_per_class = [0.0] * num_classes
        masked_acc = 0.0

    val_macro_f1, val_f1_per_class, val_cm = compute_masked_macro_f1(
        model, X_val, y_val, m_val, num_classes
    )

    results = {
        "fold_dir": fold_dir,
        "out_dir": out_dir,
        "held_out_pid": meta.get("held_out_pid", None),
        "classes": class_list,
        "val_macro_f1_masked": float(val_macro_f1),
        "val_f1_per_class": {class_list[i]: float(val_f1_per_class[i]) for i in range(num_classes)},
        "val_confusion_matrix": val_cm.tolist(),
        "test_acc_keras_masked": float(test_acc),
        "test_acc_time_weighted_masked": float(masked_acc),
        "test_macro_f1_masked": float(macro_f1),
        "f1_per_class": {class_list[i]: float(f1_per_class[i]) for i in range(num_classes)},
        "confusion_matrix": cm.tolist(),
        "tcn_config": {
            "filters": int(args.filters),
            "kernel_size": int(args.kernel_size),
            "n_blocks": int(args.n_blocks),
            "dropout": float(args.dropout),
            "causal": False,
            "padding": "same",
            "normalization": "LayerNorm" if args.use_layernorm else "BatchNorm",
        },
        "train_config": {
            "epochs": int(args.epochs),
            "batch_size": 1,
            "lr": float(args.lr),
            "seed": int(args.seed),
            "patience": int(args.patience),
            "selection_metric": "val_macro_f1",
            "class_weighting": "inverse_frequency",
            "class_weights": {class_list[i]: float(class_weights[i]) for i in range(num_classes)},
            "class_counts": {class_list[i]: int(class_counts[i]) for i in range(num_classes)},
            "unknown_label_masked": True,
        },
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    model.save(os.path.join(out_dir, "final.keras"))
    return results


def aggregate_results(all_results):
    """summarize metrics across all lopo folds."""
    accs = np.array([r["test_acc_time_weighted_masked"] for r in all_results], dtype=np.float32)
    f1s = np.array([r["test_macro_f1_masked"] for r in all_results], dtype=np.float32)
    val_f1s = np.array([r["val_macro_f1_masked"] for r in all_results], dtype=np.float32)

    cms = [np.array(r["confusion_matrix"], dtype=np.int64) for r in all_results]

    return {
        "n_folds": int(len(all_results)),
        "val_macro_f1_mean": float(val_f1s.mean()),
        "val_macro_f1_std": float(val_f1s.std(ddof=1)) if len(val_f1s) > 1 else 0.0,
        "test_acc_mean": float(accs.mean()),
        "test_acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "test_macro_f1_mean": float(f1s.mean()),
        "test_macro_f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "confusion_matrix_sum": np.sum(cms, axis=0).tolist(),
        "per_fold": [
            {
                "held_out_pid": r.get("held_out_pid"),
                "val_macro_f1": r["val_macro_f1_masked"],
                "test_acc": r["test_acc_time_weighted_masked"],
                "test_macro_f1": r["test_macro_f1_masked"],
                "out_dir": r["out_dir"],
            }
            for r in all_results
        ],
    }


def main():
    """parse arguments and run either one fold or all folds."""
    ap = argparse.ArgumentParser()

    ap.add_argument("--fold_dir", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--all_folds", action="store_true")
    ap.add_argument("--folds_root", type=str, default="../../runs/full_sequence_folds")
    ap.add_argument("--out_root", type=str, default="../../runs/training_results/tcn_fullseq_noncausal_lopo")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=7)

    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--kernel_size", type=int, default=3)
    ap.add_argument("--n_blocks", type=int, default=7)
    ap.add_argument("--dropout", type=float, default=0.2)

    ap.add_argument("--use_batchnorm", action="store_true")

    args = ap.parse_args()
    args.use_layernorm = not args.use_batchnorm

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    if args.all_folds:
        fold_dirs = list_fold_dirs(args.folds_root)
        if not fold_dirs:
            raise SystemExit(f"No fold_* directories found in: {args.folds_root}")

        os.makedirs(args.out_root, exist_ok=True)

        all_results = []
        for fold_dir in fold_dirs:
            held_out = os.path.basename(fold_dir).replace("fold_", "")
            out_dir = os.path.join(args.out_root, f"tcn_fullseq_noncausal_fold_{held_out}")

            print(f"\n[RUN] {fold_dir} -> {out_dir}")
            result = train_one_fold(fold_dir, out_dir, args)
            all_results.append(result)
            tf.keras.backend.clear_session()

        summary = aggregate_results(all_results)
        with open(os.path.join(args.out_root, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print("\n[LOPO SUMMARY]")
        print(f"  folds:         {summary['n_folds']}")
        print(f"  val macro f1:  {summary['val_macro_f1_mean']:.4f} +/- {summary['val_macro_f1_std']:.4f}")
        print(f"  test acc:      {summary['test_acc_mean']:.4f} +/- {summary['test_acc_std']:.4f}")
        print(f"  test macro f1: {summary['test_macro_f1_mean']:.4f} +/- {summary['test_macro_f1_std']:.4f}")
        return

    if args.fold_dir is None or args.out_dir is None:
        raise SystemExit("Provide --fold_dir and --out_dir, or use --all_folds.")

    train_one_fold(args.fold_dir, args.out_dir, args)


if __name__ == "__main__":
    main()
