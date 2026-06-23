#!/usr/bin/env python3
"""
train a random forest baseline on the windowed fold arrays.

the fold arrays are flattened from (windows, time, channels) into standard
tabular features, then a random forest is selected by validation macro-f1.
"""

import os
import json
import argparse
import copy
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


def load_fold(fold_dir):
    """load one windowed fold and its metadata."""
    X_train = np.load(os.path.join(fold_dir, "X_train.npy"))
    y_train = np.load(os.path.join(fold_dir, "y_train.npy"))
    X_val = np.load(os.path.join(fold_dir, "X_val.npy"))
    y_val = np.load(os.path.join(fold_dir, "y_val.npy"))
    X_test = np.load(os.path.join(fold_dir, "X_test.npy"))
    y_test = np.load(os.path.join(fold_dir, "y_test.npy"))

    with open(os.path.join(fold_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    return X_train, y_train, X_val, y_val, X_test, y_test, meta


def flatten_windows(X):
    """flatten window tensors into two-dimensional rf features."""
    if X.ndim == 3:
        return X.reshape(X.shape[0], -1)
    if X.ndim == 2:
        return X
    raise ValueError(f"Expected X to be 2D or 3D, got {X.shape}")


def remove_unknown_labels(X, y):
    """remove examples whose labels are marked unknown."""
    y = y.astype(np.int32)
    keep = y >= 0
    return X[keep], y[keep]


def get_class_weight_dict(y_train):
    """compute balanced class weights for labels present in training."""
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    return {int(c): float(w) for c, w in zip(classes, weights)}


def train_one_fold(fold_dir, out_dir, args):
    """train and evaluate the random forest for one held-out fold."""
    os.makedirs(out_dir, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, meta = load_fold(fold_dir)

    X_train, y_train = remove_unknown_labels(X_train, y_train)
    X_val, y_val = remove_unknown_labels(X_val, y_val)
    X_test, y_test = remove_unknown_labels(X_test, y_test)

    X_train = flatten_windows(X_train)
    X_val = flatten_windows(X_val)
    X_test = flatten_windows(X_test)

    class_weight_dict = get_class_weight_dict(y_train)

    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}, Test shape: {X_test.shape}", flush=True)

    clf = RandomForestClassifier(
        n_estimators=0,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        random_state=args.seed,
        n_jobs=-1,
        class_weight=class_weight_dict,
        warm_start=True,
        verbose=0,
    )

    n_steps = int(np.ceil(args.n_estimators / args.trees_per_step))
    best_val_f1 = -1.0
    best_clf = None
    training_log = []

    for step in range(1, n_steps + 1):
        n_trees = min(step * args.trees_per_step, args.n_estimators)
        clf.n_estimators = n_trees
        clf.fit(X_train, y_train)

        y_val_pred = clf.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)
        val_macro_f1 = f1_score(y_val, y_val_pred, average="macro")

        improved = val_macro_f1 > best_val_f1
        if improved:
            best_val_f1 = val_macro_f1
            best_clf = copy.deepcopy(clf)

        training_log.append({
            "step": step,
            "n_estimators": n_trees,
            "val_acc": float(val_acc),
            "val_macro_f1": float(val_macro_f1),
            "best_val_macro_f1": float(best_val_f1),
            "improved": bool(improved),
        })

        marker = " *" if improved else ""
        print(
            f"Epoch {step:02d}/{n_steps:02d} | "
            f"trees={n_trees:03d} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_macro_f1:.4f} | "
            f"best={best_val_f1:.4f}{marker}",
            flush=True,
        )

    clf = best_clf if best_clf is not None else clf

    model_path = os.path.join(out_dir, "best.joblib")
    joblib.dump(clf, model_path)

    y_val_pred = clf.predict(X_val)
    y_test_pred = clf.predict(X_test)

    val_acc = accuracy_score(y_val, y_val_pred)
    val_macro_f1 = f1_score(y_val, y_val_pred, average="macro")
    test_acc = accuracy_score(y_test, y_test_pred)
    test_macro_f1 = f1_score(y_test, y_test_pred, average="macro")

    labels = sorted(np.unique(np.concatenate([y_train, y_val, y_test])).tolist())
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)

    results = {
        "fold_dir": fold_dir,
        "out_dir": out_dir,
        "held_out_pid": meta.get("held_out_pid"),
        "model_path": model_path,
        "val_acc": float(val_acc),
        "val_macro_f1": float(val_macro_f1),
        "test_acc": float(test_acc),
        "test_macro_f1": float(test_macro_f1),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "rf_config": {
            "n_estimators_requested": int(args.n_estimators),
            "n_estimators_selected": int(clf.n_estimators),
            "trees_per_step": int(args.trees_per_step),
            "max_depth": args.max_depth,
            "min_samples_leaf": int(args.min_samples_leaf),
            "max_features": args.max_features,
            "class_weight": class_weight_dict,
            "seed": int(args.seed),
            "input_flattened": True,
            "selection_metric": "val_macro_f1",
        },
        "input_shapes": {
            "X_train_flat": list(X_train.shape),
            "X_val_flat": list(X_val.shape),
            "X_test_flat": list(X_test.shape),
        },
        "training_log": training_log,
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(
        f"[DONE] {meta.get('held_out_pid')} | "
        f"selected_trees={clf.n_estimators} | "
        f"val_f1={val_macro_f1:.4f} | "
        f"test_f1={test_macro_f1:.4f} | "
        f"test_acc={test_acc:.4f}",
        flush=True,
    )

    return results


def aggregate_results(all_results):
    """summarize random forest metrics across lopo folds."""
    accs = np.array([r["test_acc"] for r in all_results], dtype=np.float32)
    f1s = np.array([r["test_macro_f1"] for r in all_results], dtype=np.float32)
    val_accs = np.array([r["val_acc"] for r in all_results], dtype=np.float32)
    val_f1s = np.array([r["val_macro_f1"] for r in all_results], dtype=np.float32)

    cms = [np.array(r["confusion_matrix"], dtype=np.int64) for r in all_results]
    cm_sum = np.sum(cms, axis=0)

    return {
        "n_folds": int(len(all_results)),
        "val_acc_mean": float(val_accs.mean()),
        "val_acc_std": float(val_accs.std(ddof=1)),
        "val_macro_f1_mean": float(val_f1s.mean()),
        "val_macro_f1_std": float(val_f1s.std(ddof=1)),
        "test_acc_mean": float(accs.mean()),
        "test_acc_std": float(accs.std(ddof=1)),
        "test_macro_f1_mean": float(f1s.mean()),
        "test_macro_f1_std": float(f1s.std(ddof=1)),
        "confusion_matrix_sum": cm_sum.tolist(),
        "labels": all_results[0]["labels"],
        "per_fold": [
            {
                "held_out_pid": r["held_out_pid"],
                "val_acc": r["val_acc"],
                "val_macro_f1": r["val_macro_f1"],
                "test_acc": r["test_acc"],
                "test_macro_f1": r["test_macro_f1"],
                "selected_trees": r["rf_config"]["n_estimators_selected"],
                "model_path": r["model_path"],
                "out_dir": r["out_dir"],
            }
            for r in all_results
        ],
    }


def list_fold_dirs(folds_root):
    """collect fold directories that contain metadata."""
    return [
        os.path.join(folds_root, d)
        for d in sorted(os.listdir(folds_root))
        if d.startswith("fold_")
        and os.path.isdir(os.path.join(folds_root, d))
        and os.path.exists(os.path.join(folds_root, d, "meta.json"))
    ]


def main():
    """parse arguments and run all random forest folds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds_root", type=str, required=True)
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument("--all_folds", action="store_true")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--trees_per_step", type=int, default=25)
    parser.add_argument("--max_depth", type=int, default=20)
    parser.add_argument("--min_samples_leaf", type=int, default=2)
    parser.add_argument("--max_features", type=str, default="sqrt")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not args.all_folds:
        raise SystemExit("This script expects --all_folds.")

    fold_dirs = list_fold_dirs(args.folds_root)
    os.makedirs(args.out_root, exist_ok=True)

    all_results = []

    for fold_dir in fold_dirs:
        pid = os.path.basename(fold_dir).replace("fold_", "")
        out_dir = os.path.join(args.out_root, f"rf_fold_{pid}")

        print("\n" + "=" * 100, flush=True)
        print(f"[RUN] {fold_dir} -> {out_dir}", flush=True)
        print("=" * 100, flush=True)

        all_results.append(train_one_fold(fold_dir, out_dir, args))

    summary = aggregate_results(all_results)

    summary_path = os.path.join(args.out_root, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== RANDOM FOREST SUMMARY =====", flush=True)
    print(f"Folds:        {summary['n_folds']}", flush=True)
    print(f"Val F1:       {summary['val_macro_f1_mean']:.4f} +/- {summary['val_macro_f1_std']:.4f}", flush=True)
    print(f"Test F1:      {summary['test_macro_f1_mean']:.4f} +/- {summary['test_macro_f1_std']:.4f}", flush=True)
    print(f"Test Acc:     {summary['test_acc_mean']:.4f} +/- {summary['test_acc_std']:.4f}", flush=True)
    print(f"\nSaved to:\n{summary_path}", flush=True)


if __name__ == "__main__":
    main()
