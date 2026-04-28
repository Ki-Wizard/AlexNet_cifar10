"""Train AlexNet-style CIFAR-10 experiments.

Examples:
    python train.py --model baseline --epochs 3
    python train.py --model improved --epochs 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(PROJECT_DIR / ".keras"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from models import build_baseline_alexnet, build_improved_alexnet


CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AlexNet CIFAR-10 experiment runner")
    parser.add_argument("--model", choices=["baseline", "improved"], required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--augment-copies", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    run_dir = make_run_dir(args.results_dir, args.model)
    print(f"Saving outputs to: {run_dir}", flush=True)

    print("Loading CIFAR-10...", flush=True)
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_train, x_val, y_train, y_val = prepare_data(
        x_train,
        y_train,
        validation_size=args.validation_size,
        seed=args.seed,
    )
    if args.train_limit is not None:
        x_train = x_train[: args.train_limit]
        y_train = y_train[: args.train_limit]
    x_test = x_test.astype("float32") / 255.0
    if args.test_limit is not None:
        x_test = x_test[: args.test_limit]
        y_test = y_test[: args.test_limit]

    if args.model == "improved" and args.augment_copies > 0:
        print(f"Applying offline data augmentation: copies={args.augment_copies}", flush=True)
        x_train, y_train = augment_training_data(
            x_train,
            y_train,
            copies=args.augment_copies,
            seed=args.seed,
            batch_size=args.batch_size,
        )

    print(
        f"Dataset ready: train={len(x_train)}, validation={len(x_val)}, test={len(x_test)}",
        flush=True,
    )

    print(f"Building {args.model} model...", flush=True)
    model = build_model(args.model)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    print(f"Compiled model with {model.count_params():,} parameters", flush=True)

    print("Writing model summary...", flush=True)
    save_model_summary(model, run_dir / "model_summary.txt")

    print("Starting training...", flush=True)
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(x_val, y_val),
        callbacks=build_callbacks(args.model, run_dir),
        verbose=2,
    )

    print("Evaluating test set...", flush=True)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    metrics = summarize_metrics(history.history, test_loss, test_accuracy, args)

    write_history_csv(history.history, run_dir / "history.csv")
    write_metrics_json(metrics, run_dir / "metrics.json")
    append_summary_csv(metrics, args.results_dir / "summary.csv")
    plot_history(history.history, run_dir / "learning_curves.png")

    model.save_weights(run_dir / "final_model.weights.h5")
    print_report(metrics)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def make_run_dir(results_dir: Path, model_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_dir / f"{model_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def prepare_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    validation_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = x_train.astype("float32") / 255.0

    indices = np.arange(len(x_train))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_indices = indices[:validation_size]
    train_indices = indices[validation_size:]

    return (
        x_train[train_indices],
        x_train[val_indices],
        y_train[train_indices],
        y_train[val_indices],
    )


def build_model(model_name: str) -> keras.Model:
    if model_name == "baseline":
        return build_baseline_alexnet()
    if model_name == "improved":
        return build_improved_alexnet()
    raise ValueError(f"Unknown model: {model_name}")


def augment_training_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    copies: int,
    seed: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    augmentor = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal", seed=seed),
            keras.layers.RandomTranslation(0.1, 0.1, seed=seed + 1),
            keras.layers.RandomRotation(0.08, seed=seed + 2),
            keras.layers.RandomZoom(0.1, seed=seed + 3),
        ],
        name="offline_augmentation",
    )

    augmented_batches: list[np.ndarray] = [x_train]
    augmented_labels: list[np.ndarray] = [y_train]

    for _ in range(copies):
        copy_batches = []
        for start in range(0, len(x_train), batch_size):
            batch = x_train[start : start + batch_size]
            copy_batches.append(augmentor(batch, training=True).numpy().astype("float32"))
        augmented_batches.append(np.concatenate(copy_batches, axis=0))
        augmented_labels.append(y_train.copy())

    return np.concatenate(augmented_batches, axis=0), np.concatenate(augmented_labels, axis=0)


def build_callbacks(model_name: str, run_dir: Path) -> list[keras.callbacks.Callback]:
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.ModelCheckpoint(
            filepath=run_dir / "best_model.weights.h5",
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        )
    ]

    if model_name == "improved":
        callbacks.extend(
            [
                keras.callbacks.EarlyStopping(
                    monitor="val_accuracy",
                    mode="max",
                    patience=8,
                    restore_best_weights=True,
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=4,
                    min_lr=1e-6,
                    verbose=1,
                ),
            ]
        )

    return callbacks


def save_model_summary(model: keras.Model, path: Path) -> None:
    lines: list[str] = []
    model.summary(print_fn=lines.append)
    path.write_text("\n".join(lines), encoding="utf-8")


def summarize_metrics(
    history: dict[str, list[float]],
    test_loss: float,
    test_accuracy: float,
    args: argparse.Namespace,
) -> dict[str, float | int | str]:
    final_train_acc = float(history["accuracy"][-1])
    final_val_acc = float(history["val_accuracy"][-1])
    best_val_acc = float(max(history["val_accuracy"]))
    best_epoch = int(np.argmax(history["val_accuracy"]) + 1)

    return {
        "model": args.model,
        "epochs_requested": args.epochs,
        "epochs_ran": len(history["loss"]),
        "batch_size": args.batch_size,
        "train_samples": int(
            (args.train_limit if args.train_limit is not None else 50000 - args.validation_size)
            * (args.augment_copies + 1 if args.model == "improved" else 1)
        ),
        "augment_copies": args.augment_copies if args.model == "improved" else 0,
        "validation_samples": int(args.validation_size),
        "test_samples": int(args.test_limit or 10000),
        "learning_rate": args.learning_rate,
        "final_train_accuracy": final_train_acc,
        "final_validation_accuracy": final_val_acc,
        "best_validation_accuracy": best_val_acc,
        "best_epoch": best_epoch,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "overfitting_gap": final_train_acc - final_val_acc,
    }


def write_history_csv(history: dict[str, list[float]], path: Path) -> None:
    metric_names = list(history.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", *metric_names])
        for epoch in range(len(history["loss"])):
            writer.writerow([epoch + 1, *[history[name][epoch] for name in metric_names]])


def write_metrics_json(metrics: dict[str, float | int | str], path: Path) -> None:
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def append_summary_csv(metrics: dict[str, float | int | str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(metrics.keys())
    file_exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(metrics)


def plot_history(history: dict[str, list[float]], path: Path) -> None:
    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["accuracy"], label="train")
    plt.plot(epochs, history["val_accuracy"], label="validation")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="validation")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def print_report(metrics: dict[str, float | int | str]) -> None:
    print("\nFinal result")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"- {key}: {value:.4f}")
        else:
            print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
