"""Train one autoencoder (M0, M0c or M1) on training-normal Fan patches."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .data import load_condition
from .models import BUILDERS, macs_per_patch, param_counts
from .paths import RESULTS_ROOT
from .settings import SETTINGS

SEEDS = tuple(SETTINGS["training"]["seeds"])


class EpochTimer(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        logs["epoch_seconds"] = time.perf_counter() - self._start


def run_name(model_name: str, channels: int) -> str:
    return model_name if channels == 16 else f"{model_name}ch{channels}"


def build(model_name: str, channels: int = 16) -> keras.Model:
    if model_name == "M1":
        from .models import build_m1
        return build_m1(channels=channels, name=run_name(model_name, channels))
    return BUILDERS[model_name]()


def make_dataset(patches: np.ndarray, batch: int, seed: int, shuffle: bool,
                 threads: int) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((patches, patches))
    if shuffle:
        dataset = dataset.shuffle(min(len(patches), 50_000), seed=seed,
                                  reshuffle_each_iteration=True)
    dataset = dataset.batch(batch, drop_remainder=False)
    options = tf.data.Options()
    options.threading.private_threadpool_size = threads
    return dataset.with_options(options).prefetch(2)


def run(model_name: str, seed: int, epochs: int, channels: int, patience: int,
        out_root: Path, smoke: bool = False) -> dict:
    keras.utils.set_random_seed(seed)
    train_patches, _ = load_condition("native", "train")
    val_patches, _ = load_condition("native", "validation")
    x_train = np.ascontiguousarray(train_patches)
    x_val = np.ascontiguousarray(val_patches)

    batch = SETTINGS["training"]["batch_size"]
    lr = SETTINGS["training"]["learning_rate"]
    model = build(model_name, channels)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, epsilon=1e-8),
                  loss="mse")

    run_dir = out_root / f"{model.name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EpochTimer(),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(run_dir / "best.weights.h5"),
                                        monitor="val_loss", save_best_only=True,
                                        save_weights_only=True),
    ]
    start = time.perf_counter()
    history = model.fit(
        make_dataset(x_train, batch, seed, True, 8),
        validation_data=make_dataset(x_val, batch, seed, False, 4),
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=2 if os.environ.get("MACHINEEAR_VERBOSE") else 0,
    )
    seconds = time.perf_counter() - start
    h = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    model.load_weights(run_dir / "best.weights.h5")
    final_val = float(np.min(h["val_loss"]))
    record = {
        "model": model.name,
        "base_model": model_name,
        "channels": channels,
        "seed": seed,
        "params": param_counts(model),
        "macs_per_patch": macs_per_patch(model),
        "epochs_requested": epochs,
        "patience": patience,
        "epochs_run": len(h["loss"]),
        "best_epoch": int(np.argmin(h["val_loss"]) + 1),
        "val_loss": final_val,
        "train_seconds": seconds,
        "epoch_seconds": h["epoch_seconds"],
        "history": h,
        "batch_size": batch,
        "learning_rate": lr,
        "optimizer": "Adam",
        "threads": int(os.environ.get("TF_NUM_INTRAOP_THREADS", "8")),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2))
    np.savez(run_dir / "val_history.npz", train=h["loss"], val=h["val_loss"])
    print(f"{model.name} seed {seed}: best val MSE {final_val:.5f} "
          f"after {record['epochs_run']} epochs in {seconds:.1f}s", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("M0", "M0c", "M1"), required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "raw" / "runs")
    args = parser.parse_args()
    run(args.model, args.seed, args.epochs, args.channels, args.patience, args.out)


if __name__ == "__main__":
    main()
