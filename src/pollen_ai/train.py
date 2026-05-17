from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _loss_for(activation: str, n_classes: int) -> str:
    if activation == "sigmoid" and n_classes == 1:
        return "binary_crossentropy"
    return "sparse_categorical_crossentropy"


def _configure_tensorflow_runtime(tf, mixed_precision: bool = False) -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        print("TensorFlow GPU detected:")
        for gpu in gpus:
            print(f"  - {gpu.name}")
    else:
        print("TensorFlow GPU not detected. Running on CPU.")

    if mixed_precision and gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled: mixed_float16")
    elif mixed_precision:
        print("Mixed precision requested but no GPU was detected; keeping float32 on CPU.")


def train_from_config(config_path: str | Path) -> dict[str, object]:
    """Train a modern Keras model using a YAML config."""
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    from pollen_ai.config import load_config, resolve_path
    from pollen_ai.images import load_dataset
    from pollen_ai.metrics import evaluate_labels
    from pollen_ai.modeling import build_vgg_classifier

    config = load_config(config_path)
    experiment = config.get("experiment", {})
    data = config.get("data", {})
    model_cfg = config.get("model", {})
    training = config.get("training", {})
    runtime = config.get("runtime", {})

    _configure_tensorflow_runtime(tf, mixed_precision=bool(runtime.get("mixed_precision", False)))

    seed = int(experiment.get("seed", 20))
    np.random.seed(seed)
    tf.random.set_seed(seed)

    dataset_dir = resolve_path(data["dataset_dir"])
    output_dir = resolve_path(data.get("output_dir", f"results/{experiment.get('name', 'run')}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    images, labels, label_names, filenames = load_dataset(
        dataset_dir=dataset_dir,
        extension=data.get("image_extension", "png"),
        width=int(model_cfg.get("resolution", 128)),
        classes=model_cfg.get("classes"),
        max_samples_per_class=training.get("max_samples_per_class"),
        seed=seed,
    )

    train_val_images, test_images, train_val_labels, test_labels, train_val_files, test_files = train_test_split(
        images,
        labels,
        filenames,
        test_size=float(training.get("test_size", 0.15)),
        random_state=seed,
        stratify=labels,
    )
    train_images, val_images, train_labels, val_labels, _, _ = train_test_split(
        train_val_images,
        train_val_labels,
        train_val_files,
        test_size=float(training.get("validation_size", 0.10)),
        random_state=seed,
        stratify=train_val_labels,
    )

    model = build_vgg_classifier(
        resolution=int(model_cfg.get("resolution", 128)),
        output_classes=len(label_names),
        activation=model_cfg.get("activation", "softmax"),
        deep_head=bool(model_cfg.get("deep_head", True)),
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=_loss_for(model_cfg.get("activation", "softmax"), len(label_names)),
        metrics=["accuracy"],
    )

    datagen = ImageDataGenerator(
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode="constant",
        cval=0,
        shear_range=0.15,
        rotation_range=45,
    )
    datagen.fit(train_images)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            save_best_only=True,
            monitor="val_loss",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=20,
            min_delta=0.001,
            cooldown=5,
            min_lr=0,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=100,
            min_delta=0.0001,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    batch_size = int(training.get("batch_size", 32))
    history = model.fit(
        datagen.flow(train_images, train_labels, batch_size=batch_size),
        steps_per_epoch=max(1, math.ceil(len(train_images) / batch_size)),
        epochs=int(training.get("epochs", 600)),
        validation_data=(val_images, val_labels),
        callbacks=callbacks,
    )

    model.save(output_dir / "final_model.keras")
    pd.DataFrame(history.history).to_csv(output_dir / "training_history.csv", index=False)
    with (output_dir / "labels.json").open("w", encoding="utf-8") as handle:
        json.dump(label_names, handle, indent=2)

    probabilities = model.predict(test_images)
    predicted_indexes = np.argmax(probabilities, axis=1)
    predicted_labels = [label_names[index] for index in predicted_indexes]
    true_labels = [label_names[index] for index in test_labels]
    pd.DataFrame(
        {
            "filename": test_files,
            "true_label": true_labels,
            "predicted_label": predicted_labels,
            "confidence": probabilities.max(axis=1),
        }
    ).to_csv(output_dir / "test_predictions.csv", index=False)

    metrics = evaluate_labels(
        y_true=true_labels,
        y_pred=predicted_labels,
        labels=label_names,
        output_dir=output_dir,
        run_name="test",
    )
    return {"output_dir": str(output_dir), **metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a modern pollen classifier.")
    parser.add_argument("--config", default="configs/train_triporate.yaml")
    args = parser.parse_args()
    outputs = train_from_config(args.config)
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
