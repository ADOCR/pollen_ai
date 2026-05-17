from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_labels(labels_path: str | Path) -> list[str]:
    with Path(labels_path).open("r", encoding="utf-8") as handle:
        labels = json.load(handle)
    if not isinstance(labels, list):
        raise ValueError(f"Expected a label list in {labels_path}")
    return [str(label) for label in labels]


def _configure_tensorflow_runtime(tf) -> None:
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


def predict_directory(
    model_path: str | Path,
    labels_path: str | Path,
    input_dir: str | Path,
    output_csv: str | Path,
    resolution: int = 128,
    threshold: float = 0.7,
    extension: str = "png",
) -> Path:
    """Run a saved Keras model over a directory tree and write predictions."""
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    from pollen_ai.images import process_image
    from pollen_ai.metrics import predictions_with_threshold

    _configure_tensorflow_runtime(tf)

    labels = _load_labels(labels_path)
    model = tf.keras.models.load_model(model_path)
    image_paths = sorted(Path(input_dir).rglob(f"*.{extension}"))
    if not image_paths:
        raise ValueError(f"No .{extension} images found in {input_dir}")

    images = np.asarray([process_image(path, resolution) for path in image_paths], dtype=np.float32)
    probabilities = model.predict(images)
    predicted = predictions_with_threshold(probabilities, labels, threshold)
    rows = []
    for path, row, label in zip(image_paths, probabilities, predicted, strict=True):
        record = {
            "filename": str(path),
            "sample": path.parent.name,
            "predicted_label": label,
            "confidence": float(row.max()),
        }
        for class_label, value in zip(labels, row, strict=True):
            record[f"prob_{class_label}"] = float(value)
        rows.append(record)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict pollen classes with a saved modern model.")
    parser.add_argument("--model", required=True, help="Path to final_model.keras or best_model.keras.")
    parser.add_argument("--labels", required=True, help="Path to labels.json.")
    parser.add_argument("--input-dir", default="fossil_test_sample")
    parser.add_argument("--output-csv", default="results/predictions.csv")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--extension", default="png")
    args = parser.parse_args()

    output_path = predict_directory(
        model_path=args.model,
        labels_path=args.labels,
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        resolution=args.resolution,
        threshold=args.threshold,
        extension=args.extension,
    )
    print(f"predictions_csv: {output_path}")


if __name__ == "__main__":
    main()
