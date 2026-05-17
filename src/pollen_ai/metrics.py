from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def labels_with_unknown(labels: list[str]) -> list[str]:
    """Append the unknown class if it is not already present."""
    return labels if "unknown" in labels else [*labels, "unknown"]


def predictions_with_threshold(
    probabilities: np.ndarray,
    labels: list[str],
    threshold: float,
) -> list[str]:
    """Convert probability rows to labels, assigning unknown below threshold."""
    final_labels = labels_with_unknown(labels)
    predicted: list[str] = []
    for row in probabilities:
        max_index = int(np.argmax(row))
        predicted.append("unknown" if float(row[max_index]) < threshold else labels[max_index])
    return [label if label in final_labels else "unknown" for label in predicted]


def evaluate_labels(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    output_dir: str | Path,
    run_name: str = "evaluation",
) -> dict[str, object]:
    """Save thesis-ready metrics as JSON, CSV, and a confusion matrix PNG."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    final_labels = labels_with_unknown(labels)

    report = classification_report(
        y_true,
        y_pred,
        labels=final_labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=final_labels)

    metrics_path = out / f"{run_name}_metrics.json"
    report_path = out / f"{run_name}_classification_report.csv"
    matrix_path = out / f"{run_name}_confusion_matrix.csv"
    figure_path = out / f"{run_name}_confusion_matrix.png"

    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    pd.DataFrame(report).transpose().to_csv(report_path)
    pd.DataFrame(matrix, index=final_labels, columns=final_labels).to_csv(matrix_path)
    plot_confusion_matrix(matrix, final_labels, figure_path)

    return {
        "metrics_json": str(metrics_path),
        "report_csv": str(report_path),
        "matrix_csv": str(matrix_path),
        "matrix_png": str(figure_path),
        "accuracy": report.get("accuracy", 0.0),
    }


def plot_confusion_matrix(matrix: np.ndarray, labels: list[str], output_path: str | Path) -> None:
    """Render a confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.7)))
    image = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(matrix.shape[1]),
        yticks=np.arange(matrix.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2.0 if matrix.size and matrix.max() else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                format(matrix[i, j], "d"),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
