from __future__ import annotations

import argparse
from pathlib import Path


def evaluate_csv(
    predictions_csv: str | Path,
    output_dir: str | Path,
    true_col: str = "true_label",
    pred_col: str = "predicted_label",
    run_name: str = "evaluation",
) -> dict[str, object]:
    """Evaluate a CSV containing true and predicted labels."""
    import pandas as pd

    from pollen_ai.metrics import evaluate_labels

    data = pd.read_csv(predictions_csv)
    missing = {true_col, pred_col}.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns in predictions CSV: {sorted(missing)}")
    labels = sorted(set(data[true_col].dropna()) | set(data[pred_col].dropna()))
    return evaluate_labels(
        y_true=data[true_col].astype(str).tolist(),
        y_pred=data[pred_col].astype(str).tolist(),
        labels=labels,
        output_dir=output_dir,
        run_name=run_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pollen predictions for thesis reporting.")
    parser.add_argument("predictions_csv", help="CSV with true_label and predicted_label columns.")
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--true-col", default="true_label")
    parser.add_argument("--pred-col", default="predicted_label")
    parser.add_argument("--run-name", default="evaluation")
    args = parser.parse_args()

    outputs = evaluate_csv(
        predictions_csv=args.predictions_csv,
        output_dir=args.output_dir,
        true_col=args.true_col,
        pred_col=args.pred_col,
        run_name=args.run_name,
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
