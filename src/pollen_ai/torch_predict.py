from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pollen_ai.torch_data import PollenTorchDataset
from pollen_ai.torch_train import _build_transforms, _device_info


def predict_directory(
    checkpoint_path: str | Path,
    input_dir: str | Path,
    output_csv: str | Path,
    extension: str = "png",
    batch_size: int = 32,
    num_workers: int = 4,
) -> Path:
    import timm
    import torch
    from torch.utils.data import DataLoader

    device = _device_info(torch)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    label_names = checkpoint["label_names"]
    image_size = int(checkpoint.get("image_size", 224))
    model_name = checkpoint["model_name"]
    model = timm.create_model(model_name, pretrained=False, num_classes=len(label_names)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image_paths = sorted(Path(input_dir).rglob(f"*.{extension}"))
    if not image_paths:
        raise ValueError(f"No .{extension} images found in {input_dir}")
    dataset = PollenTorchDataset(image_paths, labels=None, transform=_build_transforms(image_size, {}, False))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for images, filenames in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()
            for filename, row in zip(filenames, probabilities, strict=True):
                max_index = int(np.argmax(row))
                record = {
                    "filename": filename,
                    "sample": Path(filename).parent.name,
                    "predicted_label": label_names[max_index],
                    "confidence": float(row[max_index]),
                }
                for label, value in zip(label_names, row, strict=True):
                    record[f"prob_{label}"] = float(value)
                rows.append(record)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict pollen classes with a PyTorch/timm model.")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt.")
    parser.add_argument("--input-dir", default="fossil_test_sample")
    parser.add_argument("--output-csv", default="results/torch_predictions.csv")
    parser.add_argument("--extension", default="png")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    output_path = predict_directory(
        checkpoint_path=args.checkpoint,
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        extension=args.extension,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"predictions_csv: {output_path}")


if __name__ == "__main__":
    main()
