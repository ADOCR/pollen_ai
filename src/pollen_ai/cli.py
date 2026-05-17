from __future__ import annotations

import argparse
import json
from pathlib import Path


def audit_dataset(config_path: str | Path) -> dict[str, object]:
    """Inspect configured training data and return a compact summary."""
    from pollen_ai.config import load_config, resolve_path

    config = load_config(config_path)
    data = config.get("data", {})
    model = config.get("model", {})
    dataset_dir = resolve_path(data.get("dataset_dir", "pollen_dataset"))
    extension = data.get("image_extension", "png")
    classes = model.get("classes")
    if not dataset_dir.exists():
        return {
            "dataset_dir": str(dataset_dir),
            "exists": False,
            "extension": extension,
            "total_images": 0,
            "classes": {},
        }
    from pollen_ai.images import dataset_summary, iter_image_records

    records = iter_image_records(dataset_dir, extension=extension, classes=classes)
    summary = dataset_summary(records)
    return {
        "dataset_dir": str(dataset_dir),
        "exists": True,
        "extension": extension,
        "total_images": sum(summary.values()),
        "classes": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pollen AI thesis utilities")
    parser.add_argument(
        "command",
        choices=["audit-dataset"],
        help="Utility to run.",
    )
    parser.add_argument(
        "--config",
        default="configs/train_triporate.yaml",
        help="Path to a YAML configuration file.",
    )
    args = parser.parse_args()

    if args.command == "audit-dataset":
        print(json.dumps(audit_dataset(args.config), indent=2))


if __name__ == "__main__":
    main()
