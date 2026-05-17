from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def collect_image_paths(
    dataset_dir: str | Path,
    extension: str = "png",
    classes: list[str] | None = None,
) -> tuple[list[Path], list[int], list[str]]:
    root = Path(dataset_dir)
    selected = sorted(classes) if classes else sorted(path.name for path in root.iterdir() if path.is_dir())
    label_to_index = {label: index for index, label in enumerate(selected)}

    paths: list[Path] = []
    labels: list[int] = []
    for label in selected:
        class_dir = root / label
        if not class_dir.exists():
            continue
        for image_path in sorted(class_dir.glob(f"*.{extension}")):
            paths.append(image_path)
            labels.append(label_to_index[label])
    return paths, labels, selected


class PollenTorchDataset:
    def __init__(self, image_paths: list[Path], labels: list[int] | None, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = Image.open(self.image_paths[index]).convert("RGB")
        image_array = np.asarray(image)
        if self.transform is not None:
            image_tensor = self.transform(image=image_array)["image"]
        else:
            image_tensor = image_array

        if self.labels is None:
            return image_tensor, str(self.image_paths[index])
        return image_tensor, int(self.labels[index]), str(self.image_paths[index])
