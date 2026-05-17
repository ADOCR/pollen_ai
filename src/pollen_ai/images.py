from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.exposure import rescale_intensity
from skimage.transform import resize


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str


def process_image(filename: str | Path, width: int, normalize_intensity: bool = False) -> np.ndarray:
    """Load one image as RGB, resize it, and scale pixels to the [0, 1] range."""
    image = Image.open(filename).convert("RGB")
    array = np.asarray(image, dtype=np.float32)
    array = resize(array, [width, width], order=1, mode="constant", preserve_range=True)
    array = array / 255.0
    if normalize_intensity:
        array = rescale_intensity(array, in_range="image", out_range=(0.0, 1.0))
    return array[:, :, ::-1].astype(np.float32)


def iter_image_records(
    dataset_dir: str | Path,
    extension: str = "png",
    classes: list[str] | tuple[str, ...] | None = None,
) -> list[ImageRecord]:
    """Collect image paths from class folders."""
    root = Path(dataset_dir)
    selected = set(classes) if classes else None
    records: list[ImageRecord] = []

    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        label = class_dir.name
        if selected is not None and label not in selected:
            continue
        for image_path in sorted(class_dir.glob(f"*.{extension}")):
            records.append(ImageRecord(path=image_path, label=label))
    return records


def dataset_summary(records: list[ImageRecord]) -> dict[str, int]:
    """Count images per class."""
    summary: dict[str, int] = {}
    for record in records:
        summary[record.label] = summary.get(record.label, 0) + 1
    return dict(sorted(summary.items()))


def load_dataset(
    dataset_dir: str | Path,
    extension: str,
    width: int,
    classes: list[str] | tuple[str, ...] | None = None,
    max_samples_per_class: int | None = None,
    seed: int = 20,
    normalize_intensity: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Load a class-folder image dataset into arrays and encoded labels."""
    rng = np.random.default_rng(seed)
    labels = sorted(classes) if classes else None
    records = iter_image_records(dataset_dir, extension=extension, classes=labels)

    if max_samples_per_class is not None:
        limited: list[ImageRecord] = []
        for label in sorted({record.label for record in records}):
            label_records = [record for record in records if record.label == label]
            rng.shuffle(label_records)
            limited.extend(sorted(label_records[:max_samples_per_class], key=lambda item: item.path.name))
        records = limited

    if not records:
        raise ValueError(f"No .{extension} images found in {dataset_dir}")

    label_names = sorted({record.label for record in records})
    label_to_index = {label: index for index, label in enumerate(label_names)}
    images = [process_image(record.path, width, normalize_intensity) for record in records]
    y = [label_to_index[record.label] for record in records]
    filenames = [str(record.path) for record in records]
    return np.asarray(images, dtype=np.float32), np.asarray(y, dtype=np.int64), label_names, filenames
