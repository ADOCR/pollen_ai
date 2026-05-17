from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from pollen_ai.config import load_config, resolve_path
from pollen_ai.torch_data import PollenTorchDataset, collect_image_paths


def _build_transforms(image_size: int, augmentation: dict, train: bool):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    normalize = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    if not train:
        return A.Compose([A.Resize(image_size, image_size), normalize, ToTensorV2()])

    transforms = [A.Resize(image_size, image_size)]
    if augmentation.get("horizontal_flip", True):
        transforms.append(A.HorizontalFlip(p=0.5))
    if augmentation.get("vertical_flip", True):
        transforms.append(A.VerticalFlip(p=0.5))
    rotate_limit = int(augmentation.get("rotate_limit", 180))
    if rotate_limit:
        transforms.append(A.Rotate(limit=rotate_limit, border_mode=0, p=0.8))
    if augmentation.get("brightness_contrast", True):
        transforms.append(A.RandomBrightnessContrast(p=0.35))
    if augmentation.get("coarse_dropout", True):
        transforms.append(A.CoarseDropout(p=0.25))
    transforms.extend([normalize, ToTensorV2()])
    return A.Compose(transforms)


def _device_info(torch):
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"PyTorch CUDA detected: {torch.cuda.get_device_name(0)}")
        print(f"CUDA capability: {torch.cuda.get_device_capability(0)}")
    else:
        device = torch.device("cpu")
        print("PyTorch CUDA not detected. Running on CPU.")
    return device


def _limit_per_class(paths: list[Path], labels: list[int], max_per_class: int | None, seed: int):
    if max_per_class is None:
        return paths, labels
    rng = np.random.default_rng(seed)
    selected_indexes: list[int] = []
    for label in sorted(set(labels)):
        indexes = np.asarray([idx for idx, value in enumerate(labels) if value == label])
        rng.shuffle(indexes)
        selected_indexes.extend(indexes[:max_per_class].tolist())
    selected_indexes = sorted(selected_indexes)
    return [paths[idx] for idx in selected_indexes], [labels[idx] for idx in selected_indexes]


def _class_weights(labels: list[int], n_classes: int):
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return weights


def _freeze_backbone(model, freeze: bool) -> None:
    for name, parameter in model.named_parameters():
        if not any(head_name in name for head_name in ("classifier", "fc", "head")):
            parameter.requires_grad = not freeze


def train_from_config(config_path: str | Path) -> dict[str, object]:
    import pandas as pd
    import timm
    import torch
    from sklearn.model_selection import train_test_split
    from torch import nn
    from torch.utils.data import DataLoader

    from pollen_ai.metrics import evaluate_labels

    config = load_config(config_path)
    experiment = config.get("experiment", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    training = config.get("training", {})
    augmentation = config.get("augmentation", {})

    seed = int(experiment.get("seed", 20))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    dataset_dir = resolve_path(data_cfg["dataset_dir"])
    output_dir = resolve_path(data_cfg.get("output_dir", "results/torch"))
    output_dir.mkdir(parents=True, exist_ok=True)

    paths, labels, label_names = collect_image_paths(
        dataset_dir=dataset_dir,
        extension=data_cfg.get("image_extension", "png"),
        classes=model_cfg.get("classes"),
    )
    paths, labels = _limit_per_class(
        paths,
        labels,
        training.get("max_samples_per_class"),
        seed=seed,
    )
    if not paths:
        raise ValueError(f"No images found in {dataset_dir}")

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        paths,
        labels,
        test_size=float(training.get("test_size", 0.15)),
        random_state=seed,
        stratify=labels,
    )
    val_ratio = float(training.get("validation_size", 0.15)) / (1.0 - float(training.get("test_size", 0.15)))
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=val_ratio,
        random_state=seed,
        stratify=train_val_labels,
    )

    image_size = int(model_cfg.get("image_size", 224))
    train_ds = PollenTorchDataset(train_paths, train_labels, _build_transforms(image_size, augmentation, True))
    val_ds = PollenTorchDataset(val_paths, val_labels, _build_transforms(image_size, augmentation, False))
    test_ds = PollenTorchDataset(test_paths, test_labels, _build_transforms(image_size, augmentation, False))

    batch_size = int(training.get("batch_size", 16))
    num_workers = int(training.get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    device = _device_info(torch)
    model = timm.create_model(
        model_cfg.get("name", "tf_efficientnetv2_b0.in1k"),
        pretrained=bool(model_cfg.get("pretrained", True)),
        num_classes=len(label_names),
    ).to(device)

    freeze_epochs = int(training.get("freeze_backbone_epochs", 0))
    if freeze_epochs > 0:
        _freeze_backbone(model, True)

    weights_tensor = None
    if bool(training.get("class_weights", True)):
        weights_tensor = torch.tensor(_class_weights(train_labels, len(label_names)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=float(training.get("learning_rate", 3e-4)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(training.get("epochs", 80)))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(training.get("mixed_precision", True)) and device.type == "cuda")

    best_val_loss = math.inf
    best_epoch = 0
    patience = int(training.get("patience", 15))
    history: list[dict[str, float]] = []

    def run_epoch(loader, train: bool):
        model.train(train)
        total_loss = 0.0
        correct = 0
        total = 0
        all_true: list[int] = []
        all_pred: list[int] = []
        for batch in loader:
            images, target, _ = batch
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    logits = model(images)
                    loss = criterion(logits, target)
                if train:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            predicted = logits.argmax(dim=1)
            total_loss += float(loss.item()) * images.size(0)
            correct += int((predicted == target).sum().item())
            total += int(images.size(0))
            all_true.extend(target.detach().cpu().tolist())
            all_pred.extend(predicted.detach().cpu().tolist())
        return {
            "loss": total_loss / max(total, 1),
            "accuracy": correct / max(total, 1),
            "true": all_true,
            "pred": all_pred,
        }

    epochs = int(training.get("epochs", 80))
    for epoch in range(1, epochs + 1):
        start = time.time()
        if epoch == freeze_epochs + 1:
            _freeze_backbone(model, False)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(training.get("learning_rate", 3e-4)),
                weight_decay=float(training.get("weight_decay", 1e-4)),
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - epoch + 1))

        train_metrics = run_epoch(train_loader, train=True)
        val_metrics = run_epoch(val_loader, train=False)
        scheduler.step()
        elapsed = time.time() - start

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": elapsed,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{epochs} "
            f"train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f} "
            f"lr={row['learning_rate']:.2e} time={elapsed:.1f}s"
        )

        if row["val_loss"] < best_val_loss:
            best_val_loss = row["val_loss"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label_names": label_names,
                    "config": config,
                    "model_name": model_cfg.get("name", "tf_efficientnetv2_b0.in1k"),
                    "image_size": image_size,
                },
                output_dir / "best_model.pt",
            )
            print(f"  saved best_model.pt at epoch {epoch}")
        elif epoch - best_epoch >= patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    with (output_dir / "labels.json").open("w", encoding="utf-8") as handle:
        json.dump(label_names, handle, indent=2)
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = run_epoch(test_loader, train=False)
    true_labels = [label_names[index] for index in test_metrics["true"]]
    pred_labels = [label_names[index] for index in test_metrics["pred"]]
    outputs = evaluate_labels(true_labels, pred_labels, label_names, output_dir, run_name="test")
    pd.DataFrame(
        {
            "filename": [str(path) for path in test_paths],
            "true_label": true_labels,
            "predicted_label": pred_labels,
        }
    ).to_csv(output_dir / "test_predictions.csv", index=False)

    return {"output_dir": str(output_dir), "best_epoch": best_epoch, **outputs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a modern PyTorch/timm pollen classifier.")
    parser.add_argument("--config", default="configs/train_torch_wsl.yaml")
    args = parser.parse_args()
    outputs = train_from_config(args.config)
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
