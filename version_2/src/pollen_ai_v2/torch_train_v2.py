from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from pollen_ai_v2.config import load_config, resolve_path
from pollen_ai_v2.torch_data import PollenTorchDataset, collect_image_paths


# Alias legibles para tesis -> nombres exactos que entiende la libreria timm.
ALIAS_MODELOS = {
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "efficientnetv2_b0": "tf_efficientnetv2_b0.in1k",
    "convnext_tiny": "convnext_tiny.in12k_ft_in1k",
    "resnet50": "resnet50.a1_in1k",
    "densenet121": "densenet121.tv_in1k",
}


def _tomar_opcion(primario: dict[str, Any], secundario: dict[str, Any], llave: str, default=None):
    """Lee una opcion desde `data` primero y luego desde `training`.

    Esto conserva compatibilidad con configs anteriores que guardaban algunos
    parametros en secciones distintas.
    """
    if llave in primario:
        return primario[llave]
    return secundario.get(llave, default)


def _resolver_nombre_modelo(arquitectura: str) -> str:
    return ALIAS_MODELOS.get(arquitectura, arquitectura)


def _random_resized_crop(A, image_size: int, scale: tuple[float, float]):
    """Crea el recorte aleatorio soportando versiones distintas de Albumentations."""
    try:
        return A.RandomResizedCrop(
            size=(image_size, image_size),
            scale=scale,
            ratio=(0.9, 1.1),
            p=1.0,
        )
    except TypeError:
        return A.RandomResizedCrop(
            height=image_size,
            width=image_size,
            scale=scale,
            ratio=(0.9, 1.1),
            p=1.0,
        )


def build_transforms_v2(image_size: int, augmentation: dict[str, Any], train: bool):
    """Construye el preprocesamiento de imagenes.

    En entrenamiento usa aumentos de datos para simular variaciones reales de
    microscopio. En validacion/prueba solo redimensiona y normaliza.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    normalizar = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    if not train:
        return A.Compose([A.Resize(image_size, image_size), normalizar, ToTensorV2()])

    transformaciones = []
    if augmentation.get("random_resized_crop", True):
        escala_recorte = tuple(float(valor) for valor in augmentation.get("crop_scale", [0.85, 1.0]))
        transformaciones.append(_random_resized_crop(A, image_size, escala_recorte))
    else:
        transformaciones.append(A.Resize(image_size, image_size))

    if augmentation.get("horizontal_flip", True):
        transformaciones.append(A.HorizontalFlip(p=0.5))
    if augmentation.get("vertical_flip", True):
        transformaciones.append(A.VerticalFlip(p=0.5))

    limite_rotacion = int(augmentation.get("rotate_limit", 180))
    if limite_rotacion:
        transformaciones.append(A.Rotate(limit=limite_rotacion, border_mode=0, p=0.9))

    if augmentation.get("color_jitter", True):
        transformaciones.append(A.ColorJitter(brightness=0.2, contrast=0.3, saturation=0.1, hue=0.02, p=0.4))
    if augmentation.get("gaussian_blur", True):
        transformaciones.append(A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.1, 1.0), p=0.25))

    transformaciones.extend([normalizar, ToTensorV2()])
    return A.Compose(transformaciones)


def set_reproducibility(seed: int, deterministic: bool, torch) -> None:
    """Fija semillas para que los resultados sean lo mas repetibles posible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def device_info(torch):
    """Elige GPU si esta disponible y reporta la memoria visible para PyTorch."""
    if torch.cuda.is_available():
        dispositivo = torch.device("cuda")
        print(f"PyTorch CUDA detected: {torch.cuda.get_device_name(0)}")
        print(f"CUDA capability: {torch.cuda.get_device_capability(0)}")
        memoria_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Dedicated CUDA memory visible to PyTorch: {memoria_total_gb:.2f} GB")
        return dispositivo
    print("PyTorch CUDA not detected. Running on CPU.")
    return torch.device("cpu")


def limit_per_class(paths: list[Path], labels: list[int], max_per_class: int | None, seed: int):
    """Limita muestras por clase para evitar que una clase domine el entrenamiento."""
    if max_per_class is None:
        return paths, labels
    generador = np.random.default_rng(seed)
    indices_seleccionados: list[int] = []
    for etiqueta in sorted(set(labels)):
        indices = np.asarray([indice for indice, valor in enumerate(labels) if valor == etiqueta])
        generador.shuffle(indices)
        indices_seleccionados.extend(indices[:max_per_class].tolist())
    indices_seleccionados = sorted(indices_seleccionados)
    return [paths[indice] for indice in indices_seleccionados], [labels[indice] for indice in indices_seleccionados]


def compute_class_weights(labels: list[int], num_classes: int, device, torch):
    """Calcula pesos para compensar clases con menos imagenes."""
    conteos = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    pesos = 1.0 / torch.clamp(conteos, min=1.0)
    pesos = pesos / pesos.sum() * num_classes
    print("Class counts:", {indice: int(conteos[indice].item()) for indice in range(num_classes)})
    print("Class weights:", {indice: round(float(pesos[indice].item()), 4) for indice in range(num_classes)})
    return pesos.to(device)


def trainable_parameter_count(model) -> int:
    return sum(parametro.numel() for parametro in model.parameters() if parametro.requires_grad)


def set_trainable_phase(model, phase: int) -> None:
    """Activa capas por etapas: cabeza, ultimos bloques y modelo completo."""
    for parametro in model.parameters():
        parametro.requires_grad = False

    if phase >= 1:
        for nombre, parametro in model.named_parameters():
            if any(nombre_cabeza in nombre for nombre_cabeza in ("classifier", "fc", "head")):
                parametro.requires_grad = True

    if phase >= 2:
        hijos = list(model.children())
        for hijo in hijos[-3:]:
            for parametro in hijo.parameters():
                parametro.requires_grad = True

    if phase >= 3:
        for parametro in model.parameters():
            parametro.requires_grad = True


def phase_for_epoch(epoch: int, phase_epochs: list[int]) -> int:
    primera = int(phase_epochs[0]) if len(phase_epochs) > 0 else 0
    segunda = primera + (int(phase_epochs[1]) if len(phase_epochs) > 1 else 0)
    if epoch <= primera:
        return 1
    if epoch <= segunda:
        return 2
    return 3


def create_optimizer_and_scheduler(model, training: dict[str, Any], torch):
    """Crea AdamW y el plan de aprendizaje usado durante el entrenamiento."""
    optimizador = torch.optim.AdamW(
        filter(lambda parametro: parametro.requires_grad, model.parameters()),
        lr=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    nombre_scheduler = training.get("scheduler", "cosine_warm_restarts")
    if nombre_scheduler == "cosine_warm_restarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizador,
            T_0=int(training.get("scheduler_T0", 30)),
            T_mult=int(training.get("scheduler_T_mult", 2)),
            eta_min=float(training.get("eta_min", 1e-6)),
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizador,
            T_max=int(training.get("epochs", 100)),
        )
    return optimizador, scheduler


def create_model(model_cfg: dict[str, Any], num_classes: int, timm):
    """Construye el modelo base preentrenado y cambia su salida a nuestras clases."""
    arquitectura = model_cfg.get("architecture", model_cfg.get("name", "efficientnetv2_s"))
    nombre_modelo = _resolver_nombre_modelo(str(arquitectura))
    try:
        modelo = timm.create_model(
            nombre_modelo,
            pretrained=bool(model_cfg.get("pretrained", True)),
            num_classes=num_classes,
            drop_rate=float(model_cfg.get("drop_rate", 0.0)),
            drop_path_rate=float(model_cfg.get("drop_path_rate", 0.0)),
        )
    except TypeError:
        modelo = timm.create_model(
            nombre_modelo,
            pretrained=bool(model_cfg.get("pretrained", True)),
            num_classes=num_classes,
        )
    return modelo, nombre_modelo


def make_dataloader(dataset, batch_size: int, shuffle: bool, runtime: dict[str, Any], DataLoader):
    opciones = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": int(runtime.get("num_workers", 4)),
        "pin_memory": bool(runtime.get("pin_memory", True)),
    }
    return DataLoader(dataset, **opciones)


def run_epoch(model, loader, criterion, optimizer, scaler, device, torch, train: bool):
    """Ejecuta una epoca de entrenamiento o evaluacion."""
    model.train(train)
    perdida_total = 0.0
    correctas = 0
    total = 0
    reales: list[int] = []
    predichas: list[int] = []
    confianzas: list[float] = []
    probabilidades_todas: list[list[float]] = []
    nombres_archivos: list[str] = []

    for imagenes, objetivo, archivos in loader:
        imagenes = imagenes.to(device, non_blocking=True)
        objetivo = objetivo.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                salidas = model(imagenes)
                perdida = criterion(salidas, objetivo)
            if train:
                scaler.scale(perdida).backward()
                scaler.step(optimizer)
                scaler.update()

        probabilidades = torch.softmax(salidas, dim=1)
        confianza, prediccion = probabilidades.max(dim=1)
        perdida_total += float(perdida.item()) * imagenes.size(0)
        correctas += int((prediccion == objetivo).sum().item())
        total += int(imagenes.size(0))
        reales.extend(objetivo.detach().cpu().tolist())
        predichas.extend(prediccion.detach().cpu().tolist())
        confianzas.extend(confianza.detach().cpu().tolist())
        probabilidades_todas.extend(probabilidades.detach().cpu().tolist())
        nombres_archivos.extend(list(archivos))

    return {
        "loss": perdida_total / max(total, 1),
        "accuracy": correctas / max(total, 1),
        "true": reales,
        "pred": predichas,
        "confidence": confianzas,
        "probabilities": probabilidades_todas,
        "filenames": nombres_archivos,
    }


def export_confusion_matrix(y_true, y_pred, label_names: list[str], output_path: Path, dpi: int) -> None:
    """Guarda una matriz de confusion para ver en que clases se equivoca."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    matriz = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    figura, eje = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=eje,
    )
    eje.set_xlabel("Prediccion")
    eje.set_ylabel("Etiqueta real")
    figura.tight_layout()
    figura.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figura)


def export_roc_curves(y_true, y_proba, label_names: list[str], output_dir: Path, dpi: int) -> dict[str, float]:
    """Exporta curvas ROC y valores AUC por clase."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize

    reales_binarios = label_binarize(y_true, classes=list(range(len(label_names))))
    figura, eje = plt.subplots(figsize=(8, 6))
    puntajes_auc: dict[str, float] = {}
    filas: list[dict[str, float | str]] = []

    for indice, clase in enumerate(label_names):
        falsos_positivos, verdaderos_positivos, umbrales = roc_curve(
            reales_binarios[:, indice],
            np.asarray(y_proba)[:, indice],
        )
        auc_clase = auc(falsos_positivos, verdaderos_positivos)
        puntajes_auc[clase] = float(auc_clase)
        eje.plot(falsos_positivos, verdaderos_positivos, label=f"{clase} (AUC = {auc_clase:.3f})")
        filas.extend(
            {
                "class": clase,
                "fpr": float(falso_positivo),
                "tpr": float(verdadero_positivo),
                "threshold": float(umbral),
            }
            for falso_positivo, verdadero_positivo, umbral in zip(
                falsos_positivos,
                verdaderos_positivos,
                umbrales,
                strict=True,
            )
        )

    eje.plot([0, 1], [0, 1], "k--", linewidth=0.7)
    eje.set_xlabel("Tasa de falsos positivos")
    eje.set_ylabel("Tasa de verdaderos positivos")
    eje.legend(loc="lower right")
    figura.tight_layout()
    figura.savefig(output_dir / "roc_curves.png", dpi=dpi, bbox_inches="tight")
    plt.close(figura)
    pd.DataFrame(filas).to_csv(output_dir / "roc_curves.csv", index=False)
    return puntajes_auc


def export_test_outputs(test_metrics, label_names: list[str], output_dir: Path, threshold: float, dpi: int):
    """Guarda reportes finales: metricas, predicciones y graficas."""
    import pandas as pd
    from sklearn.metrics import classification_report

    reales = test_metrics["true"]
    predichas = test_metrics["pred"]
    probabilidades = test_metrics["probabilities"]
    confianzas = test_metrics["confidence"]
    nombres_archivos = test_metrics["filenames"]

    report = classification_report(
        reales,
        predichas,
        labels=list(range(len(label_names))),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        reales,
        predichas,
        labels=list(range(len(label_names))),
        target_names=label_names,
        zero_division=0,
    )
    with (output_dir / "classification_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    export_confusion_matrix(reales, predichas, label_names, output_dir / "confusion_matrix.png", dpi=dpi)
    auc_scores = export_roc_curves(reales, probabilidades, label_names, output_dir, dpi=dpi)

    filas: list[dict[str, object]] = []
    for nombre_archivo, indice_real, indice_predicho, confianza, fila_probabilidades in zip(
        nombres_archivos, reales, predichas, confianzas, probabilidades, strict=True
    ):
        mejores_indices = np.argsort(fila_probabilidades)[::-1][:2]
        record = {
            "filename": nombre_archivo,
            "true_label": label_names[int(indice_real)],
            "predicted_label": label_names[int(indice_predicho)],
            "rejected_label": "indeterminado" if float(confianza) < threshold else label_names[int(indice_predicho)],
            "confidence": float(confianza),
            "correct": int(indice_real) == int(indice_predicho),
            "top1_label": label_names[int(mejores_indices[0])],
            "top1_confidence": float(fila_probabilidades[int(mejores_indices[0])]),
            "top2_label": label_names[int(mejores_indices[1])] if len(mejores_indices) > 1 else "",
            "top2_confidence": float(fila_probabilidades[int(mejores_indices[1])]) if len(mejores_indices) > 1 else 0.0,
        }
        for clase, valor in zip(label_names, fila_probabilidades, strict=True):
            record[f"prob_{clase}"] = float(valor)
        filas.append(record)

    predictions = pd.DataFrame(filas)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    with (output_dir / "auc_scores.json").open("w", encoding="utf-8") as handle:
        json.dump(auc_scores, handle, indent=2)
    return predictions, report


def select_gradcam_cases(predictions, evaluation_cfg: dict[str, Any]) -> list[dict[str, object]]:
    """Elige ejemplos interesantes para explicar el modelo con Grad-CAM."""
    filas_error = predictions[predictions["correct"] == False].copy()  # noqa: E712
    filas_baja_confianza = predictions[predictions["correct"] == True].copy()  # noqa: E712
    filas_baja_confianza = filas_baja_confianza.sort_values("confidence", ascending=True)

    max_errores = evaluation_cfg.get("max_error_gradcams", None)
    max_baja_confianza = int(evaluation_cfg.get("max_low_confidence_gradcams", 20))
    if max_errores is not None:
        filas_error = filas_error.head(int(max_errores))
    filas_baja_confianza = filas_baja_confianza.head(max_baja_confianza)

    casos = []
    for _, fila in filas_error.iterrows():
        casos.append({**fila.to_dict(), "predicted_index": None, "case_type": "error"})
    for _, fila in filas_baja_confianza.iterrows():
        casos.append({**fila.to_dict(), "predicted_index": None, "case_type": "low_confidence"})
    return casos


def train_from_config(config_path: str | Path) -> dict[str, object]:
    """Entrena el clasificador moderno desde el archivo YAML.

    La funcion hace el flujo completo: cargar dataset, crear splits
    estratificados, entrenar por fases, guardar el mejor modelo y generar
    reportes para defender el experimento.
    """
    import pandas as pd
    import timm
    import torch
    from sklearn.model_selection import train_test_split
    from torch import nn
    from torch.utils.data import DataLoader

    config = load_config(config_path)
    experimento = config.get("experiment", {})
    datos_cfg = config.get("data", {})
    modelo_cfg = config.get("model", {})
    entrenamiento_cfg = config.get("training", {})
    ejecucion_cfg = config.get("runtime", {})
    aumentos_cfg = config.get("augmentation", {})
    evaluacion_cfg = config.get("evaluation", {})

    semilla = int(experimento.get("seed", 20))
    set_reproducibility(semilla, bool(ejecucion_cfg.get("deterministic", True)), torch)

    carpeta_dataset = resolve_path(datos_cfg["dataset_dir"])
    carpeta_salida = resolve_path(datos_cfg.get("output_dir", f"results/{experimento.get('name', 'run')}"))
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    rutas, etiquetas, nombres_clases = collect_image_paths(
        dataset_dir=carpeta_dataset,
        extension=datos_cfg.get("image_extension", "png"),
        classes=modelo_cfg.get("classes"),
    )
    rutas, etiquetas = limit_per_class(
        rutas,
        etiquetas,
        _tomar_opcion(datos_cfg, entrenamiento_cfg, "max_samples_per_class"),
        semilla,
    )
    if not rutas:
        raise ValueError(f"No images found in {carpeta_dataset}")

    # Split estratificado: mantiene proporciones similares de clases en train,
    # validacion y prueba, incluso con dataset desbalanceado.
    tamano_prueba = float(_tomar_opcion(datos_cfg, entrenamiento_cfg, "test_size", 0.15))
    tamano_validacion = float(_tomar_opcion(datos_cfg, entrenamiento_cfg, "validation_size", 0.15))
    rutas_train_val, rutas_prueba, etiquetas_train_val, etiquetas_prueba = train_test_split(
        rutas,
        etiquetas,
        test_size=tamano_prueba,
        stratify=etiquetas,
        random_state=semilla,
    )
    validacion_ajustada = tamano_validacion / (1.0 - tamano_prueba)
    rutas_entrenamiento, rutas_validacion, etiquetas_entrenamiento, etiquetas_validacion = train_test_split(
        rutas_train_val,
        etiquetas_train_val,
        test_size=validacion_ajustada,
        stratify=etiquetas_train_val,
        random_state=semilla,
    )

    tamano_imagen = int(modelo_cfg.get("resolution", modelo_cfg.get("image_size", 128)))
    dataset_entrenamiento = PollenTorchDataset(
        rutas_entrenamiento,
        etiquetas_entrenamiento,
        build_transforms_v2(tamano_imagen, aumentos_cfg, True),
    )
    dataset_validacion = PollenTorchDataset(
        rutas_validacion,
        etiquetas_validacion,
        build_transforms_v2(tamano_imagen, aumentos_cfg, False),
    )
    transformacion_prueba = build_transforms_v2(tamano_imagen, aumentos_cfg, False)
    dataset_prueba = PollenTorchDataset(rutas_prueba, etiquetas_prueba, transformacion_prueba)

    tamano_lote = int(entrenamiento_cfg.get("batch_size", 32))
    cargador_entrenamiento = make_dataloader(dataset_entrenamiento, tamano_lote, True, ejecucion_cfg, DataLoader)
    cargador_validacion = make_dataloader(dataset_validacion, tamano_lote, False, ejecucion_cfg, DataLoader)
    cargador_prueba = make_dataloader(dataset_prueba, tamano_lote, False, ejecucion_cfg, DataLoader)

    dispositivo = device_info(torch)
    modelo, nombre_modelo = create_model(modelo_cfg, len(nombres_clases), timm)
    modelo = modelo.to(dispositivo)

    pesos_clases = None
    if bool(entrenamiento_cfg.get("class_weights", True)):
        pesos_clases = compute_class_weights(etiquetas_entrenamiento, len(nombres_clases), dispositivo, torch)
    criterio = nn.CrossEntropyLoss(
        weight=pesos_clases,
        label_smoothing=float(entrenamiento_cfg.get("label_smoothing", 0.1)),
    )

    epocas_fase = list(entrenamiento_cfg.get("phase_epochs", [0, 0, int(entrenamiento_cfg.get("epochs", 100))]))
    fase_actual = 0
    optimizador = None
    scheduler = None
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(ejecucion_cfg.get("mixed_precision", entrenamiento_cfg.get("mixed_precision", True)))
        and dispositivo.type == "cuda"
    )

    epocas = int(entrenamiento_cfg.get("epochs", 100))
    paciencia = int(entrenamiento_cfg.get("patience", 40))
    mejor_perdida_validacion = math.inf
    mejor_epoca = 0
    historial: list[dict[str, float | int]] = []

    for epoca in range(1, epocas + 1):
        fase = phase_for_epoch(epoca, epocas_fase)
        if fase != fase_actual:
            fase_actual = fase
            set_trainable_phase(modelo, fase_actual)
            optimizador, scheduler = create_optimizer_and_scheduler(modelo, entrenamiento_cfg, torch)
            print(
                f"Starting phase {fase_actual}; "
                f"trainable parameters={trainable_parameter_count(modelo):,}"
            )
        assert optimizador is not None
        assert scheduler is not None

        inicio = time.time()
        metricas_entrenamiento = run_epoch(
            modelo,
            cargador_entrenamiento,
            criterio,
            optimizador,
            scaler,
            dispositivo,
            torch,
            train=True,
        )
        metricas_validacion = run_epoch(
            modelo,
            cargador_validacion,
            criterio,
            optimizador,
            scaler,
            dispositivo,
            torch,
            train=False,
        )
        scheduler.step()
        segundos = time.time() - inicio

        fila_historial = {
            "epoch": epoca,
            "phase": fase_actual,
            "train_loss": metricas_entrenamiento["loss"],
            "train_accuracy": metricas_entrenamiento["accuracy"],
            "val_loss": metricas_validacion["loss"],
            "val_accuracy": metricas_validacion["accuracy"],
            "learning_rate": optimizador.param_groups[0]["lr"],
            "seconds": segundos,
        }
        historial.append(fila_historial)
        with (carpeta_salida / "training_history_partial.json").open("w", encoding="utf-8") as archivo:
            json.dump(historial, archivo, indent=2)
        print(
            f"Epoch {epoca:03d}/{epocas} phase={fase_actual} "
            f"train_loss={fila_historial['train_loss']:.4f} "
            f"train_acc={fila_historial['train_accuracy']:.4f} "
            f"val_loss={fila_historial['val_loss']:.4f} "
            f"val_acc={fila_historial['val_accuracy']:.4f} "
            f"lr={fila_historial['learning_rate']:.2e} time={segundos:.1f}s"
        )

        if float(fila_historial["val_loss"]) < mejor_perdida_validacion:
            mejor_perdida_validacion = float(fila_historial["val_loss"])
            mejor_epoca = epoca
            torch.save(
                {
                    "model_state": modelo.state_dict(),
                    "label_names": nombres_clases,
                    "config": config,
                    "model_name": nombre_modelo,
                    "image_size": tamano_imagen,
                    "threshold": float(entrenamiento_cfg.get("threshold", 0.70)),
                    "best_epoch": mejor_epoca,
                },
                carpeta_salida / "best_model.pt",
            )
            print(f"  saved best_model.pt at epoch {epoca}")
        elif epoca - mejor_epoca >= paciencia:
            print(f"Early stopping at epoch {epoca}; best epoch was {mejor_epoca}.")
            break

    pd.DataFrame(historial).to_csv(carpeta_salida / "training_history.csv", index=False)
    with (carpeta_salida / "training_history.json").open("w", encoding="utf-8") as archivo:
        json.dump(historial, archivo, indent=2)
    with (carpeta_salida / "labels.json").open("w", encoding="utf-8") as archivo:
        json.dump(nombres_clases, archivo, indent=2)
    with (carpeta_salida / "run_config.json").open("w", encoding="utf-8") as archivo:
        json.dump(config, archivo, indent=2)

    checkpoint = torch.load(carpeta_salida / "best_model.pt", map_location=dispositivo, weights_only=False)
    modelo.load_state_dict(checkpoint["model_state"])
    umbral = float(checkpoint.get("threshold", entrenamiento_cfg.get("threshold", 0.70)))
    metricas_prueba = run_epoch(
        modelo,
        cargador_prueba,
        criterio,
        optimizador,
        scaler,
        dispositivo,
        torch,
        train=False,
    )
    predicciones, reporte = export_test_outputs(
        metricas_prueba,
        nombres_clases,
        carpeta_salida,
        threshold=umbral,
        dpi=int(evaluacion_cfg.get("figure_dpi", 180)),
    )

    conteo_gradcam = 0
    if bool(evaluacion_cfg.get("generate_gradcam", True)):
        try:
            from pollen_ai_v2.gradcam_utils import generate_gradcam_for_cases

            casos = select_gradcam_cases(predicciones, evaluacion_cfg)
            indice_por_clase = {clase: indice for indice, clase in enumerate(nombres_clases)}
            for caso in casos:
                caso["predicted_index"] = indice_por_clase[str(caso["predicted_label"])]
            conteo_gradcam = generate_gradcam_for_cases(
                model=modelo,
                cases=casos,
                transform=transformacion_prueba,
                label_names=nombres_clases,
                output_dir=carpeta_salida / "gradcam",
                device=dispositivo,
            )
            print(f"Generated {conteo_gradcam} Grad-CAM images.")
        except Exception as exc:
            print(f"Grad-CAM generation skipped: {exc}")

    exactitud = float(reporte.get("accuracy", 0.0))
    macro_f1 = float(reporte.get("macro avg", {}).get("f1-score", 0.0))
    return {
        "output_dir": str(carpeta_salida),
        "best_epoch": mejor_epoca,
        "accuracy": exactitud,
        "macro_f1": macro_f1,
        "gradcam_images": conteo_gradcam,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pollen classifier v2 with PyTorch/timm.")
    parser.add_argument("--config", default="configs/train_torch_wsl_v2.yaml")
    argumentos = parser.parse_args()
    salidas = train_from_config(argumentos.config)
    for llave, valor in salidas.items():
        print(f"{llave}: {valor}")


if __name__ == "__main__":
    main()
