from __future__ import annotations

import argparse
from pathlib import Path

from pollen_ai_v2.config import load_config, resolve_path
from pollen_ai_v2.torch_data import PollenTorchDataset, collect_image_paths
from pollen_ai_v2.torch_train_v2 import (
    build_transforms_v2,
    create_model,
    device_info,
    export_test_outputs,
    limit_per_class,
    make_dataloader,
    run_epoch,
    select_gradcam_cases,
    set_reproducibility,
)


def evaluate_from_checkpoint(config_path: str | Path, checkpoint_path: str | Path | None = None):
    """Reevalua un modelo ya entrenado usando el mismo split del entrenamiento."""
    import torch
    from sklearn.model_selection import train_test_split
    from torch import nn
    from torch.utils.data import DataLoader
    import timm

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

    carpeta_salida = resolve_path(datos_cfg.get("output_dir", f"results/{experimento.get('name', 'run')}"))
    checkpoint = Path(checkpoint_path) if checkpoint_path else carpeta_salida / "best_model.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    carpeta_dataset = resolve_path(datos_cfg["dataset_dir"])
    rutas, etiquetas, nombres_clases = collect_image_paths(
        dataset_dir=carpeta_dataset,
        extension=datos_cfg.get("image_extension", "png"),
        classes=modelo_cfg.get("classes"),
    )
    rutas, etiquetas = limit_per_class(rutas, etiquetas, datos_cfg.get("max_samples_per_class"), semilla)

    # Se reconstruye exactamente el mismo split para evaluar sobre la particion
    # de prueba original, no sobre imagenes que el modelo ya vio entrenando.
    tamano_prueba = float(datos_cfg.get("test_size", entrenamiento_cfg.get("test_size", 0.15)))
    tamano_validacion = float(datos_cfg.get("validation_size", entrenamiento_cfg.get("validation_size", 0.15)))
    rutas_train_val, rutas_prueba, etiquetas_train_val, etiquetas_prueba = train_test_split(
        rutas,
        etiquetas,
        test_size=tamano_prueba,
        stratify=etiquetas,
        random_state=semilla,
    )
    validacion_ajustada = tamano_validacion / (1.0 - tamano_prueba)
    split_entrenamiento_validacion = train_test_split(
        rutas_train_val,
        etiquetas_train_val,
        test_size=validacion_ajustada,
        stratify=etiquetas_train_val,
        random_state=semilla,
    )
    _rutas_entrenamiento, _rutas_validacion, _etiquetas_entrenamiento, _etiquetas_validacion = (
        split_entrenamiento_validacion
    )

    dispositivo = device_info(torch)
    guardado = torch.load(checkpoint, map_location=dispositivo, weights_only=False)
    tamano_imagen = int(guardado.get("image_size", modelo_cfg.get("resolution", 128)))
    nombre_modelo = guardado.get("model_name")
    if nombre_modelo:
        modelo = timm.create_model(nombre_modelo, pretrained=False, num_classes=len(nombres_clases))
    else:
        modelo, _ = create_model(modelo_cfg, len(nombres_clases), timm)
    modelo = modelo.to(dispositivo)
    modelo.load_state_dict(guardado["model_state"])

    transformacion_prueba = build_transforms_v2(tamano_imagen, aumentos_cfg, train=False)
    dataset_prueba = PollenTorchDataset(rutas_prueba, etiquetas_prueba, transformacion_prueba)
    cargador_prueba = make_dataloader(
        dataset_prueba,
        batch_size=int(entrenamiento_cfg.get("batch_size", 32)),
        shuffle=False,
        runtime=ejecucion_cfg,
        DataLoader=DataLoader,
    )

    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    metricas_prueba = run_epoch(modelo, cargador_prueba, criterio, optimizador, scaler, dispositivo, torch, train=False)

    umbral = float(guardado.get("threshold", entrenamiento_cfg.get("threshold", 0.70)))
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
        except Exception as exc:
            print(f"Grad-CAM generation skipped: {exc}")

    return {
        "output_dir": str(carpeta_salida),
        "checkpoint": str(checkpoint),
        "accuracy": float(reporte.get("accuracy", 0.0)),
        "macro_f1": float(reporte.get("macro avg", {}).get("f1-score", 0.0)),
        "gradcam_images": conteo_gradcam,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved v2 PyTorch/timm checkpoint.")
    parser.add_argument("--config", default="configs/train_torch_wsl_v2.yaml")
    parser.add_argument("--checkpoint", default=None)
    argumentos = parser.parse_args()
    salidas = evaluate_from_checkpoint(argumentos.config, argumentos.checkpoint)
    for llave, valor in salidas.items():
        print(f"{llave}: {valor}")


if __name__ == "__main__":
    main()
