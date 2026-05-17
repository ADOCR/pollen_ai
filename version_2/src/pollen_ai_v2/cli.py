from __future__ import annotations

import argparse
import json
from pathlib import Path

from pollen_ai_v2.config import load_config, resolve_path
from pollen_ai_v2.torch_data import collect_image_paths


def audit_dataset(config_path: str | Path) -> dict[str, object]:
    """Cuenta imagenes por clase antes de entrenar.

    Este chequeo evita perder tiempo con un entrenamiento que iba a fallar por
    una ruta mala o por carpetas de clases vacias.
    """
    config = load_config(config_path)
    datos_cfg = config.get("data", {})
    modelo_cfg = config.get("model", {})
    carpeta_dataset = resolve_path(datos_cfg["dataset_dir"])
    if not carpeta_dataset.exists():
        return {
            "dataset_dir": str(carpeta_dataset),
            "exists": False,
            "total_images": 0,
            "classes": {},
        }

    rutas, etiquetas, nombres_clases = collect_image_paths(
        dataset_dir=carpeta_dataset,
        extension=datos_cfg.get("image_extension", "png"),
        classes=modelo_cfg.get("classes"),
    )
    conteos = {clase: 0 for clase in nombres_clases}
    for indice_etiqueta in etiquetas:
        conteos[nombres_clases[indice_etiqueta]] += 1
    return {
        "dataset_dir": str(carpeta_dataset),
        "exists": True,
        "total_images": len(rutas),
        "classes": conteos,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pollen AI v2 utilities.")
    parser.add_argument("command", choices=["audit-dataset"])
    parser.add_argument("--config", default="configs/train_torch_wsl_v2.yaml")
    argumentos = parser.parse_args()
    if argumentos.command == "audit-dataset":
        print(json.dumps(audit_dataset(argumentos.config), indent=2))


if __name__ == "__main__":
    main()
