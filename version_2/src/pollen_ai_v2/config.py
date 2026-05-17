from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Carga el archivo YAML que controla el experimento."""
    ruta_config = Path(path)
    with ruta_config.open("r", encoding="utf-8") as archivo:
        datos = yaml.safe_load(archivo) or {}
    if not isinstance(datos, dict):
        raise ValueError(f"Expected a mapping in {ruta_config}")
    return datos


def project_root() -> Path:
    """Devuelve la raiz del subproyecto `version_2`."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Convierte rutas relativas en rutas absolutas faciles de depurar."""
    ruta_candidata = Path(path)
    if ruta_candidata.is_absolute():
        return ruta_candidata
    raiz = Path(base_dir) if base_dir is not None else project_root()
    return (raiz / ruta_candidata).resolve()
