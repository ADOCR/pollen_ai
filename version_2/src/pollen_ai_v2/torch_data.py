from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def collect_image_paths(
    dataset_dir: str | Path,
    extension: str = "png",
    classes: list[str] | None = None,
) -> tuple[list[Path], list[int], list[str]]:
    """Recolecta imagenes organizadas como: dataset/clase/imagen.png.

    Se mantiene el nombre de la funcion en ingles porque otros modulos ya la
    usan, pero las variables internas quedan en espanol para que el flujo sea
    mas facil de leer durante la revision de tesis.
    """
    carpeta_dataset = Path(dataset_dir)
    clases_seleccionadas = (
        sorted(classes)
        if classes
        else sorted(ruta.name for ruta in carpeta_dataset.iterdir() if ruta.is_dir())
    )
    indice_por_clase = {clase: indice for indice, clase in enumerate(clases_seleccionadas)}

    rutas_imagenes: list[Path] = []
    etiquetas: list[int] = []
    for clase in clases_seleccionadas:
        carpeta_clase = carpeta_dataset / clase
        if not carpeta_clase.exists():
            continue
        for ruta_imagen in sorted(carpeta_clase.glob(f"*.{extension}")):
            rutas_imagenes.append(ruta_imagen)
            etiquetas.append(indice_por_clase[clase])
    return rutas_imagenes, etiquetas, clases_seleccionadas


class PollenTorchDataset:
    def __init__(self, image_paths: list[Path], labels: list[int] | None, transform=None):
        # Guardamos rutas y etiquetas ya listas para que PyTorch pueda pedir
        # muestras una por una sin cargar todo el dataset a la memoria.
        self.rutas_imagenes = image_paths
        self.etiquetas = labels
        self.transformacion = transform

    def __len__(self) -> int:
        return len(self.rutas_imagenes)

    def __getitem__(self, index: int):
        imagen = Image.open(self.rutas_imagenes[index]).convert("RGB")
        arreglo_imagen = np.asarray(imagen)
        if self.transformacion is not None:
            tensor_imagen = self.transformacion(image=arreglo_imagen)["image"]
        else:
            tensor_imagen = arreglo_imagen

        if self.etiquetas is None:
            return tensor_imagen, str(self.rutas_imagenes[index])
        return tensor_imagen, int(self.etiquetas[index]), str(self.rutas_imagenes[index])
