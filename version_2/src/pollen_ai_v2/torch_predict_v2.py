from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pollen_ai_v2.torch_data import PollenTorchDataset
from pollen_ai_v2.torch_train_v2 import build_transforms_v2, device_info


def predict_directory(
    checkpoint_path: str | Path,
    input_dir: str | Path,
    output_csv: str | Path,
    extension: str = "png",
    threshold: float | None = None,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Path:
    """Aplica el modelo entrenado a una carpeta nueva de imagenes.

    Si la confianza queda por debajo del umbral, la muestra se reporta como
    `indeterminado`; asi el sistema puede decir "no estoy seguro" en vez de
    forzar una clase posiblemente incorrecta.
    """
    import pandas as pd
    import timm
    import torch
    from torch.utils.data import DataLoader

    dispositivo = device_info(torch)
    checkpoint = torch.load(checkpoint_path, map_location=dispositivo, weights_only=False)
    nombres_clases = checkpoint["label_names"]
    tamano_imagen = int(checkpoint.get("image_size", 128))
    nombre_modelo = checkpoint["model_name"]
    valor_umbral = float(checkpoint.get("threshold", 0.70) if threshold is None else threshold)

    modelo = timm.create_model(nombre_modelo, pretrained=False, num_classes=len(nombres_clases)).to(dispositivo)
    modelo.load_state_dict(checkpoint["model_state"])
    modelo.eval()

    rutas_imagenes = sorted(Path(input_dir).rglob(f"*.{extension}"))
    if not rutas_imagenes:
        raise ValueError(f"No .{extension} images found in {input_dir}")

    dataset = PollenTorchDataset(
        rutas_imagenes,
        labels=None,
        transform=build_transforms_v2(tamano_imagen, {}, train=False),
    )
    cargador = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=dispositivo.type == "cuda",
    )

    filas: list[dict[str, object]] = []
    with torch.no_grad():
        for imagenes, nombres_archivos in cargador:
            imagenes = imagenes.to(dispositivo, non_blocking=True)
            salidas = modelo(imagenes)
            probabilidades = torch.softmax(salidas, dim=1).detach().cpu().numpy()
            for nombre_archivo, fila_probabilidades in zip(nombres_archivos, probabilidades, strict=True):
                indices_ordenados = np.argsort(fila_probabilidades)[::-1]
                top1 = int(indices_ordenados[0])
                top2 = int(indices_ordenados[1]) if len(indices_ordenados) > 1 else top1
                confianza = float(fila_probabilidades[top1])
                clase_predicha = nombres_clases[top1]
                clase_reportada = "indeterminado" if confianza < valor_umbral else clase_predicha

                record = {
                    "filename": nombre_archivo,
                    "sample": Path(nombre_archivo).parent.name,
                    "predicted_label": clase_predicha,
                    "reported_label": clase_reportada,
                    "confidence": confianza,
                    "threshold": valor_umbral,
                    "top1_label": nombres_clases[top1],
                    "top1_confidence": float(fila_probabilidades[top1]),
                    "top2_label": nombres_clases[top2],
                    "top2_confidence": float(fila_probabilidades[top2]),
                }
                for clase, valor in zip(nombres_clases, fila_probabilidades, strict=True):
                    record[f"prob_{clase}"] = float(valor)
                filas.append(record)

    ruta_salida = Path(output_csv)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(ruta_salida, index=False)
    return ruta_salida


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict pollen classes with rejection threshold v2.")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt.")
    parser.add_argument("--input-dir", default="fossil_test_sample")
    parser.add_argument("--output-csv", default="results/triporate_torch_v2/predictions.csv")
    parser.add_argument("--extension", default="png")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    argumentos = parser.parse_args()
    ruta_salida = predict_directory(
        checkpoint_path=argumentos.checkpoint,
        input_dir=argumentos.input_dir,
        output_csv=argumentos.output_csv,
        extension=argumentos.extension,
        threshold=argumentos.threshold,
        batch_size=argumentos.batch_size,
        num_workers=argumentos.num_workers,
    )
    print(f"predictions_csv: {ruta_salida}")


if __name__ == "__main__":
    main()
