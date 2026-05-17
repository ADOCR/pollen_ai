from __future__ import annotations

from pathlib import Path


def find_target_layers(model):
    """Busca una capa convolucional final compatible con Grad-CAM."""
    if hasattr(model, "blocks"):
        bloques = list(model.blocks)
        if bloques:
            return [bloques[-1]]
    if hasattr(model, "stages"):
        etapas = list(model.stages)
        if etapas:
            ultima_etapa = etapas[-1]
            if hasattr(ultima_etapa, "blocks") and len(ultima_etapa.blocks) > 0:
                return [ultima_etapa.blocks[-1]]
            return [ultima_etapa]
    if hasattr(model, "layer4"):
        return [model.layer4[-1]]
    hijos = list(model.children())
    if not hijos:
        raise ValueError("Could not infer Grad-CAM target layer for this model.")
    return [hijos[-1]]


def denormalize_image_tensor(image_tensor):
    import numpy as np

    media = np.asarray([0.485, 0.456, 0.406], dtype="float32")
    desviacion = np.asarray([0.229, 0.224, 0.225], dtype="float32")
    imagen = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    imagen = (imagen * desviacion) + media
    return np.clip(imagen, 0.0, 1.0)


def generate_gradcam_for_cases(
    model,
    cases: list[dict[str, object]],
    transform,
    label_names: list[str],
    output_dir: str | Path,
    device,
) -> int:
    """Genera mapas Grad-CAM para casos seleccionados.

    Esta parte es opcional: si falta el paquete grad-cam o el modelo expone una
    capa incompatible, el entrenamiento no se cae; solo se reporta el problema.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    carpeta_gradcam = Path(output_dir)
    carpeta_gradcam.mkdir(parents=True, exist_ok=True)

    capas_objetivo = find_target_layers(model)
    generadas = 0
    model.eval()

    with GradCAM(model=model, target_layers=capas_objetivo) as cam:
        for indice, caso in enumerate(cases, start=1):
            ruta_imagen = Path(str(caso["filename"]))
            imagen = Image.open(ruta_imagen).convert("RGB")
            arreglo_imagen = np.asarray(imagen)
            tensor = transform(image=arreglo_imagen)["image"].unsqueeze(0).to(device)
            indice_clase = int(caso["predicted_index"])
            objetivos = [ClassifierOutputTarget(indice_clase)]
            mapa_gris = cam(input_tensor=tensor, targets=objetivos)
            imagen_rgb = denormalize_image_tensor(tensor.squeeze(0))
            visualizacion = show_cam_on_image(imagen_rgb, mapa_gris[0], use_rgb=True)

            etiqueta_real = str(caso.get("true_label", "unknown"))
            etiqueta_predicha = str(caso.get("predicted_label", label_names[indice_clase]))
            confianza = float(caso.get("confidence", 0.0))
            nombre_seguro = ruta_imagen.stem.replace(" ", "_")
            ruta_salida = carpeta_gradcam / (
                f"{indice:03d}_{etiqueta_real}_as_{etiqueta_predicha}_{confianza:.3f}_{nombre_seguro}.png"
            )
            plt.imsave(ruta_salida, visualizacion)
            generadas += 1

    return generadas
