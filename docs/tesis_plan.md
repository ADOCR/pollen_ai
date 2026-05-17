# Plan de actualizacion para tesis

## Objetivo

Convertir `pollen_ai` en un flujo reproducible para clasificacion de polen: datos, entrenamiento, prediccion, evaluacion y resultados citables.

## Ruta recomendada

1. Conservar los scripts originales como referencia historica.
2. Usar `configs/` para fijar clases, rutas, umbrales, checkpoints y semillas.
3. Usar `src/pollen_ai/` para funciones reutilizables.
4. Guardar metricas y figuras en `results/`.
5. Reportar resultados con accuracy, precision, recall, F1, matriz de confusion y cantidad de imagenes clasificadas como `unknown`.
6. Separar dos ambientes:
   - `environment-legacy.yml` para reproducir el codigo original.
   - `environment-modern.yml` para el trabajo nuevo de tesis.

## Experimentos minimos para defender

- Baseline por rama taxonomica con VGG16 y cabeza personalizada.
- Comparacion de umbrales: 0.50, 0.70 y 0.90.
- Evaluacion por clase para detectar clases confundidas.
- Matriz de confusion normalizada y no normalizada.
- Registro de configuracion usada en cada corrida.
- Comparacion moderna con el subproyecto `version_2/`: EfficientNetV2-S, ConvNeXt Tiny y ResNet50, usando F1 macro, ROC/AUC y Grad-CAM para errores.

## Estructura esperada

```text
configs/
docs/
scripts/
src/pollen_ai/
results/
```

Los modelos pesados deben seguir fuera de Git y manejarse con DVC.
