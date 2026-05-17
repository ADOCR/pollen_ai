# Ruta moderna PyTorch/timm

Esta ruta se agrega como experimento moderno, sin reemplazar el baseline TensorFlow/VGG16.

La ruta recomendada actual es la v2:

```bash
cd version_2
python -m pollen_ai_v2.torch_train_v2 --config configs/train_torch_wsl_v2.yaml
```

La v2 agrega split estratificado, augmentacion de microscopia, class weights,
label smoothing, progressive unfreezing, cosine warm restarts, umbral de rechazo,
ROC/AUC y Grad-CAM.

## Por que cambiar

El baseline historico usa VGG16 parcialmente y limita muestras por clase. Para tesis conviene comparar contra modelos actuales con mejor eficiencia:

- EfficientNetV2: buen equilibrio entre precision, velocidad y VRAM.
- ConvNeXt Tiny: CNN moderna fuerte para textura y detalle fino.
- ResNet50: baseline moderno y facil de explicar.
- DenseNet121: util para rasgos finos y datasets medianos.

## Instalacion en WSL

Instala PyTorch desde el selector oficial de PyTorch. Para Linux + pip + CUDA 12.6, el comando suele ser:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Luego instala las herramientas del proyecto:

```bash
cd version_2
pip install -r requirements-torch-wsl.txt
pip install -e .
```

Si aparece `numpy.dtype size changed`, el ambiente mezclo binarios incompatibles de NumPy/pandas. Reinstala ambos juntos:

```bash
pip install --force-reinstall --no-cache-dir "numpy>=1.26.0,<2.0" "pandas>=2.2.2,<2.3"
pip install -r requirements-torch-wsl.txt
pip install -e .
```

## Entrenamiento v2

```bash
python -m pollen_ai_v2.torch_train_v2 --config configs/train_torch_wsl_v2.yaml
```

O, si los scripts quedaron disponibles en el ambiente:

```bash
pollen-ai-train-v2 --config configs/train_torch_wsl_v2.yaml
```

## Prediccion v2

```bash
python -m pollen_ai_v2.torch_predict_v2 \
  --checkpoint results/triporate_torch_v2/best_model.pt \
  --input-dir ../fossil_test_sample \
  --output-csv results/triporate_torch_v2/predictions.csv
```

## Evaluar un modelo ya guardado

Si detuviste el entrenamiento y ya existe `best_model.pt`, puedes generar metricas y figuras sin reentrenar:

```bash
python -m pollen_ai_v2.torch_evaluate_v2 \
  --config configs/train_torch_wsl_v2.yaml \
  --checkpoint results/triporate_torch_v2/best_model.pt
```

## Estabilidad en RTX 3070 / WSL

Si WSL se cierra o el entrenamiento desaparece sin traceback, normalmente es presion de memoria. La configuracion v2 por defecto usa `batch_size: 16`, `num_workers: 2` y Grad-CAM apagado durante entrenamiento. Grad-CAM se puede correr despues con el evaluador si el sistema esta estable.

## Que guarda

El entrenamiento genera:

- `best_model.pt`: mejor modelo segun perdida de validacion.
- `training_history.csv`: perdida, accuracy, learning rate y tiempo por epoca.
- `training_history.json`: historial listo para trazabilidad.
- `test_predictions.csv`: predicciones del conjunto de prueba.
- `classification_report.json`: precision, recall y F1 por clase.
- `classification_report.txt`: reporte legible.
- `confusion_matrix.png`: matriz de confusion lista para tesis.
- `roc_curves.png` y `roc_curves.csv`: curvas ROC one-vs-rest.
- `auc_scores.json`: AUC por clase.
- `gradcam/`: mapas Grad-CAM de errores y aciertos de baja confianza.

## Experimentos recomendados

Duplica `configs/train_torch_wsl_v2.yaml` dentro de `version_2/` y cambia solo `model.architecture`:

```yaml
model:
  architecture: convnext_tiny
```

```yaml
model:
  architecture: resnet50
```

```yaml
model:
  architecture: densenet121
```

Compara cada corrida por `accuracy`, `macro avg f1-score`, tiempo por epoca y estabilidad de validacion.
