# Version 2 - PyTorch/timm para polen

Esta carpeta contiene la ruta recomendada para entrenar y probar la version moderna del proyecto.

La implementacion vive en `src/pollen_ai/`, pero los archivos que normalmente vas a tocar estan aqui:

```text
version_2/
  pyproject.toml
  src/pollen_ai_v2/
  configs/train_torch_wsl_v2.yaml
  requirements-torch-wsl.txt
  environment-torch-wsl.yml
  scripts/
  results/
```

## 1. Abrir WSL

Usa Ubuntu/WSL, no PowerShell. El prompt debe verse parecido a:

```bash
(pollen-ai-wsl) adoni@ADO-RYZEN:/mnt/c/Users/...$
```

Entra al subproyecto v2:

```bash
cd "/mnt/c/Users/adoni/Documents/Codex/2026-05-16/https-github-com-adocr-pollen-ai"
cd version_2
```

## 2. Instalar dependencias

Si ya tienes el ambiente `pollen-ai-wsl`, activalo:

```bash
conda activate pollen-ai-wsl
```

Instala PyTorch con CUDA y las dependencias v2:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-torch-wsl.txt
pip install -e .
```

Si aparece un error de NumPy/pandas tipo `numpy.dtype size changed`, repara el ambiente:

```bash
pip install --force-reinstall --no-cache-dir "numpy>=1.26.0,<2.0" "pandas>=2.2.2,<2.3"
pip install -r requirements-torch-wsl.txt
pip install -e .
```

## 3. Verificar GPU

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Debe decir `True` y mostrar `NVIDIA GeForce RTX 3070`.

Tambien puedes monitorear:

```bash
watch -n 1 nvidia-smi
```

## 4. Verificar dataset

El config usa:

```text
/mnt/e/Universidad/11_Proyectos IA/Pollen tutorial/training_data
```

Prueba que exista:

```bash
pollen-ai-v2 audit-dataset --config configs/train_torch_wsl_v2.yaml
```

## 5. Entrenar v2

```bash
pollen-ai-train-v2 --config configs/train_torch_wsl_v2.yaml
```

Equivalente si el comando corto no aparece:

```bash
python -m pollen_ai_v2.torch_train_v2 --config configs/train_torch_wsl_v2.yaml
```

Los resultados se guardan en:

```text
results/triporate_torch_v2/
```

## 6. Evaluar un modelo guardado

Si el entrenamiento se detuvo pero existe `best_model.pt`, genera metricas sin reentrenar:

```bash
pollen-ai-evaluate-v2 \
  --config configs/train_torch_wsl_v2.yaml \
  --checkpoint results/triporate_torch_v2/best_model.pt
```

Esto genera:

```text
classification_report.json
classification_report.txt
confusion_matrix.png
roc_curves.png
roc_curves.csv
auc_scores.json
test_predictions.csv
gradcam/  (si esta activado)
```

## 7. Probar con imagenes nuevas

```bash
pollen-ai-predict-v2 \
  --checkpoint results/triporate_torch_v2/best_model.pt \
  --input-dir ../fossil_test_sample \
  --output-csv results/triporate_torch_v2/fossil_predictions.csv
```

La prediccion usa umbral de rechazo: si la confianza es menor a `threshold`, reporta `indeterminado`.

## 8. Si WSL se cierra solo

Edita `configs/train_torch_wsl_v2.yaml`:

```yaml
training:
  batch_size: 8

runtime:
  num_workers: 0

evaluation:
  generate_gradcam: false
```

Luego vuelve a entrenar.
