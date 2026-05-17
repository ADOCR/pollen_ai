[![DOI PLOS ONE](https://img.shields.io/badge/PLOS%20ONE-10.1371%2Fjournal.pone.0295474-BD3094)](https://doi.org/10.1371/journal.pone.0302424)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

# pollen_ai

Repositorio para clasificacion de imagenes de polen con redes convolucionales. El codigo original acompana el trabajo publicado en PLOS ONE: https://doi.org/10.1371/journal.pone.0302424.

Esta version agrega una base mas reproducible para tesis: ambientes declarados, configuraciones YAML, utilidades reutilizables, evaluacion formal y documentacion del equipo de pruebas.

## Estado del proyecto

- `cnn_bela.py`, `predict.py` y `predict_single.py` se conservan como scripts legacy.
- `src/pollen_ai/` contiene utilidades nuevas para imagenes, metricas, configuracion y modelos.
- `configs/` guarda parametros de entrenamiento y prediccion.
- `docs/` conecta el proyecto con la metodologia de tesis.
- `results/` queda reservado para metricas, figuras y salidas experimentales.

## Equipo de pruebas

El equipo local reportado tiene Windows 11 Pro, AMD Ryzen 5 4600G, 32 GB RAM y NVIDIA RTX 3070 de 8 GB. Ver [docs/hardware.md](docs/hardware.md).

## Ambientes

### WSL2 recomendado para GPU

Para entrenar con la RTX 3070, WSL2 suele ser el camino mas estable. Ver [docs/wsl_gpu.md](docs/wsl_gpu.md).

```bash
cd "/mnt/c/Users/adoni/Documents/Codex/2026-05-16/https-github-com-adocr-pollen-ai"
conda env create -f environment-wsl.yml
conda activate pollen-ai-wsl
pip install -e .
```

### Ambiente moderno recomendado

Usar este camino para el trabajo nuevo de tesis en Windows nativo.

```powershell
conda env create -f environment-modern.yml
conda activate pollen-ai-modern
pip install -e .
```

Python 3.11 sirve para instalar y probar las utilidades de auditoria/evaluacion. Para entrenar con GPU en Windows, usa Python 3.10: TensorFlow 2.10.1 es la ultima version con soporte GPU nativo en Windows. Para la RTX 3070, verifica CUDA/cuDNN compatibles si quieres usar GPU.

Si ya tienes TensorFlow 2.21 en WSL, no uses `requirements-modern.txt` porque ese archivo conserva pines pensados para Windows/TensorFlow 2.10. Usa `environment-wsl.yml` o `requirements-wsl.txt`. Si pandas falla con `numpy.dtype size changed`, reinstala NumPy y pandas juntos dentro del ambiente WSL.

### Ambiente legacy

Usar este camino solo para reproducir los scripts originales.

```powershell
conda env create -f environment-legacy.yml
conda activate pollen-ai-legacy
```

TensorFlow 1.14 puede no aprovechar bien una RTX 3070. Para una reproduccion estricta, CPU o un ambiente antiguo suelen ser mas estables.

## Modelos y datos grandes

Los checkpoints se manejan con DVC y no deben subirse directamente a Git.

```powershell
dvc remote add --default pollen_models gdrive://1aljipIKgMW7unbS_lwOIASlJEcH0s5Ci
dvc pull
```

Datos adicionales de entrenamiento y resultados historicos: https://osf.io/t2xns/

## Uso nuevo para tesis

Auditar un dataset configurado:

```powershell
pollen-ai-audit audit-dataset --config configs/train_triporate.yaml
```

Entrenar un modelo moderno con configuracion versionada:

```powershell
pollen-ai-train --config configs/train_triporate.yaml
```

Predecir con un modelo entrenado:

```powershell
pollen-ai-predict --model results/triporate/final_model.keras --labels results/triporate/labels.json --input-dir fossil_test_sample --output-csv results/triporate/predictions.csv
```

Evaluar un CSV con columnas `true_label` y `predicted_label`:

```powershell
pollen-ai-evaluate predictions.csv --output-dir results/evaluation --run-name triporate_baseline
```

La evaluacion genera JSON, CSV y matriz de confusion PNG.

## Ruta moderna PyTorch/timm

Para comparar contra modelos mas actuales y eficientes en WSL/GPU, usa la ruta PyTorch/timm. Ver [docs/modern_pytorch_route.md](docs/modern_pytorch_route.md).

Ruta v2 recomendada. Es un subproyecto independiente dentro de [version_2/README.md](version_2/README.md). Para usarla, entra a `version_2/` e instala desde ahi:

```bash
cd version_2
pip install -e .
python -m pollen_ai_v2.torch_train_v2 --config configs/train_torch_wsl_v2.yaml
```

Prediccion v2 con rechazo:

```bash
python -m pollen_ai_v2.torch_predict_v2 --checkpoint results/triporate_torch_v2/best_model.pt --input-dir ../fossil_test_sample --output-csv results/triporate_torch_v2/predictions.csv
```

Evaluar un checkpoint v2 ya guardado:

```bash
python -m pollen_ai_v2.torch_evaluate_v2 --config configs/train_torch_wsl_v2.yaml --checkpoint results/triporate_torch_v2/best_model.pt
```

Ruta v1 experimental:

```bash
python -m pollen_ai.torch_train --config configs/train_torch_wsl.yaml
```

Prediccion:

```bash
python -m pollen_ai.torch_predict --checkpoint results/torch_efficientnetv2_b0/best_model.pt --input-dir fossil_test_sample --output-csv results/torch_efficientnetv2_b0/predictions.csv
```

## Uso legacy

Prediccion jerarquica original:

```powershell
python predict.py
```

Entrenamiento original:

```powershell
python cnn_bela.py
```

Antes de correrlos, ajusta rutas, clases y checkpoints en la seccion de parametros de cada script.

## Plan de tesis

La ruta propuesta esta en [docs/tesis_plan.md](docs/tesis_plan.md). En resumen: mantener reproducibilidad, separar configuracion de codigo, guardar metricas completas y comparar experimentos con semillas y umbrales controlados.
