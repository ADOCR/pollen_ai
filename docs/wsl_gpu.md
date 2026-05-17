# GPU con WSL2

WSL2 es la ruta recomendada para entrenar con la RTX 3070 usando el flujo moderno del proyecto.

## 1. Preparar Windows

En PowerShell como administrador:

```powershell
wsl --install -d Ubuntu
wsl --update
wsl --set-default-version 2
```

Instala o actualiza el driver NVIDIA para Windows. No instales el driver Linux dentro de WSL; WSL usa el driver del host de Windows.

## 2. Verificar la GPU dentro de Ubuntu

Abre Ubuntu y ejecuta:

```bash
nvidia-smi
```

Debe aparecer la RTX 3070.

## 3. Preparar el proyecto

Desde Ubuntu, entra al repositorio montado desde Windows:

```bash
cd "/mnt/c/Users/adoni/Documents/Codex/2026-05-16/https-github-com-adocr-pollen-ai"
```

Ojo: estos comandos deben correrse en Ubuntu/WSL, donde el prompt se ve parecido a `adoni@ADO-RYZEN:...$`. Si el prompt empieza con `PS C:\...>`, estas en PowerShell de Windows y debes usar `configs/train_triporate.yaml`, no `configs/train_triporate_wsl.yaml`.

Si usas Conda:

```bash
conda env create -f environment-wsl.yml
conda activate pollen-ai-wsl
pip install -e .
```

Si venias de instalar el ambiente de Windows y ves un conflicto como `tensorflow 2.21.0 requires numpy>=1.26.0`, reinstala NumPy en el ambiente WSL:

```bash
pip install --upgrade "numpy>=1.26.0,<2.3"
pip install -e .
```

Si usas `venv`:

```bash
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-wsl.txt
pip install -e .
```

## 4. Configurar ruta del dataset

En WSL, las unidades de Windows se leen desde `/mnt`. La ruta:

```text
E:\Universidad\11_Proyectos IA\Pollen tutorial\training_data
```

se escribe como:

```text
/mnt/e/Universidad/11_Proyectos IA/Pollen tutorial/training_data
```

Puedes usar directamente `configs/train_triporate_wsl.yaml`, que ya trae la ruta convertida:

```bash
pollen-ai-audit audit-dataset --config configs/train_triporate_wsl.yaml
pollen-ai-train --config configs/train_triporate_wsl.yaml
```

## 5. Probar y entrenar

```bash
pollen-ai-audit audit-dataset --config configs/train_triporate_wsl.yaml
pollen-ai-train --config configs/train_triporate_wsl.yaml
```

Para la ruta moderna PyTorch/timm v2:

```bash
cd version_2
python -m pollen_ai_v2.torch_train_v2 --config configs/train_torch_wsl_v2.yaml
```

Al iniciar, el entrenamiento debe imprimir:

```text
TensorFlow GPU detected:
```

Si imprime que no detecta GPU, revisa `nvidia-smi`, WSL2 y el driver NVIDIA de Windows.

## Memoria de GPU

La RTX 3070 tiene 8 GB, pero TensorFlow dentro de WSL puede reservar menos memoria util porque Windows, WSL y el escritorio tambien usan VRAM. Por eso el config WSL usa `batch_size: 8` y `mixed_precision: true`.

Si ves `CUDA_ERROR_OUT_OF_MEMORY`, detén el entrenamiento y prueba:

```yaml
training:
  batch_size: 4
```
