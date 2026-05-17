# Hardware de pruebas

Resumen del equipo reportado en `DxDiag.txt` del 27 de abril de 2026:

- Sistema operativo: Windows 11 Pro 64-bit.
- CPU: AMD Ryzen 5 4600G, 6 nucleos / 12 hilos, ~3.7 GHz.
- RAM: 32 GB.
- GPU: NVIDIA GeForce RTX 3070, 8 GB de memoria dedicada.
- Pantallas: 1920 x 1080, hasta 100 Hz.

## Implicaciones para la tesis

Este equipo es adecuado para entrenamiento local con imagenes de 128 x 128 y modelos de transferencia como VGG16. La RTX 3070 permite acelerar entrenamiento, pero hay una decision importante:

- Para reproducir los scripts originales, usar el ambiente legacy con TensorFlow 1.14. Ese camino es historico y puede requerir CPU o una configuracion antigua de CUDA.
- Para nuevo trabajo de tesis, usar el ambiente moderno con TensorFlow 2.10.1 en Windows. Es la ultima version de TensorFlow con soporte GPU nativo en Windows.

Si el entrenamiento crece mucho, se recomienda usar lotes de 16 o 32 imagenes y registrar tiempo por epoca, uso de memoria y semilla experimental.
