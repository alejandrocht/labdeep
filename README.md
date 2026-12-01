# labdeep — Reconocimiento de acciones en UCF101

Laboratorio de Deep Learning sobre **UCF101** (13,320 videos, 101 acciones). Cubre los cuatro puntos del enunciado:

| Enunciado | Implementación | Paso |
|---|---|---|
| ViT para reconocer acciones **desde cero** | `VideoViT`: embedding por tubelets 3D, atención multi-cabeza escrita a mano, token CLS (`src/models.py`) | `vit_scratch` |
| ViT **preentrenado** | ViT-Small de ImageNet-21k (timm) por frame + Transformer temporal, fine-tuning completo | `vit_pretrained` |
| Arquitectura **siamesa con triplet loss** para recuperar videos similares | `SiameseEncoder` (pesos compartidos) + triplet loss con minado *batch-hard*; métricas Recall@k, Precision@k y mAP | `features` + `siamese` |
| **Encoder-decoder** → vector latente → **XGBoost** | Autoencoder convolucional 3D (latente de 256), luego XGBoost multiclase | `autoencoder` + `xgboost` |
| **Analizar y comparar ViT vs XGBoost** | Accuracy, Precision, Recall y F1 (macro y por clase), matriz de confusión de cada modelo, curvas train vs validación (sobreajuste), tiempos y un experimento de control (XGBoost sobre features del ViT) | `compare` |

Todo se ejecuta con **un solo comando** y deja un `REPORTE.md` con tablas y figuras.

---

## 1. Requisitos

- PC con **GPU NVIDIA** (recomendado ≥ 8 GB de VRAM) y drivers CUDA. También corre en CPU, pero muy lento.
- Python 3.10–3.12.
- ~20 GB libres en disco: 7 GB del zip + ~7 GB descomprimido + ~5 GB de frames en caché.

## 2. Instalación

```bash
git clone https://github.com/alejandrocht/labdeep.git
cd labdeep
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

# 1) PyTorch con CUDA (elige tu versión en https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# 2) El resto
pip install -r requirements.txt

# Comprobar la GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Datos

Sirve cualquiera de las dos fuentes del enunciado (son los mismos videos):

- **Kaggle** (`archive.zip`, 7 GB): https://www.kaggle.com/datasets/matthewjansen/ucf101-action-recognition
- **Oficial** (`UCF101.rar`, 6.5 GB): https://www.crcv.ucf.edu/data/UCF101.php

No hace falta descomprimir: pasa el `.zip` directamente con `--data` y el script lo descomprime la primera vez. Si usas el `.rar`, necesitas `unrar` o `7z` instalado, o puedes descomprimirlo tú y pasar la carpeta.

> **Split usado:** el split oficial 1 de UCF101 **por grupos**: test = grupos g01–g07, validación = g08–g10 y train = g11–g25. La clase y el grupo se leen del nombre del archivo (`v_<Clase>_gXX_cYY.avi`). Se ignoran los CSV de Kaggle porque mezclan clips del mismo video original entre splits (verificado: **1942 de 2525** pares clase-grupo aparecen en más de un split, y hay 131 filas duplicadas), lo que infla artificialmente el accuracy.

## 4. Ejecutar

```bash
# Flujo completo (101 clases)
python run.py all --data "C:/Users/TU_USUARIO/Downloads/archive.zip"

# Prueba rápida con 10 clases (≈15 min en GPU) para verificar antes de la corrida larga
python run.py all --data "C:/.../archive.zip" --num_classes 10 --out outputs_10clases

# Sin descargar a mano (usa kagglehub)
python run.py all --download
```

Cada paso guarda sus resultados. Si algo falla o cortas la ejecución, puedes relanzar solo lo que falta:

```bash
python run.py vit_pretrained siamese compare
```

Pasos en orden: `prepare → vit_scratch → vit_pretrained → features → siamese → autoencoder → xgboost → compare`.

### Tiempos aproximados (101 clases, GPU tipo T4 / RTX 3060)

| Paso | Tiempo aprox. |
|---|---|
| `prepare` (descomprimir + extraer 8 frames por video) | 20–40 min (una sola vez) |
| `vit_scratch` (40 épocas) | 30–45 min |
| `vit_pretrained` (6 épocas) | 30–50 min |
| `features` + `siamese` | ~10 min |
| `autoencoder` (30 épocas) + `xgboost` | 20–30 min |

### Si te quedas sin memoria de GPU (CUDA out of memory)

- `--bs_pt 4 --grad_ckpt` para el ViT preentrenado
- `--bs_scratch 16` para el ViT desde cero
- `--bs_ae 16` para el autoencoder

### Si no tienes GPU

Usa una prueba reducida: `--num_classes 10 --epochs_scratch 10 --epochs_pt 2 --epochs_ae 10`.

## 5. Resultados

Se guardan en `outputs/`:

```
outputs/
├── REPORTE.md                 <- resumen con tablas y figuras (empieza aquí)
├── metrics/                   <- JSON por modelo, comparacion.csv y reporte_por_clase_<modelo>.csv
├── figures/                   <- PNG: métricas (acc/prec/recall/F1), sobreajuste (train vs val), matriz de confusión por modelo,
│                                 precision/recall/F1 por clase, recuperación, t-SNE, reconstrucciones
├── checkpoints/               <- pesos de los modelos
├── preds/                     <- probabilidades y embeddings de test
└── cache/                     <- frames extraídos, features y latentes (reutilizables)
```

Para presentar, abre `notebooks/analisis.ipynb`: carga los resultados y muestra todas las tablas y figuras, con espacio para tu análisis.

## 6. Detalles de los modelos

**ViT desde cero (`VideoViT`).** Entrada de 8 frames de 112×112. Tubelets de 2×16×16 → 196 tokens + CLS. 6 bloques Transformer (dim 256, 4 cabezas), DropPath 0.1, label smoothing 0.1, AdamW con warmup y cosine decay. Augmentations: recorte aleatorio y flip horizontal.

**ViT preentrenado.** `vit_small_patch16_224.augreg_in21k_ft_in1k` aplicado a cada frame (reescalado a 224), con un bloque Transformer temporal encima y promedio temporal. Learning rate diferenciado: 3e-5 para el backbone y 5e-4 para la cabeza.

**Red siamesa.** El backbone ViT preentrenado queda **congelado** y extrae features por frame. La rama siamesa (proyección, 2 bloques Transformer temporales y MLP) produce un embedding L2 de 128 dimensiones. Ancla, positivo y negativo pasan por la **misma** red. La triplet loss usa minado *batch-hard*: para cada ancla toma el positivo más lejano y el negativo más cercano dentro del batch, con batches de P=16 clases × K=4 clips. Se evalúa la recuperación usando test como consultas y train como galería, frente a una línea base sin entrenamiento.

**Encoder-decoder + XGBoost.** Conv3D con 4 etapas (3→32→64→128→256 canales) que lleva una entrada de 3×8×64×64 a un latente de 256 dimensiones, y un decoder simétrico con ConvTranspose3d y salida sigmoide. Se entrena con MSE de reconstrucción. Con los latentes se entrena un XGBoost multiclase (`hist`, en GPU si hay) con *early stopping* sobre validación.

**Control extra.** El mismo XGBoost se entrena sobre las features del ViT congelado. Sirve para separar dos cosas: cuánto de la diferencia ViT vs XGBoost se debe al **clasificador** y cuánto a la **representación**.

## 7. Verificar sin el dataset

```bash
python tools/make_synthetic.py --out synthetic_ucf
python run.py all --data synthetic_ucf --smoke --out outputs_smoke
```
