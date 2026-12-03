# dl-servicio-arancibia-contreras

Servicio de inferencia de Deep Learning para clasificar prendas de vestir (Caso A – Visión).
Asignatura Machine Learning (TIEL26). Equipo: **Francisco Arancibia** y **Benjamín Contreras**.

[![CI](https://github.com/Aksnezzz/dl-servicio-arancibia-contreras/actions/workflows/ci.yml/badge.svg)](https://github.com/Aksnezzz/dl-servicio-arancibia-contreras/actions/workflows/ci.yml)

> Estado: **Hito 2**. Modelo MobileNetV2 optimizado (ONNX INT8) servido con FastAPI en Docker, con pipeline
> de integración continua (lint → pruebas de la API → calidad del modelo → imagen Docker) y despliegue
> local o en EC2 (AWS Academy Learner Lab).

## Inicio rápido (servicio local con Docker, ~2 min)

```bash
git clone https://github.com/Aksnezzz/dl-servicio-arancibia-contreras.git
cd dl-servicio-arancibia-contreras
docker build -t clasificador-prendas .
docker run -d --name servicio -p 8000:8000 --memory=4g --cpus=2 clasificador-prendas

curl localhost:8000/health
curl -F "file=@mi_foto.jpg" localhost:8000/predict
docker logs -f servicio          # una línea por petición con su tiempo de respuesta
```

Documentación interactiva de la API: <http://localhost:8000/docs>.

### API

| Endpoint | Método | Entrada | Respuesta |
|---|---|---|---|
| `/health` | GET | — | estado, modelo, versión (hash SHA-256), tiempo de carga |
| `/predict` | POST | `file`: JPEG o PNG, máx. 2 MB (multipart) | clase, probabilidad, top-3 y tiempos por etapa |

Errores: `413` archivo > 2 MB · `415` no es JPEG/PNG · `400` imagen dañada · `422` falta el archivo.
Cada respuesta trae la cabecera `X-Process-Time-ms`.

### Despliegue en la nube (AWS Academy Learner Lab)

1. Iniciar el Learner Lab y copiar las credenciales de *AWS Details → AWS CLI* a `~/.aws/credentials`
   (**nunca** al repositorio; expiran con la sesión de 4 h).
2. `bash deploy/desplegar_ec2.sh` → crea un Security Group con **solo el puerto 8000 abierto a la IP de quien
   lo ejecuta** (sin SSH) y una instancia **t3.medium (2 vCPU, 4 GB)**, el hardware del cliente. El script
   `deploy/user-data.sh` instala Docker, clona el repositorio, construye la imagen y levanta el servicio.
3. Al terminar: `bash deploy/terminar_ec2.sh`.

Si la sesión expira, basta repetir el paso 1 y el 2: el servicio queda arriba desde cero en pocos minutos.
Al cambiar de red (por ejemplo, el día de la defensa) no hace falta recrear nada: `bash deploy/autorizar_ip.sh`.

**Medido en EC2 (03-12-2026, us-east-1, t3.medium):**

| Métrica | Valor | Criterio |
|---|---|---|
| `run-instances` → servicio respondiendo (instala Docker, clona, construye, levanta) | **112 s** | CA6: < 10 min ✔ |
| Tiempo en el servidor, foto 3000×3000 (1,1 MB), p50 / p95 | 19,8 / 21,4 ms | CA3: p95 < 200 ms ✔ |
| Tiempo en el servidor, foto 800×800 (90 KB), p50 / p95 | 6,4 / 6,9 ms | — |
| Latencia de punta a punta desde Chile, foto 800×800, p50 / p95 | 452 / 515 ms | depende de la red |
| Latencia de punta a punta desde Chile, foto 1,1 MB, p50 | 2,8 s | depende de la red |

La latencia vista por el cliente la domina la red, no el servicio: ~285 ms de ida y vuelta Chile → us-east-1
(el Learner Lab no permite la región de São Paulo) más la subida de la foto (~3,6 Mbit/s en la conexión del
equipo). Para la tienda conviene redimensionar la foto en el cliente antes de subirla (800 px bastan: el modelo
trabaja en 28×28) o desplegar en `sa-east-1`. Detalle en `reports/servicio.json` y `reports/benchmark_http.json`.

Nota de red: el proveedor del equipo envía el HTTP sin cifrar por un proxy transparente que sale a internet con
otra IP; por eso los scripts autorizan la IP vista por HTTPS y la vista por HTTP (cada una /32).

### Integración continua (`.github/workflows/ci.yml`)

En cada push y pull request, en cadena (si una etapa falla, las siguientes no corren):

1. **Lint** con ruff.
2. **Pruebas de la API** (`tests/test_api.py`): `/health`, `/predict` con JPEG y PNG, clase correcta, y rechazo
   de archivos grandes, no imagen, GIF, dañados o ausentes.
3. **Calidad del modelo** (`tests/test_model_quality.py`): validación de los datos (forma, tipo, 10 clases),
   el ONNX carga y entrega 10 salidas, y la **exactitud en 500 imágenes de validación ≥ 0,87**.
4. **Imagen Docker**: build y prueba de humo (levanta el contenedor y llama a `/health` y `/predict`).

## Resultados del servicio (Docker `--memory=4g --cpus=2`, vía HTTP)

Cliente `scripts/benchmark_http.py`: fotos JPEG de 3000×3000 (~1,1 MB), 300 peticiones tras 20 de calentamiento.
Detalle en `reports/benchmark_http.json` y `reports/servicio.json`.

| Métrica | Valor | Criterio |
|---|---|---|
| Latencia p50 / p95 / p99, 1 cliente | 40 / 75 / 87 ms | CA3: p95 < 200 ms ✔ |
| Latencia p95 con 4 / 8 clientes | 77 / 127 ms | — |
| Throughput con 1 / 4 / 8 clientes | 23 / 85 / 87 pet/s | — |
| RAM del contenedor (reposo / tras la carga) | 64 / 108 MB | CA4: ≤ 1 GB ✔ |
| `docker run` → `/health` 200 | 1,6 s | CA5: < 10 s ✔ |
| Exactitud con fotos sintéticas por el flujo completo | 0,87 | — |
| Tamaño de la imagen Docker | 493 MB | R7: < 600 MB ✔ |

**Ajuste de hilos de ONNX Runtime.** Con la configuración por defecto, ONNX Runtime crea un hilo por núcleo del
*host* (16) y los deja en espera activa; dentro de un contenedor limitado a 2 CPU eso agota la cuota y Linux
frena el proceso. Fijar 1 hilo y desactivar el *spinning* (`app/main.py`) bajó la latencia p50 de **99 a 30 ms**
y subió el throughput con 8 clientes de **24 a 92 pet/s** (medido con el modelo anterior; ver `reports/servicio.json`).

**Cuantización portable entre CPUs.** El primer modelo INT8 (pesos int8, U8S8) daba 0,92 en el subconjunto de CI en
una CPU con VNNI y **0,86 en los runners de GitHub Actions** (sin VNNI): el CI lo detectó y bloqueó la publicación.
La causa es que el kernel U8S8 de ONNX Runtime satura sus sumas de 16 bits en CPUs solo AVX2. Se reprodujo en local
emulando una CPU Haswell con QEMU (`scripts/eval_cpu.py`) y se compararon 5 variantes (`reports/cuantizacion.json`).
Se eligió **pesos uint8 (U8U8) con la primera convolución y la capa final en FP32**: 0,92 en ambas CPUs, a cambio de
~0,4 ms más de inferencia.

## Problema

Una tienda de vestuario de la Región de Coquimbo necesita clasificar automáticamente fotos de productos en
10 categorías (camiseta, pantalón, suéter, vestido, abrigo, sandalia, camisa, zapatilla, bolso, botín) para
ordenar su catálogo. Requisito del cliente: < 300 ms por petición en CPU con ≤ 4 GB de RAM.

## Modelo baseline

- **Arquitectura:** MobileNetV2 preentrenada en ImageNet; se reemplaza la última capa por una lineal de 10 clases y se ajusta toda la red.
- **Entrada:** 28×28 en gris → 96×96 (bilineal) → replicada a 3 canales → normalización ImageNet.
- **Particiones** (`reports/particion.json`): 12.000 imágenes de entrenamiento y 5.000 de validación, ambas
  del set de entrenamiento oficial, y las 10.000 de prueba oficial.
- **Entrenamiento:** 2 épocas, AdamW + OneCycle (lr 1e-3), label smoothing 0,1, volteo horizontal, semilla 42. Toma ~4 min en 2 vCPU.
- **Optimización:** exportación a ONNX y cuantización estática INT8 por canal (QDQ, U8U8; primera convolución y capa
  final en FP32), calibrada con 300 imágenes de entrenamiento.

## Resultados (contenedor Docker `--memory=4g --cpus=2`, Intel Xeon 2,1 GHz con AVX-512 VNNI)

Flujo real de `/predict`: una foto JPEG de 3000×3000 (~1,8 MB) se decodifica a escala reducida, se pasa a gris,
se recorta la prenda, se lleva a 28×28 → 96×96×3 y se infiere. Se usaron 300 peticiones de 1 imagen, tras 20 de calentamiento.

| Métrica | PyTorch FP32 | ONNX FP32 | ONNX INT8 |
|---|---|---|---|
| Exactitud / F1 macro en prueba (10.000) | 0,918 / 0,918 | 0,918 / 0,918 | 0,913 / 0,913 |
| Exactitud en validación (5.000) | 0,927 | 0,927 | 0,921 |
| Tamaño del artefacto | 9,19 MB | 8,92 MB | 2,65 MB |
| **Foto JPEG: latencia total p50 / p95** | **33,8 / 42,4 ms** | **26,1 / 32,0 ms** | **25,1 / 30,4 ms** |
| ↳ decodificación y adaptación de la foto (p50) | 24,7 ms | 24,4 ms | 24,0 ms |
| ↳ preprocesamiento 96×96×3 (p50) | 0,13 ms | 0,14 ms | 0,12 ms |
| ↳ inferencia (p50) | 8,35 ms | 1,58 ms | 1,03 ms |
| Solo inferencia p50 / p95 | 6,00 / 8,26 ms | 1,05 / 1,44 ms | 0,69 / 0,87 ms |
| Throughput (foto / solo inferencia) | 29 / 158 pet/s | 37 / 874 pet/s | 39 / 1.403 pet/s |
| RAM del proceso (RSS) | 813 MB | 139 MB | 130 MB |
| Arranque del proceso (importar + cargar + 1.ª predicción) | 3.095 ms | 244 ms | 216 ms |

Las exactitudes corresponden al modelo reentrenado el 02-12 (PyTorch 2.15, misma semilla y particiones). Los tiempos
por etapa se midieron con el primer modelo (misma arquitectura); con la cuantización U8U8 actual la inferencia INT8
sube de ~0,7 a ~1,2 ms (`reports/cuantizacion.json`).

Las fotos de `scripts/make_test_jpegs.py` son **sintéticas**: sirven para medir tiempos, no exactitud.
La decodificación del JPEG ocupa ~95 % del tiempo total. Con `Image.draft()` baja de 61 a 23,5 ms.
Detalle en `reports/benchmark.json`, `reports/evaluation.json` y `reports/baseline_metrics.json`.

## Cómo reproducir

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Datos (Fashion-MNIST, ~30 MB)
mkdir -p data/fashion
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -L -o data/fashion/$f.gz https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/$f.gz
done

# 2. Entrenar el baseline (descarga los pesos ImageNet de torchvision) — o solo evaluar: --eval-only
python scripts/train_baseline.py

# 3. Exportar a ONNX + cuantizar INT8
python scripts/export_onnx.py

# 4. Exactitud de los modelos ONNX (verifica CA1: >= 0,90 en prueba)
python scripts/evaluate.py

# 5. Fotos sintéticas y benchmark por etapas
python scripts/make_test_jpegs.py --n 20
python scripts/benchmark.py --requests 300
```

### Benchmark con los límites del cliente (4 GB, 2 CPU)

Se usa un contenedor por modelo, para que la RAM de uno no afecte a otro:

```bash
for b in pytorch_fp32 onnx_fp32 onnx_int8; do
  docker run --rm --memory=4g --memory-swap=4g --cpus=2 -v "$PWD":/work -w /work python:3.12-slim \
    sh -c "pip install -q -r requirements.txt && python scripts/benchmark.py --backends $b --append"
done
```

## Estructura

```
app/preprocessing.py         # preprocesamiento sin PyTorch (lo usará la API): foto -> 28x28 -> 96x96x3
notebooks/01_baseline.ipynb  # entrenamiento y métricas (Colab)
scripts/train_baseline.py    # entrenamiento reproducible + particiones + métricas
scripts/export_onnx.py       # exportación ONNX + cuantización estática INT8
scripts/evaluate.py          # exactitud/F1 de los ONNX en validación, prueba y subconjunto de CI
scripts/make_test_jpegs.py   # fotos JPEG sintéticas de ~1,8 MB para medir tiempos
scripts/benchmark.py         # p50/p95 por etapa, throughput, RAM, arranque
tests/data/val_subset_500.npz# 500 imágenes de validación para la prueba de calidad en CI (umbral 0,87)
reports/                     # métricas en JSON y figuras
model/model_int8.onnx        # artefacto optimizado (2,6 MB)
```

```
.github/workflows/ci.yml     # lint + pruebas + calidad del modelo + build Docker
app/main.py                  # API FastAPI: /health, /predict, log de tiempos
deploy/                      # user-data y scripts para EC2 (Learner Lab)
scripts/benchmark_http.py    # latencia p50/p95/p99 y throughput del servicio vía HTTP
scripts/eval_cpu.py          # exactitud del ONNX en el subconjunto de CI (para comparar CPUs con QEMU)
tests/test_api.py            # pruebas unitarias de la API
tests/test_model_quality.py  # datos + modelo: falla si la exactitud < 0,87
Dockerfile                   # imagen de inferencia (python:3.12-slim, sin PyTorch, usuario no root)
requirements-serve.txt       # dependencias del servicio · requirements-dev.txt: + pytest, httpx, ruff
```

## Uso de IA generativa

Se utilizó Claude (Anthropic) como apoyo para estructurar los scripts y redactar documentación.
Todo el código fue revisado y ejecutado, y puede ser explicado por ambos integrantes.
