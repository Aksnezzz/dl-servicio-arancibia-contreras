"""Servicio de inferencia: clasifica fotos de prendas en 10 categorías.

Endpoints
- GET  /health  -> estado del servicio y versión del modelo.
- POST /predict -> recibe una imagen PNG/JPEG (campo multipart "file", máx. 2 MB) y devuelve
                   la clase, la probabilidad, el top-3 y los tiempos de cada etapa.

Configuración por variables de entorno (sin credenciales: el servicio no necesita ninguna)
- MODEL_PATH       ruta del modelo ONNX (por defecto model/model_int8.onnx)
- MAX_UPLOAD_MB    tamaño máximo del archivo (por defecto 2)
- LOG_FILE         si se define, además de la consola el log se escribe en ese archivo

Ejecutar en local: uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import hashlib
import io
import logging
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from app.preprocessing import CLASSES, image_bytes_to_array, preprocess

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model" / "model_int8.onnx"))
MAX_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "2")) * 1024 * 1024)
FORMATOS = {"JPEG", "PNG"}
# Protección contra "bombas de descompresión": un PNG pequeño que se expande a gigapíxeles.
Image.MAX_IMAGE_PIXELS = 50_000_000

# ---------- Log: una línea por petición con su tiempo de respuesta ----------
log = logging.getLogger("servicio")
log.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
_h = logging.StreamHandler()
_h.setFormatter(_fmt)
log.addHandler(_h)
if os.getenv("LOG_FILE"):
    _fh = logging.FileHandler(os.environ["LOG_FILE"], encoding="utf-8")
    _fh.setFormatter(_fmt)
    log.addHandler(_fh)
log.propagate = False

# ---------- Carga del modelo (una sola vez, al iniciar el proceso) ----------
_t0 = time.perf_counter()
_opts = ort.SessionOptions()
# Hilos de ONNX Runtime. Con el valor por defecto (0), ORT crea un hilo por núcleo del HOST (no del
# contenedor) y los deja en espera activa ("spinning") tras cada inferencia; con --cpus=2 eso agota la
# cuota de CPU del contenedor y Linux lo frena (throttling) hasta el siguiente periodo de 100 ms.
# Por eso se fija 1 hilo y se desactiva el spinning: para 1 imagen de 96x96 un hilo basta (~1 ms).
_opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "1"))
_opts.inter_op_num_threads = 1
_opts.add_session_config_entry("session.intra_op.allow_spinning", os.getenv("ORT_SPINNING", "0"))
SESSION = ort.InferenceSession(str(MODEL_PATH), sess_options=_opts, providers=["CPUExecutionProvider"])
INPUT_NAME = SESSION.get_inputs()[0].name
MODEL_SHA = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]
SESSION.run(None, {INPUT_NAME: preprocess(np.zeros((1, 28, 28), np.uint8))})  # calentamiento
CARGA_MS = round((time.perf_counter() - _t0) * 1000, 1)
INICIO = time.time()
log.info("modelo=%s sha=%s carga_ms=%s", MODEL_PATH.name, MODEL_SHA, CARGA_MS)

app = FastAPI(title="Clasificador de prendas", version="1.0.0",
              description="MobileNetV2 (ONNX INT8) ajustada en Fashion-MNIST. Caso A – Visión, TIEL26.")


@app.middleware("http")
async def registrar_tiempo(request: Request, call_next):
    """Mide cada petición, la escribe en el log y la devuelve en la cabecera X-Process-Time-ms."""
    t = time.perf_counter()
    # Rechazo temprano por Content-Length, antes de leer el cuerpo completo.
    cl = request.headers.get("content-length")
    if request.url.path == "/predict" and cl and cl.isdigit() and int(cl) > MAX_BYTES + 64 * 1024:
        resp = JSONResponse(status_code=413, content={"detail": f"Archivo mayor a {MAX_BYTES // 1024} KB"})
    else:
        resp = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    resp.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    log.info("%s %s status=%d tiempo_ms=%.2f", request.method, request.url.path, resp.status_code, ms)
    return resp


@app.get("/health")
def health():
    return {"status": "ok", "modelo": MODEL_PATH.name, "version_modelo": MODEL_SHA,
            "clases": CLASSES, "carga_modelo_ms": CARGA_MS, "uptime_s": round(time.time() - INICIO, 1)}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Función síncrona: FastAPI la ejecuta en un hilo aparte y no bloquea el servidor."""
    t0 = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Archivo mayor a {MAX_BYTES // 1024} KB")
    if not data:
        raise HTTPException(400, "Archivo vacío")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in FORMATOS:
            raise HTTPException(415, f"Formato no soportado ({img.format}); use JPEG o PNG")
        arr28 = image_bytes_to_array(img)
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(415, "El archivo no es una imagen JPEG o PNG válida")
    except (OSError, ValueError, SyntaxError):
        raise HTTPException(400, "Imagen dañada o incompleta")
    t1 = time.perf_counter()
    x = preprocess(arr28[None])
    logits = SESSION.run(None, {INPUT_NAME: x})[0][0]
    t2 = time.perf_counter()
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(p)[::-1][:3]
    return {
        "clase": CLASSES[int(top[0])],
        "probabilidad": round(float(p[top[0]]), 4),
        "top3": [{"clase": CLASSES[int(i)], "probabilidad": round(float(p[i]), 4)} for i in top],
        "tiempos_ms": {"decodificacion": round((t1 - t0) * 1000, 2),
                       "inferencia": round((t2 - t1) * 1000, 2),
                       "total": round((t2 - t0) * 1000, 2)},
        "version_modelo": MODEL_SHA,
    }
