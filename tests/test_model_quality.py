"""Prueba de calidad del modelo y de los datos de validación (falla el pipeline si no se cumplen).

Umbral 0,87 en 500 imágenes de validación: el modelo INT8 obtiene ~0,92 y el error estándar con
n = 500 es ~1,2 puntos, así que 0,87 deja ~4 errores estándar de margen contra falsos positivos,
pero detecta un modelo o un preprocesamiento roto (que cae a ~0,10-0,60).
El criterio de aceptación CA1 (>= 0,90) se verifica aparte, en las 10.000 de prueba (scripts/evaluate.py).
"""
import os

import numpy as np
import onnxruntime as ort
import pytest

from app.main import MODEL_PATH
from app.preprocessing import preprocess

UMBRAL = float(os.getenv("UMBRAL_EXACTITUD", "0.87"))
DATA = "tests/data/val_subset_500.npz"


@pytest.fixture(scope="module")
def datos():
    d = np.load(DATA)
    return d["x"], d["y"]


def test_datos_validacion(datos):
    """Validación de datos: forma, tipo y que estén las 10 clases."""
    x, y = datos
    assert x.shape == (500, 28, 28)
    assert x.dtype == np.uint8
    assert set(np.unique(y).tolist()) == set(range(10))


def test_modelo_carga_y_salida():
    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: preprocess(np.zeros((2, 28, 28), np.uint8))})[0]
    assert out.shape == (2, 10)
    assert np.isfinite(out).all()


def test_exactitud_sobre_umbral(datos):
    x, y = datos
    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    pred = np.concatenate([sess.run(None, {name: preprocess(x[i:i + 100])})[0].argmax(1)
                           for i in range(0, len(x), 100)])
    acc = float((pred == y).mean())
    print(f"\nExactitud en {len(y)} imágenes de validación: {acc:.4f} (umbral {UMBRAL})")
    assert acc >= UMBRAL, f"Exactitud {acc:.4f} bajo el umbral {UMBRAL}: el modelo no se publica"
