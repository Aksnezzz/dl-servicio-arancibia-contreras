"""Pruebas unitarias de la API (/health y /predict). Se ejecutan en CI en cada push y pull request."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import MAX_BYTES, app
from app.preprocessing import CLASSES

client = TestClient(app)


@pytest.fixture(scope="module")
def prenda():
    """Una prenda real del subconjunto de validación (28x28) y su etiqueta."""
    d = np.load("tests/data/val_subset_500.npz")
    return d["x"][0], int(d["y"][0])


def foto(arr28: np.ndarray, fmt: str = "JPEG", side: int = 600) -> bytes:
    """Simula una foto de producto: prenda oscura sobre fondo claro, ampliada."""
    img = Image.fromarray(255 - arr28).resize((side, side), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert len(body["clases"]) == 10
    assert len(body["version_modelo"]) == 12


@pytest.mark.parametrize("fmt,mime", [("JPEG", "image/jpeg"), ("PNG", "image/png")])
def test_predict_respuesta_valida(prenda, fmt, mime):
    arr, _ = prenda
    r = client.post("/predict", files={"file": (f"p.{fmt.lower()}", foto(arr, fmt), mime)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["clase"] in CLASSES
    assert 0.0 <= body["probabilidad"] <= 1.0
    assert len(body["top3"]) == 3
    assert body["tiempos_ms"]["total"] > 0
    assert "X-Process-Time-ms" in r.headers


def test_predict_clase_correcta(prenda):
    arr, y = prenda
    r = client.post("/predict", files={"file": ("p.png", foto(arr, "PNG"), "image/png")})
    assert r.json()["clase"] == CLASSES[y]


def test_predict_rechaza_no_imagen():
    r = client.post("/predict", files={"file": ("a.txt", b"esto no es una imagen", "text/plain")})
    assert r.status_code == 415


def test_predict_rechaza_formato_no_permitido(prenda):
    buf = io.BytesIO()
    Image.fromarray(prenda[0]).save(buf, format="GIF")
    r = client.post("/predict", files={"file": ("a.gif", buf.getvalue(), "image/gif")})
    assert r.status_code == 415


def test_predict_rechaza_archivo_grande():
    grande = b"\xff\xd8\xff" + b"0" * (MAX_BYTES + 10)
    r = client.post("/predict", files={"file": ("g.jpg", grande, "image/jpeg")})
    assert r.status_code == 413


def test_predict_rechaza_imagen_danada(prenda):
    datos = foto(prenda[0])[:300]  # JPEG truncado
    r = client.post("/predict", files={"file": ("d.jpg", datos, "image/jpeg")})
    assert r.status_code in (400, 415)


def test_predict_sin_archivo():
    assert client.post("/predict").status_code == 422
