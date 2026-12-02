# Imagen de inferencia: solo ONNX Runtime + FastAPI (sin PyTorch). Meta del plan (R7): < 600 MB.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# Primero las dependencias (capa que se reutiliza si solo cambia el código).
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY app/ app/
COPY model/model_int8.onnx model/model_int8.onnx

# Usuario sin privilegios de root.
RUN useradd --create-home --uid 1000 servicio
USER servicio

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
