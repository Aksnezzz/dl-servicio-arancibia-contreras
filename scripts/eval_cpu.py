"""Exactitud de uno o más modelos ONNX en el subconjunto de CI (500 imágenes de validación).

Sirve para comparar el mismo modelo en CPUs distintas, por ejemplo emulando con QEMU una CPU
sin VNNI (como los runners de GitHub Actions o algunas instancias EC2):

    qemu-x86_64 -cpu Haswell python scripts/eval_cpu.py model/model_int8.onnx
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.preprocessing import preprocess  # noqa: E402

d = np.load(Path(__file__).resolve().parents[1] / "tests" / "data" / "val_subset_500.npz")
x, y = d["x"], d["y"]
for ruta in sys.argv[1:] or ["model/model_int8.onnx"]:
    s = ort.InferenceSession(ruta, providers=["CPUExecutionProvider"])
    n = s.get_inputs()[0].name
    pred = np.concatenate([s.run(None, {n: preprocess(x[i:i + 100])})[0].argmax(1) for i in range(0, len(x), 100)])
    print(f"{ruta}: exactitud {float((pred == y).mean()):.4f}")
