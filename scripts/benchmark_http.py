"""Benchmark del servicio desplegado, vía HTTP (verifica CA3: p95 de /predict < 200 ms).

Envía fotos JPEG a /predict y mide, desde el cliente, la latencia de punta a punta (red + decodificación +
inferencia). Las fotos se generan a partir del subconjunto de validación (tests/data/val_subset_500.npz):
prenda oscura ampliada sobre un fondo claro con ruido, ~1,8 MB cada una (como una foto de celular). Como se
conoce la etiqueta, también se reporta la exactitud del flujo completo.

Uso:
  python scripts/benchmark_http.py --url http://localhost:8000 --requests 300
  python scripts/benchmark_http.py --url http://<ip-ec2>:8000 --requests 300 --tag ec2
"""
import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["camiseta", "pantalon", "sueter", "vestido", "abrigo",
           "sandalia", "camisa", "zapatilla", "bolso", "botin"]


def fotos(n: int, side: int, seed: int = 7):
    d = np.load(ROOT / "tests" / "data" / "val_subset_500.npz")
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.choice(len(d["y"]), n, replace=False):
        x = d["x"][i]
        prenda = Image.fromarray(255 - x).resize((int(side * 0.8),) * 2, Image.BICUBIC)
        fondo = Image.fromarray(rng.normal(235, 12, (side, side)).clip(0, 255).astype(np.uint8))
        fondo = fondo.filter(ImageFilter.GaussianBlur(1))
        mask = Image.fromarray(x).resize(prenda.size, Image.BICUBIC).point(lambda v: 255 if v > 20 else 0)
        fondo.paste(prenda, (int(side * 0.1),) * 2, mask)
        buf = io.BytesIO()
        fondo.convert("RGB").save(buf, "JPEG", quality=92)
        out.append((buf.getvalue(), int(d["y"][i])))
    return out


def pct(a, q):
    return round(float(np.percentile(a, q)), 2)


def run(url, imgs, n, conc):
    def one(k):
        data, y = imgs[k % len(imgs)]
        t = time.perf_counter()
        r = cli.post(f"{url}/predict", files={"file": ("f.jpg", data, "image/jpeg")})
        ms = (time.perf_counter() - t) * 1000
        r.raise_for_status()
        j = r.json()
        return ms, j["tiempos_ms"]["total"], j["clase"] == CLASSES[y]

    with httpx.Client(timeout=30, limits=httpx.Limits(max_connections=conc)) as cli:
        for k in range(20):  # calentamiento
            one(k)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(conc) as ex:
            res = list(ex.map(one, range(n)))
        dur = time.perf_counter() - t0
    lat = [r[0] for r in res]
    srv = [r[1] for r in res]
    return {"concurrencia": conc, "peticiones": n,
            "latencia_cliente_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99),
                                    "max": round(max(lat), 2)},
            "tiempo_servidor_ms": {"p50": pct(srv, 50), "p95": pct(srv, 95)},
            "throughput_pet_s": round(n / dur, 1),
            "exactitud_flujo_completo": round(float(np.mean([r[2] for r in res])), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--fotos", type=int, default=40)
    ap.add_argument("--side", type=int, default=3000)
    ap.add_argument("--concurrencia", default="1,4,8")
    ap.add_argument("--tag", default="local")
    ap.add_argument("--out", default=str(ROOT / "reports" / "benchmark_http.json"))
    a = ap.parse_args()

    imgs = fotos(a.fotos, a.side)
    tam = np.mean([len(d) for d, _ in imgs]) / 1e6
    print(f"{len(imgs)} fotos JPEG de {a.side}x{a.side}, {tam:.2f} MB en promedio")
    health = httpx.get(f"{a.url}/health", timeout=10).json()
    res = {"url": a.url, "tag": a.tag, "fecha": time.strftime("%Y-%m-%d %H:%M"),
           "foto_mb_promedio": round(tam, 2), "modelo": health.get("modelo"),
           "version_modelo": health.get("version_modelo"), "resultados": []}
    for c in [int(c) for c in a.concurrencia.split(",")]:
        r = run(a.url, imgs, a.requests, c)
        res["resultados"].append(r)
        lc = r["latencia_cliente_ms"]
        print(f"concurrencia={c}: p50={lc['p50']} ms  p95={lc['p95']} ms  p99={lc['p99']} ms  "
              f"throughput={r['throughput_pet_s']} pet/s  exactitud={r['exactitud_flujo_completo']}")
    p95 = res["resultados"][0]["latencia_cliente_ms"]["p95"]
    print(f"CA3 (p95 < 200 ms, 1 cliente): {'CUMPLE' if p95 < 200 else 'NO CUMPLE'} ({p95} ms)")

    out = Path(a.out)
    todo = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    todo[a.tag] = res
    out.write_text(json.dumps(todo, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
