# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Script de prueba: detecta embarcaciones (clase "boat" de COCO) en una imagen con YOLO.

Uso: uv run --no-sync python scripts/detectar_barcos.py <ruta_imagen>
"""

import sys
from pathlib import Path

from ultralytics import YOLO

ruta_imagen = sys.argv[1]

# Ruta explícita a los pesos (descargados a mano en models/).
modelo = YOLO("models/yolo26n.pt")

# classes=[8]: en COCO la clase 8 es "boat". Guarda la imagen anotada en runs/detectar_barcos/.
# project debe ser una ruta absoluta: si es relativa, Ultralytics la mete dentro de su runs_dir global.
resultados = modelo.predict(
    ruta_imagen,
    classes=[8],
    device="mps",
    save=True,
    project=str(Path("runs").resolve()),
    name="detectar_barcos",
    exist_ok=True,
)

cajas = resultados[0].boxes
print(f"Embarcaciones detectadas: {len(cajas)}")
for confianza, (x1, y1, x2, y2) in zip(cajas.conf.tolist(), cajas.xyxy.tolist()):
    print(f"  confianza={confianza:.2f}  caja=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
