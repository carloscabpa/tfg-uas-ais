# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Línea base del detector: YOLO26n preentrenado (COCO) sobre la validación de SeaDronesSee.

Sin afinar y sin SAHI. Clase objetivo «embarcación» = ``boat`` + ``jetski`` de
SeaDronesSee; del modelo se usan solo las predicciones de la clase ``boat`` de
COCO. Métricas estándar de COCO (``detection/coco_eval.py``) y recall por
subcategoría.

Salidas (en ``runs/linea_base_yolo/imgsz<IMGSZ>/``, carpeta no versionada):

- ``predicciones.json``: predicciones en el formato de resultados de COCO.
- ``metricas.json``: configuración usada, versiones, tiempo, métricas COCO y
  recall por subcategoría (con su regla exacta).

Uso (desde la raíz del repo):
    uv run --no-sync python scripts/linea_base_yolo.py            # imgsz = 640
    uv run --no-sync python scripts/linea_base_yolo.py --imgsz 1280
"""

import argparse
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from tfg_uas_ais.detection.coco_eval import (
    REGLA_RECALL_SUBCATEGORIA,
    evaluar_coco,
    fusionar_embarcaciones,
    ids_por_nombre,
    indice_de_clase,
    predicciones_a_coco,
    recall_por_subcategoria,
)

# --- Configuración (rutas relativas a la raíz del repo) ---
# Ruta explícita: si el fichero no existiera, YOLO("yolo26n.pt") lo descargaría.
RUTA_MODELO = Path("models/yolo26n.pt")
CARPETA_DATASET = Path("data/SeaDronesSee_v2/Compressed Version")
RUTA_VERDAD = CARPETA_DATASET / "annotations" / "instances_val.json"
CARPETA_IMAGENES = CARPETA_DATASET / "images" / "val"
CARPETA_SALIDA = Path("runs/linea_base_yolo")

CLASE_MODELO = "boat"  # clase de COCO que se toma como «embarcación»
IMGSZ_POR_DEFECTO = 640  # lado largo de la imagen que ve la red (línea base)
CONF = 0.001  # umbral de confianza bajo: lo habitual para calcular la mAP
MAX_DET = 300  # máximo de detecciones por imagen (valor por defecto de Ultralytics)
DEVICE = "mps"  # GPU de Apple
CADA_CUANTAS_IMAGENES_INFORMAR = 100


def inferir(modelo, rutas, id_por_nombre, id_clase, imgsz, conf, max_det, device):
    """Ejecuta el detector sobre ``rutas`` y devuelve las predicciones en formato COCO.

    - Una llamada a ``predict`` por imagen, con una sola ruta. Si se le pasa
      una **lista** de rutas, Ultralytics decodifica todas las imágenes en
      memoria a la vez y las trata como un único lote (``autocast_list`` y
      ``LoadPilAndNumpy`` en ``ultralytics/data/``): con 1.547 imágenes de
      hasta 5456×3632 px el sistema mata el proceso por falta de memoria.
    - ``classes=[id_clase]``: solo la clase ``boat``.
    - El ``image_id`` se obtiene del nombre del fichero de cada resultado
      (``resultado.path``), no del orden de las imágenes.
    """
    predicciones = []
    inicio = time.perf_counter()
    for numero, ruta in enumerate(rutas, start=1):
        resultados = modelo.predict(
            source=str(ruta),
            imgsz=imgsz,
            conf=conf,
            max_det=max_det,
            classes=[id_clase],
            device=device,
            save=False,
            verbose=False,
        )
        if len(resultados) != 1:
            raise ValueError(f"{ruta}: se esperaba un resultado y hay {len(resultados)}")
        resultado = resultados[0]
        nombre = Path(resultado.path).name
        if nombre not in id_por_nombre:
            raise ValueError(f"La imagen {nombre} no está en la verdad")
        # tolist() sirve tanto para tensores de PyTorch como para arrays de NumPy.
        predicciones += predicciones_a_coco(
            id_por_nombre[nombre], resultado.boxes.xyxy.tolist(), resultado.boxes.conf.tolist()
        )
        if numero % CADA_CUANTAS_IMAGENES_INFORMAR == 0:
            print(f"  {numero}/{len(rutas)} imágenes, {time.perf_counter() - inicio:.0f} s")
    return predicciones


def main():
    analizador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analizador.add_argument("--imgsz", type=int, default=IMGSZ_POR_DEFECTO)
    imgsz = analizador.parse_args().imgsz

    # Ultralytics se importa aquí (y no arriba) para que los tests puedan
    # importar este script sin cargar PyTorch.
    from ultralytics import YOLO

    if not RUTA_MODELO.exists():
        raise FileNotFoundError(f"No existe {RUTA_MODELO}: descárgalo a mano (no se descarga solo)")

    verdad_original = json.loads(RUTA_VERDAD.read_text(encoding="utf-8"))
    verdad, n_areas_calculadas = fusionar_embarcaciones(verdad_original)
    id_por_nombre = ids_por_nombre(verdad)
    rutas = [CARPETA_IMAGENES / imagen["file_name"] for imagen in verdad["images"]]

    modelo = YOLO(str(RUTA_MODELO))
    id_clase = indice_de_clase(modelo.names, CLASE_MODELO)

    print(f"Inferencia: {len(rutas)} imágenes, imgsz={imgsz}, conf={CONF}, device={DEVICE}")
    inicio = time.perf_counter()
    predicciones = inferir(modelo, rutas, id_por_nombre, id_clase, imgsz, CONF, MAX_DET, DEVICE)
    tiempo_s = time.perf_counter() - inicio
    print(f"Inferencia terminada en {tiempo_s:.0f} s; {len(predicciones)} predicciones")

    metricas_coco = evaluar_coco(verdad, predicciones)
    recall = recall_por_subcategoria(verdad, predicciones)

    carpeta = CARPETA_SALIDA / f"imgsz{imgsz}"
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "predicciones.json").write_text(json.dumps(predicciones), encoding="utf-8")
    salida = {
        "configuracion": {
            "modelo": str(RUTA_MODELO),
            "clase_modelo": CLASE_MODELO,
            "id_clase_modelo": id_clase,
            "imgsz": imgsz,
            "conf": CONF,
            "max_det": MAX_DET,
            "device": DEVICE,
            "verdad": str(RUTA_VERDAD),
            "categorias_verdad": "boat (2) + jetski (3) fusionadas en «embarcacion»",
            "n_imagenes": len(rutas),
            "n_embarcaciones_verdad": len(verdad["annotations"]),
            "n_areas_calculadas": n_areas_calculadas,
            "versiones": {
                "ultralytics": version("ultralytics"),
                "torch": version("torch"),
                "pycocotools": version("pycocotools"),
            },
            "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "tiempo_inferencia_s": round(tiempo_s, 1),
        "tiempo_por_imagen_s": round(tiempo_s / len(rutas), 3),
        "n_predicciones": len(predicciones),
        "metricas_coco": metricas_coco,
        "recall_por_subcategoria": {
            "regla": REGLA_RECALL_SUBCATEGORIA,
            "conf_minima": CONF,
            "resultados": recall,
        },
    }
    (carpeta / "metricas.json").write_text(
        json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Guardado en {carpeta}/")


if __name__ == "__main__":
    main()
