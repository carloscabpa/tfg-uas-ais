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
    SUBCATEGORY_RECALL_RULE,
    build_image_id_by_file_name,
    compute_recall_by_subcategory,
    convert_predictions_to_coco,
    evaluate_coco,
    find_class_index,
    merge_vessel_categories,
)
from tfg_uas_ais.detection.model_file import MODEL_CLASS_NAME, MODEL_PATH, require_model_file

# --- Configuración (rutas relativas a la raíz del repo) ---
# La ruta de los pesos (MODEL_PATH) y la clase que se toma como «embarcación»
# (MODEL_CLASS_NAME) vienen de detection/model_file.py, compartidas con la app.
DATASET_DIR = Path("data/SeaDronesSee_v2/Compressed Version")
GROUND_TRUTH_PATH = DATASET_DIR / "annotations" / "instances_val.json"
IMAGES_DIR = DATASET_DIR / "images" / "val"
OUTPUT_DIR = Path("runs/linea_base_yolo")

# Lado largo de la imagen que ve la red, en píxeles (línea base): es el valor por
# defecto de Ultralytics (default.yaml). Antes de pasar la imagen a la red,
# Ultralytics la reduce hasta que su lado largo mide eso, así que, por ejemplo,
# un barco de 20 px en una foto de 5456 px queda en unos 2 px; por eso se prueba
# también 1280.
DEFAULT_IMGSZ = 640
# Umbral de confianza muy bajo: se guardan casi todas las cajas, porque la AP se
# calcula recorriendo todos los niveles de confianza. Es el valor que usa
# Ultralytics al validar (default.yaml: predict = 0,25, val = 0,001).
CONFIDENCE_THRESHOLD = 0.001
# Máximo de detecciones por imagen (valor por defecto de Ultralytics, default.yaml).
MAX_DETECTIONS_PER_IMAGE = 300
# Umbral de solapamiento (IoU) de la supresión de no máximos (NMS): si dos cajas se
# solapan más que esto, solo se queda la de mayor confianza. 0,5 es el valor que usa
# Ultralytics al predecir si no se le indica (PREDICT_IOU; al validar usa 0,7). Se
# pasa de forma explícita para que quede escrito y guardado en metricas.json. Con la
# versión instalada (8.4.208), yolo26n.pt usa su salida de varias cajas por objeto,
# que necesita NMS, así que este valor sí cambia el resultado (comprobado el 11/12).
NMS_IOU_THRESHOLD = 0.5
DEVICE = "mps"  # GPU de Apple
# Cada 100 imágenes se imprime cuánto lleva; con 1.547 imágenes, unas 15 líneas
# (decisión nuestra).
PROGRESS_EVERY_N_IMAGES = 100


def run_inference(
    model,
    image_paths,
    image_id_by_file_name,
    class_index,
    imgsz,
    confidence_threshold,
    nms_iou_threshold,
    max_detections,
    device,
):
    """Ejecuta el detector sobre ``image_paths`` y devuelve las predicciones en formato COCO.

    - Una llamada a ``predict`` por imagen, con una sola ruta. Si se le pasa
      una **lista** de rutas, Ultralytics decodifica todas las imágenes en
      memoria a la vez y las trata como un único lote (``autocast_list`` y
      ``LoadPilAndNumpy`` en ``ultralytics/data/``): con 1.547 imágenes de
      hasta 5456×3632 px el sistema mata el proceso por falta de memoria.
    - ``classes=[class_index]``: solo la clase ``boat``.
    - El ``image_id`` se obtiene del nombre del fichero de cada resultado
      (``yolo_result.path``), no del orden de las imágenes.
    """
    predictions = []
    start_time_s = time.perf_counter()
    for image_number, image_path in enumerate(image_paths, start=1):
        yolo_results = model.predict(
            source=str(image_path),
            imgsz=imgsz,
            conf=confidence_threshold,
            iou=nms_iou_threshold,
            max_det=max_detections,
            classes=[class_index],
            device=device,
            save=False,
            verbose=False,
        )
        if len(yolo_results) != 1:
            raise ValueError(f"{image_path}: se esperaba un resultado y hay {len(yolo_results)}")
        yolo_result = yolo_results[0]
        file_name = Path(yolo_result.path).name
        if file_name not in image_id_by_file_name:
            raise ValueError(f"La imagen {file_name} no está en la verdad")
        # tolist() sirve tanto para tensores de PyTorch como para arrays de NumPy.
        predictions += convert_predictions_to_coco(
            image_id_by_file_name[file_name],
            yolo_result.boxes.xyxy.tolist(),
            yolo_result.boxes.conf.tolist(),
        )
        if image_number % PROGRESS_EVERY_N_IMAGES == 0:
            print(
                f"  {image_number}/{len(image_paths)} imágenes, "
                f"{time.perf_counter() - start_time_s:.0f} s"
            )
    return predictions


def main():
    """Lee la verdad, ejecuta el detector sobre todas las imágenes de validación,
    calcula las métricas y guarda ``predicciones.json`` y ``metricas.json``.
    """
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # imgsz: nombre que usa Ultralytics para el lado largo de la imagen, en píxeles.
    argument_parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    imgsz = argument_parser.parse_args().imgsz

    # Ultralytics se importa aquí (y no arriba) para que los tests puedan
    # importar este script sin cargar PyTorch.
    from ultralytics import YOLO

    require_model_file(MODEL_PATH)

    original_ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    ground_truth, n_computed_areas = merge_vessel_categories(original_ground_truth)
    image_id_by_file_name = build_image_id_by_file_name(ground_truth)
    image_paths = [IMAGES_DIR / image["file_name"] for image in ground_truth["images"]]

    model = YOLO(str(MODEL_PATH))
    class_index = find_class_index(model.names, MODEL_CLASS_NAME)

    print(
        f"Inferencia: {len(image_paths)} imágenes, imgsz={imgsz}, "
        f"conf={CONFIDENCE_THRESHOLD}, device={DEVICE}"
    )
    start_time_s = time.perf_counter()
    predictions = run_inference(
        model,
        image_paths,
        image_id_by_file_name,
        class_index,
        imgsz,
        CONFIDENCE_THRESHOLD,
        NMS_IOU_THRESHOLD,
        MAX_DETECTIONS_PER_IMAGE,
        DEVICE,
    )
    inference_time_s = time.perf_counter() - start_time_s
    print(f"Inferencia terminada en {inference_time_s:.0f} s; {len(predictions)} predicciones")

    coco_metrics = evaluate_coco(ground_truth, predictions)
    recall_by_subcategory = compute_recall_by_subcategory(ground_truth, predictions)

    run_dir = OUTPUT_DIR / f"imgsz{imgsz}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predicciones.json").write_text(json.dumps(predictions), encoding="utf-8")
    metrics_report = {
        "configuration": {
            "model": str(MODEL_PATH),
            "model_class_name": MODEL_CLASS_NAME,
            "model_class_index": class_index,
            "imgsz": imgsz,
            "conf": CONFIDENCE_THRESHOLD,
            "iou": NMS_IOU_THRESHOLD,
            "max_det": MAX_DETECTIONS_PER_IMAGE,
            "device": DEVICE,
            "ground_truth": str(GROUND_TRUTH_PATH),
            "ground_truth_categories": "boat (2) + jetski (3) fusionadas en «embarcacion»",
            "n_images": len(image_paths),
            "n_true_vessels": len(ground_truth["annotations"]),
            "n_computed_areas": n_computed_areas,
            "versions": {
                "ultralytics": version("ultralytics"),
                "torch": version("torch"),
                "pycocotools": version("pycocotools"),
            },
            "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        # Redondeos solo para que el fichero se lea.
        "inference_time_s": round(inference_time_s, 1),
        "time_per_image_s": round(inference_time_s / len(image_paths), 3),
        "n_predictions": len(predictions),
        "coco_metrics": coco_metrics,
        "recall_by_subcategory": {
            "rule": SUBCATEGORY_RECALL_RULE,
            "min_confidence": CONFIDENCE_THRESHOLD,
            "results": recall_by_subcategory,
        },
    }
    (run_dir / "metricas.json").write_text(
        json.dumps(metrics_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Guardado en {run_dir}/")


if __name__ == "__main__":
    main()
