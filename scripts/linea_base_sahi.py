# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Línea base del detector con SAHI: YOLO26n por trozos sobre la validación de SeaDronesSee.

SAHI (*Slicing Aided Hyper Inference*, biblioteca ``sahi``) corta cada imagen
en trozos de 512 × 512 px que se solapan, pasa cada trozo por YOLO como si
fuera una imagen y vuelve a juntar las cajas en la imagen entera; además pasa
la imagen entera, para los barcos que no caben en un trozo. Así un barco
pequeño se ve más grande: en la línea base a 1280, una foto de 3840 px se
reduce 3 veces; con trozos de 512 px a ``imgsz`` 640, se amplía 1,25 veces.

Todo lo demás es igual que en ``linea_base_yolo.py`` (mismos pesos, clase
``boat``, confianza mínima, NMS a IoU 0,5, máximo de cajas por imagen), de
donde se importan esos valores para que no puedan diferir. Los parámetros de
SAHI son sus valores por defecto, no ajustados con nuestras imágenes.

Dos variantes (``SAHI_VARIANT_BY_NAME``), que solo difieren en cómo se juntan las
cajas de los trozos: ``nms`` (principal, como la línea base) y ``greedynmm``
(sensibilidad: funde las cajas que se solapan, con confianza mínima 0,25).

Salidas (en ``runs/linea_base_sahi/`` o ``runs/linea_base_sahi_greedynmm/``,
carpetas no versionadas):

- ``predicciones.json``: mismo formato que la línea base (resultados de COCO).
- ``metricas.json``: configuración, versiones, tiempos (también por tamaño de
  imagen), métricas COCO, recall por subcategoría y por tamaño, y los
  argumentos con los que Ultralytics hizo la última predicción (para comprobar
  que se respetaron la clase, la NMS y el máximo de cajas).

Uso (desde la raíz del repo):
    uv run --no-sync python scripts/linea_base_sahi.py
    uv run --no-sync python scripts/linea_base_sahi.py --variant greedynmm
    uv run --no-sync python scripts/linea_base_sahi.py --pilot --output-dir <carpeta>
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import linea_base_yolo as baseline_script
from tfg_uas_ais.detection.coco_eval import (
    SIZE_RECALL_RULE,
    SUBCATEGORY_RECALL_RULE,
    compute_recall_by_size,
    compute_recall_by_subcategory,
    convert_predictions_to_coco,
    evaluate_coco,
    find_class_index,
    merge_vessel_categories,
    select_ground_truth_images,
)
from tfg_uas_ais.detection.model_file import MODEL_CLASS_NAME, MODEL_PATH, require_model_file

# --- Configuración ---
# Rutas, confianza mínima, NMS, máximo de cajas y dispositivo: los de la línea
# base (linea_base_yolo.py), para que las dos ejecuciones solo difieran en SAHI.
GROUND_TRUTH_PATH = baseline_script.GROUND_TRUTH_PATH
IMAGES_DIR = baseline_script.IMAGES_DIR
CONFIDENCE_THRESHOLD = baseline_script.CONFIDENCE_THRESHOLD
NMS_IOU_THRESHOLD = baseline_script.NMS_IOU_THRESHOLD
MAX_DETECTIONS_PER_IMAGE = baseline_script.MAX_DETECTIONS_PER_IMAGE
DEVICE = baseline_script.DEVICE
PROGRESS_EVERY_N_IMAGES = baseline_script.PROGRESS_EVERY_N_IMAGES
OUTPUT_DIR = Path("runs/linea_base_sahi")

# Lado de cada trozo, en píxeles: valor por defecto de SAHI en sahi.predict.predict()
# y en su línea de órdenes (versión 0.14.2). No se usa el reparto automático de
# get_sliced_prediction: para 3840 × 2160 da trozos de 960 × 1080, que a imgsz
# 640 se reducen en vez de ampliarse.
SLICE_SIZE_PX = 512
# Solape entre trozos vecinos, como fracción del lado (0,2 = 102 px): valor por
# defecto de get_sliced_prediction en SAHI 0.14.2. Un barco cortado por un borde
# aparece entero en el trozo vecino si mide menos que el solape.
SLICE_OVERLAP_RATIO = 0.2
# Lado largo con el que YOLO ve cada trozo (y la imagen entera), en píxeles:
# valor por defecto de Ultralytics (default.yaml), el tamaño con el que se
# entrenó YOLO26n. SAHI usa el mismo para los trozos y para la imagen entera.
SLICE_IMGSZ = 640
# Pasar también la imagen entera: valor por defecto de SAHI. Hace falta para los
# barcos grandes: el mayor de la validación mide 947 × 1202 px y no cabe en un trozo.
PERFORM_FULL_IMAGE_PASS = True
# Solape a partir del cual se juntan dos cajas de los trozos y de la imagen entera:
# el mismo que la NMS de la línea base, y también el valor por defecto de SAHI.
# Detalle: SAHI junta con solape ≥ 0,5 y Ultralytics descarta con IoU > 0,5;
# solo difieren si el solape es exactamente 0,5.
POSTPROCESS_MATCH_THRESHOLD = NMS_IOU_THRESHOLD
# Juntar las cajas por clase (valor por defecto de SAHI). Con una sola clase da igual.
POSTPROCESS_CLASS_AGNOSTIC = False


@dataclass(frozen=True)
class SahiVariant:
    """Una forma de juntar las cajas de los trozos y de la imagen entera."""

    confidence_threshold: float  # confianza mínima de cada caja (también en cada trozo)
    postprocess_type: str  # "NMS": se queda la de más confianza; "GREEDYNMM": se funden
    postprocess_match_metric: str  # "IOU": solape / unión; "IOS": solape / caja menor
    output_dir: Path  # carpeta de salida por defecto


# Las dos variantes (decisión del autor, 14/12). Solo cambian la confianza mínima y la
# forma de juntar las cajas; todo lo demás es igual.
SAHI_VARIANT_BY_NAME = {
    # Principal: NMS medida con IoU, como la línea base. SAHI usa por defecto
    # GREEDYNMM con IOS, pero el propio SAHI cambia a NMS con IoU si la confianza
    # mínima es menor que 0,1 (LOW_MODEL_CONFIDENCE en sahi/predict.py), que es el
    # caso con 0,001 (la confianza de la línea base, necesaria para la AP).
    "nms": SahiVariant(confidence_threshold=CONFIDENCE_THRESHOLD, postprocess_type="NMS",
                       postprocess_match_metric="IOU", output_dir=OUTPUT_DIR),
    # Sensibilidad: los valores por defecto de SAHI para juntar cajas (GREEDYNMM con
    # IOS): el trozo de un barco cortado por el borde de un trozo cae casi entero
    # dentro de la caja del barco (IOS alto) y se funde con ella. Con la confianza
    # del experimento 2 (0,25, el valor por defecto de Ultralytics para predecir),
    # porque fundir cajas de confianza casi nula agrandaría las cajas buenas.
    "greedynmm": SahiVariant(confidence_threshold=0.25, postprocess_type="GREEDYNMM",
                             postprocess_match_metric="IOS",
                             output_dir=Path("runs/linea_base_sahi_greedynmm")),
}
MAIN_SAHI_VARIANT = "nms"

# Prueba corta antes de la ejecución completa: 5 imágenes de cada uno de los 4
# tamaños de imagen más frecuentes de la validación (20 imágenes; decisión nuestra,
# para medir el tiempo en todos los tamaños, también en las fotos en vertical).
PILOT_N_SIZES = 4
PILOT_IMAGES_PER_SIZE = 5


@dataclass(frozen=True)
class SlicedInferenceResult:
    """Lo que devuelve ``run_sliced_inference``."""

    predictions: list  # predicciones de todas las imágenes, en formato de resultados de COCO
    elapsed_s_by_image_id: dict  # segundos que tardó cada imagen (lectura, trozos y unión)
    n_capped_images: int  # imágenes con más de max_detections cajas, recortadas


def build_slicing_arguments(variant: SahiVariant) -> dict:
    """Argumentos de ``sahi.predict.get_sliced_prediction`` (todos explícitos).

    Se escriben todos, también los que coinciden con el valor por defecto, para
    que un cambio de los valores por defecto en otra versión de SAHI no cambie
    el resultado sin avisar. ``force_postprocess_type`` evita el cambio
    automático de SAHI: la forma de juntar las cajas es siempre la de ``variant``.
    """
    return {
        "slice_height": SLICE_SIZE_PX,
        "slice_width": SLICE_SIZE_PX,
        "overlap_height_ratio": SLICE_OVERLAP_RATIO,
        "overlap_width_ratio": SLICE_OVERLAP_RATIO,
        "perform_standard_pred": PERFORM_FULL_IMAGE_PASS,
        "postprocess_type": variant.postprocess_type,
        "postprocess_match_metric": variant.postprocess_match_metric,
        "postprocess_match_threshold": POSTPROCESS_MATCH_THRESHOLD,
        "postprocess_class_agnostic": POSTPROCESS_CLASS_AGNOSTIC,
        "force_postprocess_type": True,
        "verbose": 0,
    }


def configure_ultralytics_overrides(yolo_model, class_index: int, nms_iou_threshold: float,
                                    max_detections: int) -> None:
    """Fija en el modelo de Ultralytics la clase, la NMS y el máximo de cajas.

    SAHI solo pasa a Ultralytics la confianza, el dispositivo y el ``imgsz``.
    Ultralytics mezcla ``yolo_model.overrides`` con los argumentos de cada
    predicción (``Model.predict`` en ``ultralytics/engine/model.py``), así que
    escribirlos aquí equivale a pasarlos en cada llamada, como en la línea base.
    Sin ``classes``, las 80 clases de COCO competirían por las ``max_det`` cajas.
    """
    yolo_model.overrides["classes"] = [class_index]
    yolo_model.overrides["iou"] = nms_iou_threshold
    yolo_model.overrides["max_det"] = max_detections


def load_sahi_model(model_path: Path, device: str, confidence_threshold: float):
    """Carga YOLO26n desde ``model_path`` y lo envuelve en el modelo de SAHI.

    Primero comprueba que el fichero existe (``require_model_file``): si no,
    se detiene antes de importar nada, y Ultralytics no puede descargar pesos.
    El modelo se carga con ``YOLO(ruta)``, igual que en la línea base, y se
    pasa ya cargado a SAHI, con la confianza mínima de la variante.
    Devuelve ``(sahi_model, class_index)``.
    """
    require_model_file(model_path)
    # Se importan aquí (y no arriba) para que los tests puedan importar el script
    # sin cargar PyTorch ni SAHI.
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from ultralytics import YOLO

    yolo_model = YOLO(str(model_path))
    class_index = find_class_index(yolo_model.names, MODEL_CLASS_NAME)
    configure_ultralytics_overrides(yolo_model, class_index, NMS_IOU_THRESHOLD,
                                    MAX_DETECTIONS_PER_IMAGE)
    sahi_model = UltralyticsDetectionModel(model=yolo_model,
                                           confidence_threshold=confidence_threshold,
                                           device=device, image_size=SLICE_IMGSZ)
    return sahi_model, class_index


def convert_sahi_predictions(object_predictions, class_name: str) -> tuple[list, list]:
    """Cajas ``[izquierda, arriba, derecha, abajo]`` y confianzas de las predicciones de SAHI.

    Lanza ``ValueError`` si llega una predicción de otra clase: no debería pasar
    (``configure_ultralytics_overrides`` deja solo ``boat``) y, si pasa, la
    configuración no se ha respetado y no se debe seguir.
    """
    boxes_xyxy = []
    confidences = []
    for object_prediction in object_predictions:
        if object_prediction.category.name != class_name:
            raise ValueError(f"Predicción de la clase {object_prediction.category.name!r}; "
                             f"solo se esperaba {class_name!r}")
        boxes_xyxy.append([float(coordinate) for coordinate in object_prediction.bbox.to_xyxy()])
        confidences.append(float(object_prediction.score.value))
    return boxes_xyxy, confidences


def keep_top_detections(boxes_xyxy: list, confidences: list,
                        max_detections: int) -> tuple[list, list]:
    """Las ``max_detections`` cajas de más confianza, de mayor a menor.

    La línea base tiene como mucho ``max_det`` = 300 cajas por imagen; SAHI
    aplica ese límite en cada trozo, pero no a la imagen juntada, así que se
    aplica aquí. Con empate de confianza se conserva el orden de llegada
    (``sorted`` es estable).
    """
    if len(boxes_xyxy) != len(confidences):
        raise ValueError(f"{len(boxes_xyxy)} cajas y {len(confidences)} confianzas: "
                         "deben coincidir")
    order = sorted(range(len(confidences)), key=lambda box_index: confidences[box_index],
                   reverse=True)[:max_detections]
    return [boxes_xyxy[box_index] for box_index in order], [confidences[box_index]
                                                            for box_index in order]


def run_sliced_inference(predict_image, images: list[dict], images_dir: Path,
                         max_detections: int) -> SlicedInferenceResult:
    """Pasa SAHI por cada imagen y devuelve sus predicciones en formato COCO.

    ``predict_image(ruta)`` hace la predicción por trozos de una imagen y
    devuelve ``(cajas_xyxy, confianzas, (ancho, alto))``, con el tamaño con el
    que SAHI leyó la imagen; los tests le pasan una función falsa. Se comprueba
    que ese tamaño es el de la anotación: si SAHI girara la imagen (por la
    orientación guardada en el fichero), las cajas no casarían con la verdad.
    El ``image_id`` es el de la anotación de cada imagen.
    """
    predictions = []
    elapsed_s_by_image_id = {}
    n_capped_images = 0
    start_time_s = time.perf_counter()
    for image_number, image in enumerate(images, start=1):
        image_start_time_s = time.perf_counter()
        boxes_xyxy, confidences, read_size_px = predict_image(images_dir / image["file_name"])
        elapsed_s_by_image_id[image["id"]] = time.perf_counter() - image_start_time_s
        if tuple(read_size_px) != (image["width"], image["height"]):
            raise ValueError(f"{image['file_name']}: SAHI la lee con {tuple(read_size_px)} px y la "
                             f"anotación dice {(image['width'], image['height'])}")
        n_capped_images += int(len(confidences) > max_detections)
        top_boxes_xyxy, top_confidences = keep_top_detections(boxes_xyxy, confidences,
                                                              max_detections)
        predictions += convert_predictions_to_coco(image["id"], top_boxes_xyxy, top_confidences)
        if image_number % PROGRESS_EVERY_N_IMAGES == 0:
            print(f"  {image_number}/{len(images)} imágenes, "
                  f"{time.perf_counter() - start_time_s:.0f} s")
    return SlicedInferenceResult(predictions=predictions,
                                 elapsed_s_by_image_id=elapsed_s_by_image_id,
                                 n_capped_images=n_capped_images)


def select_pilot_images(images: list[dict], n_sizes: int, n_images_per_size: int) -> list[dict]:
    """Imágenes de la prueba corta: las de menor id de los ``n_sizes`` tamaños más frecuentes.

    Con empate de frecuencia, el tamaño menor primero. Devuelve las imágenes
    ordenadas por id.
    """
    count_by_size = Counter((image["width"], image["height"]) for image in images)
    chosen_sizes = sorted(count_by_size, key=lambda size: (-count_by_size[size], size))[:n_sizes]
    pilot_images = []
    for size in chosen_sizes:
        images_of_size = sorted((image for image in images
                                 if (image["width"], image["height"]) == size),
                                key=lambda image: image["id"])
        pilot_images += images_of_size[:n_images_per_size]
    return sorted(pilot_images, key=lambda image: image["id"])


def summarize_time_by_image_size(images: list[dict], elapsed_s_by_image_id: dict) -> dict:
    """Tiempo medio por imagen (s) de cada tamaño de imagen, con clave ``"ANCHOxALTO"``.

    Sin la primera imagen procesada (``images[0]``): incluye la puesta en marcha
    del modelo en la GPU y no es representativa (regla de CLAUDE.md para medir
    tiempos: descartar la primera ejecución).
    """
    elapsed_s_by_size = {}
    for image in images[1:]:
        size_label = f"{image['width']}x{image['height']}"
        elapsed_s_by_size.setdefault(size_label, []).append(elapsed_s_by_image_id[image["id"]])
    return {size_label: {"n_images": len(elapsed_s_list),
                         "mean_time_per_image_s": sum(elapsed_s_list) / len(elapsed_s_list)}
            for size_label, elapsed_s_list in sorted(elapsed_s_by_size.items())}


def main():
    """Ejecuta SAHI sobre la validación (o sobre la prueba corta), calcula las
    métricas y guarda ``predicciones.json`` y ``metricas.json``."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--pilot", action="store_true",
                                 help="solo las 20 imágenes de la prueba corta")
    argument_parser.add_argument("--variant", choices=tuple(SAHI_VARIANT_BY_NAME),
                                 default=MAIN_SAHI_VARIANT,
                                 help="forma de juntar las cajas (por defecto, nms)")
    argument_parser.add_argument("--output-dir", type=Path, default=None,
                                 help="por defecto, la carpeta de la variante")
    arguments = argument_parser.parse_args()
    variant = SAHI_VARIANT_BY_NAME[arguments.variant]
    output_dir = arguments.output_dir or variant.output_dir

    original_ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    ground_truth, n_computed_areas = merge_vessel_categories(original_ground_truth)
    images = sorted(ground_truth["images"], key=lambda image: image["id"])
    if arguments.pilot:
        images = select_pilot_images(images, PILOT_N_SIZES, PILOT_IMAGES_PER_SIZE)
        ground_truth = select_ground_truth_images(ground_truth,
                                                  [image["id"] for image in images])

    sahi_model, class_index = load_sahi_model(MODEL_PATH, DEVICE, variant.confidence_threshold)
    from sahi.predict import get_sliced_prediction
    from sahi.utils.cv import read_image_size

    slicing_arguments = build_slicing_arguments(variant)

    def predict_image(image_path):
        """Predicción por trozos de una imagen (cajas, confianzas y tamaño leído)."""
        prediction_result = get_sliced_prediction(str(image_path), sahi_model,
                                                  **slicing_arguments)
        boxes_xyxy, confidences = convert_sahi_predictions(
            prediction_result.object_prediction_list, MODEL_CLASS_NAME)
        # read_image_size aplica la orientación guardada en el fichero igual que
        # la lectura de SAHI (exif_fix=True en los dos).
        return boxes_xyxy, confidences, read_image_size(str(image_path))

    print(f"SAHI ({arguments.variant}): {len(images)} imágenes, trozos de {SLICE_SIZE_PX} px, "
          f"solape {SLICE_OVERLAP_RATIO}, imgsz={SLICE_IMGSZ}, "
          f"conf={variant.confidence_threshold}, device={DEVICE}")
    start_time_s = time.perf_counter()
    inference_result = run_sliced_inference(predict_image, images, IMAGES_DIR,
                                            MAX_DETECTIONS_PER_IMAGE)
    inference_time_s = time.perf_counter() - start_time_s
    predictions = inference_result.predictions
    print(f"Inferencia terminada en {inference_time_s:.0f} s; {len(predictions)} predicciones")

    # Argumentos con los que Ultralytics hizo la última predicción (la de la
    # imagen entera): prueban que se respetaron la clase, la NMS y el máximo.
    predictor_arguments = sahi_model.model.predictor.args
    ultralytics_predict_arguments = {
        argument_name: getattr(predictor_arguments, argument_name)
        for argument_name in ("classes", "iou", "max_det", "conf", "imgsz")}
    print(f"Argumentos de Ultralytics en la última predicción: {ultralytics_predict_arguments}")

    coco_metrics = evaluate_coco(ground_truth, predictions)
    recall_by_subcategory = compute_recall_by_subcategory(ground_truth, predictions)
    recall_by_size = compute_recall_by_size(ground_truth, predictions)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predicciones.json").write_text(json.dumps(predictions), encoding="utf-8")
    metrics_report = {
        "configuration": {
            "model": str(MODEL_PATH),
            "model_class_name": MODEL_CLASS_NAME,
            "model_class_index": class_index,
            "slicing": {argument_name: value for argument_name, value in slicing_arguments.items()
                        if argument_name != "verbose"},
            "variant": arguments.variant,
            "imgsz": SLICE_IMGSZ,
            "conf": variant.confidence_threshold,
            "iou": NMS_IOU_THRESHOLD,
            "max_det": MAX_DETECTIONS_PER_IMAGE,
            "device": DEVICE,
            "pilot": arguments.pilot,
            "ground_truth": str(GROUND_TRUTH_PATH),
            "ground_truth_categories": "boat (2) + jetski (3) fusionadas en «embarcacion»",
            "n_images": len(images),
            "n_true_vessels": len(ground_truth["annotations"]),
            "n_computed_areas": n_computed_areas,
            "versions": {
                "sahi": version("sahi"),
                "ultralytics": version("ultralytics"),
                "torch": version("torch"),
                "pycocotools": version("pycocotools"),
            },
            "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "ultralytics_predict_arguments": ultralytics_predict_arguments,
        # Redondeos solo para que el fichero se lea.
        "inference_time_s": round(inference_time_s, 1),
        "time_per_image_s": round(inference_time_s / len(images), 3),
        "time_by_image_size": summarize_time_by_image_size(
            images, inference_result.elapsed_s_by_image_id),
        "warmup_image_id": images[0]["id"],
        "time_s_by_image_id": {str(image_id): round(elapsed_s, 3) for image_id, elapsed_s
                               in inference_result.elapsed_s_by_image_id.items()},
        "n_predictions": len(predictions),
        "n_capped_images": inference_result.n_capped_images,
        "coco_metrics": coco_metrics,
        "recall_by_subcategory": {
            "rule": SUBCATEGORY_RECALL_RULE,
            "min_confidence": variant.confidence_threshold,
            "results": recall_by_subcategory,
        },
        "recall_by_size": {
            "rule": SIZE_RECALL_RULE,
            "min_confidence": variant.confidence_threshold,
            "results": recall_by_size,
        },
    }
    (output_dir / "metricas.json").write_text(
        json.dumps(metrics_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado en {output_dir}/")


if __name__ == "__main__":
    main()
