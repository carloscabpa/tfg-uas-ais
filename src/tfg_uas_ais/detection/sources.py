# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Fuentes de detecciones intercambiables para el experimento híbrido.

Una «fuente» da las cajas de embarcación de una imagen como ``Detection``. El
resto de la cadena (georreferenciación, AIS, correlación) no sabe de dónde
salen, así que cambiar de detector es cambiar de fuente:

- ``AnnotationSource``: el «detector perfecto», las cajas anotadas (boat + jetski).
- ``StoredPredictionsSource``: predicciones guardadas en formato COCO, filtradas
  por confianza. Hoy, las de YOLO de la línea base
  (``runs/linea_base_yolo/imgsz1280/predicciones.json``); mañana, las de SAHI
  con otro fichero del mismo formato. No ejecuta ningún modelo: así no carga
  pesos ni puede descargar nada.

``build_true_box_by_detection`` da a cada caja de YOLO la identidad de la caja
anotada con la que se empareja por IoU (la misma regla que el recall de la
línea base); una caja sin pareja es un falso positivo del detector.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from tfg_uas_ais.datamodel import Detection
from tfg_uas_ais.detection.coco_eval import (
    convert_yolo_boxes_to_detections,
    group_by_image,
    match_predictions_to_true_boxes,
)
from tfg_uas_ais.ingest.seadronessee import read_vessel_boxes


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


class DetectionSource(Protocol):
    """Lo que debe ofrecer una fuente de detecciones: un nombre y ``detect``."""

    name: str  # nombre corto que sale en los CSV (p. ej. «perfecto», «yolo»)

    def detect(self, coco: dict, image: dict) -> list[Detection]:
        """Cajas de embarcación de una imagen de ``coco``."""
        ...


@dataclass(frozen=True)
class AnnotationSource:
    """«Detector perfecto»: las cajas anotadas de embarcación (boat + jetski)."""

    name: str = "perfecto"

    def detect(self, coco: dict, image: dict) -> list[Detection]:
        """Las cajas anotadas de la imagen, como las lee el adaptador de SeaDronesSee."""
        return read_vessel_boxes(coco, image)


@dataclass(frozen=True)
class StoredPredictionsSource:
    """Predicciones guardadas (formato COCO) con confianza ≥ ``min_confidence``."""

    name: str  # nombre corto que sale en los CSV
    predictions_by_image_id: dict[int, list[dict]]  # de load_stored_predictions
    min_confidence: float  # en [0, 1]; la predicción con confianza igual al umbral entra

    def __post_init__(self) -> None:
        """Comprueba que el umbral de confianza está en [0, 1]."""
        _require(math.isfinite(self.min_confidence) and 0 <= self.min_confidence <= 1,
                 f"min_confidence debe estar en [0, 1] (recibido: {self.min_confidence})")

    def kept_predictions(self, image: dict) -> list[dict]:
        """Predicciones de la imagen que pasan el umbral, por confianza descendente.

        ``sorted`` es estable: con la misma confianza se conserva el orden del
        fichero, así que el resultado es reproducible.
        """
        image_predictions = self.predictions_by_image_id.get(image["id"], [])
        kept = [prediction for prediction in image_predictions
                if prediction["score"] >= self.min_confidence]
        return sorted(kept, key=lambda prediction: prediction["score"], reverse=True)

    def detect(self, coco: dict, image: dict) -> list[Detection]:
        """Las predicciones conservadas como ``Detection``, en el orden de
        ``kept_predictions`` (ids ``{nombre}_yolo_000``…). ``coco`` no se usa: está
        para cumplir el mismo contrato que las demás fuentes."""
        kept = self.kept_predictions(image)
        # COCO guarda [x, y, ancho, alto]; Detection usa izquierda, arriba, derecha, abajo.
        boxes_xyxy = [[left_px, top_px, left_px + width_px, top_px + height_px]
                      for left_px, top_px, width_px, height_px
                      in (prediction["bbox"] for prediction in kept)]
        return convert_yolo_boxes_to_detections(
            image["file_name"], boxes_xyxy, [prediction["score"] for prediction in kept])


def load_stored_predictions(path: Path) -> dict[int, list[dict]]:
    """Lee un fichero de predicciones en formato COCO y las agrupa por ``image_id``.

    Si el fichero no existe, se para con un error que dice cuál falta y cómo se
    genera. No ejecuta YOLO por su cuenta, porque Ultralytics podría descargar
    pesos.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Falta {path}. Se genera con «uv run --no-sync python scripts/linea_base_yolo.py "
            f"--imgsz 1280» (necesita los pesos en models/).")
    return group_by_image(json.loads(path.read_text(encoding="utf-8")))


def build_true_box_by_detection(detections: list[Detection], kept_predictions: list[dict],
                                annotation_boxes: list[Detection]) -> dict[str, str | None]:
    """Identidad de cada caja de YOLO: la caja anotada con la que se empareja, o None.

    ``detections`` y ``kept_predictions`` son de la misma fuente y van en el mismo
    orden (una detección por predicción conservada). El emparejamiento es el de
    ``match_predictions_to_true_boxes`` (IoU ≥ 0,5, uno a uno, por confianza).
    Devuelve ``detection_id`` de YOLO → ``detection_id`` de la caja anotada, o
    None si no tiene pareja (falso positivo del detector).
    """
    _require(len(detections) == len(kept_predictions),
             f"hace falta una detección por predicción ({len(detections)} detecciones y "
             f"{len(kept_predictions)} predicciones)")
    # Las cajas anotadas, otra vez en el formato de COCO [x, y, ancho, alto].
    annotation_boxes_coco = [
        {"bbox": [box.left_px, box.top_px, box.right_px - box.left_px, box.bottom_px - box.top_px]}
        for box in annotation_boxes]
    true_box_by_detection = {detection.detection_id: None for detection in detections}
    for prediction_index, box_index in match_predictions_to_true_boxes(kept_predictions,
                                                                       annotation_boxes_coco):
        true_box_by_detection[detections[prediction_index].detection_id] = (
            annotation_boxes[box_index].detection_id)
    return true_box_by_detection
