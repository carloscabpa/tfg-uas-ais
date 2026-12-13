# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Evaluación de un detector con las métricas estándar de COCO (``pycocotools``).

Se usa para la línea base del detector sobre la validación de SeaDronesSee:

1. ``merge_vessel_categories``: la verdad de SeaDronesSee tiene ``boat`` y
   ``jetski`` por separado; se fusionan en una sola categoría «embarcación».
   El resto de categorías (nadadores, boyas, salvavidas) se descarta: si el
   detector marca una boya como barco, esa predicción no coincide con ninguna
   embarcación y cuenta como falso positivo.
2. ``build_image_id_by_file_name`` y ``convert_predictions_to_coco``: pasan las
   cajas de Ultralytics al formato de resultados de COCO. El ``image_id`` se
   obtiene siempre buscando el nombre del fichero en el JSON de la verdad,
   nunca por el orden de lectura de las imágenes.
3. ``evaluate_coco``: ejecuta ``COCOeval`` (la implementación de referencia de
   la mAP de COCO) y devuelve sus 12 métricas en un diccionario.
4. ``compute_recall_by_subcategory``: qué fracción de los ``boat`` y de los
   ``jetski`` se detecta, con la regla de ``SUBCATEGORY_RECALL_RULE``.
   Una AP solo de ``jetski`` no tendría sentido (cada barco bien detectado
   contaría como falso positivo), por eso por subcategoría se da solo recall.

Formato de COCO: las cajas son ``[x, y, ancho, alto]`` en píxeles de la
imagen original, con ``(x, y)`` la esquina superior izquierda.

Dos términos:

- IoU: cuánto se solapan dos cajas, de 0 (nada) a 1 (iguales).
- recall: de los barcos reales, qué fracción encuentra el detector; AP resume
  a la vez cuántos encuentra y cuántas falsas alarmas da.
"""

import copy
import warnings
from pathlib import Path

import numpy as np
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from tfg_uas_ais.datamodel import Detection

# Ids de las categorías de SeaDronesSee que forman la clase «embarcación»; los
# asigna el fichero de anotaciones de SeaDronesSee (instances_val.json).
SEADRONESSEE_VESSEL_CATEGORY_IDS = {2: "boat", 3: "jetski"}
# Categoría única de la verdad fusionada: cualquier número valdría; se usa 1
# porque es la única categoría.
VESSEL_CATEGORY_ID = 1
VESSEL_CATEGORY_NAME = "embarcacion"

# Nombres de las 12 métricas de COCOeval.stats, en su orden (ver
# COCOeval.summarize). AP = precisión media; AR = recall medio. Sin umbral,
# se promedia en IoU 0,50:0,05:0,95. small/medium/large: área de la caja
# verdadera < 32², entre 32² y 96², > 96² píxeles de la imagen original.
COCO_METRIC_NAMES = (
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR1",
    "AR10",
    "AR100",
    "AR_small",
    "AR_medium",
    "AR_large",
)

# Una detección cuenta como acierto si la parte común de su caja y la del barco
# real es al menos la mitad de lo que ocupan las dos juntas (IoU ≥ 0,5). Es el
# umbral clásico de PASCAL VOC y el de la métrica AP50 de COCO (norma de facto
# en detección).
RECALL_IOU_THRESHOLD = 0.5

# Texto que se copia en metricas.json para saber exactamente qué cifra se cita.
SUBCATEGORY_RECALL_RULE = (
    "Por imagen, emparejamiento uno a uno: las predicciones se recorren por "
    "confianza descendente (con empate, en el orden en que llegan) y cada una "
    "se empareja con la caja verdadera aún libre de mayor IoU, si ese IoU es "
    f">= {RECALL_IOU_THRESHOLD}. Se usan todas las predicciones guardadas (sin "
    "el límite de 100 por imagen de COCOeval), es decir, el recall máximo con "
    "el umbral de confianza de la inferencia. Recall de una subcategoría = "
    "cajas verdaderas emparejadas / cajas verdaderas de esa subcategoría."
)


def merge_vessel_categories(ground_truth, source_category_ids=SEADRONESSEE_VESSEL_CATEGORY_IDS):
    """Devuelve una copia de la verdad con ``boat`` y ``jetski`` fusionadas.

    - Se conservan **todas** las imágenes (también las que no tienen barcos:
      sus predicciones son falsos positivos).
    - Solo se conservan las anotaciones de ``source_category_ids``; pasan a la
      categoría ``VESSEL_CATEGORY_ID``. La categoría original se guarda en
      ``original_category_id`` para el recall por subcategoría.
    - Se añade ``iscrowd = 0``: COCOeval lo lee al calcular el IoU y
      SeaDronesSee no lo trae.
    - Si falta ``area``, se calcula como ancho × alto. COCOeval usa este
      campo (no la caja) para clasificar en small/medium/large.

    Devuelve ``(merged_ground_truth, n_computed_areas)``.
    """
    merged_annotations = []
    n_computed_areas = 0
    for annotation in ground_truth["annotations"]:
        if annotation["category_id"] not in source_category_ids:
            continue
        new_annotation = copy.deepcopy(annotation)
        new_annotation["original_category_id"] = annotation["category_id"]
        new_annotation["category_id"] = VESSEL_CATEGORY_ID
        new_annotation["iscrowd"] = 0
        if "area" not in new_annotation:
            _, _, width_px, height_px = new_annotation["bbox"]
            new_annotation["area"] = width_px * height_px
            n_computed_areas += 1
        merged_annotations.append(new_annotation)

    if n_computed_areas > 0:
        warnings.warn(
            f"{n_computed_areas} anotaciones sin 'area': se ha calculado como ancho × alto."
        )

    merged_ground_truth = {
        "images": copy.deepcopy(ground_truth["images"]),
        "annotations": merged_annotations,
        "categories": [{"id": VESSEL_CATEGORY_ID, "name": VESSEL_CATEGORY_NAME}],
    }
    return merged_ground_truth, n_computed_areas


def build_image_id_by_file_name(ground_truth):
    """Diccionario ``file_name → image_id`` de la verdad.

    Lanza ``ValueError`` si dos imágenes tienen el mismo nombre: entonces el
    nombre no identificaría la imagen.
    """
    image_id_by_file_name = {}
    for image in ground_truth["images"]:
        file_name = image["file_name"]
        if file_name in image_id_by_file_name:
            raise ValueError(f"Nombre de imagen repetido en la verdad: {file_name}")
        image_id_by_file_name[file_name] = image["id"]
    return image_id_by_file_name


def find_class_index(class_names, wanted_name):
    """Índice de la clase ``wanted_name`` en ``model.names`` de Ultralytics.

    ``class_names`` es un diccionario ``índice → nombre``. Lanza ``ValueError``
    si el nombre no aparece exactamente una vez (así no se usa un índice escrito
    a mano que podría no corresponder al modelo cargado).
    """
    matching_indices = [
        class_index for class_index, class_name in class_names.items() if class_name == wanted_name
    ]
    if len(matching_indices) != 1:
        raise ValueError(
            f"La clase {wanted_name!r} aparece {len(matching_indices)} veces "
            "en los nombres del modelo"
        )
    return matching_indices[0]


def convert_predictions_to_coco(image_id, boxes_xyxy, confidences, category_id=VESSEL_CATEGORY_ID):
    """Convierte las cajas de una imagen al formato de resultados de COCO.

    ``boxes_xyxy``: una fila ``[x1, y1, x2, y2]`` por caja (esquinas superior
    izquierda e inferior derecha, como ``boxes.xyxy`` de Ultralytics); en el
    código, ``left_px``, ``top_px``, ``right_px`` y ``bottom_px``. COCO quiere
    ``[x, y, ancho, alto]``: ``ancho = right_px − left_px``, ``alto = bottom_px − top_px``.

    Devuelve una lista de diccionarios ``{image_id, category_id, bbox, score}``.
    """
    boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    confidences = np.asarray(confidences, dtype=float).reshape(-1)
    if len(boxes) != len(confidences):
        raise ValueError(f"{len(boxes)} cajas y {len(confidences)} confianzas: deben coincidir")

    predictions = []
    for (left_px, top_px, right_px, bottom_px), confidence in zip(boxes, confidences):
        if right_px < left_px or bottom_px < top_px:
            raise ValueError(
                "Caja con la esquina final antes que la inicial: "
                f"{[left_px, top_px, right_px, bottom_px]}"
            )
        predictions.append(
            {
                "image_id": int(image_id),
                "category_id": int(category_id),
                "bbox": [
                    float(left_px),
                    float(top_px),
                    float(right_px - left_px),
                    float(bottom_px - top_px),
                ],
                "score": float(confidence),
            }
        )
    return predictions


def convert_yolo_boxes_to_detections(frame_id, boxes_xyxy, confidences):
    """Convierte las cajas de YOLO de una imagen en ``Detection`` (para georreferenciarlas).

    ``boxes_xyxy``: una fila ``[izquierda, arriba, derecha, abajo]`` por caja,
    como ``boxes.xyxy`` de Ultralytics. Identificador:
    ``{nombre sin extensión}_yolo_{posición con 3 cifras}`` (p. ej.
    ``3464_yolo_000``), en el orden en que llegan las cajas (Ultralytics las
    da de mayor a menor confianza), así que es reproducible.
    """
    boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    confidences = np.asarray(confidences, dtype=float).reshape(-1)
    if len(boxes) != len(confidences):
        raise ValueError(f"{len(boxes)} cajas y {len(confidences)} confianzas: deben coincidir")
    image_name = Path(frame_id).stem  # «3464.jpg» → «3464»
    detections = []
    for box_index, ((left_px, top_px, right_px, bottom_px), confidence) in enumerate(
            zip(boxes, confidences)):
        detections.append(Detection(
            # Posición con 3 cifras (supuesto nuestro: para que los ids se ordenen
            # bien como texto hasta 1.000 cajas por imagen; con más, siguen siendo únicos).
            detection_id=f"{image_name}_yolo_{box_index:03d}",
            frame_id=frame_id,
            left_px=float(left_px),
            top_px=float(top_px),
            right_px=float(right_px),
            bottom_px=float(bottom_px),
            confidence=float(confidence),
        ))
    return detections


def evaluate_coco(ground_truth, predictions):
    """Ejecuta COCOeval (cajas) y devuelve sus 12 métricas en un diccionario.

    ``ground_truth``: diccionario de COCO (p. ej., el de ``merge_vessel_categories``).
    ``predictions``: lista de predicciones (p. ej., de ``convert_predictions_to_coco``).
    Se evalúan todas las imágenes de la verdad con los parámetros por defecto
    de COCO. Una métrica vale −1 si no hay cajas verdaderas de ese tamaño.
    COCOeval imprime su resumen por pantalla.
    """
    if len(predictions) == 0:
        # loadRes de pycocotools falla con un IndexError poco claro.
        raise ValueError("No hay predicciones: COCOeval no puede evaluar una lista vacía")

    coco_ground_truth = COCO()
    coco_ground_truth.dataset = copy.deepcopy(ground_truth)
    coco_ground_truth.createIndex()
    # loadRes modifica las predicciones (añade id, area…): se le pasa una copia.
    coco_predictions = coco_ground_truth.loadRes(copy.deepcopy(predictions))

    coco_evaluation = COCOeval(coco_ground_truth, coco_predictions, iouType="bbox")
    coco_evaluation.evaluate()
    coco_evaluation.accumulate()
    coco_evaluation.summarize()
    return {
        metric_name: float(value)
        for metric_name, value in zip(COCO_METRIC_NAMES, coco_evaluation.stats)
    }


def group_by_image(items):
    """Agrupa anotaciones o predicciones por ``image_id``: ``{image_id: [elementos]}``.

    Dentro de cada imagen se conserva el orden de llegada.
    """
    items_by_image = {}
    for item in items:
        items_by_image.setdefault(item["image_id"], []).append(item)
    return items_by_image


def match_predictions_to_true_boxes(predictions, true_boxes):
    """Parejas predicción–caja verdadera de **una** imagen, uno a uno.

    Regla de ``SUBCATEGORY_RECALL_RULE``: predicciones por confianza
    descendente; cada una toma la caja verdadera aún libre de mayor IoU, si
    ese IoU es ≥ ``RECALL_IOU_THRESHOLD``. El IoU se calcula con la misma función
    que usa COCOeval (``pycocotools.mask.iou``), con ``iscrowd = 0``.

    Devuelve una lista de parejas ``(prediction_index, true_box_index)``: la
    posición de la predicción **en la lista recibida** (no en el orden por
    confianza) y la de su caja verdadera, en el orden en que se forman (de mayor
    a menor confianza). Las predicciones y cajas que no salen no tienen pareja.
    La usan ``match_one_to_one`` y el experimento híbrido (identidad de las cajas
    de YOLO).
    """
    if len(predictions) == 0 or len(true_boxes) == 0:
        return []
    # Posiciones de las predicciones por confianza descendente. sorted es estable
    # (también con reverse=True): con la misma confianza se mantiene el orden de llegada.
    prediction_order = sorted(range(len(predictions)),
                              key=lambda prediction_index: predictions[prediction_index]["score"],
                              reverse=True)
    iou_matrix = coco_mask.iou(
        [predictions[prediction_index]["bbox"] for prediction_index in prediction_order],
        [annotation["bbox"] for annotation in true_boxes],
        [0] * len(true_boxes),  # iscrowd = 0 en todas
    )
    is_matched = [False] * len(true_boxes)
    pairs = []
    # Una fila de IoU por predicción, de mayor a menor confianza.
    for prediction_index, prediction_ious in zip(prediction_order, iou_matrix):
        candidate_box_indices = [
            box_index
            for box_index in range(len(true_boxes))
            if not is_matched[box_index] and prediction_ious[box_index] >= RECALL_IOU_THRESHOLD
        ]
        if candidate_box_indices:
            # max devuelve la primera si hay empate de IoU.
            best_box_index = max(
                candidate_box_indices, key=lambda box_index: prediction_ious[box_index]
            )
            is_matched[best_box_index] = True
            pairs.append((prediction_index, best_box_index))
    return pairs


def match_one_to_one(predictions, true_boxes):
    """Empareja las predicciones y las cajas verdaderas de **una** imagen.

    Misma regla que ``match_predictions_to_true_boxes``. Devuelve una lista de
    booleanos, uno por caja verdadera y en su orden: ``True`` si se ha
    emparejado con alguna predicción. Como el emparejamiento es uno a uno, las
    predicciones emparejadas son tantas como los ``True``.
    """
    matched_box_indices = {box_index for _, box_index in
                           match_predictions_to_true_boxes(predictions, true_boxes)}
    return [box_index in matched_box_indices for box_index in range(len(true_boxes))]


def compute_recall_by_subcategory(
    merged_ground_truth, predictions, subcategory_names=SEADRONESSEE_VESSEL_CATEGORY_IDS
):
    """Recall por subcategoría original (``boat``, ``jetski``) a IoU ≥ 0,5.

    Regla exacta en ``SUBCATEGORY_RECALL_RULE`` (``match_one_to_one``).
    Se programa aparte porque COCOeval no informa por subcategoría de la verdad.

    Devuelve ``{nombre: {"n_true", "n_detected", "recall"}}``; ``recall``
    es ``None`` si no hay cajas verdaderas de esa subcategoría.
    """
    true_boxes_by_image = group_by_image(merged_ground_truth["annotations"])
    predictions_by_image = group_by_image(predictions)

    true_count_by_category = {category_id: 0 for category_id in subcategory_names}
    detected_count_by_category = {category_id: 0 for category_id in subcategory_names}

    for image_id, true_boxes in true_boxes_by_image.items():
        image_predictions = predictions_by_image.get(image_id, [])
        is_matched = match_one_to_one(image_predictions, true_boxes)
        for annotation, was_detected in zip(true_boxes, is_matched):
            true_count_by_category[annotation["original_category_id"]] += 1
            if was_detected:
                detected_count_by_category[annotation["original_category_id"]] += 1

    return {
        subcategory_name: {
            "n_true": true_count_by_category[category_id],
            "n_detected": detected_count_by_category[category_id],
            "recall": (
                detected_count_by_category[category_id] / true_count_by_category[category_id]
                if true_count_by_category[category_id]
                else None
            ),
        }
        for category_id, subcategory_name in subcategory_names.items()
    }
