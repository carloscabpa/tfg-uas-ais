# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de las fuentes de detecciones intercambiables (experimento 2): DET-01 a DET-05.

DET-04 (emparejamiento por IoU con índice de llegada) está en
``test_detection_coco_eval.py``, junto a la función que prueba.
"""

import json

import pytest

from tfg_uas_ais.detection.sources import (
    AnnotationSource,
    StoredPredictionsSource,
    build_true_box_by_detection,
    load_stored_predictions,
)
from tfg_uas_ais.ingest.seadronessee import read_vessel_boxes

IMAGE = {"id": 3464, "file_name": "3464.jpg", "width": 3840, "height": 2160}
EMPTY_IMAGE = {"id": 99, "file_name": "99.jpg", "width": 3840, "height": 2160}


def make_coco():
    """Una imagen con un boat (2), un jetski (3) y un nadador (1)."""
    return {"images": [IMAGE, EMPTY_IMAGE], "categories": [], "annotations": [
        {"id": 10, "image_id": 3464, "category_id": 2, "bbox": [100, 200, 40, 20]},
        {"id": 11, "image_id": 3464, "category_id": 3, "bbox": [500, 600, 20, 10]},
        {"id": 12, "image_id": 3464, "category_id": 1, "bbox": [900, 900, 5, 5]},
    ]}


def make_prediction(bbox, score, image_id=3464):
    """Una predicción guardada en formato COCO (bbox = [x, y, ancho, alto])."""
    return {"image_id": image_id, "category_id": 1, "bbox": bbox, "score": score}


def make_yolo_source(min_confidence=0.25):
    """Fuente de predicciones guardadas con cuatro cajas en la imagen 3464."""
    predictions_by_image_id = {3464: [
        make_prediction([500, 600, 20, 10], 0.2499),   # se queda fuera con 0,25
        make_prediction([100, 200, 40, 20], 0.25),     # justo en el umbral: entra
        make_prediction([2000, 1000, 30, 30], 0.9),    # falso positivo
        make_prediction([102, 201, 40, 20], 0.6),      # casi igual que el boat
    ]}
    return StoredPredictionsSource(name="yolo", predictions_by_image_id=predictions_by_image_id,
                                   min_confidence=min_confidence)


def test_det01_anotaciones_solo_embarcaciones():
    """DET-01: el detector perfecto da las cajas boat y jetski (no el nadador), las
    mismas que read_vessel_boxes."""
    coco = make_coco()
    detections = AnnotationSource().detect(coco, IMAGE)
    assert detections == read_vessel_boxes(coco, IMAGE)
    assert [detection.detection_id for detection in detections] == ["3464_gt_10", "3464_gt_11"]
    assert AnnotationSource().name == "perfecto"


def test_det02_umbral_de_confianza_y_orden():
    """DET-02: con umbral 0,25 entra la de 0,25 y no la de 0,2499; quedan por
    confianza descendente, con ids 3464_yolo_000… y la caja pasada a
    izquierda, arriba, derecha, abajo."""
    source = make_yolo_source()
    detections = source.detect(make_coco(), IMAGE)
    assert [detection.confidence for detection in detections] == [0.9, 0.6, 0.25]
    assert [detection.detection_id for detection in detections] == [
        "3464_yolo_000", "3464_yolo_001", "3464_yolo_002"]
    last = detections[2]
    assert (last.left_px, last.top_px, last.right_px, last.bottom_px) == (100, 200, 140, 220)
    assert all(detection.frame_id == "3464.jpg" for detection in detections)
    assert [prediction["score"] for prediction in source.kept_predictions(IMAGE)] == [0.9, 0.6, 0.25]


@pytest.mark.parametrize("invalid_confidence", [-0.1, 1.1, float("nan")])
def test_det02_umbral_fuera_de_0_1_lanza_error(invalid_confidence):
    """DET-02: el umbral de confianza debe estar en [0, 1]."""
    with pytest.raises(ValueError, match="min_confidence"):
        make_yolo_source(min_confidence=invalid_confidence)


def test_det03_imagen_sin_predicciones():
    """DET-03: una imagen sin predicciones guardadas no da detecciones."""
    assert make_yolo_source().detect(make_coco(), EMPTY_IMAGE) == []


def test_det03_carga_las_predicciones_por_imagen(tmp_path):
    """DET-03: load_stored_predictions agrupa por imagen."""
    path = tmp_path / "predicciones.json"
    path.write_text(json.dumps([make_prediction([0, 0, 5, 5], 0.5),
                                make_prediction([1, 1, 5, 5], 0.4, image_id=7)]), encoding="utf-8")
    predictions_by_image_id = load_stored_predictions(path)
    assert sorted(predictions_by_image_id) == [7, 3464]
    assert len(predictions_by_image_id[3464]) == 1


def test_det03_fichero_que_no_existe_dice_que_falta(tmp_path):
    """DET-03: si falta el fichero, el error dice cuál y cómo se genera (sin
    ejecutar YOLO, que podría descargar pesos)."""
    missing_path = tmp_path / "predicciones.json"
    with pytest.raises(FileNotFoundError, match="linea_base_yolo"):
        load_stored_predictions(missing_path)


def test_det05_identidad_de_las_cajas_de_yolo():
    """DET-05: cada caja de YOLO toma la identidad de la anotada con la que se
    empareja (IoU ≥ 0,5, uno a uno, por confianza); sin pareja, None (falso
    positivo). La de 0,6 se lleva el boat; la de 0,25, que también lo cubre,
    llega tarde y es un falso positivo; la de 0,9 no toca nada."""
    coco = make_coco()
    source = make_yolo_source()
    true_box_by_detection = build_true_box_by_detection(
        source.detect(coco, IMAGE), source.kept_predictions(IMAGE), read_vessel_boxes(coco, IMAGE))
    assert true_box_by_detection == {"3464_yolo_000": None, "3464_yolo_001": "3464_gt_10",
                                     "3464_yolo_002": None}


def test_det05_identidad_con_parejas_en_posiciones_no_simetricas():
    """DET-05: cuatro cajas conservadas; el boat empareja con la primera y el jetski
    con la tercera. Cada identidad va a su detección, no a la de otra posición."""
    coco = make_coco()
    source = StoredPredictionsSource(name="yolo", min_confidence=0.25, predictions_by_image_id={
        3464: [make_prediction([100, 200, 40, 20], 0.9),     # boat
               make_prediction([3000, 100, 30, 30], 0.5),    # falso positivo
               make_prediction([500, 600, 20, 10], 0.3),     # jetski
               make_prediction([3000, 900, 30, 30], 0.28)]})  # falso positivo
    true_box_by_detection = build_true_box_by_detection(
        source.detect(coco, IMAGE), source.kept_predictions(IMAGE), read_vessel_boxes(coco, IMAGE))
    assert true_box_by_detection == {"3464_yolo_000": "3464_gt_10", "3464_yolo_001": None,
                                     "3464_yolo_002": "3464_gt_11", "3464_yolo_003": None}


def test_det05_detecciones_y_predicciones_deben_casar():
    """DET-05: una detección por predicción conservada; si no, ValueError."""
    coco = make_coco()
    source = make_yolo_source()
    with pytest.raises(ValueError):
        build_true_box_by_detection(source.detect(coco, IMAGE), [], read_vessel_boxes(coco, IMAGE))
