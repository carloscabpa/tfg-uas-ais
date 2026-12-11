# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de la línea base del detector, con un modelo falso (sin pesos ni red)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import linea_base_yolo

# Índice de `boat` en las clases COCO de Ultralytics.
BOAT_CLASS_INDEX = 8


class FakeModel:
    """Imita ``YOLO.predict`` con una sola ruta: devuelve la lista de resultados fijada para ella.

    Guarda los argumentos de cada llamada en ``predict_calls``.
    """

    def __init__(self, yolo_results_by_source):
        self.yolo_results_by_source = yolo_results_by_source
        self.predict_calls = []

    def predict(self, **predict_arguments):
        self.predict_calls.append(predict_arguments)
        return self.yolo_results_by_source[predict_arguments["source"]]


def make_fake_yolo_result(path, boxes_xyxy, confidences):
    """Un resultado con la forma de los de Ultralytics: ``.path`` y ``.boxes.xyxy`` / ``.boxes.conf``."""
    boxes = SimpleNamespace(
        xyxy=np.array(boxes_xyxy, dtype=float).reshape(-1, 4),
        conf=np.array(confidences, dtype=float),
    )
    return SimpleNamespace(path=path, boxes=boxes)


def test_run_inference_asigna_image_id_por_nombre_y_no_por_orden():
    """Rutas en orden b, a; ids 20 y 10, distintos de las posiciones 0 y 1.

    Cada caja debe ir al id de su fichero: si se usara la posición, b recibiría
    el 0 (o el id de la primera imagen del JSON).
    """
    image_id_by_file_name = {"a.jpg": 10, "b.jpg": 20}
    image_paths = [Path("val/b.jpg"), Path("val/a.jpg")]
    model = FakeModel(
        {
            "val/b.jpg": [make_fake_yolo_result("val/b.jpg", [[0, 0, 5, 5]], [0.7])],
            "val/a.jpg": [make_fake_yolo_result("val/a.jpg", [[10, 20, 50, 80]], [0.9])],
        }
    )
    predictions = linea_base_yolo.run_inference(
        model, image_paths, image_id_by_file_name, BOAT_CLASS_INDEX, 640, 0.001, 0.5, 300, "mps"
    )
    assert [(prediction["image_id"], prediction["bbox"]) for prediction in predictions] == [
        (20, [0.0, 0.0, 5.0, 5.0]),
        (10, [10.0, 20.0, 40.0, 60.0]),
    ]


def test_run_inference_llama_al_modelo_una_vez_por_imagen_con_una_sola_ruta():
    """Con una lista de rutas, Ultralytics cargaría todas las imágenes en memoria a la vez."""
    model = FakeModel(
        {
            "val/a.jpg": [make_fake_yolo_result("val/a.jpg", [], [])],
            "val/b.jpg": [make_fake_yolo_result("val/b.jpg", [], [])],
        }
    )
    image_paths = [Path("val/a.jpg"), Path("val/b.jpg")]
    linea_base_yolo.run_inference(
        model, image_paths, {"a.jpg": 10, "b.jpg": 20}, BOAT_CLASS_INDEX, 1280, 0.001, 0.5,
        300, "mps"
    )
    assert [predict_call["source"] for predict_call in model.predict_calls] == [
        "val/a.jpg",
        "val/b.jpg",
    ]
    assert model.predict_calls[0] == {
        "source": "val/a.jpg",
        "imgsz": 1280,
        "conf": 0.001,
        "iou": 0.5,
        "max_det": 300,
        "classes": [BOAT_CLASS_INDEX],
        "device": "mps",
        "save": False,
        "verbose": False,
    }


def test_run_inference_imagen_sin_cajas_no_aporta_predicciones():
    model = FakeModel({"val/a.jpg": [make_fake_yolo_result("val/a.jpg", [], [])]})
    predictions = linea_base_yolo.run_inference(
        model, [Path("val/a.jpg")], {"a.jpg": 10}, BOAT_CLASS_INDEX, 640, 0.001, 0.5, 300, "mps"
    )
    assert predictions == []


def test_run_inference_falla_si_la_imagen_no_esta_en_la_verdad():
    model = FakeModel({"val/x.jpg": [make_fake_yolo_result("val/x.jpg", [[0, 0, 1, 1]], [0.5])]})
    with pytest.raises(ValueError, match="no está en la verdad"):
        linea_base_yolo.run_inference(
            model, [Path("val/x.jpg")], {"a.jpg": 10}, BOAT_CLASS_INDEX, 640, 0.001, 0.5, 300,
            "mps"
        )


def test_run_inference_falla_si_el_modelo_no_devuelve_un_resultado():
    model = FakeModel({"val/a.jpg": []})
    with pytest.raises(ValueError, match="se esperaba un resultado"):
        linea_base_yolo.run_inference(
            model, [Path("val/a.jpg")], {"a.jpg": 10}, BOAT_CLASS_INDEX, 640, 0.001, 0.5, 300,
            "mps"
        )
