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


class ModeloFalso:
    """Imita ``YOLO.predict`` con una sola ruta: devuelve la lista de resultados fijada para ella.

    Guarda los argumentos de cada llamada en ``llamadas``.
    """

    def __init__(self, resultados_por_ruta):
        self.resultados_por_ruta = resultados_por_ruta
        self.llamadas = []

    def predict(self, **argumentos):
        self.llamadas.append(argumentos)
        return self.resultados_por_ruta[argumentos["source"]]


def resultado_falso(ruta, xyxy, conf):
    """Un resultado con la forma de los de Ultralytics: ``.path`` y ``.boxes.xyxy`` / ``.boxes.conf``."""
    cajas = SimpleNamespace(xyxy=np.array(xyxy, dtype=float).reshape(-1, 4), conf=np.array(conf, dtype=float))
    return SimpleNamespace(path=ruta, boxes=cajas)


def test_inferir_asigna_image_id_por_nombre_y_no_por_orden():
    """Rutas en orden b, a; ids 20 y 10, distintos de las posiciones 0 y 1.

    Cada caja debe ir al id de su fichero: si se usara la posición, b recibiría
    el 0 (o el id de la primera imagen del JSON).
    """
    id_por_nombre = {"a.jpg": 10, "b.jpg": 20}
    rutas = [Path("val/b.jpg"), Path("val/a.jpg")]
    modelo = ModeloFalso(
        {
            "val/b.jpg": [resultado_falso("val/b.jpg", [[0, 0, 5, 5]], [0.7])],
            "val/a.jpg": [resultado_falso("val/a.jpg", [[10, 20, 50, 80]], [0.9])],
        }
    )
    predicciones = linea_base_yolo.inferir(modelo, rutas, id_por_nombre, 8, 640, 0.001, 300, "mps")
    assert [(p["image_id"], p["bbox"]) for p in predicciones] == [
        (20, [0.0, 0.0, 5.0, 5.0]),
        (10, [10.0, 20.0, 40.0, 60.0]),
    ]


def test_inferir_llama_al_modelo_una_vez_por_imagen_con_una_sola_ruta():
    """Con una lista de rutas, Ultralytics cargaría todas las imágenes en memoria a la vez."""
    modelo = ModeloFalso(
        {
            "val/a.jpg": [resultado_falso("val/a.jpg", [], [])],
            "val/b.jpg": [resultado_falso("val/b.jpg", [], [])],
        }
    )
    rutas = [Path("val/a.jpg"), Path("val/b.jpg")]
    linea_base_yolo.inferir(modelo, rutas, {"a.jpg": 10, "b.jpg": 20}, 8, 1280, 0.001, 300, "mps")
    assert [llamada["source"] for llamada in modelo.llamadas] == ["val/a.jpg", "val/b.jpg"]
    assert modelo.llamadas[0] == {
        "source": "val/a.jpg",
        "imgsz": 1280,
        "conf": 0.001,
        "max_det": 300,
        "classes": [8],
        "device": "mps",
        "save": False,
        "verbose": False,
    }


def test_inferir_imagen_sin_cajas_no_aporta_predicciones():
    modelo = ModeloFalso({"val/a.jpg": [resultado_falso("val/a.jpg", [], [])]})
    assert linea_base_yolo.inferir(modelo, [Path("val/a.jpg")], {"a.jpg": 10}, 8, 640, 0.001, 300, "mps") == []


def test_inferir_falla_si_la_imagen_no_esta_en_la_verdad():
    modelo = ModeloFalso({"val/x.jpg": [resultado_falso("val/x.jpg", [[0, 0, 1, 1]], [0.5])]})
    with pytest.raises(ValueError, match="no está en la verdad"):
        linea_base_yolo.inferir(modelo, [Path("val/x.jpg")], {"a.jpg": 10}, 8, 640, 0.001, 300, "mps")


def test_inferir_falla_si_el_modelo_no_devuelve_un_resultado():
    modelo = ModeloFalso({"val/a.jpg": []})
    with pytest.raises(ValueError, match="se esperaba un resultado"):
        linea_base_yolo.inferir(modelo, [Path("val/a.jpg")], {"a.jpg": 10}, 8, 640, 0.001, 300, "mps")
