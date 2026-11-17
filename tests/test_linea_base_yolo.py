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
    """Imita ``YOLO.predict``: devuelve resultados fijos y guarda los argumentos recibidos.

    Los resultados salen en el orden de ``resultados``, que puede no ser el de
    las rutas (así se comprueba que el ``image_id`` sale del nombre).
    """

    def __init__(self, resultados):
        self.resultados = resultados
        self.argumentos = None

    def predict(self, **argumentos):
        self.argumentos = argumentos
        return iter(self.resultados)


def resultado_falso(ruta, xyxy, conf):
    """Un resultado con la forma de los de Ultralytics: ``.path`` y ``.boxes.xyxy`` / ``.boxes.conf``."""
    cajas = SimpleNamespace(xyxy=np.array(xyxy, dtype=float).reshape(-1, 4), conf=np.array(conf, dtype=float))
    return SimpleNamespace(path=ruta, boxes=cajas)


def test_inferir_asigna_image_id_por_nombre_y_no_por_orden():
    """Las rutas van a, b; el modelo devuelve b, a. Cada caja debe ir al id de su fichero."""
    id_por_nombre = {"a.jpg": 10, "b.jpg": 20}
    rutas = [Path("val/a.jpg"), Path("val/b.jpg")]
    modelo = ModeloFalso(
        [
            resultado_falso("val/b.jpg", [[0, 0, 5, 5]], [0.7]),
            resultado_falso("val/a.jpg", [[10, 20, 50, 80]], [0.9]),
        ]
    )
    predicciones = linea_base_yolo.inferir(modelo, rutas, id_por_nombre, 8, 640, 0.001, 300, "mps")
    assert [(p["image_id"], p["bbox"]) for p in predicciones] == [
        (20, [0.0, 0.0, 5.0, 5.0]),
        (10, [10.0, 20.0, 40.0, 60.0]),
    ]


def test_inferir_pasa_la_configuracion_al_modelo():
    modelo = ModeloFalso([resultado_falso("val/a.jpg", [], [])])
    linea_base_yolo.inferir(modelo, [Path("val/a.jpg")], {"a.jpg": 10}, 8, 1280, 0.001, 300, "mps")
    assert modelo.argumentos == {
        "source": ["val/a.jpg"],
        "stream": True,
        "imgsz": 1280,
        "conf": 0.001,
        "max_det": 300,
        "classes": [8],
        "device": "mps",
        "save": False,
        "verbose": False,
    }


def test_inferir_imagen_sin_cajas_no_aporta_predicciones():
    modelo = ModeloFalso([resultado_falso("val/a.jpg", [], [])])
    assert linea_base_yolo.inferir(modelo, [Path("val/a.jpg")], {"a.jpg": 10}, 8, 640, 0.001, 300, "mps") == []


def test_inferir_falla_si_la_imagen_no_esta_en_la_verdad():
    modelo = ModeloFalso([resultado_falso("val/x.jpg", [[0, 0, 1, 1]], [0.5])])
    with pytest.raises(ValueError, match="no está en la verdad"):
        linea_base_yolo.inferir(modelo, [Path("val/x.jpg")], {"a.jpg": 10}, 8, 640, 0.001, 300, "mps")
