# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de estructura: el paquete y todos sus subpaquetes se pueden importar."""

import importlib

import pytest

# Módulos que deben existir según la estructura definida en CLAUDE.md.
MODULOS = [
    "tfg_uas_ais",
    "tfg_uas_ais.ingest",
    "tfg_uas_ais.detection",
    "tfg_uas_ais.georef",
    "tfg_uas_ais.ais",
    "tfg_uas_ais.scenarios",
    "tfg_uas_ais.correlation",
    "tfg_uas_ais.evaluation",
    "tfg_uas_ais.app",
]


@pytest.mark.parametrize("nombre", MODULOS)
def test_modulo_importable(nombre):
    """Cada módulo se importa sin errores y tiene un docstring que lo describe."""
    modulo = importlib.import_module(nombre)
    assert modulo.__doc__, f"{nombre} no tiene docstring"
