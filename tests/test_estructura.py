# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de estructura: subpaquetes importables y dependencias prohibidas."""

import ast
import importlib
from pathlib import Path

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


# --- Dependencias ----------------------------------------------------------------
# Regla de CLAUDE.md: el núcleo (ais, correlation, georef) nunca importa del
# simulador (scenarios), porque con datos reales no hay simulador. Lo
# compartido va en datamodel.py o kinematics.py.

PAQUETES_SIN_SIMULADOR = [
    "tfg_uas_ais.ais",
    "tfg_uas_ais.correlation",
    "tfg_uas_ais.georef",
]


def modulos_importados(fichero: Path) -> set[str]:
    """Nombres de todos los módulos que importa un fichero .py, leídos con ast.

    Para «import a.b» devuelve "a.b"; para «from a import b» devuelve "a" y
    "a.b", de modo que también se detecta «from tfg_uas_ais import scenarios».
    """
    arbol = ast.parse(fichero.read_text(encoding="utf-8"))
    nombres = set()
    for nodo in ast.walk(arbol):  # recorre todos los nodos del árbol
        if isinstance(nodo, ast.Import):
            nombres.update(alias.name for alias in nodo.names)
        elif isinstance(nodo, ast.ImportFrom):
            modulo = nodo.module or ""  # None en «from . import x»
            nombres.add(modulo)
            nombres.update(f"{modulo}.{alias.name}" for alias in nodo.names)
    return nombres


@pytest.mark.parametrize("nombre", PAQUETES_SIN_SIMULADOR)
def test_nucleo_no_depende_de_scenarios(nombre):
    """Ningún fichero del paquete importa el simulador (scenarios)."""
    carpeta = Path(importlib.import_module(nombre).__file__).parent
    ficheros = sorted(carpeta.glob("*.py"))
    assert ficheros, f"no se han encontrado ficheros en {nombre}"
    for fichero in ficheros:
        for importado in modulos_importados(fichero):
            assert "scenarios" not in importado.split("."), (
                f"{fichero.name} importa {importado}: {nombre} no debe depender de scenarios/")
