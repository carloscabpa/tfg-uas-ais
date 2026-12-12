# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de estructura: subpaquetes importables y dependencias prohibidas."""

import ast
import importlib
from pathlib import Path

import pytest

# Módulos que deben existir según la estructura definida en CLAUDE.md.
EXPECTED_MODULES = [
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


@pytest.mark.parametrize("module_name", EXPECTED_MODULES)
def test_modulo_importable(module_name):
    """Cada módulo se importa sin errores y tiene un docstring que lo describe."""
    module = importlib.import_module(module_name)
    assert module.__doc__, f"{module_name} no tiene docstring"


# --- Dependencias ----------------------------------------------------------------
# Regla de CLAUDE.md: el núcleo (ais, correlation, georef) nunca importa del
# simulador (scenarios), porque con datos reales no hay simulador. Lo
# compartido va en datamodel.py o kinematics.py. La ingesta (ingest) tampoco:
# lee datos reales (decisión del autor, 12/12).

PACKAGES_WITHOUT_SIMULATOR = [
    "tfg_uas_ais.ais",
    "tfg_uas_ais.correlation",
    "tfg_uas_ais.georef",
    "tfg_uas_ais.ingest",
]


def find_imported_modules(file_path: Path) -> set[str]:
    """Nombres de todos los módulos que importa un fichero .py, leídos con ast.

    Para «import a.b» devuelve "a.b"; para «from a import b» devuelve "a" y
    "a.b", de modo que también se detecta «from tfg_uas_ais import scenarios».
    """
    syntax_tree = ast.parse(file_path.read_text(encoding="utf-8"))
    module_names = set()
    for node in ast.walk(syntax_tree):  # recorre todos los nodos del árbol
        if isinstance(node, ast.Import):
            module_names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module_name = node.module or ""  # None en «from . import x»
            module_names.add(module_name)
            module_names.update(f"{module_name}.{alias.name}" for alias in node.names)
    return module_names


@pytest.mark.parametrize("package_name", PACKAGES_WITHOUT_SIMULATOR)
def test_nucleo_no_depende_de_scenarios(package_name):
    """Ningún fichero del paquete importa el simulador (scenarios)."""
    package_dir = Path(importlib.import_module(package_name).__file__).parent
    python_files = sorted(package_dir.glob("*.py"))
    assert python_files, f"no se han encontrado ficheros en {package_name}"
    for file_path in python_files:
        for imported_module in find_imported_modules(file_path):
            assert "scenarios" not in imported_module.split("."), (
                f"{file_path.name} importa {imported_module}: "
                f"{package_name} no debe depender de scenarios/")
