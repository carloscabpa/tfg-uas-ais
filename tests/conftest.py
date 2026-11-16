# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Configuración común de pytest: se carga automáticamente antes de los tests.

``scripts/`` no es un paquete de Python. Se añade a las rutas de búsqueda de
módulos para que los tests importen los scripts (``import experimento1_edad_ais``)
igual que los scripts se importan entre ellos cuando se ejecutan.
"""

import sys
from pathlib import Path

CARPETA_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(CARPETA_SCRIPTS))
