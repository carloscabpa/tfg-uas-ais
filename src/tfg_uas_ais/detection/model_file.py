# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Dónde están los pesos del modelo de detección y comprobación de que existen.

Ultralytics descarga por su cuenta los pesos oficiales si el fichero no
existe, aunque se le dé la ruta completa (función ``attempt_download_asset`` de
``ultralytics/utils/downloads.py``). Para que nunca se descargue nada sin
permiso, quien carga el modelo llama antes a ``require_model_file``, que se
detiene con un error claro si el fichero no está.

Este módulo no importa Ultralytics, así que los tests pueden usarlo sin cargar
PyTorch.
"""

from pathlib import Path

# Pesos de YOLO26n preentrenados con COCO, descargados a mano de la versión
# v8.4.0 de ultralytics/assets; no están en git (los .pt van en .gitignore).
# Ruta relativa a la raíz del repo, desde donde se ejecutan los scripts y la app.
MODEL_PATH = Path("models/yolo26n.pt")

# Nombre de la clase de barco en el modelo preentrenado con COCO. Se busca por
# su nombre, y no por su posición en la lista de clases (hoy la 8), porque esa
# posición cambia al afinar el modelo con otras clases.
MODEL_CLASS_NAME = "boat"

# Página de la versión de la que se descargan a mano los pesos; el mensaje de
# error la cita para que se sepa de dónde sacarlos.
MODEL_RELEASE_URL = "https://github.com/ultralytics/assets/releases/tag/v8.4.0"


def require_model_file(model_path: Path) -> None:
    """Comprueba que el fichero de pesos existe; si no, se detiene con un error.

    No descarga nada ni pregunta: la versión de los pesos la elige siempre el
    autor, descargándolos a mano.

    Lanza ``FileNotFoundError`` si ``model_path`` no existe o no es un fichero
    (por ejemplo, si es una carpeta).
    """
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No existe el fichero de pesos {model_path}. Descárgalo a mano de la "
            f"versión v8.4.0 de ultralytics/assets ({MODEL_RELEASE_URL}) y guárdalo "
            f"en esa ruta. El programa no lo descarga solo."
        )
