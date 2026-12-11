# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la comprobación de los pesos del modelo (sin pesos de verdad ni red)."""

import pytest

from tfg_uas_ais.detection.model_file import require_model_file


def test_require_model_file_acepta_un_fichero_que_existe(tmp_path):
    """Con el fichero en su sitio no lanza nada; su contenido no se lee."""
    model_path = tmp_path / "yolo26n.pt"
    model_path.write_bytes(b"no son pesos de verdad")
    require_model_file(model_path)  # si lanzara una excepción, el test fallaría


def test_require_model_file_falla_si_el_fichero_no_existe(tmp_path):
    """El mensaje dice qué fichero falta y de qué versión descargarlo a mano."""
    model_path = tmp_path / "yolo26n.pt"
    with pytest.raises(FileNotFoundError) as error_info:
        require_model_file(model_path)
    error_message = str(error_info.value)
    assert str(model_path) in error_message
    assert "v8.4.0" in error_message
    assert "ultralytics/assets" in error_message


def test_require_model_file_falla_si_la_ruta_es_una_carpeta(tmp_path):
    """Una carpeta con el nombre de los pesos no sirve: YOLO no podría cargarla."""
    model_path = tmp_path / "yolo26n.pt"
    model_path.mkdir()
    with pytest.raises(FileNotFoundError):
        require_model_file(model_path)
