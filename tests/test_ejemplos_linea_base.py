# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de figuras de ejemplo de la línea base (datos hechos a mano, sin pesos ni red)."""

from PIL import Image

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import ejemplos_linea_base as ejemplos
from tfg_uas_ais.detection.coco_eval import ID_EMBARCACION


def verdad_fusionada():
    """Tres imágenes; la 3 sin embarcaciones. Cajas small (área ≤ 32²) y medium."""
    return {
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": 200, "height": 100} for i in (1, 2, 3)],
        "annotations": [
            # Imagen 1: un barco medium y uno small (área 1024 = 32², justo en el límite).
            {"id": 1, "image_id": 1, "bbox": [0, 0, 40, 40], "area": 1600, "category_id": ID_EMBARCACION},
            {"id": 2, "image_id": 1, "bbox": [100, 0, 32, 32], "area": 1024, "category_id": ID_EMBARCACION},
            # Imagen 2: un barco con área 1025, justo por encima del límite de small.
            {"id": 3, "image_id": 2, "bbox": [0, 0, 41, 25], "area": 1025, "category_id": ID_EMBARCACION},
        ],
        "categories": [{"id": ID_EMBARCACION, "name": "embarcacion"}],
    }


def prediccion(image_id, bbox, score):
    return {"image_id": image_id, "category_id": ID_EMBARCACION, "bbox": bbox, "score": score}


def test_resumen_umbral_de_confianza_en_el_limite_cuenta():
    """Una predicción con confianza exactamente 0,25 se usa; detecta el barco medium."""
    resumen = ejemplos.resumen_por_imagen(verdad_fusionada(), [prediccion(1, [0, 0, 40, 40], 0.25)], 0.25)
    assert resumen[1]["detectada"] == [True, False]
    assert resumen[1]["n_aciertos"] == 1


def test_resumen_umbral_de_confianza_justo_por_debajo_no_cuenta():
    resumen = ejemplos.resumen_por_imagen(verdad_fusionada(), [prediccion(1, [0, 0, 40, 40], 0.2499)], 0.25)
    assert resumen[1]["detectada"] == [False, False]
    assert resumen[1]["n_falsos_positivos"] == 0  # tampoco cuenta como falso positivo


def test_resumen_small_incluye_el_limite_de_coco():
    """Sin predicciones: el barco de área 1024 es small perdido; el de 1025 no es small."""
    resumen = ejemplos.resumen_por_imagen(verdad_fusionada(), [], 0.25)
    assert resumen[1]["n_perdidas_small"] == 1
    assert resumen[2]["n_perdidas_small"] == 0
    assert resumen[2]["n_perdidas"] == 1


def test_resumen_cuenta_falsos_positivos_y_cubre_imagenes_sin_barcos():
    predicciones = [
        prediccion(1, [0, 0, 40, 40], 0.9),  # acierto
        prediccion(1, [150, 50, 10, 10], 0.8),  # FP
        prediccion(3, [10, 10, 10, 10], 0.7),  # FP en la imagen sin barcos
    ]
    resumen = ejemplos.resumen_por_imagen(verdad_fusionada(), predicciones, 0.25)
    assert set(resumen) == {1, 2, 3}
    assert resumen[1]["n_falsos_positivos"] == 1
    assert resumen[3] == {
        "detectada": [],
        "n_aciertos": 0,
        "n_perdidas": 0,
        "n_perdidas_small": 0,
        "n_falsos_positivos": 1,
    }


def test_elegir_ejemplos_criterios_y_desempates():
    def r(aciertos, perdidas, small, fp):
        return {"detectada": [], "n_aciertos": aciertos, "n_perdidas": perdidas,
                "n_perdidas_small": small, "n_falsos_positivos": fp}

    resumen = {
        7: r(3, 2, 1, 0),
        5: r(3, 1, 2, 4),  # mismos aciertos que la 7 pero menos perdidas → gana aciertos
        9: r(1, 0, 2, 4),  # empata con la 5 en small y en FP → gana la 5 (id menor)
    }
    assert ejemplos.elegir_ejemplos(resumen) == {
        "aciertos": 5,
        "pequenas_perdidas": 5,
        "falsos_positivos": 5,
    }


def test_elegir_ejemplos_gana_el_criterio_principal():
    def r(aciertos, small, fp):
        return {"detectada": [], "n_aciertos": aciertos, "n_perdidas": 0,
                "n_perdidas_small": small, "n_falsos_positivos": fp}

    resumen = {1: r(1, 0, 0), 2: r(5, 0, 0), 3: r(0, 3, 0), 4: r(0, 0, 6)}
    assert ejemplos.elegir_ejemplos(resumen) == {
        "aciertos": 2,
        "pequenas_perdidas": 3,
        "falsos_positivos": 4,
    }


def test_dibujar_ejemplo_guarda_png_y_pdf(tmp_path):
    ruta_imagen = tmp_path / "1.jpg"
    Image.new("RGB", (200, 100), color=(40, 80, 120)).save(ruta_imagen)
    destino = tmp_path / "figuras" / "ejemplo_prueba"
    ejemplos.dibujar_ejemplo(
        ruta_imagen,
        verdad_fusionada()["annotations"][:2],
        [True, False],
        [prediccion(1, [0, 0, 40, 40], 0.9)],
        "prueba",
        destino,
    )
    assert (tmp_path / "figuras" / "ejemplo_prueba.png").stat().st_size > 0
    assert (tmp_path / "figuras" / "ejemplo_prueba.pdf").stat().st_size > 0
