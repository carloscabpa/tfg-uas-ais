# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de figuras de ejemplo de la línea base (datos hechos a mano, sin pesos ni red)."""

from PIL import Image

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import ejemplos_linea_base as baseline_examples
from tfg_uas_ais.detection.coco_eval import VESSEL_CATEGORY_ID, VESSEL_CATEGORY_NAME


def make_merged_ground_truth():
    """Tres imágenes; la 3 sin embarcaciones. Cajas small (área ≤ 32²) y medium."""
    return {
        "images": [
            {"id": image_id, "file_name": f"{image_id}.jpg", "width": 200, "height": 100}
            for image_id in (1, 2, 3)
        ],
        "annotations": [
            # Imagen 1: un barco medium y uno small (área 1024 = 32², justo en el límite).
            {"id": 1, "image_id": 1, "bbox": [0, 0, 40, 40], "area": 1600,
             "category_id": VESSEL_CATEGORY_ID},
            {"id": 2, "image_id": 1, "bbox": [100, 0, 32, 32], "area": 1024,
             "category_id": VESSEL_CATEGORY_ID},
            # Imagen 2: un barco con área 1025, justo por encima del límite de small.
            {"id": 3, "image_id": 2, "bbox": [0, 0, 41, 25], "area": 1025,
             "category_id": VESSEL_CATEGORY_ID},
        ],
        "categories": [{"id": VESSEL_CATEGORY_ID, "name": VESSEL_CATEGORY_NAME}],
    }


def make_prediction(image_id, bbox, score):
    return {"image_id": image_id, "category_id": VESSEL_CATEGORY_ID, "bbox": bbox, "score": score}


def test_summarize_by_image_umbral_de_confianza_en_el_limite_cuenta():
    """Una predicción con confianza exactamente 0,25 se usa; detecta el barco medium."""
    summary_by_image = baseline_examples.summarize_by_image(
        make_merged_ground_truth(), [make_prediction(1, [0, 0, 40, 40], 0.25)], 0.25
    )
    assert summary_by_image[1]["was_detected"] == [True, False]
    assert summary_by_image[1]["n_detected"] == 1


def test_summarize_by_image_umbral_de_confianza_justo_por_debajo_no_cuenta():
    summary_by_image = baseline_examples.summarize_by_image(
        make_merged_ground_truth(), [make_prediction(1, [0, 0, 40, 40], 0.2499)], 0.25
    )
    assert summary_by_image[1]["was_detected"] == [False, False]
    assert summary_by_image[1]["n_false_positives"] == 0  # tampoco cuenta como falso positivo


def test_summarize_by_image_small_incluye_el_limite_de_coco():
    """Sin predicciones: el barco de área 1024 es small perdido; el de 1025 no es small."""
    summary_by_image = baseline_examples.summarize_by_image(make_merged_ground_truth(), [], 0.25)
    assert summary_by_image[1]["n_missed_small"] == 1
    assert summary_by_image[2]["n_missed_small"] == 0
    assert summary_by_image[2]["n_missed"] == 1


def test_summarize_by_image_cuenta_falsos_positivos_y_cubre_imagenes_sin_barcos():
    predictions = [
        make_prediction(1, [0, 0, 40, 40], 0.9),  # acierto
        make_prediction(1, [150, 50, 10, 10], 0.8),  # FP
        make_prediction(3, [10, 10, 10, 10], 0.7),  # FP en la imagen sin barcos
    ]
    summary_by_image = baseline_examples.summarize_by_image(
        make_merged_ground_truth(), predictions, 0.25
    )
    assert set(summary_by_image) == {1, 2, 3}
    assert summary_by_image[1]["n_false_positives"] == 1
    assert summary_by_image[3] == {
        "was_detected": [],
        "n_detected": 0,
        "n_missed": 0,
        "n_missed_small": 0,
        "n_false_positives": 1,
    }


def test_choose_example_images_criterios_y_desempates():
    def make_image_summary(n_detected, n_missed, n_missed_small, n_false_positives):
        return {"was_detected": [], "n_detected": n_detected, "n_missed": n_missed,
                "n_missed_small": n_missed_small, "n_false_positives": n_false_positives}

    summary_by_image = {
        7: make_image_summary(3, 2, 1, 0),
        # mismos aciertos que la 7 pero menos perdidas → gana aciertos
        5: make_image_summary(3, 1, 2, 4),
        # empata con la 5 en small y en FP → gana la 5 (id menor)
        9: make_image_summary(1, 0, 2, 4),
    }
    assert baseline_examples.choose_example_images(summary_by_image) == {
        "aciertos": 5,
        "pequenas_perdidas": 5,
        "falsos_positivos": 5,
    }


def test_choose_example_images_gana_el_criterio_principal():
    def make_image_summary(n_detected, n_missed_small, n_false_positives):
        return {"was_detected": [], "n_detected": n_detected, "n_missed": 0,
                "n_missed_small": n_missed_small, "n_false_positives": n_false_positives}

    summary_by_image = {
        1: make_image_summary(1, 0, 0),
        2: make_image_summary(5, 0, 0),
        3: make_image_summary(0, 3, 0),
        4: make_image_summary(0, 0, 6),
    }
    assert baseline_examples.choose_example_images(summary_by_image) == {
        "aciertos": 2,
        "pequenas_perdidas": 3,
        "falsos_positivos": 4,
    }


def test_draw_example_guarda_png_y_pdf(tmp_path):
    image_path = tmp_path / "1.jpg"
    Image.new("RGB", (200, 100), color=(40, 80, 120)).save(image_path)
    path_without_suffix = tmp_path / "figuras" / "ejemplo_prueba"
    baseline_examples.draw_example(
        image_path,
        make_merged_ground_truth()["annotations"][:2],
        [True, False],
        [make_prediction(1, [0, 0, 40, 40], 0.9)],
        "prueba",
        path_without_suffix,
    )
    assert (tmp_path / "figuras" / "ejemplo_prueba.png").stat().st_size > 0
    assert (tmp_path / "figuras" / "ejemplo_prueba.pdf").stat().st_size > 0
