# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script que compara los detectores (datos minúsculos hechos a mano, sin pesos)."""

import json

import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import comparar_detectores
import experimento2_hibrido
import linea_base_sahi
from tfg_uas_ais.detection.coco_eval import VESSEL_CATEGORY_ID, merge_vessel_categories
from tfg_uas_ais.ingest.seadronessee import COMPLETE_FORMAT_FIELD, EXCLUDED_DRONE


def make_prediction(image_id, bbox, score):
    """Una predicción en formato COCO (bbox = [x, y, ancho, alto])."""
    return {"image_id": image_id, "category_id": VESSEL_CATEGORY_ID, "bbox": bbox, "score": score}


def make_ground_truth():
    """Imagen 1 (300 × 300) con tres boats: small (20 × 20), medium (40 × 40) y large
    (100 × 100); imagen 2 (300 × 300) con un boat medium."""
    ground_truth = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 300, "height": 300},
                   {"id": 2, "file_name": "b.jpg", "width": 300, "height": 300}],
        "annotations": [
            {"id": 1, "image_id": 1, "bbox": [0, 0, 20, 20], "area": 400, "category_id": 2},
            {"id": 2, "image_id": 1, "bbox": [100, 0, 40, 40], "area": 1600, "category_id": 2},
            {"id": 3, "image_id": 1, "bbox": [0, 150, 100, 100], "area": 10000, "category_id": 2},
            {"id": 4, "image_id": 2, "bbox": [50, 50, 40, 40], "area": 1600, "category_id": 2},
        ],
        "categories": [{"id": 2, "name": "boat"}],
    }
    return merge_vessel_categories(ground_truth)[0]


def make_first_image_predictions():
    """Imagen 1: el small con confianza 0,9, el large con 0,1 y un falso positivo con 0,5."""
    return [make_prediction(1, [0, 0, 20, 20], 0.9), make_prediction(1, [0, 150, 100, 100], 0.1),
            make_prediction(1, [200, 200, 30, 30], 0.5)]


# --- Grupos de imágenes (CMP-01, CMP-02) ---


def test_cmp01_split_image_ids():
    """CMP-01: al híbrido solo va la imagen con metadatos completos, pitch distinto de 0
    y dron distinto del M210 (los filtros de select_usable_images)."""
    def make_meta(pitch):
        return {COMPLETE_FORMAT_FIELD: 30.0, "gimbal_pitch(degrees)": pitch}
    images = [{"id": 4, "meta": make_meta(20.0), "source": {"drone": "mavic"}},
              {"id": 1, "meta": None, "source": {"drone": "mavic"}},
              {"id": 3, "meta": make_meta(0.0), "source": {"drone": "mavic"}},
              {"id": 2, "meta": make_meta(20.0), "source": {"drone": EXCLUDED_DRONE}}]
    assert comparar_detectores.split_image_ids(images) == {
        "todas": [1, 2, 3, 4], "hibrido": [4], "fuera_del_hibrido": [1, 2, 3]}


def test_cmp02_select_predictions():
    """CMP-02: solo las predicciones de las imágenes pedidas, en su orden."""
    predictions = [make_prediction(1, [0, 0, 1, 1], 0.9), make_prediction(2, [0, 0, 1, 1], 0.8),
                   make_prediction(1, [1, 1, 1, 1], 0.7)]
    assert comparar_detectores.select_predictions(predictions, [1]) == [predictions[0],
                                                                        predictions[2]]


# --- evaluate_detector (CMP-03) ---


def test_cmp03_evaluate_detector_recall_y_precision():
    """CMP-03: en la imagen 1, con todas las predicciones se encuentran el small y el
    large; con el umbral 0,25 solo el small. Pasan el umbral 2 cajas (0,9 y el falso
    positivo de 0,5) y acierta 1: precisión 1/2."""
    ground_truth = comparar_detectores.select_ground_truth_images(make_ground_truth(), [1])
    metrics = comparar_detectores.evaluate_detector(
        ground_truth, make_first_image_predictions(), operating_confidence=0.25,
        network_view_imgsz=300)
    assert (metrics["n_images"], metrics["n_true"]) == (1, 3)
    assert [metrics[f"recall_{size}"] for size in ("small", "medium", "large")] == [1.0, 0.0, 1.0]
    assert [metrics[f"operating_recall_{size}"] for size in ("small", "medium", "large")] == [
        1.0, 0.0, 0.0]
    assert (metrics["operating_n_kept"], metrics["operating_precision"]) == (2, 0.5)
    assert [metrics[f"n_true_{size}"] for size in ("small", "medium", "large")] == [1, 1, 1]


def test_cmp03_evaluate_detector_tamano_como_lo_ve_la_red():
    """CMP-03b: a 150 px, la imagen de 300 se reduce a la mitad y las áreas a la cuarta
    parte: 400 → 100 y 1.600 → 400 (small los dos), 10.000 → 2.500 (medium); no queda
    ningún large, así que su recall es None."""
    ground_truth = comparar_detectores.select_ground_truth_images(make_ground_truth(), [1])
    metrics = comparar_detectores.evaluate_detector(
        ground_truth, make_first_image_predictions(), operating_confidence=0.25,
        network_view_imgsz=150)
    assert [metrics[f"network_n_true_{size}"] for size in ("small", "medium", "large")] == [
        2, 1, 0]
    assert [metrics[f"network_recall_{size}"] for size in ("small", "medium", "large")] == [
        0.5, 1.0, None]
    assert [metrics[f"network_operating_recall_{size}"]
            for size in ("small", "medium", "large")] == [0.5, 0.0, None]


def test_cmp03_evaluate_detector_ap_sin_barcos_de_ese_tamano_es_none():
    """CMP-03c: COCO da −1 si no hay barcos de un tamaño; se guarda None, no −1."""
    ground_truth = comparar_detectores.select_ground_truth_images(make_ground_truth(), [2])
    metrics = comparar_detectores.evaluate_detector(
        ground_truth, [make_prediction(2, [50, 50, 40, 40], 0.9)], operating_confidence=0.25,
        network_view_imgsz=300)
    assert metrics["AP_small"] is None and metrics["AP_large"] is None
    assert metrics["AP_medium"] == pytest.approx(1.0)
    assert metrics["AP50"] == pytest.approx(1.0)


# --- build_comparison_rows (CMP-04) ---


def test_cmp04_build_comparison_rows_por_grupo_y_detector():
    """CMP-04: dos grupos × dos detectores = 4 filas, en orden. En el grupo de la imagen
    2 no cuentan las cajas de la imagen 1 (si contaran, el falso positivo de 0,5 bajaría
    la precisión). El tiempo solo va en el grupo de todas las imágenes."""
    predictions_by_detector = {
        "uno": make_first_image_predictions() + [make_prediction(2, [50, 50, 40, 40], 0.8)],
        "dos": [make_prediction(2, [50, 50, 40, 40], 0.3)],
    }
    comparison_rows = comparar_detectores.build_comparison_rows(
        make_ground_truth(), predictions_by_detector, {"todas": [1, 2], "solo_2": [2]},
        {"uno": 0.5, "dos": 2.0}, operating_confidence=0.25, network_view_imgsz=300)
    assert [(row["subset"], row["detector"]) for row in comparison_rows] == [
        ("todas", "uno"), ("todas", "dos"), ("solo_2", "uno"), ("solo_2", "dos")]
    assert [row["time_per_image_s"] for row in comparison_rows] == [0.5, 2.0, None, None]
    first_detector_on_image_2 = comparison_rows[2]
    assert (first_detector_on_image_2["operating_n_kept"],
            first_detector_on_image_2["operating_precision"]) == (1, 1.0)
    assert comparison_rows[0]["operating_precision"] == pytest.approx(2 / 3)
    assert first_detector_on_image_2["n_true"] == 1


# --- Lectura, formato e informe (CMP-05 a CMP-08) ---


def test_cmp05_load_detector_runs(tmp_path):
    """CMP-05: lee las predicciones y el tiempo por imagen de cada carpeta."""
    run_dir = tmp_path / "yolo"
    run_dir.mkdir()
    predictions = [make_prediction(1, [0, 0, 1, 1], 0.9)]
    (run_dir / "predicciones.json").write_text(json.dumps(predictions), encoding="utf-8")
    (run_dir / "metricas.json").write_text(json.dumps({"time_per_image_s": 0.035}),
                                           encoding="utf-8")
    assert comparar_detectores.load_detector_runs({"yolo": run_dir}) == (
        {"yolo": predictions}, {"yolo": 0.035})


def test_cmp05_load_detector_runs_falta_un_fichero(tmp_path):
    """CMP-05b: si falta metricas.json (el detector no se ha ejecutado), FileNotFoundError."""
    run_dir = tmp_path / "sahi"
    run_dir.mkdir()
    (run_dir / "predicciones.json").write_text("[]", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="metricas.json"):
        comparar_detectores.load_detector_runs({"sahi": run_dir})


@pytest.mark.parametrize("column, value, expected_text", [
    ("recall_small", None, "—"),
    ("recall_small", 0.5, "50,0 %"),
    ("operating_precision", 0.8978, "89,8 %"),
    ("AP50", 0.39, "0,390"),
    ("operating_n_kept", 137, "137"),
])
def test_cmp06_format_cell(column, value, expected_text):
    """CMP-06: recall y precisión en %, AP con tres decimales, enteros tal cual, «—» sin valor."""
    assert comparar_detectores.format_cell(column, value) == expected_text


def test_cmp07_mismos_valores_que_el_experimento_2():
    """CMP-07: el umbral es el del experimento 2, y la carpeta de YOLO a 1280 (la
    referencia «como lo ve la red») es la de las predicciones que usa el experimento 2."""
    assert comparar_detectores.OPERATING_CONFIDENCE == experimento2_hibrido.MIN_CONFIDENCE
    assert (comparar_detectores.RUN_DIR_BY_DETECTOR["yolo_1280"]
            == experimento2_hibrido.PREDICTIONS_PATH.parent)
    assert comparar_detectores.NETWORK_VIEW_IMGSZ == 1280


def test_cmp08_build_report():
    """CMP-08: el informe tiene una tabla por cada bloque y una fila por detector."""
    predictions_by_detector = {"uno": make_first_image_predictions()}
    comparison_rows = comparar_detectores.build_comparison_rows(
        make_ground_truth(), predictions_by_detector,
        {"todas": [1, 2], "hibrido": [1], "fuera_del_hibrido": [1]}, {"uno": 0.5},
        operating_confidence=0.25, network_view_imgsz=300)
    report = comparar_detectores.build_report(comparison_rows)
    assert report.count("| uno |") == 2 * 3 + 3  # 3 tablas en 2 grupos + 3 de precisión
    assert "## Todas las imágenes (2 imágenes, 4 barcos)" in report
    assert "Barcos por tamaño de COCO: small 1, medium 2, large 1." in report
    assert "Aviso" not in report


def test_cmp08_aviso_si_un_detector_solo_guardo_cajas_de_025():
    """CMP-08b: con sahi_greedynmm (que solo guardó cajas con confianza ≥ 0,25), el
    informe avisa de que su AP no se puede comparar."""
    comparison_rows = comparar_detectores.build_comparison_rows(
        make_ground_truth(), {"sahi_greedynmm": make_first_image_predictions()},
        {"todas": [1, 2], "hibrido": [1], "fuera_del_hibrido": [1]}, {"sahi_greedynmm": 0.5},
        operating_confidence=0.25, network_view_imgsz=300)
    report = comparar_detectores.build_report(comparison_rows)
    assert report.startswith("Aviso: sahi_greedynmm solo guardó cajas con confianza ≥ 0,25")


def test_cmp08_greedynmm_con_su_carpeta():
    """CMP-08c: la carpeta de sahi_greedynmm es la de su variante en linea_base_sahi.py."""
    assert (comparar_detectores.RUN_DIR_BY_DETECTOR["sahi_greedynmm"]
            == linea_base_sahi.SAHI_VARIANT_BY_NAME["greedynmm"].output_dir)
    assert (comparar_detectores.RUN_DIR_BY_DETECTOR["sahi"]
            == linea_base_sahi.SAHI_VARIANT_BY_NAME["nms"].output_dir)
