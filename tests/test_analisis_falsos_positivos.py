# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de ``scripts/analisis_falsos_positivos.py`` (FPA-01…FPA-09).

Con cajas pequeñas escritas a mano: no leen predicciones guardadas ni cargan
ningún modelo.
"""

import pytest

import analisis_falsos_positivos as analysis_script
import experimento2_hibrido


def make_true_box(annotation_id, bbox, image_id=1):
    """Barco anotado en formato COCO (ya con la categoría única «embarcación»)."""
    return {"id": annotation_id, "image_id": image_id, "category_id": 1, "bbox": bbox,
            "area": bbox[2] * bbox[3], "iscrowd": 0}


def make_prediction(bbox, score=0.9, image_id=1):
    """Predicción guardada en formato COCO."""
    return {"image_id": image_id, "category_id": 1, "bbox": bbox, "score": score}


# --- FPA-01: geometría --------------------------------------------------------------------


def test_fpa01_interseccion_y_area():
    """FPA-01: la intersección de [0, 0, 10, 10] y [5, 5, 10, 10] es 5 × 5; sin solape, 0."""
    assert analysis_script.compute_intersection_area_px2([0, 0, 10, 10], [5, 5, 10, 10]) == 25
    assert analysis_script.compute_intersection_area_px2([0, 0, 10, 10], [20, 0, 5, 5]) == 0
    assert analysis_script.compute_box_area_px2([3, 4, 10, 6]) == 60


def test_fpa01_is_inside_en_la_mitad_y_justo_por_debajo():
    """FPA-01b: «dentro» con exactamente la mitad del área (frontera incluida) y no con
    un poco menos."""
    assert analysis_script.is_inside([0, 0, 10, 10], [5, 0, 100, 100])       # 50 de 100
    assert not analysis_script.is_inside([0, 0, 10, 10], [5.1, 0, 100, 100])  # 49 de 100


def test_fpa01_iou_como_pycocotools():
    """FPA-01c: IoU de dos cajas que comparten la mitad: 50 / 150."""
    assert analysis_script.compute_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)


# --- FPA-02: rejilla de trozos de SAHI ----------------------------------------------------


def test_fpa02_bordes_interiores_de_los_trozos():
    """FPA-02: imagen de 1000 × 600 con trozos de 512 px y solape 0,2 (102 px): en x,
    trozos [0, 512], [410, 922] y el último pegado al borde [488, 1000]; en y, [0, 512]
    y [88, 600]. Sin los bordes de la imagen."""
    assert analysis_script.find_interior_slice_edges(1000, 600) == ([410, 488, 512, 922],
                                                                    [88, 512])


def test_fpa02_imagen_menor_que_un_trozo_no_tiene_bordes_interiores():
    """FPA-02b: una imagen de 400 × 300 cabe en un solo trozo."""
    assert analysis_script.find_interior_slice_edges(400, 300) == ([], [])


# --- FPA-03: tocar un borde de trozo ------------------------------------------------------


@pytest.mark.parametrize("box, expected", [
    ([514, 100, 30, 20], True),    # lado izquierdo a 2 px del borde x = 512
    ([515, 100, 30, 20], False),   # a 3 px
    ([480, 100, 30, 20], True),    # lado derecho (510) a 2 px de 512
    ([600, 490, 30, 20], True),    # lado de abajo (510) a 2 px del borde y = 512
    ([600, 86, 30, 20], True),     # lado de arriba (86) a 2 px de y = 88
    ([88, 600, 30, 20], False),    # x = 88 es borde en y, no en x
])
def test_fpa03_toca_borde_de_trozo(box, expected):
    """FPA-03: con los bordes de 1000 × 600, frontera de 2 px incluida, y cada lado
    comparado solo con los bordes de su dirección."""
    x_edges_px, y_edges_px = [410, 488, 512, 922], [88, 512]
    assert analysis_script.touches_slice_edge(box, x_edges_px, y_edges_px) is expected


# --- FPA-04 y FPA-05: tipos de falso positivo ---------------------------------------------


BOAT = make_true_box(10, [100, 100, 40, 20])


@pytest.mark.parametrize("box, expected_kind", [
    ([101, 100, 40, 20], "duplicada"),          # IoU alto con el barco
    ([100, 100, 12, 20], "trozo_de_barco"),      # entera dentro del barco, IoU 0,3
    ([90, 90, 80, 50], "contiene_un_barco"),     # el barco entero dentro, IoU 0,2
    ([500, 500, 40, 20], "otra"),                # lejos de todo
])
def test_fpa04_tipos_de_falso_positivo(box, expected_kind):
    """FPA-04: una caja de cada tipo frente a un barco de 40 × 20."""
    assert analysis_script.classify_false_positive(box, [BOAT]) == expected_kind


def test_fpa04_duplicada_va_antes_que_trozo():
    """FPA-04b: una caja que cumple «duplicada» y «trozo» (cae dentro del barco con IoU
    0,9) es duplicada: la primera regla que se cumple."""
    assert analysis_script.classify_false_positive([102, 100, 36, 20], [BOAT]) == "duplicada"


def test_fpa05_clasifica_las_cajas_de_una_imagen():
    """FPA-05: dos cajas casi iguales sobre el barco: la de más confianza es el acierto y
    la otra, duplicada; la tercera está lejos (otra) y toca el borde x = 512."""
    predictions = [make_prediction([101, 100, 40, 20], score=0.5),
                   make_prediction([100, 100, 40, 20], score=0.9),
                   make_prediction([514, 300, 30, 20], score=0.4)]
    assert analysis_script.classify_image_predictions(
        predictions, [BOAT], [410, 488, 512, 922], [88, 512]) == [
        ("duplicada", False), ("acierto", False), ("otra", True)]


# --- FPA-06: barcos fundidos --------------------------------------------------------------


def test_fpa06_caja_fundida_con_pareja_absorbe_al_barco_pequeno():
    """FPA-06: un barco de 40 × 20 y otro de 10 × 20 pegados; una sola caja con los dos
    (IoU 0,77 con el grande): se empareja con el grande y el pequeño queda absorbido."""
    true_boxes = [make_true_box(1, [0, 0, 40, 20]), make_true_box(2, [42, 0, 10, 20])]
    fusion = analysis_script.measure_fusion_in_image([make_prediction([0, 0, 52, 20])],
                                                     true_boxes)
    assert fusion == {"n_merged_boxes": 1, "n_matched_merged_boxes": 1,
                      "n_vessels_in_merged_boxes": 2, "absorbed_vessel_ids": {2},
                      "matched_vessel_ids": {1}}


def test_fpa06_sin_absorbidos_si_el_barco_pequeno_tiene_su_caja():
    """FPA-06b: lo mismo, pero el pequeño tiene también su propia caja: hay una caja
    fundida, pero ningún barco absorbido."""
    true_boxes = [make_true_box(1, [0, 0, 40, 20]), make_true_box(2, [42, 0, 10, 20])]
    fusion = analysis_script.measure_fusion_in_image(
        [make_prediction([0, 0, 52, 20]), make_prediction([42, 0, 10, 20], score=0.8)],
        true_boxes)
    assert fusion["n_merged_boxes"] == 1
    assert fusion["absorbed_vessel_ids"] == set()


def test_fpa06_caja_fundida_sin_pareja_absorbe_a_los_dos():
    """FPA-06c: dos barcos iguales de 20 × 20; la caja con los dos tiene IoU 0,48 con
    cada uno (< 0,5): no se empareja y los dos quedan absorbidos."""
    true_boxes = [make_true_box(1, [0, 0, 20, 20]), make_true_box(2, [22, 0, 20, 20])]
    fusion = analysis_script.measure_fusion_in_image([make_prediction([0, 0, 42, 20])],
                                                     true_boxes)
    assert (fusion["n_merged_boxes"], fusion["n_matched_merged_boxes"]) == (1, 0)
    assert fusion["absorbed_vessel_ids"] == {1, 2}


def test_fpa06_una_caja_con_un_solo_barco_no_es_fundida():
    """FPA-06d: una caja grande con un solo barco dentro no cuenta como fundida."""
    fusion = analysis_script.measure_fusion_in_image([make_prediction([0, 0, 100, 100])],
                                                     [make_true_box(1, [0, 0, 20, 20])])
    assert fusion["n_merged_boxes"] == 0
    assert fusion["absorbed_vessel_ids"] == set()


# --- FPA-07 y FPA-08: recuentos de un detector y filas ------------------------------------


def make_ground_truth():
    """Dos imágenes de 1000 × 600: en la 1, los dos barcos pegados de FPA-06; en la 2,
    un barco."""
    return {"images": [{"id": 1, "width": 1000, "height": 600},
                       {"id": 2, "width": 1000, "height": 600}],
            "annotations": [make_true_box(1, [0, 0, 40, 20]), make_true_box(2, [42, 0, 10, 20]),
                            make_true_box(3, [600, 300, 40, 20], image_id=2)],
            "categories": [{"id": 1, "name": "embarcacion"}]}


def test_fpa07_recuentos_y_umbral_de_confianza():
    """FPA-07: en la imagen 1, la caja fundida (acierto) y un trozo del barco grande
    (x = 0…12, lejos de los bordes de trozo); en la 2, un falso positivo «otra» con
    confianza 0,25 (entra) y otro con 0,2499 (no entra)."""
    predictions = [make_prediction([0, 0, 52, 20], score=0.9),
                   make_prediction([0, 0, 12, 20], score=0.6),
                   make_prediction([300, 100, 30, 20], score=0.25, image_id=2),
                   make_prediction([700, 100, 30, 20], score=0.2499, image_id=2)]
    analysis = analysis_script.analyze_detector(make_ground_truth(), predictions, [1, 2], 0.25)
    assert (analysis["n_boxes"], analysis["n_matched"], analysis["n_false_positives"]) == (3, 1, 2)
    assert (analysis["n_trozo_de_barco"], analysis["n_otra"]) == (1, 1)
    assert analysis["n_trozo_de_barco_at_slice_edge"] == 0
    assert analysis["n_merged_boxes"] == 1
    assert analysis["absorbed_vessel_ids"] == {2}
    assert analysis["matched_vessel_ids"] == {1}


def test_fpa07_solo_las_imagenes_pedidas():
    """FPA-07b: con solo la imagen 2 no cuenta nada de la 1."""
    predictions = [make_prediction([0, 0, 52, 20]),
                   make_prediction([600, 300, 40, 20], image_id=2)]
    analysis = analysis_script.analyze_detector(make_ground_truth(), predictions, [2], 0.25)
    assert (analysis["n_boxes"], analysis["n_merged_boxes"]) == (1, 0)
    assert analysis["matched_vessel_ids"] == {3}


def test_fpa08_absorbidos_que_encuentra_sahi():
    """FPA-08: el barco 2, absorbido por «sahi_greedynmm», sí tiene caja en «sahi»: 1 de
    1. La columna solo tiene valor en la fila del que funde."""
    predictions_by_detector = {
        "sahi": [make_prediction([0, 0, 40, 20]), make_prediction([42, 0, 10, 20])],
        "sahi_greedynmm": [make_prediction([0, 0, 52, 20])],
    }
    rows = analysis_script.build_analysis_rows(make_ground_truth(), predictions_by_detector,
                                               {"todas": [1, 2]}, 0.25)
    row_by_detector = {row["detector"]: row for row in rows}
    assert row_by_detector["sahi_greedynmm"]["n_absorbed_vessels"] == 1
    assert row_by_detector["sahi_greedynmm"]["n_absorbed_found_by_sahi"] == 1
    assert row_by_detector["sahi"]["n_absorbed_found_by_sahi"] is None
    assert all("vessel_ids" not in column for column in rows[0])


# --- FPA-09: informe y configuración ------------------------------------------------------


def test_fpa09_informe_y_porcentajes():
    """FPA-09: el informe tiene una fila por detector en cada tabla; los porcentajes
    van sobre el total de falsos positivos (en «sahi», 1 de 1 = 100 %, no 1 de 2 cajas)."""
    predictions_by_detector = {"yolo": [make_prediction([0, 0, 52, 20])],
                               "sahi": [make_prediction([0, 0, 40, 20]),
                                        make_prediction([0, 0, 12, 20], score=0.5)],
                               "sahi_greedynmm": [make_prediction([0, 0, 52, 20])]}
    rows = analysis_script.build_analysis_rows(make_ground_truth(), predictions_by_detector,
                                               {"todas": [1, 2], "hibrido": [1]}, 0.25)
    report = analysis_script.build_report(rows)
    assert report.count("| sahi_greedynmm |") == 4  # 2 tablas × 2 grupos
    assert ("| sahi | 2 | 1 | 1 | 0 (0 %) [0] | 1 (100 %) [0] | 0 (0 %) [0] | 0 (0 %) [0] |"
            in report)
    assert "confianza ≥ 0,25" in report
    assert analysis_script.format_count_with_share(564, 1095) == "564 (52 %)"
    assert analysis_script.format_count_with_share(0, 0) == "0"


def test_fpa09_mismas_predicciones_que_el_experimento_2():
    """FPA-09b: los detectores y sus ficheros son los del experimento 2, y el umbral
    también."""
    assert (analysis_script.PREDICTIONS_PATH_BY_DETECTOR
            == experimento2_hibrido.PREDICTIONS_PATH_BY_DETECTOR)
    assert analysis_script.OPERATING_CONFIDENCE == experimento2_hibrido.MIN_CONFIDENCE
