# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la evaluación COCO del detector (datos minúsculos hechos a mano, sin pesos ni red)."""

import copy

import pytest

from tfg_uas_ais.detection.coco_eval import (
    VESSEL_CATEGORY_ID,
    VESSEL_CATEGORY_NAME,
    build_image_id_by_file_name,
    compute_precision,
    compute_recall_by_size,
    compute_recall_by_subcategory,
    convert_predictions_to_coco,
    convert_yolo_boxes_to_detections,
    evaluate_coco,
    find_area_sizes,
    find_class_index,
    group_by_image,
    match_one_to_one,
    match_predictions_to_true_boxes,
    merge_vessel_categories,
    scale_areas_to_network_input,
    select_ground_truth_images,
)


def make_small_ground_truth():
    """Dos imágenes al estilo de SeaDronesSee.

    - Imagen 10: un boat (40×40, medium), un jetski (20×10, small) y una boya.
    - Imagen 20: solo un nadador, es decir, ninguna embarcación.
    Los ids de imagen (10, 20) no coinciden con su posición en la lista (0, 1).
    """
    return {
        "images": [
            {"id": 10, "file_name": "a.jpg", "width": 200, "height": 100},
            {"id": 20, "file_name": "b.jpg", "width": 200, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 10, "bbox": [10, 10, 40, 40], "area": 1600, "category_id": 2},
            {"id": 2, "image_id": 10, "bbox": [100, 20, 20, 10], "area": 200, "category_id": 3},
            {"id": 3, "image_id": 10, "bbox": [150, 50, 10, 10], "area": 100, "category_id": 5},
            {"id": 4, "image_id": 20, "bbox": [30, 30, 10, 10], "area": 100, "category_id": 1},
        ],
        "categories": [
            {"id": 1, "name": "swimmer"},
            {"id": 2, "name": "boat"},
            {"id": 3, "name": "jetski"},
            {"id": 5, "name": "buoy"},
        ],
    }


def make_prediction(image_id, bbox, score):
    """Una predicción en formato COCO (bbox = [x, y, ancho, alto])."""
    return {"image_id": image_id, "category_id": VESSEL_CATEGORY_ID, "bbox": bbox, "score": score}


def make_perfect_predictions():
    """Una predicción idéntica a cada embarcación de la verdad."""
    return [
        make_prediction(10, [10, 10, 40, 40], 0.9),
        make_prediction(10, [100, 20, 20, 10], 0.8),
    ]


# --- merge_vessel_categories ---


def test_fusion_conserva_imagenes_y_solo_embarcaciones():
    """Quedan las dos imágenes; boat y jetski pasan a una sola categoría; la boya y el nadador se van."""
    merged_ground_truth, n_computed_areas = merge_vessel_categories(make_small_ground_truth())
    merged_annotations = merged_ground_truth["annotations"]
    assert [image["id"] for image in merged_ground_truth["images"]] == [10, 20]
    assert [annotation["id"] for annotation in merged_annotations] == [1, 2]
    assert {annotation["category_id"] for annotation in merged_annotations} == {VESSEL_CATEGORY_ID}
    assert [annotation["original_category_id"] for annotation in merged_annotations] == [2, 3]
    assert all(annotation["iscrowd"] == 0 for annotation in merged_annotations)
    assert merged_ground_truth["categories"] == [
        {"id": VESSEL_CATEGORY_ID, "name": VESSEL_CATEGORY_NAME}
    ]
    assert n_computed_areas == 0


def test_fusion_no_modifica_la_verdad_original():
    ground_truth = make_small_ground_truth()
    original_ground_truth = copy.deepcopy(ground_truth)
    merge_vessel_categories(ground_truth)
    assert ground_truth == original_ground_truth


def test_fusion_respeta_el_area_existente():
    """Si el campo area existe, se usa tal cual (es el que usa COCOeval), aunque no sea ancho × alto."""
    ground_truth = make_small_ground_truth()
    ground_truth["annotations"][0]["area"] = 1500
    merged_ground_truth, n_computed_areas = merge_vessel_categories(ground_truth)
    assert merged_ground_truth["annotations"][0]["area"] == 1500
    assert n_computed_areas == 0


def test_fusion_calcula_el_area_que_falta_y_avisa():
    ground_truth = make_small_ground_truth()
    del ground_truth["annotations"][1]["area"]  # jetski de 20 × 10
    with pytest.warns(UserWarning, match="sin 'area'"):
        merged_ground_truth, n_computed_areas = merge_vessel_categories(ground_truth)
    assert merged_ground_truth["annotations"][1]["area"] == 200
    assert n_computed_areas == 1


# --- build_image_id_by_file_name y find_class_index ---


def test_build_image_id_by_file_name_usa_el_id_del_json_y_no_la_posicion():
    assert build_image_id_by_file_name(make_small_ground_truth()) == {"a.jpg": 10, "b.jpg": 20}


def test_build_image_id_by_file_name_rechaza_nombres_repetidos():
    ground_truth = make_small_ground_truth()
    ground_truth["images"][1]["file_name"] = "a.jpg"
    with pytest.raises(ValueError, match="repetido"):
        build_image_id_by_file_name(ground_truth)


def test_find_class_index_encuentra_la_clase():
    class_names = {0: "person", 8: "boat", 9: "traffic light"}
    assert find_class_index(class_names, "boat") == 8


@pytest.mark.parametrize("class_names", [{0: "person"}, {3: "boat", 8: "boat"}])
def test_find_class_index_falla_si_no_aparece_exactamente_una_vez(class_names):
    with pytest.raises(ValueError, match="aparece"):
        find_class_index(class_names, "boat")


# --- convert_predictions_to_coco ---


def test_conversion_xyxy_a_xywh():
    """[x1, y1, x2, y2] = [10, 20, 50, 80] → [x, y, ancho, alto] = [10, 20, 40, 60]."""
    predictions = convert_predictions_to_coco(7, [[10, 20, 50, 80], [0, 0, 1.5, 2.5]], [0.9, 0.1])
    assert predictions == [
        {
            "image_id": 7,
            "category_id": VESSEL_CATEGORY_ID,
            "bbox": [10.0, 20.0, 40.0, 60.0],
            "score": 0.9,
        },
        {
            "image_id": 7,
            "category_id": VESSEL_CATEGORY_ID,
            "bbox": [0.0, 0.0, 1.5, 2.5],
            "score": 0.1,
        },
    ]


def test_conversion_sin_cajas_devuelve_lista_vacia():
    assert convert_predictions_to_coco(7, [], []) == []


def test_conversion_rechaza_longitudes_distintas():
    with pytest.raises(ValueError, match="deben coincidir"):
        convert_predictions_to_coco(7, [[0, 0, 1, 1]], [0.5, 0.4])


def test_conversion_rechaza_caja_invertida():
    with pytest.raises(ValueError, match="esquina final"):
        convert_predictions_to_coco(7, [[50, 0, 10, 10]], [0.5])


# --- evaluate_coco (resultados conocidos) ---


def test_predicciones_identicas_a_la_verdad_dan_ap_1():
    """Sin errores, AP = 1. No hay embarcaciones large: AP_large = −1 (no definido)."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    coco_metrics = evaluate_coco(merged_ground_truth, make_perfect_predictions())
    assert coco_metrics["AP"] == pytest.approx(1.0)
    assert coco_metrics["AP50"] == pytest.approx(1.0)
    assert coco_metrics["AR100"] == pytest.approx(1.0)
    assert coco_metrics["AP_small"] == pytest.approx(1.0)  # el jetski (área 200 < 32²)
    assert coco_metrics["AP_medium"] == pytest.approx(1.0)  # el boat (32² ≤ 1600 < 96²)
    assert coco_metrics["AP_large"] == -1.0


def test_una_de_dos_embarcaciones_da_ap_51_de_101():
    """Solo se detecta el boat: precisión 1 hasta recall 0,5 y 0 después.

    COCO interpola en 101 puntos de recall (0, 0,01, …, 1): 51 puntos con
    precisión 1 → AP50 = 51/101 ≈ 0,505. AR100 = 1/2.
    """
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    coco_metrics = evaluate_coco(merged_ground_truth, [make_prediction(10, [10, 10, 40, 40], 0.9)])
    assert coco_metrics["AP50"] == pytest.approx(51 / 101)
    assert coco_metrics["AR100"] == pytest.approx(0.5)
    assert coco_metrics["AP_small"] == pytest.approx(0.0)  # el jetski no se detecta


def test_boya_marcada_como_barco_cuenta_como_falso_positivo():
    """Un FP con la confianza más alta: precisión 1/2 y 2/3 en los dos aciertos → AP50 = 2/3."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    buoy_prediction = make_prediction(10, [150, 50, 10, 10], 0.95)
    coco_metrics = evaluate_coco(
        merged_ground_truth, make_perfect_predictions() + [buoy_prediction]
    )
    assert coco_metrics["AP50"] == pytest.approx(2 / 3)


def test_falso_positivo_en_imagen_sin_embarcaciones_tambien_cuenta():
    """La imagen 20 no tiene barcos, pero se evalúa: su FP baja la AP igual que el de la boya."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    false_positive = make_prediction(20, [30, 30, 10, 10], 0.95)
    coco_metrics = evaluate_coco(
        merged_ground_truth, make_perfect_predictions() + [false_positive]
    )
    assert coco_metrics["AP50"] == pytest.approx(2 / 3)


def test_falso_positivo_con_la_confianza_mas_baja_no_baja_la_ap():
    """La AP depende del orden por confianza: un FP detrás de todos los aciertos no la cambia."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    false_positive = make_prediction(20, [30, 30, 10, 10], 0.01)
    coco_metrics = evaluate_coco(
        merged_ground_truth, make_perfect_predictions() + [false_positive]
    )
    assert coco_metrics["AP50"] == pytest.approx(1.0)


def test_evaluate_coco_sin_predicciones_da_error_claro():
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    with pytest.raises(ValueError, match="No hay predicciones"):
        evaluate_coco(merged_ground_truth, [])


# --- group_by_image y match_one_to_one ---


def test_group_by_image_conserva_el_orden():
    items = [{"image_id": 2, "n": "a"}, {"image_id": 1, "n": "b"}, {"image_id": 2, "n": "c"}]
    items_by_image = group_by_image(items)
    assert [item["n"] for item in items_by_image[2]] == ["a", "c"]
    assert [item["n"] for item in items_by_image[1]] == ["b"]


def test_match_one_to_one_devuelve_un_booleano_por_caja_verdadera():
    """Verdad: boat y jetski de la imagen 10. Solo se predice el jetski."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    true_boxes = group_by_image(merged_ground_truth["annotations"])[10]
    assert match_one_to_one(
        [make_prediction(10, [100, 20, 20, 10], 0.9)], true_boxes
    ) == [False, True]


def test_match_one_to_one_sin_predicciones_o_sin_verdad():
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    true_boxes = group_by_image(merged_ground_truth["annotations"])[10]
    assert match_one_to_one([], true_boxes) == [False, False]
    assert match_one_to_one([make_prediction(20, [0, 0, 5, 5], 0.9)], []) == []


# --- match_predictions_to_true_boxes (DET-04, experimento 2) ---
# Devuelve las parejas (índice de la predicción en la lista recibida, índice de la
# caja verdadera) con la misma regla que match_one_to_one.


def make_overlapping_boat_and_jetski():
    """Boat B = x 0..10 y jetski J = x 4..14, de 10 de alto (los del test de la regla)."""
    return [{"bbox": [0, 0, 10, 10]}, {"bbox": [4, 0, 10, 10]}]


def test_det04_parejas_con_el_indice_de_llegada():
    """DET-04a: la floja (0,3, índice 0) llega antes que la fuerte (0,9, índice 1).
    La fuerte va primero y toma J (mayor IoU); la floja se queda sin pareja. La
    pareja lleva el índice de la fuerte en la lista recibida: (1, 1)."""
    weak_prediction = make_prediction(1, [4, 0, 10, 10], 0.3)
    strong_prediction = make_prediction(1, [3, 0, 10, 10], 0.9)
    assert match_predictions_to_true_boxes(
        [weak_prediction, strong_prediction], make_overlapping_boat_and_jetski()) == [(1, 1)]


@pytest.mark.parametrize("box_height, expected_pairs", [
    (20, [(0, 0)]),    # IoU = 800 / 1600 = 0,5: en el límite, se empareja
    (19.6, []),        # IoU = 784 / 1600 = 0,49: justo por debajo, no
])
def test_det04_iou_en_el_limite(box_height, expected_pairs):
    """DET-04b: frontera de IoU 0,5 con la caja verdadera de 40 × 40."""
    true_boxes = [{"bbox": [10, 10, 40, 40]}]
    assert match_predictions_to_true_boxes(
        [make_prediction(10, [10, 10, 40, box_height], 0.9)], true_boxes) == expected_pairs


def test_det04_dos_predicciones_sobre_el_mismo_barco():
    """DET-04c: la de más confianza (índice 1) se lleva el barco aunque la otra
    coincida exactamente; uno a uno, la otra se queda sin pareja."""
    exact_but_weaker = make_prediction(10, [10, 10, 40, 40], 0.8)
    shifted_but_stronger = make_prediction(10, [12, 10, 40, 40], 0.9)
    assert match_predictions_to_true_boxes(
        [exact_but_weaker, shifted_but_stronger], [{"bbox": [10, 10, 40, 40]}]) == [(1, 0)]


def test_det04_sin_predicciones_o_sin_verdad():
    """DET-04d: sin predicciones o sin cajas verdaderas no hay parejas."""
    assert match_predictions_to_true_boxes([], [{"bbox": [0, 0, 5, 5]}]) == []
    assert match_predictions_to_true_boxes([make_prediction(1, [0, 0, 5, 5], 0.9)], []) == []


def test_det04_match_one_to_one_coincide_con_las_parejas():
    """DET-04e: match_one_to_one marca exactamente las cajas que salen en las parejas."""
    predictions = [make_prediction(1, [4, 0, 10, 10], 0.3), make_prediction(1, [3, 0, 10, 10], 0.9),
                   make_prediction(1, [0, 0, 10, 10], 0.5)]
    true_boxes = make_overlapping_boat_and_jetski()
    matched_box_indices = {box_index for _, box_index in
                           match_predictions_to_true_boxes(predictions, true_boxes)}
    assert match_one_to_one(predictions, true_boxes) == [
        box_index in matched_box_indices for box_index in range(len(true_boxes))]
    assert matched_box_indices == {0, 1}


# --- compute_recall_by_subcategory ---


def test_recall_perfecto_por_subcategoria():
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    recall_by_subcategory = compute_recall_by_subcategory(
        merged_ground_truth, make_perfect_predictions()
    )
    assert recall_by_subcategory == {
        "boat": {"n_true": 1, "n_detected": 1, "recall": 1.0},
        "jetski": {"n_true": 1, "n_detected": 1, "recall": 1.0},
    }


def test_recall_iou_justo_en_el_limite_cuenta():
    """Caja verdadera 40×40; predicción 40×20 dentro de ella: IoU = 800 / 1600 = 0,5 → cuenta."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    recall_by_subcategory = compute_recall_by_subcategory(
        merged_ground_truth, [make_prediction(10, [10, 10, 40, 20], 0.9)]
    )
    assert recall_by_subcategory["boat"]["n_detected"] == 1


def test_recall_iou_justo_por_debajo_del_limite_no_cuenta():
    """Predicción 40×19,6: IoU = 784 / 1600 = 0,49 → no cuenta."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    recall_by_subcategory = compute_recall_by_subcategory(
        merged_ground_truth, [make_prediction(10, [10, 10, 40, 19.6], 0.9)]
    )
    assert recall_by_subcategory["boat"]["n_detected"] == 0


def test_recall_uno_a_uno_dos_predicciones_sobre_el_mismo_barco_cuentan_una_vez():
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    duplicate_predictions = [
        make_prediction(10, [10, 10, 40, 40], 0.9),
        make_prediction(10, [11, 10, 40, 40], 0.8),
    ]
    recall_by_subcategory = compute_recall_by_subcategory(
        merged_ground_truth, duplicate_predictions
    )
    assert recall_by_subcategory["boat"] == {"n_true": 1, "n_detected": 1, "recall": 1.0}
    assert recall_by_subcategory["jetski"]["n_detected"] == 0


def test_recall_no_empareja_entre_imagenes_distintas():
    """Una caja en la imagen 20 con las coordenadas del boat de la imagen 10 no lo detecta."""
    merged_ground_truth, _ = merge_vessel_categories(make_small_ground_truth())
    recall_by_subcategory = compute_recall_by_subcategory(
        merged_ground_truth, [make_prediction(20, [10, 10, 40, 40], 0.9)]
    )
    assert recall_by_subcategory["boat"]["n_detected"] == 0


def test_recall_orden_por_confianza_y_mayor_iou():
    """Boat B = x 0..10 y jetski J = x 4..14 (ambos de 10 de alto), solapados.

    - P_fuerte (0,9) = x 3..13: IoU con B = 70/130 ≈ 0,54; con J = 90/110 ≈ 0,82.
    - P_floja (0,3) = x 4..14 (igual que J): IoU con J = 1; con B = 60/140 ≈ 0,43.

    Regla: P_fuerte va primero y elige J (mayor IoU); P_floja ya no tiene
    pareja (B queda por debajo de 0,5) → boat 0, jetski 1.
    Si se recorrieran en el orden de llegada (P_floja primero), o si P_fuerte
    tomara la primera caja válida (B) en vez de la de mayor IoU, saldría
    boat 1, jetski 1.
    """
    ground_truth = {
        "images": [{"id": 1, "file_name": "c.jpg", "width": 20, "height": 20}],
        "annotations": [
            {"id": 1, "image_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "category_id": 2},
            {"id": 2, "image_id": 1, "bbox": [4, 0, 10, 10], "area": 100, "category_id": 3},
        ],
        "categories": [{"id": 2, "name": "boat"}, {"id": 3, "name": "jetski"}],
    }
    merged_ground_truth, _ = merge_vessel_categories(ground_truth)
    weak_prediction = make_prediction(1, [4, 0, 10, 10], 0.3)
    strong_prediction = make_prediction(1, [3, 0, 10, 10], 0.9)
    recall_by_subcategory = compute_recall_by_subcategory(
        merged_ground_truth, [weak_prediction, strong_prediction]
    )  # la floja llega antes
    assert recall_by_subcategory["boat"]["n_detected"] == 0
    assert recall_by_subcategory["jetski"]["n_detected"] == 1


def test_recall_none_si_no_hay_verdad_de_esa_subcategoria():
    ground_truth = make_small_ground_truth()
    ground_truth["annotations"] = [
        annotation for annotation in ground_truth["annotations"] if annotation["category_id"] != 3
    ]
    merged_ground_truth, _ = merge_vessel_categories(ground_truth)
    recall_by_subcategory = compute_recall_by_subcategory(
        merged_ground_truth, make_perfect_predictions()
    )
    assert recall_by_subcategory["jetski"] == {"n_true": 0, "n_detected": 0, "recall": None}


# --- Recall por tamaño y precisión (DET-05, línea base con SAHI) ---


def make_sized_ground_truth():
    """Una imagen de 300 × 300 con tres boats: small (20 × 20, área 400), medium
    (40 × 40, área 1.600) y large (100 × 100, área 10.000); y una imagen sin barcos."""
    ground_truth = {
        "images": [{"id": 1, "file_name": "d.jpg", "width": 300, "height": 300},
                   {"id": 2, "file_name": "e.jpg", "width": 300, "height": 300}],
        "annotations": [
            {"id": 1, "image_id": 1, "bbox": [0, 0, 20, 20], "area": 400, "category_id": 2},
            {"id": 2, "image_id": 1, "bbox": [100, 0, 40, 40], "area": 1600, "category_id": 2},
            {"id": 3, "image_id": 1, "bbox": [0, 150, 100, 100], "area": 10000, "category_id": 2},
        ],
        "categories": [{"id": 2, "name": "boat"}],
    }
    return merge_vessel_categories(ground_truth)[0]


@pytest.mark.parametrize("area_px2, expected_sizes", [
    (0, ["small"]),
    (1023.99, ["small"]),
    (1024, ["small", "medium"]),     # 32²: en la frontera, en los dos (regla de COCOeval)
    (1024.01, ["medium"]),
    (9216, ["medium", "large"]),     # 96²
    (9216.01, ["large"]),
])
def test_det05_find_area_sizes_fronteras(area_px2, expected_sizes):
    """DET-05a: las fronteras 32² y 96², justo en el límite y justo después."""
    assert find_area_sizes(area_px2) == expected_sizes


@pytest.mark.parametrize("area_px2, expected_ap_medium", [(1024, 1.0), (1023, -1.0)])
def test_det05_la_frontera_coincide_con_cocoeval(area_px2, expected_ap_medium):
    """DET-05b: COCOeval cuenta un área de exactamente 32² también como medium (su
    AP_medium deja de ser −1, el valor de «no hay barcos de ese tamaño»). Así se
    comprueba que find_area_sizes copia la regla de pycocotools y no otra."""
    ground_truth = {
        "images": [{"id": 1, "file_name": "f.jpg", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "bbox": [10, 10, 32, 32], "area": area_px2,
                         "category_id": 2}],
        "categories": [{"id": 2, "name": "boat"}],
    }
    merged_ground_truth, _ = merge_vessel_categories(ground_truth)
    coco_metrics = evaluate_coco(merged_ground_truth, [make_prediction(1, [10, 10, 32, 32], 0.9)])
    assert coco_metrics["AP_medium"] == pytest.approx(expected_ap_medium)
    assert ("medium" in find_area_sizes(area_px2)) == (expected_ap_medium > 0)


def test_det05_recall_por_tamano():
    """DET-05c: se detectan el small y el large, no el medium → recall 1, 0 y 1."""
    predictions = [make_prediction(1, [0, 0, 20, 20], 0.9),
                   make_prediction(1, [0, 150, 100, 100], 0.8)]
    assert compute_recall_by_size(make_sized_ground_truth(), predictions) == {
        "small": {"n_true": 1, "n_detected": 1, "recall": 1.0},
        "medium": {"n_true": 1, "n_detected": 0, "recall": 0.0},
        "large": {"n_true": 1, "n_detected": 1, "recall": 1.0},
    }


@pytest.mark.parametrize("score, min_confidence, expected_detected", [
    (0.2, 0.001, 1),
    (0.2, 0.25, 0),
    (0.25, 0.25, 1),       # la del umbral entra
    (0.2499, 0.25, 0),     # justo por debajo, no
])
def test_det05_recall_por_tamano_con_umbral_de_confianza(score, min_confidence, expected_detected):
    """DET-05d: solo cuentan las predicciones con confianza ≥ min_confidence."""
    recall_by_size = compute_recall_by_size(
        make_sized_ground_truth(), [make_prediction(1, [100, 0, 40, 40], score)], min_confidence)
    assert recall_by_size["medium"]["n_detected"] == expected_detected


def test_det05_recall_por_tamano_none_sin_barcos_de_ese_tamano():
    """DET-05e: sin barcos small, su recall es None (no 0)."""
    ground_truth = make_sized_ground_truth()
    ground_truth["annotations"] = [annotation for annotation in ground_truth["annotations"]
                                   if annotation["area"] != 400]
    assert compute_recall_by_size(ground_truth, [])["small"] == {"n_true": 0, "n_detected": 0,
                                                                 "recall": None}


def test_det05_recall_caja_en_la_frontera_cuenta_en_los_dos_tamanos():
    """DET-05f: un barco de área 32² detectado suma en small y en medium."""
    ground_truth = make_sized_ground_truth()
    ground_truth["annotations"][0]["area"] = 1024
    recall_by_size = compute_recall_by_size(ground_truth, [make_prediction(1, [0, 0, 20, 20], 0.9)])
    assert recall_by_size["small"] == {"n_true": 1, "n_detected": 1, "recall": 1.0}
    assert recall_by_size["medium"] == {"n_true": 2, "n_detected": 1, "recall": 0.5}


def test_det05_scale_areas_to_network_input():
    """DET-05g: con imgsz 1280, una foto de 3840 × 2160 se reduce 3 veces (área / 9) y
    una vertical de 2160 × 3840 también (cuenta el lado largo, el alto). Las cajas y
    la verdad original no cambian."""
    ground_truth = {
        "images": [{"id": 1, "file_name": "g.jpg", "width": 3840, "height": 2160},
                   {"id": 2, "file_name": "h.jpg", "width": 2160, "height": 3840}],
        "annotations": [
            {"id": 1, "image_id": 1, "bbox": [0, 0, 96, 96], "area": 9216, "category_id": 1},
            {"id": 2, "image_id": 2, "bbox": [0, 0, 96, 96], "area": 9216, "category_id": 1},
        ],
        "categories": [{"id": 1, "name": "embarcacion"}],
    }
    original_ground_truth = copy.deepcopy(ground_truth)
    scaled_ground_truth = scale_areas_to_network_input(ground_truth, imgsz=1280)
    assert [annotation["area"] for annotation in scaled_ground_truth["annotations"]] == [
        pytest.approx(1024), pytest.approx(1024)]
    assert [annotation["bbox"] for annotation in scaled_ground_truth["annotations"]] == [
        [0, 0, 96, 96], [0, 0, 96, 96]]
    assert ground_truth == original_ground_truth


def test_det05_compute_precision():
    """DET-05h: con umbral 0,25 pasan tres: la exacta (acierto), una segunda caja sobre
    el mismo barco (uno a uno, falso positivo) y una en la imagen sin barcos (falso
    positivo); la de 0,1 no pasa → 1 de 3."""
    predictions = [make_prediction(1, [0, 0, 20, 20], 0.9),
                   make_prediction(1, [1, 0, 20, 20], 0.8),
                   make_prediction(2, [0, 0, 20, 20], 0.7),
                   make_prediction(1, [100, 0, 40, 40], 0.1)]
    assert compute_precision(make_sized_ground_truth(), predictions, min_confidence=0.25) == {
        "n_kept": 3, "n_matched": 1, "precision": pytest.approx(1 / 3)}


def test_det05_compute_precision_none_si_ninguna_pasa_el_umbral():
    """DET-05i: si ninguna predicción pasa el umbral, la precisión es None (no 0)."""
    assert compute_precision(make_sized_ground_truth(), [make_prediction(1, [0, 0, 20, 20], 0.1)],
                             min_confidence=0.25) == {"n_kept": 0, "n_matched": 0,
                                                      "precision": None}


def test_det05_select_ground_truth_images():
    """DET-05j: con la imagen 2 (sin barcos) queda solo ella y ninguna anotación; con
    la 1, sus tres barcos. La verdad recibida no cambia."""
    ground_truth = make_sized_ground_truth()
    original_ground_truth = copy.deepcopy(ground_truth)
    only_empty_image = select_ground_truth_images(ground_truth, [2])
    assert [image["id"] for image in only_empty_image["images"]] == [2]
    assert only_empty_image["annotations"] == []
    only_first_image = select_ground_truth_images(ground_truth, {1})
    assert [annotation["id"] for annotation in only_first_image["annotations"]] == [1, 2, 3]
    assert only_first_image["categories"] == ground_truth["categories"]
    assert ground_truth == original_ground_truth


def test_det05_select_ground_truth_images_rechaza_ids_desconocidos():
    """DET-05k: un id que no está en la verdad da ValueError."""
    with pytest.raises(ValueError, match="99"):
        select_ground_truth_images(make_sized_ground_truth(), [1, 99])


# --- Cajas de YOLO como Detection (I-13) -----------------------------------------------


def test_i13_convert_yolo_boxes_to_detections():
    """I-13: dos cajas de YOLO dan dos Detection con id {nombre}_yolo_{posición}, en el
    orden recibido, con sus coordenadas y confianzas."""
    detections = convert_yolo_boxes_to_detections(
        "3464.jpg", [[10.0, 20.0, 110.0, 70.0], [200.0, 300.0, 260.0, 330.0]], [0.9, 0.4])
    assert [detection.detection_id for detection in detections] == ["3464_yolo_000",
                                                                   "3464_yolo_001"]
    assert all(detection.frame_id == "3464.jpg" for detection in detections)
    first_detection = detections[0]
    assert (first_detection.left_px, first_detection.top_px, first_detection.right_px,
            first_detection.bottom_px) == (10.0, 20.0, 110.0, 70.0)
    assert [detection.confidence for detection in detections] == [0.9, 0.4]


def test_i13_convert_yolo_boxes_to_detections_sin_cajas():
    """I-13: una imagen sin detecciones da una lista vacía."""
    assert convert_yolo_boxes_to_detections("3464.jpg", [], []) == []


def test_i13_convert_yolo_boxes_to_detections_tamanos_distintos():
    """I-13: distinto número de cajas que de confianzas: ValueError."""
    with pytest.raises(ValueError):
        convert_yolo_boxes_to_detections("3464.jpg", [[10.0, 20.0, 110.0, 70.0]], [0.9, 0.4])
