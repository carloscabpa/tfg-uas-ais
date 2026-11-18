# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la evaluación COCO del detector (datos minúsculos hechos a mano, sin pesos ni red)."""

import copy

import pytest

from tfg_uas_ais.detection.coco_eval import (
    ID_EMBARCACION,
    agrupar_por_imagen,
    emparejar_uno_a_uno,
    evaluar_coco,
    fusionar_embarcaciones,
    ids_por_nombre,
    indice_de_clase,
    predicciones_a_coco,
    recall_por_subcategoria,
)


def verdad_mini():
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


def prediccion(image_id, bbox, score):
    """Una predicción en formato COCO (bbox = [x, y, ancho, alto])."""
    return {"image_id": image_id, "category_id": ID_EMBARCACION, "bbox": bbox, "score": score}


def predicciones_perfectas():
    """Una predicción idéntica a cada embarcación de la verdad."""
    return [
        prediccion(10, [10, 10, 40, 40], 0.9),
        prediccion(10, [100, 20, 20, 10], 0.8),
    ]


# --- fusionar_embarcaciones ---


def test_fusion_conserva_imagenes_y_solo_embarcaciones():
    """Quedan las dos imágenes; boat y jetski pasan a una sola categoría; la boya y el nadador se van."""
    fusionada, n_areas = fusionar_embarcaciones(verdad_mini())
    assert [imagen["id"] for imagen in fusionada["images"]] == [10, 20]
    assert [a["id"] for a in fusionada["annotations"]] == [1, 2]
    assert {a["category_id"] for a in fusionada["annotations"]} == {ID_EMBARCACION}
    assert [a["categoria_original"] for a in fusionada["annotations"]] == [2, 3]
    assert all(a["iscrowd"] == 0 for a in fusionada["annotations"])
    assert fusionada["categories"] == [{"id": ID_EMBARCACION, "name": "embarcacion"}]
    assert n_areas == 0


def test_fusion_no_modifica_la_verdad_original():
    verdad = verdad_mini()
    original = copy.deepcopy(verdad)
    fusionar_embarcaciones(verdad)
    assert verdad == original


def test_fusion_respeta_el_area_existente():
    """Si el campo area existe, se usa tal cual (es el que usa COCOeval), aunque no sea ancho × alto."""
    verdad = verdad_mini()
    verdad["annotations"][0]["area"] = 1500
    fusionada, n_areas = fusionar_embarcaciones(verdad)
    assert fusionada["annotations"][0]["area"] == 1500
    assert n_areas == 0


def test_fusion_calcula_el_area_que_falta_y_avisa():
    verdad = verdad_mini()
    del verdad["annotations"][1]["area"]  # jetski de 20 × 10
    with pytest.warns(UserWarning, match="sin 'area'"):
        fusionada, n_areas = fusionar_embarcaciones(verdad)
    assert fusionada["annotations"][1]["area"] == 200
    assert n_areas == 1


# --- ids_por_nombre e indice_de_clase ---


def test_ids_por_nombre_usa_el_id_del_json_y_no_la_posicion():
    assert ids_por_nombre(verdad_mini()) == {"a.jpg": 10, "b.jpg": 20}


def test_ids_por_nombre_rechaza_nombres_repetidos():
    verdad = verdad_mini()
    verdad["images"][1]["file_name"] = "a.jpg"
    with pytest.raises(ValueError, match="repetido"):
        ids_por_nombre(verdad)


def test_indice_de_clase():
    nombres = {0: "person", 8: "boat", 9: "traffic light"}
    assert indice_de_clase(nombres, "boat") == 8


@pytest.mark.parametrize("nombres", [{0: "person"}, {3: "boat", 8: "boat"}])
def test_indice_de_clase_falla_si_no_aparece_exactamente_una_vez(nombres):
    with pytest.raises(ValueError, match="aparece"):
        indice_de_clase(nombres, "boat")


# --- predicciones_a_coco ---


def test_conversion_xyxy_a_xywh():
    """[x1, y1, x2, y2] = [10, 20, 50, 80] → [x, y, ancho, alto] = [10, 20, 40, 60]."""
    resultado = predicciones_a_coco(7, [[10, 20, 50, 80], [0, 0, 1.5, 2.5]], [0.9, 0.1])
    assert resultado == [
        {"image_id": 7, "category_id": ID_EMBARCACION, "bbox": [10.0, 20.0, 40.0, 60.0], "score": 0.9},
        {"image_id": 7, "category_id": ID_EMBARCACION, "bbox": [0.0, 0.0, 1.5, 2.5], "score": 0.1},
    ]


def test_conversion_sin_cajas_devuelve_lista_vacia():
    assert predicciones_a_coco(7, [], []) == []


def test_conversion_rechaza_longitudes_distintas():
    with pytest.raises(ValueError, match="deben coincidir"):
        predicciones_a_coco(7, [[0, 0, 1, 1]], [0.5, 0.4])


def test_conversion_rechaza_caja_invertida():
    with pytest.raises(ValueError, match="esquina final"):
        predicciones_a_coco(7, [[50, 0, 10, 10]], [0.5])


# --- evaluar_coco (resultados conocidos) ---


def test_predicciones_identicas_a_la_verdad_dan_ap_1():
    """Sin errores, AP = 1. No hay embarcaciones large: AP_large = −1 (no definido)."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    metricas = evaluar_coco(verdad, predicciones_perfectas())
    assert metricas["AP"] == pytest.approx(1.0)
    assert metricas["AP50"] == pytest.approx(1.0)
    assert metricas["AR100"] == pytest.approx(1.0)
    assert metricas["AP_small"] == pytest.approx(1.0)  # el jetski (área 200 < 32²)
    assert metricas["AP_medium"] == pytest.approx(1.0)  # el boat (32² ≤ 1600 < 96²)
    assert metricas["AP_large"] == -1.0


def test_una_de_dos_embarcaciones_da_ap_51_de_101():
    """Solo se detecta el boat: precisión 1 hasta recall 0,5 y 0 después.

    COCO interpola en 101 puntos de recall (0, 0,01, …, 1): 51 puntos con
    precisión 1 → AP50 = 51/101 ≈ 0,505. AR100 = 1/2.
    """
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    metricas = evaluar_coco(verdad, [prediccion(10, [10, 10, 40, 40], 0.9)])
    assert metricas["AP50"] == pytest.approx(51 / 101)
    assert metricas["AR100"] == pytest.approx(0.5)
    assert metricas["AP_small"] == pytest.approx(0.0)  # el jetski no se detecta


def test_boya_marcada_como_barco_cuenta_como_falso_positivo():
    """Un FP con la confianza más alta: precisión 1/2 y 2/3 en los dos aciertos → AP50 = 2/3."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    boya = prediccion(10, [150, 50, 10, 10], 0.95)
    metricas = evaluar_coco(verdad, predicciones_perfectas() + [boya])
    assert metricas["AP50"] == pytest.approx(2 / 3)


def test_falso_positivo_en_imagen_sin_embarcaciones_tambien_cuenta():
    """La imagen 20 no tiene barcos, pero se evalúa: su FP baja la AP igual que el de la boya."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    falso = prediccion(20, [30, 30, 10, 10], 0.95)
    metricas = evaluar_coco(verdad, predicciones_perfectas() + [falso])
    assert metricas["AP50"] == pytest.approx(2 / 3)


def test_falso_positivo_con_la_confianza_mas_baja_no_baja_la_ap():
    """La AP depende del orden por confianza: un FP detrás de todos los aciertos no la cambia."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    falso = prediccion(20, [30, 30, 10, 10], 0.01)
    metricas = evaluar_coco(verdad, predicciones_perfectas() + [falso])
    assert metricas["AP50"] == pytest.approx(1.0)


def test_evaluar_sin_predicciones_da_error_claro():
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    with pytest.raises(ValueError, match="No hay predicciones"):
        evaluar_coco(verdad, [])


# --- agrupar_por_imagen y emparejar_uno_a_uno ---


def test_agrupar_por_imagen_conserva_el_orden():
    elementos = [{"image_id": 2, "n": "a"}, {"image_id": 1, "n": "b"}, {"image_id": 2, "n": "c"}]
    grupos = agrupar_por_imagen(elementos)
    assert [e["n"] for e in grupos[2]] == ["a", "c"]
    assert [e["n"] for e in grupos[1]] == ["b"]


def test_emparejar_devuelve_un_booleano_por_caja_verdadera():
    """Verdad: boat y jetski de la imagen 10. Solo se predice el jetski."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    cajas = agrupar_por_imagen(verdad["annotations"])[10]
    assert emparejar_uno_a_uno([prediccion(10, [100, 20, 20, 10], 0.9)], cajas) == [False, True]


def test_emparejar_sin_predicciones_o_sin_verdad():
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    cajas = agrupar_por_imagen(verdad["annotations"])[10]
    assert emparejar_uno_a_uno([], cajas) == [False, False]
    assert emparejar_uno_a_uno([prediccion(20, [0, 0, 5, 5], 0.9)], []) == []


# --- recall_por_subcategoria ---


def test_recall_perfecto_por_subcategoria():
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    recall = recall_por_subcategoria(verdad, predicciones_perfectas())
    assert recall == {
        "boat": {"n_verdad": 1, "n_detectadas": 1, "recall": 1.0},
        "jetski": {"n_verdad": 1, "n_detectadas": 1, "recall": 1.0},
    }


def test_recall_iou_justo_en_el_limite_cuenta():
    """Caja verdadera 40×40; predicción 40×20 dentro de ella: IoU = 800 / 1600 = 0,5 → cuenta."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    recall = recall_por_subcategoria(verdad, [prediccion(10, [10, 10, 40, 20], 0.9)])
    assert recall["boat"]["n_detectadas"] == 1


def test_recall_iou_justo_por_debajo_del_limite_no_cuenta():
    """Predicción 40×19,6: IoU = 784 / 1600 = 0,49 → no cuenta."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    recall = recall_por_subcategoria(verdad, [prediccion(10, [10, 10, 40, 19.6], 0.9)])
    assert recall["boat"]["n_detectadas"] == 0


def test_recall_uno_a_uno_dos_predicciones_sobre_el_mismo_barco_cuentan_una_vez():
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    repetidas = [prediccion(10, [10, 10, 40, 40], 0.9), prediccion(10, [11, 10, 40, 40], 0.8)]
    recall = recall_por_subcategoria(verdad, repetidas)
    assert recall["boat"] == {"n_verdad": 1, "n_detectadas": 1, "recall": 1.0}
    assert recall["jetski"]["n_detectadas"] == 0


def test_recall_no_empareja_entre_imagenes_distintas():
    """Una caja en la imagen 20 con las coordenadas del boat de la imagen 10 no lo detecta."""
    verdad, _ = fusionar_embarcaciones(verdad_mini())
    recall = recall_por_subcategoria(verdad, [prediccion(20, [10, 10, 40, 40], 0.9)])
    assert recall["boat"]["n_detectadas"] == 0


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
    verdad = {
        "images": [{"id": 1, "file_name": "c.jpg", "width": 20, "height": 20}],
        "annotations": [
            {"id": 1, "image_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "category_id": 2},
            {"id": 2, "image_id": 1, "bbox": [4, 0, 10, 10], "area": 100, "category_id": 3},
        ],
        "categories": [{"id": 2, "name": "boat"}, {"id": 3, "name": "jetski"}],
    }
    fusionada, _ = fusionar_embarcaciones(verdad)
    floja = prediccion(1, [4, 0, 10, 10], 0.3)
    fuerte = prediccion(1, [3, 0, 10, 10], 0.9)
    recall = recall_por_subcategoria(fusionada, [floja, fuerte])  # la floja llega antes
    assert recall["boat"]["n_detectadas"] == 0
    assert recall["jetski"]["n_detectadas"] == 1


def test_recall_none_si_no_hay_verdad_de_esa_subcategoria():
    verdad = verdad_mini()
    verdad["annotations"] = [a for a in verdad["annotations"] if a["category_id"] != 3]
    fusionada, _ = fusionar_embarcaciones(verdad)
    recall = recall_por_subcategoria(fusionada, predicciones_perfectas())
    assert recall["jetski"] == {"n_verdad": 0, "n_detectadas": 0, "recall": None}
