# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la evaluación del experimento híbrido: HEV-01 a HEV-07.

HEV-07 (métricas por barco anotado, totales y por clase) sale de las respuestas
del autor del 13/12 (puntos 7 y 11) al diseño del experimento 2.
"""

from datetime import datetime, timezone

import numpy as np
import pytest

from tfg_uas_ais.correlation.correlate import NOTE_CLOSE_ALTERNATIVE
from tfg_uas_ais.datamodel import AISPosition, CorrelationResult, GeoDetection
from tfg_uas_ais.evaluation.hybrid_outcomes import (
    DETECTOR_FALSE_POSITIVE,
    FALSE_POSITIVE_CATEGORIES,
    HYBRID_OUTCOMES,
    OUTCOME_GROUPS,
    compute_paired_frame_bootstrap_difference,
    compute_ratio,
    count_hybrid_detection_outcomes,
    count_outcome_groups,
    count_vessel_outcomes,
    evaluate_ais_without_detection,
)
from tfg_uas_ais.evaluation.outcomes import OUTCOMES
from tfg_uas_ais.scenarios.generator import Vessel

IMAGE_TIMESTAMP_UTC = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
MMSI_1 = 224_000_001
MMSI_2 = 224_000_002
MMSI_3 = 224_000_003
MMSI_OUTSIDE = 225_000_001


def make_ais_position(mmsi):
    """Posición AIS; para la evaluación solo importa el MMSI."""
    return AISPosition(mmsi=mmsi, x_m=0.0, y_m=0.0, sigma_m=10.0, sog_mps=0.0, cog_deg=0.0,
                       ais_class="A", length_m=None, message_timestamp_utc=IMAGE_TIMESTAMP_UTC,
                       age_s=0.0, is_stale=False, is_extrapolated=False)


def make_result(category, detection_id=None, mmsi=None):
    """CorrelationResult válido de la categoría dada (como en test_evaluation_outcomes)."""
    is_pair = category in ("compatible", "ambigua")
    return CorrelationResult(
        category=category,
        detection=(GeoDetection(detection_id=detection_id, x_m=0.0, y_m=0.0, sigma_m=10.0)
                   if detection_id is not None else None),
        ais=make_ais_position(mmsi) if mmsi is not None else None,
        distance_m=1.0 if is_pair else None, normalized_cost=0.1 if is_pair else None,
        note=NOTE_CLOSE_ALTERNATIVE if category == "ambigua" else "")


def make_vessel(vessel_id, mmsi=None, ais_class=None):
    """Barco; para la evaluación solo importan su identidad, su MMSI y su clase."""
    return Vessel(vessel_id=vessel_id, x_m=0.0, y_m=0.0, sog_mps=0.0, cog_deg=0.0,
                  has_ais=mmsi is not None, mmsi=mmsi, ais_class=ais_class)


# --- HEV-01 a HEV-03: siete casos por detección ------------------------------------------


def test_hev01_falso_positivo_emparejado_compatible():
    """HEV-01: d_ok (barco con AIS, compatible con su MMSI), d_dark (barco sin AIS,
    detección sin AIS) y d_fp (falso positivo, compatible con MMSI_2)."""
    results = [make_result("compatible", "d_ok", MMSI_1), make_result("compatible", "d_fp", MMSI_2),
               make_result("deteccion_sin_ais", "d_dark")]
    outcome_counts, false_positive_counts, n_detections = count_hybrid_detection_outcomes(
        results, {"d_ok": MMSI_1, "d_dark": None}, {"d_fp"})
    assert HYBRID_OUTCOMES == OUTCOMES + (DETECTOR_FALSE_POSITIVE,)
    assert list(outcome_counts) == list(HYBRID_OUTCOMES)
    assert outcome_counts["compatible_right"] == 1
    assert outcome_counts["no_ais_right"] == 1
    assert outcome_counts[DETECTOR_FALSE_POSITIVE] == 1
    assert false_positive_counts == {"compatible": 1, "ambigua": 0, "deteccion_sin_ais": 0}
    assert list(false_positive_counts) == list(FALSE_POSITIVE_CATEGORIES)
    assert n_detections == 3 == sum(outcome_counts.values())


def test_hev02_falso_positivo_sin_ais_no_es_discrepancia_correcta():
    """HEV-02: un falso positivo como «detección sin AIS» no cuenta como discrepancia
    correcta (lo que pasaría si su MMSI verdadero se pusiera a None)."""
    outcome_counts, false_positive_counts, _ = count_hybrid_detection_outcomes(
        [make_result("deteccion_sin_ais", "d_fp")], {}, {"d_fp"})
    assert outcome_counts["no_ais_right"] == 0
    assert outcome_counts[DETECTOR_FALSE_POSITIVE] == 1
    assert false_positive_counts["deteccion_sin_ais"] == 1


@pytest.mark.parametrize("results, true_mmsi_by_detection, false_positive_ids", [
    ([make_result("deteccion_sin_ais", "d1")], {"d1": None}, {"d1"}),  # identidad y falso positivo
    ([], {}, {"d_fp"}),                                                 # falta el falso positivo
    ([make_result("deteccion_sin_ais", "d_x")], {}, set()),             # no está en ninguno
    ([make_result("deteccion_sin_ais", "d_fp"), make_result("deteccion_sin_ais", "d_fp")],
     {}, {"d_fp"}),                                                     # falso positivo repetido
])
def test_hev03_verdad_incoherente_lanza_error(results, true_mmsi_by_detection, false_positive_ids):
    """HEV-03: cada detección es o un barco con identidad o un falso positivo, y sale
    una sola vez en los resultados; si no, ValueError."""
    with pytest.raises(ValueError):
        count_hybrid_detection_outcomes(results, true_mmsi_by_detection, false_positive_ids)


def test_hev03_identidad_y_falso_positivo_a_la_vez_dice_cual():
    """HEV-03: si una detección tiene identidad y a la vez es falso positivo, el error lo dice."""
    with pytest.raises(ValueError, match="identidad y a la vez falso positivo"):
        count_hybrid_detection_outcomes([make_result("deteccion_sin_ais", "d1")], {"d1": None},
                                        {"d1"})


# --- HEV-04: AIS sin detección ------------------------------------------------------------


def test_hev04_ais_sin_deteccion():
    """HEV-04: MMSI_1 dentro y sin detectar, informado → acierto; MMSI_OUTSIDE fuera de
    la huella con el AIS dentro, informado → falso positivo «fuera»; MMSI_2 dentro y
    detectado pero emparejado con otro AIS, informado → falso positivo «detectado»;
    MMSI_3 dentro, sin detectar y no informado → perdido."""
    results = [make_result("ais_sin_deteccion", mmsi=MMSI_1),
               make_result("ais_sin_deteccion", mmsi=MMSI_OUTSIDE),
               make_result("ais_sin_deteccion", mmsi=MMSI_2),
               make_result("compatible", "d1", MMSI_OUTSIDE + 1)]
    evaluation = evaluate_ais_without_detection(
        results, inside_footprint_mmsis={MMSI_1, MMSI_2, MMSI_3}, detected_mmsis={MMSI_2})
    assert evaluation == {
        "n_reported": 3, "n_should_be_reported": 2, "true_positives": 1,
        "false_positives_outside_footprint": 1, "false_positives_detected": 1,
        "false_negatives": 1, "precision": 1 / 3, "recall": 1 / 2}


def test_hev04_sin_denominador_da_none():
    """HEV-04: sin informados la precisión es None; sin barcos que informar, la exhaustividad."""
    evaluation = evaluate_ais_without_detection([], inside_footprint_mmsis=set(),
                                                detected_mmsis=set())
    assert (evaluation["precision"], evaluation["recall"]) == (None, None)
    assert compute_ratio(0, 0) is None
    assert compute_ratio(1, 4) == 0.25


# --- HEV-05: tres grupos ----------------------------------------------------------------


@pytest.mark.parametrize("outcome, false_positive_category, expected_group", [
    ("compatible_right", None, "resolved"),
    ("no_ais_right", None, "resolved"),
    ("ambiguous_right", None, "review"),
    ("ambiguous_wrong", None, "review"),
    ("compatible_wrong", None, "silent_error"),
    ("no_ais_wrong", None, "silent_error"),
    (DETECTOR_FALSE_POSITIVE, "ambigua", "review"),
    (DETECTOR_FALSE_POSITIVE, "compatible", "silent_error"),
    (DETECTOR_FALSE_POSITIVE, "deteccion_sin_ais", "silent_error"),
])
def test_hev05_grupo_de_cada_caso(outcome, false_positive_category, expected_group):
    """HEV-05: grupos de la tabla del cap. 5 de la memoria, con los falsos positivos
    según la decisión del autor (13/12)."""
    outcome_counts = {each_outcome: 0 for each_outcome in HYBRID_OUTCOMES} | {outcome: 1}
    false_positive_counts = {category: 0 for category in FALSE_POSITIVE_CATEGORIES}
    if false_positive_category is not None:
        false_positive_counts[false_positive_category] = 1
    group_counts = count_outcome_groups(outcome_counts, false_positive_counts)
    assert list(group_counts) == list(OUTCOME_GROUPS)
    assert group_counts == {group: int(group == expected_group) for group in OUTCOME_GROUPS}


def test_hev05_falsos_positivos_que_no_cuadran_lanzan_error():
    """HEV-05: el desglose de los falsos positivos debe sumar su recuento."""
    outcome_counts = {outcome: 0 for outcome in HYBRID_OUTCOMES} | {DETECTOR_FALSE_POSITIVE: 2}
    with pytest.raises(ValueError):
        count_outcome_groups(outcome_counts, {"compatible": 1, "ambigua": 0,
                                              "deteccion_sin_ais": 0})


# --- HEV-06: bootstrap pareado por imagen ---------------------------------------------------


def test_hev06_brazos_identicos_dan_cero():
    """HEV-06: si los dos brazos son iguales, la diferencia es 0 en todos los remuestreos."""
    numerators, totals = [1, 2, 0, 3], [2, 3, 1, 4]
    assert compute_paired_frame_bootstrap_difference(
        numerators, totals, numerators, totals, rng=np.random.default_rng(0),
        n_resamples=200) == (0.0, 0.0)


def test_hev06_diferencia_conocida_y_reproducible():
    """HEV-06: brazo A siempre 1 y brazo B siempre 0 → [1, 1]; misma semilla, mismo intervalo."""
    totals = [2, 3, 1, 4]
    assert compute_paired_frame_bootstrap_difference(
        totals, totals, [0, 0, 0, 0], totals, rng=np.random.default_rng(0),
        n_resamples=200) == (1.0, 1.0)
    arguments = ([1, 2, 0, 3, 2], [2, 3, 1, 4, 2], [0, 2, 1, 1, 0], [2, 3, 1, 4, 3])
    first = compute_paired_frame_bootstrap_difference(*arguments, rng=np.random.default_rng(4),
                                                      n_resamples=500)
    second = compute_paired_frame_bootstrap_difference(*arguments, rng=np.random.default_rng(4),
                                                       n_resamples=500)
    assert first == second
    assert first[0] < first[1]


def test_hev06_remuestrea_por_imagen_los_dos_brazos_a_la_vez():
    """HEV-06: con el emparejamiento por imagen, una diferencia que es la misma en
    todas las imágenes (A = B + 1 de 4 en cada una) da un intervalo de anchura 0;
    sin emparejar, los remuestreos mezclarían imágenes y el intervalo se abriría."""
    numerators_b = [0, 1, 2, 3, 0, 1, 2, 3]
    numerators_a = [count + 1 for count in numerators_b]
    totals = [4] * 8
    low, high = compute_paired_frame_bootstrap_difference(
        numerators_a, totals, numerators_b, totals, rng=np.random.default_rng(1),
        n_resamples=300)
    assert (low, high) == pytest.approx((0.25, 0.25))


def test_hev06_proporcion_agregada_no_media_por_imagen():
    """HEV-06: brazo A con 1 de 1 en la imagen 0 y 0 de 9 en la 1; brazo B, 0. Con
    dos imágenes, la mitad de los remuestreos toman una de cada: A agregada =
    1 / 10 = 0,1 (la media de las proporciones daría 0,5). Con un intervalo del
    20 % (percentiles 40 a 60) los dos extremos caen en esos remuestreos."""
    low, high = compute_paired_frame_bootstrap_difference(
        [1, 0], [1, 9], [0, 0], [1, 9], rng=np.random.default_rng(2), n_resamples=2000,
        confidence_level=0.2)
    assert (low, high) == pytest.approx((0.1, 0.1))


def test_hev06_una_sola_imagen_dice_que_faltan_imagenes():
    """HEV-06: con una sola imagen el error lo dice (no lo deja a SciPy)."""
    with pytest.raises(ValueError, match="al menos 2 imágenes"):
        compute_paired_frame_bootstrap_difference([1], [2], [1], [2],
                                                  rng=np.random.default_rng(0), n_resamples=100)


@pytest.mark.parametrize("arguments", [
    ([1, 2], [2, 3], [1], [2]),          # longitudes distintas
    ([1], [2], [1], [2]),                # una sola imagen
    ([3, 1], [2, 3], [1, 1], [2, 3]),    # más aciertos que total
    ([0, 0], [0, 0], [0, 0], [1, 1]),    # brazo A sin ningún caso
])
def test_hev06_entradas_no_validas_lanzan_error(arguments):
    """HEV-06: mismas imágenes en los dos brazos (al menos 2), 0 ≤ recuento ≤ total y
    algún caso en cada brazo."""
    with pytest.raises(ValueError):
        compute_paired_frame_bootstrap_difference(*arguments, rng=np.random.default_rng(0),
                                                  n_resamples=100)


# --- HEV-07: métricas por barco anotado --------------------------------------------------


def test_hev07_metricas_por_barco_totales_y_por_clase():
    """HEV-07: barco 0 (A) acierto; barco 1 (B) ambigua con su MMSI (no es acierto);
    barco 2 (A) compatible con un MMSI ajeno; barco 3 (B) sin detectar; barco 4 (sin
    AIS) discrepancia correcta; barco 5 (sin AIS) emparejado con un AIS ajeno. El
    falso positivo d_fp no es de ningún barco."""
    vessels = [make_vessel(0, MMSI_1, "A"), make_vessel(1, MMSI_2, "B"),
               make_vessel(2, MMSI_3, "A"), make_vessel(3, MMSI_OUTSIDE, "B"),
               make_vessel(4), make_vessel(5)]
    results = [make_result("compatible", "d0", MMSI_1), make_result("ambigua", "d1", MMSI_2),
               make_result("compatible", "d2", MMSI_OUTSIDE),
               make_result("deteccion_sin_ais", "d4"),
               make_result("ambigua", "d5", MMSI_3), make_result("compatible", "d_fp", 1)]
    counts = count_vessel_outcomes(results, {"d0": 0, "d1": 1, "d2": 2, "d4": 4, "d5": 5}, vessels)
    # Pareja correcta (acierto + ambigua correcta): barcos 0 y 1, como en el experimento 1.
    assert counts == {
        "n_with_ais": 4, "n_compatible_right": 1, "n_pair_right": 2,
        "n_with_ais_class_a": 2, "n_compatible_right_class_a": 1, "n_pair_right_class_a": 1,
        "n_with_ais_class_b": 2, "n_compatible_right_class_b": 0, "n_pair_right_class_b": 1,
        "n_without_ais": 2, "n_no_ais_right": 1}


def test_hev07_dos_detecciones_del_mismo_barco_lanzan_error():
    """HEV-07: el emparejamiento por IoU es uno a uno: un barco no puede tener dos
    detecciones; si las tiene, ValueError."""
    results = [make_result("compatible", "d0", MMSI_1), make_result("deteccion_sin_ais", "d0b")]
    with pytest.raises(ValueError):
        count_vessel_outcomes(results, {"d0": 0, "d0b": 0}, [make_vessel(0, MMSI_1, "A")])
