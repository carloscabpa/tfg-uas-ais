# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la evaluación de la correlación frente a la verdad de identidades."""

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.correlation.correlate import (
    NOTE_CLOSE_ALTERNATIVE, CorrelationConfig, correlate)
from tfg_uas_ais.datamodel import AISPosition, CorrelationResult, GeoDetection
from tfg_uas_ais.evaluation.outcomes import (
    OUTCOMES,
    build_true_mmsi_by_detection,
    count_detection_outcomes,
)
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

IMAGE_TIMESTAMP_UTC = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

# MMSI de los casos (prefijo 224 de España).
MMSI_A1 = 224000001
MMSI_A2 = 224000002

# Verdad de los casos a mano: d0 es un barco con AIS (MMSI_A1); d1, uno sin AIS.
DETECTION_WITH_AIS = "d0"
DETECTION_WITHOUT_AIS = "d1"
TRUE_MMSI_BY_DETECTION = {DETECTION_WITH_AIS: MMSI_A1, DETECTION_WITHOUT_AIS: None}


# --- Funciones auxiliares ----------------------------------------------------------


def make_detection(detection_id):
    """Crea una detección; la posición no influye en la evaluación."""
    return GeoDetection(detection_id=detection_id, x_m=0.0, y_m=0.0, sigma_m=10.0)


def make_ais_position(mmsi):
    """Crea una posición AIS; solo importa el MMSI para la evaluación."""
    return AISPosition(
        mmsi=mmsi, x_m=0.0, y_m=0.0, sigma_m=10.0,
        sog_mps=0.0, cog_deg=0.0, ais_class="A", length_m=None,
        message_timestamp_utc=IMAGE_TIMESTAMP_UTC, age_s=0.0, is_stale=False,
        is_extrapolated=False,
    )


def make_result(category, detection_id=None, mmsi=None):
    """Crea un CorrelationResult válido de la categoría dada.

    En una pareja, distancia y coste se fijan (no influyen en la evaluación) y
    la ambigua lleva una nota, que es obligatoria.
    """
    detection = make_detection(detection_id) if detection_id is not None else None
    ais_position = make_ais_position(mmsi) if mmsi is not None else None
    is_pair = category in ("compatible", "ambigua")
    return CorrelationResult(
        category=category,
        detection=detection,
        ais=ais_position,
        distance_m=1.0 if is_pair else None,
        normalized_cost=0.1 if is_pair else None,
        note=NOTE_CLOSE_ALTERNATIVE if category == "ambigua" else "",
    )


def make_counts_with_only(outcome, count=1):
    """Recuentos esperados: count en el caso dado y 0 en los demás."""
    return {each_outcome: (count if each_outcome == outcome else 0) for each_outcome in OUTCOMES}


# --- Un test por caso de la tabla -----------------------------------------------


@pytest.mark.parametrize("category, detection_id, chosen_mmsi, expected_outcome", [
    ("compatible", DETECTION_WITH_AIS, MMSI_A1, "compatible_right"),
    ("ambigua", DETECTION_WITH_AIS, MMSI_A1, "ambiguous_right"),
    ("ambigua", DETECTION_WITH_AIS, MMSI_A2, "ambiguous_wrong"),  # barco con AIS, otro MMSI
    # barco sin AIS, cualquier MMSI
    ("ambigua", DETECTION_WITHOUT_AIS, MMSI_A1, "ambiguous_wrong"),
    ("compatible", DETECTION_WITH_AIS, MMSI_A2, "compatible_wrong"),  # barco con AIS, otro MMSI
    # barco sin AIS, cualquier MMSI
    ("compatible", DETECTION_WITHOUT_AIS, MMSI_A1, "compatible_wrong"),
    ("deteccion_sin_ais", DETECTION_WITH_AIS, None, "no_ais_wrong"),
    ("deteccion_sin_ais", DETECTION_WITHOUT_AIS, None, "no_ais_right"),
])
def test_cada_caso_de_la_tabla(category, detection_id, chosen_mmsi, expected_outcome):
    """Cada combinación (barco real, decisión del sistema) cae en su caso y solo en él."""
    true_mmsi_by_detection = {detection_id: TRUE_MMSI_BY_DETECTION[detection_id]}
    outcome_counts, n_detections = count_detection_outcomes(
        [make_result(category, detection_id, chosen_mmsi)], true_mmsi_by_detection)
    assert outcome_counts == make_counts_with_only(expected_outcome)
    assert n_detections == 1


# --- Forma del resultado ------------------------------------------------------------


def test_seis_casos_siempre_presentes_y_en_orden():
    """Sin detecciones, los seis casos aparecen con 0, en el orden de OUTCOMES."""
    outcome_counts, n_detections = count_detection_outcomes([], {})
    assert list(outcome_counts) == list(OUTCOMES)
    assert all(count == 0 for count in outcome_counts.values())
    assert n_detections == 0


def test_ais_sin_deteccion_no_cuenta():
    """Un AIS sin detección no se evalúa: no suma en ningún caso."""
    results = [
        make_result("compatible", DETECTION_WITH_AIS, MMSI_A1),
        make_result("ais_sin_deteccion", mmsi=MMSI_A2),
    ]
    outcome_counts, n_detections = count_detection_outcomes(
        results, {DETECTION_WITH_AIS: MMSI_A1})
    assert outcome_counts == make_counts_with_only("compatible_right")
    assert n_detections == 1


def test_varias_detecciones_suman_su_numero():
    """Con dos detecciones en casos distintos, cada una suma en el suyo."""
    results = [
        make_result("compatible", DETECTION_WITH_AIS, MMSI_A1),
        make_result("deteccion_sin_ais", DETECTION_WITHOUT_AIS),
    ]
    outcome_counts, n_detections = count_detection_outcomes(results, TRUE_MMSI_BY_DETECTION)
    assert outcome_counts["compatible_right"] == 1
    assert outcome_counts["no_ais_right"] == 1
    assert sum(outcome_counts.values()) == n_detections == 2


# --- Comprobaciones de coherencia -----------------------------------------------


def test_deteccion_fuera_de_la_verdad():
    """Un detection_id que no está en la verdad lanza ValueError."""
    with pytest.raises(ValueError, match="no está en la verdad"):
        count_detection_outcomes([make_result("deteccion_sin_ais", "d9")],
                                 TRUE_MMSI_BY_DETECTION)


def test_deteccion_repetida():
    """Una detección que aparece dos veces lanza ValueError."""
    results = [
        make_result("compatible", DETECTION_WITH_AIS, MMSI_A1),
        make_result("deteccion_sin_ais", DETECTION_WITH_AIS),
    ]
    with pytest.raises(ValueError, match="más de una vez"):
        count_detection_outcomes(results, {DETECTION_WITH_AIS: MMSI_A1})


def test_falta_una_deteccion():
    """Si falta una detección de la verdad en los resultados, lanza ValueError."""
    with pytest.raises(ValueError, match="faltan detecciones"):
        count_detection_outcomes([make_result("compatible", DETECTION_WITH_AIS, MMSI_A1)],
                                 TRUE_MMSI_BY_DETECTION)


# --- Verdad de un escenario generado ----------------------------------------------

# Huella igual a la zona y detección segura: se detectan todos los barcos, así
# que hay detecciones de barcos con AIS y sin AIS (no depende de la semilla).
ALL_VISIBLE_CONFIG = replace(
    ScenarioConfig(),
    footprint_east_extent_m=ScenarioConfig().zone_east_extent_m,
    footprint_north_extent_m=ScenarioConfig().zone_north_extent_m,
    detection_probability=1.0,
)


def test_build_true_mmsi_by_detection_da_el_mmsi_de_cada_barco():
    """Cada detección recibe el MMSI de su barco real, o None si no lleva AIS."""
    scenario = generate_scenario(ALL_VISIBLE_CONFIG, seed=0)
    true_mmsi_by_detection = build_true_mmsi_by_detection(scenario)
    assert (set(true_mmsi_by_detection)
            == {detection.detection_id for detection in scenario.detections})
    for detection_id, mmsi in true_mmsi_by_detection.items():
        true_vessel_id = scenario.true_vessel_id_by_detection[detection_id]
        assert mmsi == scenario.vessels[true_vessel_id].mmsi
    n_vessels_without_ais = sum(1 for vessel in scenario.vessels if not vessel.has_ais)
    assert list(true_mmsi_by_detection.values()).count(None) == n_vessels_without_ais > 0


# --- Verificación del núcleo simulado: generador → estimación AIS → correlación → recuento


def run_simulated_core(config, seed):
    """Ejecuta el núcleo simulado (generador → estimación AIS → correlación) en
    modo normalizado y devuelve el escenario, el recuento y el número de detecciones."""
    scenario = generate_scenario(config, seed)
    ais_positions = estimate_positions(scenario.ais_messages, config.image_timestamp_utc,
                                       AISConfig())
    results = correlate(scenario.detections, ais_positions, scenario.footprint,
                        CorrelationConfig())
    outcome_counts, n_detections = count_detection_outcomes(
        results, build_true_mmsi_by_detection(scenario))
    return scenario, outcome_counts, n_detections


@pytest.mark.parametrize("ais_delay_s", [0.0, 60.0])
@pytest.mark.parametrize("seed", range(5))
def test_nucleo_simulado_suma_el_numero_de_detecciones(seed, ais_delay_s):
    """En un escenario generado, los seis casos suman el número de detecciones."""
    config = replace(ScenarioConfig(), ais_delay_s=ais_delay_s)
    scenario, outcome_counts, n_detections = run_simulated_core(config, seed)
    assert n_detections == len(scenario.detections) > 0
    assert sum(outcome_counts.values()) == n_detections


@pytest.mark.parametrize("seed", range(5))
def test_con_ais_obsoleto_no_hay_compatibles(seed):
    """Con 60 s de retraso todos los AIS son obsoletos: ninguna pareja es compatible.

    La edad es 60 s + U[0, intervalo], mayor que stale_after_s = 60 s, y la
    correlación marca como ambigua toda pareja con un AIS obsoleto.
    """
    config = replace(ScenarioConfig(), ais_delay_s=AISConfig().stale_after_s)
    _, outcome_counts, _ = run_simulated_core(config, seed)
    assert outcome_counts["compatible_right"] == 0
    assert outcome_counts["compatible_wrong"] == 0
    # Sí hay parejas (todas ambiguas): el test no pasa por falta de parejas.
    assert outcome_counts["ambiguous_right"] + outcome_counts["ambiguous_wrong"] > 0
