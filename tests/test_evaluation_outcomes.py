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
    CASOS,
    count_detection_outcomes,
    true_mmsi_by_detection,
)
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

T = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

# MMSI de los casos (prefijo 224 de España).
A1 = 224000001
A2 = 224000002

# Verdad de los casos a mano: d0 es un barco con AIS (A1); d1, uno sin AIS.
CON_AIS = "d0"
SIN_AIS = "d1"
VERDAD = {CON_AIS: A1, SIN_AIS: None}


# --- Funciones auxiliares ----------------------------------------------------------


def det(det_id):
    """Crea una detección; la posición no influye en la evaluación."""
    return GeoDetection(detection_id=det_id, x_m=0.0, y_m=0.0, sigma_m=10.0)


def ais(mmsi):
    """Crea una posición AIS; solo importa el MMSI para la evaluación."""
    return AISPosition(
        mmsi=mmsi, x_m=0.0, y_m=0.0, sigma_m=10.0,
        sog_mps=0.0, cog_deg=0.0, ais_class="A", length_m=None,
        message_timestamp_utc=T, age_s=0.0, is_stale=False, is_extrapolated=False,
    )


def resultado(categoria, det_id=None, mmsi=None):
    """Crea un CorrelationResult válido de la categoría dada.

    En una pareja, distancia y coste se fijan (no influyen en la evaluación) y
    la ambigua lleva una nota, que es obligatoria.
    """
    detection = det(det_id) if det_id is not None else None
    ais_position = ais(mmsi) if mmsi is not None else None
    es_pareja = categoria in ("compatible", "ambigua")
    return CorrelationResult(
        category=categoria,
        detection=detection,
        ais=ais_position,
        distance_m=1.0 if es_pareja else None,
        normalized_cost=0.1 if es_pareja else None,
        note=NOTE_CLOSE_ALTERNATIVE if categoria == "ambigua" else "",
    )


def solo(caso, n=1):
    """Recuentos esperados: n en el caso dado y 0 en los demás."""
    return {c: (n if c == caso else 0) for c in CASOS}


# --- Un test por caso de la tabla -----------------------------------------------


@pytest.mark.parametrize("categoria, det_id, mmsi_elegido, caso", [
    ("compatible", CON_AIS, A1, "acierto"),
    ("ambigua", CON_AIS, A1, "ambigua_correcta"),
    ("ambigua", CON_AIS, A2, "ambigua_incorrecta"),  # barco con AIS, otro MMSI
    ("ambigua", SIN_AIS, A1, "ambigua_incorrecta"),  # barco sin AIS, cualquier MMSI
    ("compatible", CON_AIS, A2, "error_peligroso"),  # barco con AIS, otro MMSI
    ("compatible", SIN_AIS, A1, "error_peligroso"),  # barco sin AIS, cualquier MMSI
    ("deteccion_sin_ais", CON_AIS, None, "falsa_alarma"),
    ("deteccion_sin_ais", SIN_AIS, None, "discrepancia_correcta"),
])
def test_cada_caso_de_la_tabla(categoria, det_id, mmsi_elegido, caso):
    """Cada combinación (barco real, decisión del sistema) cae en su caso y solo en él."""
    verdad = {det_id: VERDAD[det_id]}
    recuentos, n = count_detection_outcomes([resultado(categoria, det_id, mmsi_elegido)], verdad)
    assert recuentos == solo(caso)
    assert n == 1


# --- Forma del resultado ------------------------------------------------------------


def test_seis_casos_siempre_presentes_y_en_orden():
    """Sin detecciones, los seis casos aparecen con 0, en el orden de CASOS."""
    recuentos, n = count_detection_outcomes([], {})
    assert list(recuentos) == list(CASOS)
    assert all(valor == 0 for valor in recuentos.values())
    assert n == 0


def test_ais_sin_deteccion_no_cuenta():
    """Un AIS sin detección no se evalúa: no suma en ningún caso."""
    resultados = [
        resultado("compatible", CON_AIS, A1),
        resultado("ais_sin_deteccion", mmsi=A2),
    ]
    recuentos, n = count_detection_outcomes(resultados, {CON_AIS: A1})
    assert recuentos == solo("acierto")
    assert n == 1


def test_varias_detecciones_suman_su_numero():
    """Con dos detecciones en casos distintos, cada una suma en el suyo."""
    resultados = [
        resultado("compatible", CON_AIS, A1),
        resultado("deteccion_sin_ais", SIN_AIS),
    ]
    recuentos, n = count_detection_outcomes(resultados, VERDAD)
    assert recuentos["acierto"] == 1
    assert recuentos["discrepancia_correcta"] == 1
    assert sum(recuentos.values()) == n == 2


# --- Comprobaciones de coherencia -----------------------------------------------


def test_deteccion_fuera_de_la_verdad():
    """Un det_id que no está en la verdad lanza ValueError."""
    with pytest.raises(ValueError, match="no está en la verdad"):
        count_detection_outcomes([resultado("deteccion_sin_ais", "d9")], VERDAD)


def test_deteccion_repetida():
    """Una detección que aparece dos veces lanza ValueError."""
    resultados = [
        resultado("compatible", CON_AIS, A1),
        resultado("deteccion_sin_ais", CON_AIS),
    ]
    with pytest.raises(ValueError, match="más de una vez"):
        count_detection_outcomes(resultados, {CON_AIS: A1})


def test_falta_una_deteccion():
    """Si falta una detección de la verdad en los resultados, lanza ValueError."""
    with pytest.raises(ValueError, match="faltan detecciones"):
        count_detection_outcomes([resultado("compatible", CON_AIS, A1)], VERDAD)


# --- Verdad de un escenario generado ----------------------------------------------

# Huella igual a la zona y detección segura: se detectan todos los barcos, así
# que hay detecciones de barcos con AIS y sin AIS (no depende de la semilla).
TODOS_VISIBLES = replace(
    ScenarioConfig(),
    footprint_east_extent_m=ScenarioConfig().zone_east_extent_m,
    footprint_north_extent_m=ScenarioConfig().zone_north_extent_m,
    detection_probability=1.0,
)


def test_true_mmsi_by_detection():
    """Cada detección recibe el MMSI de su barco real, o None si no lleva AIS."""
    escenario = generate_scenario(TODOS_VISIBLES, seed=0)
    verdad = true_mmsi_by_detection(escenario)
    assert set(verdad) == {d.detection_id for d in escenario.detections}
    for det_id, mmsi in verdad.items():
        assert mmsi == escenario.vessels[escenario.true_vessel_id_by_detection[det_id]].mmsi
    sin_ais = sum(1 for b in escenario.vessels if not b.has_ais)
    assert list(verdad.values()).count(None) == sin_ais > 0


# --- Cadena completa: generador → estimación AIS → correlación → recuento --------


def evaluar(config, semilla):
    """Ejecuta la cadena completa en modo normalizado y devuelve el recuento."""
    escenario = generate_scenario(config, semilla)
    posiciones = estimate_positions(escenario.ais_messages, config.image_timestamp_utc,
                                    AISConfig())
    resultados = correlate(escenario.detections, posiciones, escenario.footprint,
                           CorrelationConfig())
    recuentos, n = count_detection_outcomes(resultados, true_mmsi_by_detection(escenario))
    return escenario, recuentos, n


@pytest.mark.parametrize("retraso_s", [0.0, 60.0])
@pytest.mark.parametrize("semilla", range(5))
def test_cadena_completa_suma_el_numero_de_detecciones(semilla, retraso_s):
    """En un escenario generado, los seis casos suman el número de detecciones."""
    config = replace(ScenarioConfig(), ais_delay_s=retraso_s)
    escenario, recuentos, n = evaluar(config, semilla)
    assert n == len(escenario.detections) > 0
    assert sum(recuentos.values()) == n


@pytest.mark.parametrize("semilla", range(5))
def test_con_ais_obsoleto_no_hay_compatibles(semilla):
    """Con 60 s de retraso todos los AIS son obsoletos: ninguna pareja es compatible.

    La edad es 60 s + U[0, intervalo], mayor que max_age_s = 60 s, y la
    correlación marca como ambigua toda pareja con un AIS obsoleto.
    """
    config = replace(ScenarioConfig(), ais_delay_s=AISConfig().stale_after_s)
    _, recuentos, _ = evaluar(config, semilla)
    assert recuentos["acierto"] == 0
    assert recuentos["error_peligroso"] == 0
    # Sí hay parejas (todas ambiguas): el test no pasa por falta de parejas.
    assert recuentos["ambigua_correcta"] + recuentos["ambigua_incorrecta"] > 0
