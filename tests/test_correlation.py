# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la correlación: cada paso por separado y los casos CP-01 a CP-18.

Los casos CP-01 a CP-18 los validó el autor el 16/11. Datos comunes a todos:

- Huella de 200 × 150 m centrada en el origen: x en [−100, 100], y en [−75, 75].
- «Duda combinada 10 m»: σ de la detección 6 m y σ del AIS 8 m, porque
  √(6² + 8²) = √100 = 10 exacto (sin errores de redondeo). Así el coste
  normalizado es la distancia dividida entre 10.
- Configuración por defecto: max_pair_cost 3,0 · ambiguity_margin 1,0 ·
  borderline_pair_cost 2,5.
- Las σ e ``is_stale`` se fijan a mano: aquí se prueba la correlación, no la
  estimación AIS.
"""

import math
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tfg_uas_ais.correlation.correlate import (
    NOTE_CLOSE_ALTERNATIVE,
    NOTE_NEAR_GATE,
    NOTE_NEAR_IMAGE_EDGE,
    NOTE_SEPARATOR,
    NOTE_STALE_AIS,
    NOTE_STALE_UNPAIRED_AIS,
    CorrelationConfig,
    assign_pairs,
    build_pair_notes,
    build_unpaired_ais_notes,
    compute_cost_matrix,
    correlate,
)
from tfg_uas_ais.datamodel import AISPosition, Footprint, GeoDetection

IMAGE_TIMESTAMP_UTC = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)  # instante de la imagen
FOOTPRINT = Footprint(east_extent_m=200.0, north_extent_m=150.0)
CONFIG = CorrelationConfig()

DETECTION_SIGMA_M = 6.0  # m, σ de la detección en la «duda combinada 10 m»
AIS_SIGMA_M = 8.0  # m, σ del AIS en la «duda combinada 10 m»

# MMSI de los casos (prefijo 224 de España).
MMSI_A1 = 224000001
MMSI_A2 = 224000002
MMSI_A3 = 224000003
MMSI_A4 = 224000004


# --- Funciones auxiliares ----------------------------------------------------------


def make_detection(detection_id, x_m, y_m, sigma_m):
    """Crea una detección en (x_m, y_m) con incertidumbre sigma_m."""
    return GeoDetection(detection_id=detection_id, x_m=x_m, y_m=y_m, sigma_m=sigma_m)


def make_ais_position(mmsi, x_m, y_m, sigma_m, age_s=5, is_stale=False):
    """Crea una posición AIS en (x_m, y_m) con incertidumbre sigma_m, edad e is_stale dados.

    Velocidad, rumbo, clase y eslora no influyen en la correlación: se fijan.
    """
    return AISPosition(
        mmsi=mmsi, x_m=x_m, y_m=y_m, sigma_m=sigma_m,
        sog_mps=0.0, cog_deg=0.0, ais_class="A", length_m=None,
        message_timestamp_utc=IMAGE_TIMESTAMP_UTC - timedelta(seconds=age_s), age_s=age_s,
        is_stale=is_stale, is_extrapolated=age_s > 0,
    )


def correlate_test_case(detections, ais_positions):
    """Llama a correlate con la huella y la configuración de los casos."""
    return correlate(detections, ais_positions, FOOTPRINT, CONFIG)


def compute_expected_cost(detection, ais_position):
    """Coste normalizado calculado aquí, aparte, para comprobar los datos del caso."""
    return (math.hypot(detection.x_m - ais_position.x_m, detection.y_m - ais_position.y_m)
            / math.sqrt(detection.sigma_m**2 + ais_position.sigma_m**2))


def summarize_unordered(results):
    """Cuenta los resultados como (categoría, detection_id o None, mmsi o None).

    Counter cuenta cuántas veces aparece cada elemento; comparar dos Counter
    es comparar los resultados sin que importe su orden, pero sí cuántos hay.
    """
    return Counter(
        (result.category,
         result.detection.detection_id if result.detection else None,
         result.ais.mmsi if result.ais else None)
        for result in results
    )


def find_result(results, detection_id=None, mmsi=None):
    """Devuelve el único resultado con esa detección y ese AIS (None = sin él)."""
    found_results = [
        result for result in results
        if (result.detection.detection_id if result.detection else None) == detection_id
        and (result.ais.mmsi if result.ais else None) == mmsi
    ]
    assert len(found_results) == 1, f"se esperaba un resultado ({detection_id}, {mmsi})"
    return found_results[0]


def split_note_reasons(note):
    """Motivos de una nota, como conjunto: la separa por NOTE_SEPARATOR.

    Las notas no llevan detalles (las alternativas, con su coste, están en
    ``candidates``), así que cada trozo es un motivo completo. Una nota vacía
    no tiene motivos.
    """
    if not note:
        return set()
    return set(note.split(NOTE_SEPARATOR))


def list_candidate_ids(result):
    """Identificadores de los candidatos, en su orden: detection_id o mmsi."""
    return [candidate.detection.detection_id if candidate.detection else candidate.ais.mmsi
            for candidate in result.candidates]


# --- Paso 1: matriz de costes --------------------------------------------------------


def test_compute_cost_matrix_valores_y_orden():
    """Fila i = detección i, columna j = AIS j; con duda 10, coste = distancia / 10.

    Se usan 2 detecciones y 3 AIS (matriz no cuadrada) para que una matriz
    traspuesta o con filas y columnas cambiadas no pase el test.
    """
    detections = [make_detection("D1", 0, 0, DETECTION_SIGMA_M),
                  make_detection("D2", 10, 0, DETECTION_SIGMA_M)]
    ais_positions = [make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M),
                     make_ais_position(MMSI_A2, 30, 40, AIS_SIGMA_M),
                     make_ais_position(224000003, 10, 0, AIS_SIGMA_M)]

    costs = compute_cost_matrix(detections, ais_positions)

    expected_costs = np.array([
        [0.0, 5.0, 1.0],                     # D1: 0 m, 50 m (30-40-50), 10 m
        [1.0, math.sqrt(20**2 + 40**2) / 10, 0.0],  # D2: 10 m, ≈44,7 m, 0 m
    ])
    assert costs.shape == (2, 3)
    np.testing.assert_allclose(costs, expected_costs)


def test_compute_cost_matrix_combina_las_sigmas_en_cuadratura():
    """σ_det 3 y σ_ais 4 dan una duda de 5 (no 7, la suma, ni 3 o 4 por separado).

    A 10 m de distancia el coste debe ser 10 / 5 = 2,0.
    """
    costs = compute_cost_matrix([make_detection("D1", 0, 0, 3)],
                                [make_ais_position(MMSI_A1, 6, 8, 4)])  # 6-8-10
    assert costs[0, 0] == pytest.approx(2.0)


@pytest.mark.parametrize("n_detections, n_ais", [(0, 2), (2, 0), (0, 0)])
def test_compute_cost_matrix_listas_vacias(n_detections, n_ais):
    """Con una lista vacía, la matriz conserva su forma (n, m) con 0 filas o columnas."""
    detections = [make_detection(f"D{detection_index}", 10 * detection_index, 0,
                                 DETECTION_SIGMA_M)
                  for detection_index in range(n_detections)]
    ais_positions = [make_ais_position(MMSI_A1 + ais_index, 10 * ais_index, 0, AIS_SIGMA_M)
                     for ais_index in range(n_ais)]
    assert compute_cost_matrix(detections, ais_positions).shape == (n_detections, n_ais)


def test_compute_cost_matrix_escala_fija_ignora_las_sigmas():
    """Con fixed_scale_m = 10, a 10 m el coste es 1,0 (con σ 3 y 4 sería 2,0)."""
    detections = [make_detection("D1", 0, 0, 3)]
    ais_positions = [make_ais_position(MMSI_A1, 6, 8, 4)]  # 6-8-10
    assert compute_cost_matrix(detections, ais_positions)[0, 0] == pytest.approx(2.0)
    assert (compute_cost_matrix(detections, ais_positions, fixed_scale_m=10.0)[0, 0]
            == pytest.approx(1.0))


def test_compute_cost_matrix_acepta_tuplas():
    """estimate_positions devuelve una tupla: compute_cost_matrix debe aceptarla como una lista."""
    costs = compute_cost_matrix((make_detection("D1", 0, 0, DETECTION_SIGMA_M),),
                                (make_ais_position(MMSI_A1, 10, 0, AIS_SIGMA_M),))
    assert costs[0, 0] == pytest.approx(1.0)


# --- Paso 2: reparto con barrera -----------------------------------------------------
MAX_PAIR_COST = CONFIG.max_pair_cost  # 3,0


@pytest.mark.parametrize("pair_cost, expected_pairs", [
    (0.5, [(0, 0)]),   # dentro de la barrera
    (3.0, [(0, 0)]),   # justo en la barrera: válido (solo se excluye c > max_pair_cost)
    (3.01, []),        # justo fuera: la pareja forzada se deshace
    (7.1, []),         # muy fuera (como CP-02)
])
def test_assign_pairs_un_par(pair_cost, expected_pairs):
    """Con un solo par, se empareja si y solo si c <= max_pair_cost."""
    assert assign_pairs(np.array([[pair_cost]]), MAX_PAIR_COST) == expected_pairs


def test_assign_pairs_reparto_global_no_voraz():
    """Matriz de CP-03: el par más barato (0,0) no entra en el reparto óptimo.

    Un reparto voraz cogería (0,0) con coste 1,0 y dejaría la fila 1 sin
    pareja válida (3,2 > 3). El óptimo es (0,1) + (1,0), con coste 2,3.
    """
    costs = np.array([[1.0, 1.2],
                      [1.1, 3.2]])
    assert assign_pairs(costs, MAX_PAIR_COST) == [(0, 1), (1, 0)]


def test_assign_pairs_maximiza_primero_las_parejas_validas():
    """Dos parejas válidas valen más que una sola más barata.

    Con los costes tal cual, la diagonal suma 4,0 y la cruzada 5,8: SciPy
    elegiría la diagonal, y al deshacer (1,1) (4,0 > 3) quedaría una sola
    pareja. Con el coste prohibido, la diagonal pasa a costar 1e6 y gana la
    cruzada, con dos parejas válidas. Este test falla si se le pasan a SciPy
    los costes sin el coste prohibido.
    """
    costs = np.array([[0.0, 2.9],
                      [2.9, 4.0]])
    assert assign_pairs(costs, MAX_PAIR_COST) == [(0, 1), (1, 0)]


def test_assign_pairs_ninguna_pareja_valida():
    """Si todos los pares están fuera de la barrera, no hay ninguna pareja."""
    costs = np.array([[5.0, 6.0],
                      [7.0, 8.0]])
    assert assign_pairs(costs, MAX_PAIR_COST) == []


@pytest.mark.parametrize("costs, expected_pairs", [
    (np.array([[5.0, 0.5, 2.0]]), [(0, 1)]),        # 1 detección, 3 AIS
    (np.array([[5.0], [0.5], [2.0]]), [(1, 0)]),    # 3 detecciones, 1 AIS
])
def test_assign_pairs_matriz_no_cuadrada(costs, expected_pairs):
    """Con más AIS que detecciones (o al revés) se elige el par más barato."""
    assert assign_pairs(costs, MAX_PAIR_COST) == expected_pairs


@pytest.mark.parametrize("shape", [(0, 2), (2, 0), (0, 0)])
def test_assign_pairs_matriz_vacia(shape):
    """Sin detecciones o sin AIS, no hay parejas (y no se lanza ningún error)."""
    assert assign_pairs(np.zeros(shape), MAX_PAIR_COST) == []


def test_assign_pairs_devuelve_enteros_de_python_ordenados_por_fila():
    """Las parejas son tuplas de int (no enteros de NumPy), ordenadas por fila."""
    costs = np.array([[9.0, 0.1, 9.0],
                      [0.2, 9.0, 9.0],
                      [9.0, 9.0, 0.3]])
    pairs = assign_pairs(costs, MAX_PAIR_COST)
    assert pairs == [(0, 1), (1, 0), (2, 2)]
    assert all(type(detection_index) is int and type(ais_index) is int
               for detection_index, ais_index in pairs)


# --- Paso 3: criterio de ambigüedad de una pareja ------------------------------------
# Las matrices de coste se escriben a mano: aquí solo importa el criterio.


def make_ais_list(count, stale_index=None):
    """count posiciones AIS (columnas de la matriz); la de índice stale_index tiene is_stale."""
    return [make_ais_position(MMSI_A1 + ais_index, 0, 0, AIS_SIGMA_M,
                              is_stale=(ais_index == stale_index))
            for ais_index in range(count)]


def compute_pair_notes_for(costs, detection_index=0, ais_index=0, config=CONFIG,
                           stale_index=None):
    """Llama a build_pair_notes con una matriz escrita a mano."""
    costs = np.array(costs)
    return build_pair_notes(detection_index, ais_index, costs,
                            make_ais_list(costs.shape[1], stale_index), config)


def test_build_pair_notes_sin_motivos():
    """Pareja barata y alternativa claramente peor (1,5 más): compatible."""
    assert compute_pair_notes_for([[0.5, 2.0]]) == []


def test_build_pair_notes_la_propia_pareja_no_es_alternativa():
    """Con un solo par no hay alternativas (si contase, 0,5 − 0,5 = 0 < 1 sería ambigua)."""
    assert compute_pair_notes_for([[0.5]]) == []


@pytest.mark.parametrize("costs, detection_index, ais_index, expected_notes", [
    ([[1.0, 1.6]], 0, 0, [NOTE_CLOSE_ALTERNATIVE]),             # otro AIS para la detección
    ([[1.0], [1.6]], 0, 0, [NOTE_CLOSE_ALTERNATIVE]),           # otra detección para el AIS
    ([[2.0, 0.5]], 0, 0, [NOTE_CLOSE_ALTERNATIVE]),             # alternativa más barata (CP-18)
    ([[0.5, 1.5]], 0, 0, []),                                   # diferencia = margen: no cuenta
    ([[2.4, 3.0]], 0, 0, [NOTE_CLOSE_ALTERNATIVE]),             # alternativa justo en la barrera
    ([[2.4, 3.1]], 0, 0, []),                                   # alternativa fuera de la barrera
    ([[1.0, 1.2], [1.1, 3.2]], 0, 1, [NOTE_CLOSE_ALTERNATIVE]),  # CP-03: D1–A2, alternativa A1
    ([[1.0, 1.2], [1.1, 3.2]], 1, 0, [NOTE_CLOSE_ALTERNATIVE]),  # CP-03: D2–A1, alternativa D1
    ([[0.5, 9.0], [9.0, 0.6]], 0, 0, []),                       # 0,6 está en otra fila y columna
], ids=["otro_ais", "otra_deteccion", "mas_barata", "diferencia_igual_a_delta",
        "alternativa_en_la_barrera", "alternativa_fuera_de_barrera",
        "cp03_d1_a2", "cp03_d2_a1", "solo_su_fila_y_columna"])
def test_build_pair_notes_alternativa(costs, detection_index, ais_index, expected_notes):
    """Cuentan las alternativas de su fila y su columna, dentro de la barrera, con c₂ − c₁ < 1."""
    assert compute_pair_notes_for(costs, detection_index, ais_index) == expected_notes


@pytest.mark.parametrize("pair_cost, expected_notes", [
    (2.5, []),                 # igual a borderline_pair_cost: no basta (c₁ > 2,5)
    (2.7, [NOTE_NEAR_GATE]),   # como CP-05
    (3.0, [NOTE_NEAR_GATE]),   # en la propia barrera (como CP-14)
])
def test_build_pair_notes_cerca_de_la_barrera(pair_cost, expected_notes):
    """Una pareja con c₁ > borderline_pair_cost (2,5) es ambigua: está cerca de la barrera."""
    assert compute_pair_notes_for([[pair_cost]]) == expected_notes


def test_build_pair_notes_ais_obsoleto():
    """Una pareja barata con AIS obsoleto (is_stale) es ambigua (como CP-06)."""
    assert compute_pair_notes_for([[0.5]], stale_index=0) == [NOTE_STALE_AIS]


def test_build_pair_notes_solo_mira_su_propio_ais():
    """Que otro AIS (columna 1, no emparejado aquí) sea obsoleto no afecta a la pareja."""
    assert compute_pair_notes_for([[0.5, 9.0]], stale_index=1) == []


def test_build_pair_notes_varios_motivos_en_orden():
    """Si se cumplen los tres criterios, salen los tres en orden: alternativa, barrera, obsoleto."""
    assert compute_pair_notes_for([[2.7, 3.0]], stale_index=0) == [
        NOTE_CLOSE_ALTERNATIVE, NOTE_NEAR_GATE, NOTE_STALE_AIS]


@pytest.mark.parametrize("costs, expected_notes", [
    ([[1.0, 1.0]], []),                         # empate: 0 < 0 es falso
    ([[1.0, 0.5]], [NOTE_CLOSE_ALTERNATIVE]),   # más barata: −0,5 < 0 (regla con signo)
])
def test_build_pair_notes_ambiguity_margin_cero(costs, expected_notes):
    """Con ambiguity_margin = 0 solo cuentan las alternativas estrictamente más baratas."""
    assert compute_pair_notes_for(costs, config=replace(CONFIG, ambiguity_margin=0.0)) == (
        expected_notes)


def test_build_pair_notes_borderline_pair_cost_igual_a_max_pair_cost():
    """Con borderline_pair_cost = max_pair_cost el criterio de barrera queda desactivado.

    (c₁ ≤ max_pair_cost siempre.)
    """
    assert compute_pair_notes_for([[3.0]], config=replace(CONFIG, borderline_pair_cost=3.0)) == []


# --- Paso 4: notas de un AIS sin pareja ----------------------------------------------
# Huella de los casos: x en [−100, 100], y en [−75, 75].


@pytest.mark.parametrize("x_m, y_m, sigma_m, is_stale, expected_notes", [
    (0, 0, 8, False, []),                                 # centro, reciente (como CP-08)
    (0, 0, 8, True, [NOTE_STALE_UNPAIRED_AIS]),           # centro, obsoleto
    (95, 0, 20, False, [NOTE_NEAR_IMAGE_EDGE]),           # 5 m al borde < σ 20 (CP-11 b)
    (92, 0, 8, False, []),                                # σ = distancia (8 m): solo toca
    (92, 0, 8.5, False, [NOTE_NEAR_IMAGE_EDGE]),          # σ apenas mayor que la distancia
    (0, 70, 8, False, [NOTE_NEAR_IMAGE_EDGE]),            # cerca del borde de arriba: 5 m < 8
    (100, 0, 8, False, [NOTE_NEAR_IMAGE_EDGE]),           # centro sobre el borde: distancia 0
    (0, 0, 130, True, [NOTE_STALE_UNPAIRED_AIS, NOTE_NEAR_IMAGE_EDGE]),  # CP-10: los dos
], ids=["reciente_en_el_centro", "obsoleto", "cerca_del_borde", "sigma_igual_a_distancia",
        "sigma_mayor_que_distancia", "cerca_del_borde_norte", "sobre_el_borde", "cp10"])
def test_build_unpaired_ais_notes_obsoleto_y_borde(x_m, y_m, sigma_m, is_stale, expected_notes):
    """Nota de obsoleto si tiene is_stale; nota de borde si σ > distancia al borde."""
    ais_position = make_ais_position(MMSI_A1, x_m, y_m, sigma_m, is_stale=is_stale)
    assert build_unpaired_ais_notes(ais_position, FOOTPRINT) == expected_notes


def test_build_unpaired_ais_notes_centro_fuera():
    """Un AIS con el centro fuera no debe llegar aquí: se lanza ValueError."""
    with pytest.raises(ValueError):
        build_unpaired_ais_notes(make_ais_position(MMSI_A1, 105, 0, 20), FOOTPRINT)


# --- Paso 5: correlate (lo que no cubren los casos CP) -------------------------------


def summarize_in_order(results):
    """Lista (no Counter) de (categoría, detection_id, mmsi): aquí sí importa el orden."""
    return [(result.category,
             result.detection.detection_id if result.detection else None,
             result.ais.mmsi if result.ais else None) for result in results]


def test_correlate_orden_de_salida():
    """Parejas por detection_id, luego detecciones sin AIS por detection_id, luego AIS por MMSI.

    La entrada llega desordenada y las parejas se cruzan (D1–A3, D3–A1) para
    que ordenar por MMSI en lugar de por detection_id no pase el test. Todos
    los puntos están a más de 30 m de los demás salvo sus parejas (a 5 m).
    """
    detections = [make_detection("D4", 0, -60, DETECTION_SIGMA_M),
                  make_detection("D2", 60, 0, DETECTION_SIGMA_M),
                  make_detection("D3", -60, 0, DETECTION_SIGMA_M),
                  make_detection("D1", 0, 0, DETECTION_SIGMA_M)]
    ais_positions = [make_ais_position(MMSI_A4, 60, 60, AIS_SIGMA_M),
                     make_ais_position(MMSI_A2, -60, 60, AIS_SIGMA_M),
                     make_ais_position(MMSI_A1, -55, 0, AIS_SIGMA_M),
                     make_ais_position(MMSI_A3, 5, 0, AIS_SIGMA_M)]

    assert summarize_in_order(correlate_test_case(detections, ais_positions)) == [
        ("compatible", "D1", MMSI_A3),
        ("compatible", "D3", MMSI_A1),
        ("deteccion_sin_ais", "D2", None),
        ("deteccion_sin_ais", "D4", None),
        ("ais_sin_deteccion", None, MMSI_A2),
        ("ais_sin_deteccion", None, MMSI_A4),
    ]


def test_correlate_candidatos_ordenados_por_coste():
    """candidates va de menor a mayor coste, no por MMSI.

    D(0,0) se empareja con A1(10,0) (1,0). Las alternativas son A3(−18,0)
    con 1,8 y A2(0,25) con 2,5: deben salir A3 y luego A2, aunque A2 < A3.
    """
    results = correlate_test_case([make_detection("D1", 0, 0, DETECTION_SIGMA_M)],
                                  [make_ais_position(MMSI_A1, 10, 0, AIS_SIGMA_M),
                                   make_ais_position(MMSI_A2, 0, 25, AIS_SIGMA_M),
                                   make_ais_position(MMSI_A3, -18, 0, AIS_SIGMA_M)])
    pair_result = find_result(results, "D1", MMSI_A1)
    assert list_candidate_ids(pair_result) == [MMSI_A3, MMSI_A2]
    assert ([candidate.normalized_cost for candidate in pair_result.candidates]
            == pytest.approx([1.8, 2.5]))


def test_correlate_varias_notas_unidas_con_separador():
    """Una pareja con dos motivos los une con NOTE_SEPARATOR, en orden."""
    results = correlate_test_case(
        [make_detection("D1", 0, 0, DETECTION_SIGMA_M)],
        [make_ais_position(MMSI_A1, 27, 0, AIS_SIGMA_M, age_s=90, is_stale=True)])
    assert results[0].note == NOTE_NEAR_GATE + NOTE_SEPARATOR + NOTE_STALE_AIS


def test_correlate_deteccion_sin_pareja_con_candidato():
    """Dos detecciones cerca de un solo AIS: la que queda sin pareja lo lleva en candidates.

    D1(0,0)–A1(2,0) cuesta 0,2 y D2(12,0)–A1 cuesta 1,0. A1 se empareja con
    D1; D2 queda sin AIS, con A1 como candidato (emparejado con otra).
    """
    results = correlate_test_case([make_detection("D1", 0, 0, DETECTION_SIGMA_M),
                                   make_detection("D2", 12, 0, DETECTION_SIGMA_M)],
                                  [make_ais_position(MMSI_A1, 2, 0, AIS_SIGMA_M)])
    assert summarize_unordered(results) == Counter([
        ("ambigua", "D1", MMSI_A1),          # D2 es una alternativa cercana (1,0 − 0,2 < 1)
        ("deteccion_sin_ais", "D2", None),
    ])
    unpaired_result = find_result(results, "D2", None)
    assert list_candidate_ids(unpaired_result) == [MMSI_A1]
    assert unpaired_result.note == ""


def test_correlate_empate_no_depende_del_orden_de_entrada():
    """Dos detecciones exactamente a la misma distancia de un AIS (empate de coste).

    SciPy desempata por la posición en la matriz; como correlate ordena la
    entrada, el resultado es el mismo sea cual sea el orden de las listas.
    """
    detection_d1 = make_detection("D1", -5, 0, DETECTION_SIGMA_M)
    detection_d2 = make_detection("D2", 5, 0, DETECTION_SIGMA_M)
    ais_a1 = make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M)
    assert (summarize_in_order(correlate_test_case([detection_d1, detection_d2], [ais_a1]))
            == summarize_in_order(correlate_test_case([detection_d2, detection_d1], [ais_a1])))


@pytest.mark.parametrize("detections, ais_positions, error_pattern", [
    ([make_detection("D1", 0, 0, DETECTION_SIGMA_M),
      make_detection("D1", 50, 0, DETECTION_SIGMA_M)], [], r"detection_id.*'D1'"),
    ([], [make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M),
          make_ais_position(MMSI_A1, 50, 0, AIS_SIGMA_M)], rf"mmsi.*{MMSI_A1}"),
], ids=["detection_id", "mmsi"])
def test_correlate_repetidos_dice_cual(detections, ais_positions, error_pattern):
    """El mensaje de error nombra el campo y el valor repetido."""
    with pytest.raises(ValueError, match=error_pattern):
        correlate_test_case(detections, ais_positions)


def test_correlate_umbral_fijo_excluye_ais_obsoleto_lejano():
    """Modo de umbral fijo (subpaso e): un AIS obsoleto con σ grande a 40 m.

    D(0,0) σ6 y A(40,0) σ50, 240 s, obsoleto (is_stale).
    - Coste normalizado: 40 / √(6² + 50²) ≈ 0,79 → pareja (ambigua por obsoleta).
    - Umbral fijo de 10 m: 40 / 10 = 4,0 > 3 → ya no es candidato; quedan los
      dos sin pareja (el AIS tiene el centro dentro de la huella).
    """
    detection = make_detection("D1", 0, 0, DETECTION_SIGMA_M)
    ais_position = make_ais_position(MMSI_A1, 40, 0, 50, age_s=240, is_stale=True)

    normalized_results = correlate_test_case([detection], [ais_position])
    assert summarize_unordered(normalized_results) == Counter([("ambigua", "D1", MMSI_A1)])
    assert split_note_reasons(normalized_results[0].note) == {NOTE_STALE_AIS}

    fixed_results = correlate([detection], [ais_position], FOOTPRINT,
                              replace(CONFIG, fixed_scale_m=10.0))
    assert summarize_unordered(fixed_results) == Counter([
        ("deteccion_sin_ais", "D1", None),
        ("ais_sin_deteccion", None, MMSI_A1),
    ])
    # Fuera de la barrera: no es candidato.
    assert find_result(fixed_results, "D1", None).candidates == ()
    assert (split_note_reasons(find_result(fixed_results, None, MMSI_A1).note)
            == {NOTE_STALE_UNPAIRED_AIS})


# --- Casos de prueba ---------------------------------------------------------------


def test_cp01_pareja_clara():
    """CP-01: D(0,0) σ10 y A(5,0) σ10, coste ≈ 0,35. Una sola pareja compatible."""
    detection = make_detection("D1", 0, 0, 10)
    ais_position = make_ais_position(MMSI_A1, 5, 0, 10)
    results = correlate_test_case([detection], [ais_position])

    assert summarize_unordered(results) == Counter([("compatible", "D1", MMSI_A1)])
    result = results[0]
    assert result.note == ""
    assert result.distance_m == pytest.approx(5.0)
    assert result.normalized_cost == pytest.approx(5 / math.sqrt(200))  # ≈ 0,354


def test_cp02_fuera_de_barrera_nunca_compatible():
    """CP-02: D(0,0) σ5 y A(50,0) σ5, coste ≈ 7,1 > 3. Quedan los dos sin pareja."""
    detection = make_detection("D1", 0, 0, 5)
    ais_position = make_ais_position(MMSI_A1, 50, 0, 5)
    results = correlate_test_case([detection], [ais_position])

    assert summarize_unordered(results) == Counter([
        ("deteccion_sin_ais", "D1", None),
        ("ais_sin_deteccion", None, MMSI_A1),
    ])


def test_cp03_reparto_global():
    """CP-03: el reparto óptimo global no es el voraz.

    A1(0,0), A2(20,45; 5,89), D1(10,0), D2(−11,0), duda 10. D1–A1 es el par
    más barato (1,0), pero elegirlo deja a D2 sin pareja (D2–A2 = 3,2 > 3).
    El reparto debe dar D1–A2 (1,2) y D2–A1 (1,1), y las dos parejas son
    ambiguas porque cada una tiene una alternativa cercana (D1–A1).
    """
    detection_d1 = make_detection("D1", 10, 0, DETECTION_SIGMA_M)
    detection_d2 = make_detection("D2", -11, 0, DETECTION_SIGMA_M)
    ais_a1 = make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M)
    ais_a2 = make_ais_position(MMSI_A2, 20.45, 5.89, AIS_SIGMA_M)
    # Comprobación de los datos del caso (no depende de correlate).
    assert compute_expected_cost(detection_d1, ais_a1) == pytest.approx(1.0, abs=0.01)
    assert compute_expected_cost(detection_d1, ais_a2) == pytest.approx(1.2, abs=0.01)
    assert compute_expected_cost(detection_d2, ais_a1) == pytest.approx(1.1, abs=0.01)
    assert compute_expected_cost(detection_d2, ais_a2) == pytest.approx(3.2, abs=0.01)

    results = correlate_test_case([detection_d1, detection_d2], [ais_a1, ais_a2])

    assert summarize_unordered(results) == Counter([
        ("ambigua", "D1", MMSI_A2),
        ("ambigua", "D2", MMSI_A1),
    ])
    result_d1_a2 = find_result(results, "D1", MMSI_A2)
    result_d2_a1 = find_result(results, "D2", MMSI_A1)
    assert split_note_reasons(result_d1_a2.note) == {NOTE_CLOSE_ALTERNATIVE}
    assert split_note_reasons(result_d2_a1.note) == {NOTE_CLOSE_ALTERNATIVE}
    # Alternativas dentro de la barrera: A1 para D1, D1 para A1 (D2–A2 queda fuera).
    assert list_candidate_ids(result_d1_a2) == [MMSI_A1]
    assert list_candidate_ids(result_d2_a1) == ["D1"]


def test_cp04_alternativa_cercana():
    """CP-04: D(0,0); A1(10,0) coste 1,0; A2(0,16) coste 1,6; duda 10.

    D se empareja con A1, pero A2 solo cuesta 0,6 más (< 1): ambigua. A2 queda
    sin pareja dentro de la huella y conserva a D como candidato.
    """
    detection = make_detection("D1", 0, 0, DETECTION_SIGMA_M)
    ais_a1 = make_ais_position(MMSI_A1, 10, 0, AIS_SIGMA_M)
    ais_a2 = make_ais_position(MMSI_A2, 0, 16, AIS_SIGMA_M)
    results = correlate_test_case([detection], [ais_a1, ais_a2])

    assert summarize_unordered(results) == Counter([
        ("ambigua", "D1", MMSI_A1),
        ("ais_sin_deteccion", None, MMSI_A2),
    ])
    assert (split_note_reasons(find_result(results, "D1", MMSI_A1).note)
            == {NOTE_CLOSE_ALTERNATIVE})
    unpaired_result = find_result(results, None, MMSI_A2)
    assert list_candidate_ids(unpaired_result) == ["D1"]
    assert unpaired_result.candidates[0].normalized_cost == pytest.approx(1.6)


def test_cp05_cerca_de_la_barrera():
    """CP-05: D(0,0); A(27,0), coste 2,7. Ambigua.

    El coste está entre borderline_pair_cost (2,5) y max_pair_cost (3).
    """
    results = correlate_test_case([make_detection("D1", 0, 0, DETECTION_SIGMA_M)],
                                  [make_ais_position(MMSI_A1, 27, 0, AIS_SIGMA_M)])

    assert summarize_unordered(results) == Counter([("ambigua", "D1", MMSI_A1)])
    assert split_note_reasons(results[0].note) == {NOTE_NEAR_GATE}


def test_cp06_ais_obsoleto():
    """CP-06: D(0,0); A(5,0), coste 0,5, pero el AIS tiene 90 s y es obsoleto. Ambigua."""
    results = correlate_test_case(
        [make_detection("D1", 0, 0, DETECTION_SIGMA_M)],
        [make_ais_position(MMSI_A1, 5, 0, AIS_SIGMA_M, age_s=90, is_stale=True)])

    assert summarize_unordered(results) == Counter([("ambigua", "D1", MMSI_A1)])
    assert split_note_reasons(results[0].note) == {NOTE_STALE_AIS}


def test_cp07_ais_fuera_sin_pareja_no_se_informa():
    """CP-07: D(90,0); A(135,0) fuera de la huella, coste 4,5 > 3.

    D queda como detección sin AIS; A, con el centro fuera y sin pareja, no aparece.
    """
    results = correlate_test_case([make_detection("D1", 90, 0, DETECTION_SIGMA_M)],
                                  [make_ais_position(MMSI_A1, 135, 0, AIS_SIGMA_M)])

    assert summarize_unordered(results) == Counter([("deteccion_sin_ais", "D1", None)])


def test_cp08_ais_sin_deteccion():
    """CP-08: A(0,0) σ8, reciente, sin detecciones. AIS sin detección y sin nota."""
    results = correlate_test_case([], [make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M)])

    assert summarize_unordered(results) == Counter([("ais_sin_deteccion", None, MMSI_A1)])
    assert results[0].note == ""


def test_cp09_ais_fuera_de_la_huella():
    """CP-09: A(150,0) σ8, 50 m fuera de la huella, sin detecciones. No se informa."""
    assert correlate_test_case([], [make_ais_position(MMSI_A1, 150, 0, AIS_SIGMA_M)]) == []


def test_cp10_ais_obsoleto_sin_pareja():
    """CP-10: A(0,0) σ130, 240 s, obsoleto (is_stale), sin detecciones.

    Se informa como AIS sin detección, con dos notas: obsoleto (puede haber
    salido de la foto) y cerca del borde (σ 130 m > 75 m hasta el borde).
    """
    results = correlate_test_case(
        [], [make_ais_position(MMSI_A1, 0, 0, 130, age_s=240, is_stale=True)])

    assert summarize_unordered(results) == Counter([("ais_sin_deteccion", None, MMSI_A1)])
    assert (split_note_reasons(results[0].note)
            == {NOTE_STALE_UNPAIRED_AIS, NOTE_NEAR_IMAGE_EDGE})


def test_cp11a_ais_con_centro_fuera_y_circulo_dentro():
    """CP-11 (a): A(105,0) σ20; el centro está fuera aunque el círculo entre. No se informa."""
    assert correlate_test_case([], [make_ais_position(MMSI_A1, 105, 0, 20)]) == []


def test_cp11b_ais_con_centro_dentro_cerca_del_borde():
    """CP-11 (b): A(95,0) σ20; centro dentro, a 5 m del borde (< 20). Nota de borde."""
    results = correlate_test_case([], [make_ais_position(MMSI_A1, 95, 0, 20)])

    assert summarize_unordered(results) == Counter([("ais_sin_deteccion", None, MMSI_A1)])
    assert split_note_reasons(results[0].note) == {NOTE_NEAR_IMAGE_EDGE}


def test_cp12_varias_parejas_independientes():
    """CP-12: D1(−60,0), D2(0,0), D3(60,0); A1(−55,0), A2(5,0); duda 10.

    D1–A1 y D2–A2 (coste 0,5 cada una, sin alternativas) son compatibles; D3
    no tiene AIS dentro de la barrera.
    """
    detections = [make_detection("D1", -60, 0, DETECTION_SIGMA_M),
                  make_detection("D2", 0, 0, DETECTION_SIGMA_M),
                  make_detection("D3", 60, 0, DETECTION_SIGMA_M)]
    ais_positions = [make_ais_position(MMSI_A1, -55, 0, AIS_SIGMA_M),
                     make_ais_position(MMSI_A2, 5, 0, AIS_SIGMA_M)]
    results = correlate_test_case(detections, ais_positions)

    assert summarize_unordered(results) == Counter([
        ("compatible", "D1", MMSI_A1),
        ("compatible", "D2", MMSI_A2),
        ("deteccion_sin_ais", "D3", None),
    ])


def test_cp13a_sin_datos():
    """CP-13 (a): sin detecciones ni AIS. Lista vacía."""
    assert correlate_test_case([], []) == []


def test_cp13b_solo_deteccion():
    """CP-13 (b): solo D(0,0). Una detección sin AIS."""
    results = correlate_test_case([make_detection("D1", 0, 0, DETECTION_SIGMA_M)], [])

    assert summarize_unordered(results) == Counter([("deteccion_sin_ais", "D1", None)])


def test_cp13c_solo_ais():
    """CP-13 (c): solo A(0,0) σ8. Un AIS sin detección."""
    results = correlate_test_case([], [make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M)])

    assert summarize_unordered(results) == Counter([("ais_sin_deteccion", None, MMSI_A1)])


@pytest.mark.parametrize("detections, ais_positions", [
    # detection_id repetido
    ([make_detection("D1", 0, 0, DETECTION_SIGMA_M),
      make_detection("D1", 50, 0, DETECTION_SIGMA_M)], []),
    # MMSI repetido (caso límite conocido: dos barcos con el mismo MMSI)
    ([], [make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M),
          make_ais_position(MMSI_A1, 50, 0, AIS_SIGMA_M)]),
], ids=["detection_id_repetido", "mmsi_repetido"])
def test_cp13d_identificadores_repetidos(detections, ais_positions):
    """CP-13 (d): un detection_id o un MMSI repetido en la entrada lanza ValueError."""
    with pytest.raises(ValueError):
        correlate_test_case(detections, ais_positions)


def test_cp14_coste_igual_a_la_barrera():
    """CP-14: D(0,0); A(30,0), coste 3,0 exacto. La barrera incluye el límite.

    El par es válido (solo se excluye c > max_pair_cost) y, por estar por
    encima de borderline_pair_cost, es ambiguo.
    """
    detection = make_detection("D1", 0, 0, DETECTION_SIGMA_M)
    ais_position = make_ais_position(MMSI_A1, 30, 0, AIS_SIGMA_M)
    assert compute_expected_cost(detection, ais_position) == 3.0  # exacto: 30 / √100

    results = correlate_test_case([detection], [ais_position])

    assert summarize_unordered(results) == Counter([("ambigua", "D1", MMSI_A1)])
    assert results[0].normalized_cost == 3.0
    assert split_note_reasons(results[0].note) == {NOTE_NEAR_GATE}


def test_cp15_alternativa_claramente_peor():
    """CP-15: D(0,0); A1(5,0) coste 0,5; A2(0,20) coste 2,0; duda 10.

    La alternativa cuesta 1,5 más (≥ 1): D–A1 es compatible, con A2 en
    candidates. A2 queda sin pareja dentro de la huella.
    """
    detection = make_detection("D1", 0, 0, DETECTION_SIGMA_M)
    ais_a1 = make_ais_position(MMSI_A1, 5, 0, AIS_SIGMA_M)
    ais_a2 = make_ais_position(MMSI_A2, 0, 20, AIS_SIGMA_M)
    results = correlate_test_case([detection], [ais_a1, ais_a2])

    assert summarize_unordered(results) == Counter([
        ("compatible", "D1", MMSI_A1),
        ("ais_sin_deteccion", None, MMSI_A2),
    ])
    pair_result = find_result(results, "D1", MMSI_A1)
    assert pair_result.note == ""
    assert list_candidate_ids(pair_result) == [MMSI_A2]


def test_cp16_la_huella_no_impide_emparejar():
    """CP-16: D(95,0); A(103,0) con el centro fuera de la huella, coste 0,8.

    Para emparejar se usan todos los AIS: la pareja es compatible.
    """
    results = correlate_test_case([make_detection("D1", 95, 0, DETECTION_SIGMA_M)],
                                  [make_ais_position(MMSI_A1, 103, 0, AIS_SIGMA_M)])

    assert summarize_unordered(results) == Counter([("compatible", "D1", MMSI_A1)])
    assert results[0].note == ""


def test_cp17_el_orden_de_entrada_no_cambia_el_resultado():
    """CP-17: los datos de CP-03 con las listas en orden inverso dan lo mismo."""
    detections = [make_detection("D1", 10, 0, DETECTION_SIGMA_M),
                  make_detection("D2", -11, 0, DETECTION_SIGMA_M)]
    ais_positions = [make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M),
                     make_ais_position(MMSI_A2, 20.45, 5.89, AIS_SIGMA_M)]

    direct_results = correlate_test_case(detections, ais_positions)
    reversed_results = correlate_test_case(detections[::-1], ais_positions[::-1])

    assert summarize_unordered(reversed_results) == summarize_unordered(direct_results)
    assert summarize_unordered(reversed_results) == Counter([("ambigua", "D1", MMSI_A2),
                                                             ("ambigua", "D2", MMSI_A1)])


def test_cp18_alternativa_mas_barata_que_la_pareja():
    """CP-18: el reparto da a D1 su segunda opción; la diferencia con signo lo detecta.

    A1(0,0), A2(−25,0), D1(−5,0), D2(6,0), duda 10. Costes: D1–A1 0,5;
    D1–A2 2,0; D2–A1 0,6; D2–A2 3,1 (> 3). El reparto da D1–A2 y D2–A1. D1
    tiene una alternativa más barata que su pareja (0,5 − 2,0 < 1): con valor
    absoluto saldría «compatible», que sería el error peligroso. Las dos son
    ambiguas.
    """
    detection_d1 = make_detection("D1", -5, 0, DETECTION_SIGMA_M)
    detection_d2 = make_detection("D2", 6, 0, DETECTION_SIGMA_M)
    ais_a1 = make_ais_position(MMSI_A1, 0, 0, AIS_SIGMA_M)
    ais_a2 = make_ais_position(MMSI_A2, -25, 0, AIS_SIGMA_M)
    # Comprobación de los datos del caso (no depende de correlate).
    assert compute_expected_cost(detection_d1, ais_a1) == pytest.approx(0.5)
    assert compute_expected_cost(detection_d1, ais_a2) == pytest.approx(2.0)
    assert compute_expected_cost(detection_d2, ais_a1) == pytest.approx(0.6)
    assert compute_expected_cost(detection_d2, ais_a2) == pytest.approx(3.1)

    results = correlate_test_case([detection_d1, detection_d2], [ais_a1, ais_a2])

    assert summarize_unordered(results) == Counter([
        ("ambigua", "D1", MMSI_A2),
        ("ambigua", "D2", MMSI_A1),
    ])
    assert (split_note_reasons(find_result(results, "D1", MMSI_A2).note)
            == {NOTE_CLOSE_ALTERNATIVE})
    assert (split_note_reasons(find_result(results, "D2", MMSI_A1).note)
            == {NOTE_CLOSE_ALTERNATIVE})
