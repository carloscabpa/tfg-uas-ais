# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la correlación: cada paso por separado y los casos CP-01 a CP-18.

Los casos CP-01 a CP-18 los validó el autor el 16/11. Datos comunes a todos:

- Huella de 200 × 150 m centrada en el origen: x en [−100, 100], y en [−75, 75].
- «Duda combinada 10 m»: σ de la detección 6 m y σ del AIS 8 m, porque
  √(6² + 8²) = √100 = 10 exacto (sin errores de redondeo). Así el coste
  normalizado es la distancia dividida entre 10.
- Configuración por defecto: k_gate 3,0 · delta_ambiguedad 1,0 · k_borde 2,5.
- Las σ y ``stale`` se fijan a mano: aquí se prueba la correlación, no la
  estimación AIS.
"""

import math
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tfg_uas_ais.correlation.correlate import (
    NOTA_ALTERNATIVA,
    NOTA_BARRERA,
    NOTA_BORDE,
    NOTA_OBSOLETO,
    NOTA_OBSOLETO_SIN_PAREJA,
    SEPARADOR_NOTAS,
    CorrelationConfig,
    assign,
    correlate,
    cost_matrix,
    pair_notes,
    unpaired_ais_notes,
)
from tfg_uas_ais.datamodel import AISPosition, Footprint, GeoDetection

T = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)  # instante de la imagen
HUELLA = Footprint(east_extent_m=200.0, north_extent_m=150.0)
CONFIG = CorrelationConfig()

SIGMA_DET = 6.0  # m, σ de la detección en la «duda combinada 10 m»
SIGMA_AIS = 8.0  # m, σ del AIS en la «duda combinada 10 m»

# MMSI de los casos (prefijo 224 de España).
A1 = 224000001
A2 = 224000002
A3 = 224000003
A4 = 224000004


# --- Funciones auxiliares ----------------------------------------------------------


def det(det_id, x, y, sigma):
    """Crea una detección en (x, y) con incertidumbre sigma."""
    return GeoDetection(detection_id=det_id, x_m=x, y_m=y, sigma_m=sigma)


def ais(mmsi, x, y, sigma, age_s=5, stale=False):
    """Crea una posición AIS en (x, y) con incertidumbre sigma, edad y stale dados.

    Velocidad, rumbo, clase y eslora no influyen en la correlación: se fijan.
    """
    return AISPosition(
        mmsi=mmsi, x_m=x, y_m=y, sigma_m=sigma,
        sog_mps=0.0, cog_deg=0.0, ais_class="A", length_m=None,
        message_timestamp_utc=T - timedelta(seconds=age_s), age_s=age_s,
        is_stale=stale, is_extrapolated=age_s > 0,
    )


def correlar(detecciones, posiciones):
    """Llama a correlate con la huella y la configuración de los casos."""
    return correlate(detecciones, posiciones, HUELLA, CONFIG)


def coste(d, a):
    """Coste normalizado calculado aquí, aparte, para comprobar los datos del caso."""
    return math.hypot(d.x_m - a.x_m, d.y_m - a.y_m) / math.sqrt(d.sigma_m**2 + a.sigma_m**2)


def resumen(resultados):
    """Cuenta los resultados como (categoría, det_id o None, mmsi o None).

    Counter cuenta cuántas veces aparece cada elemento; comparar dos Counter
    es comparar los resultados sin que importe su orden, pero sí cuántos hay.
    """
    return Counter(
        (r.category,
         r.detection.detection_id if r.detection else None,
         r.ais.mmsi if r.ais else None)
        for r in resultados
    )


def buscar(resultados, det_id=None, mmsi=None):
    """Devuelve el único resultado con esa detección y ese AIS (None = sin él)."""
    encontrados = [
        r for r in resultados
        if (r.detection.detection_id if r.detection else None) == det_id
        and (r.ais.mmsi if r.ais else None) == mmsi
    ]
    assert len(encontrados) == 1, f"se esperaba un resultado ({det_id}, {mmsi})"
    return encontrados[0]


def motivos(nota):
    """Motivos de una nota: la separa por SEPARADOR_NOTAS y quita los detalles tras «:»."""
    if not nota:
        return set()
    return {parte.split(":")[0] for parte in nota.split(SEPARADOR_NOTAS)}


def ids_candidatos(resultado):
    """Identificadores de los candidatos, en su orden: det_id o mmsi."""
    return [c.detection.detection_id if c.detection else c.ais.mmsi for c in resultado.candidates]


# --- Paso 1: matriz de costes --------------------------------------------------------


def test_cost_matrix_valores_y_orden():
    """Fila i = detección i, columna j = AIS j; con duda 10, coste = distancia / 10.

    Se usan 2 detecciones y 3 AIS (matriz no cuadrada) para que una matriz
    traspuesta o con filas y columnas cambiadas no pase el test.
    """
    detecciones = [det("D1", 0, 0, SIGMA_DET), det("D2", 10, 0, SIGMA_DET)]
    posiciones = [ais(A1, 0, 0, SIGMA_AIS), ais(A2, 30, 40, SIGMA_AIS),
                  ais(224000003, 10, 0, SIGMA_AIS)]

    costes = cost_matrix(detecciones, posiciones)

    esperado = np.array([
        [0.0, 5.0, 1.0],                     # D1: 0 m, 50 m (30-40-50), 10 m
        [1.0, math.sqrt(20**2 + 40**2) / 10, 0.0],  # D2: 10 m, ≈44,7 m, 0 m
    ])
    assert costes.shape == (2, 3)
    np.testing.assert_allclose(costes, esperado)


def test_cost_matrix_combina_las_sigmas_en_cuadratura():
    """σ_det 3 y σ_ais 4 dan una duda de 5 (no 7, la suma, ni 3 o 4 por separado).

    A 10 m de distancia el coste debe ser 10 / 5 = 2,0.
    """
    costes = cost_matrix([det("D1", 0, 0, 3)], [ais(A1, 6, 8, 4)])  # 6-8-10
    assert costes[0, 0] == pytest.approx(2.0)


@pytest.mark.parametrize("n, m", [(0, 2), (2, 0), (0, 0)])
def test_cost_matrix_listas_vacias(n, m):
    """Con una lista vacía, la matriz conserva su forma (n, m) con 0 filas o columnas."""
    detecciones = [det(f"D{i}", 10 * i, 0, SIGMA_DET) for i in range(n)]
    posiciones = [ais(A1 + j, 10 * j, 0, SIGMA_AIS) for j in range(m)]
    assert cost_matrix(detecciones, posiciones).shape == (n, m)


def test_cost_matrix_escala_fija_ignora_las_sigmas():
    """Con fixed_scale_m = 10, a 10 m el coste es 1,0 (con σ 3 y 4 sería 2,0)."""
    detecciones, posiciones = [det("D1", 0, 0, 3)], [ais(A1, 6, 8, 4)]  # 6-8-10
    assert cost_matrix(detecciones, posiciones)[0, 0] == pytest.approx(2.0)
    assert cost_matrix(detecciones, posiciones, fixed_scale_m=10.0)[0, 0] == pytest.approx(1.0)


def test_cost_matrix_acepta_tuplas():
    """estimate_positions devuelve una tupla: cost_matrix debe aceptarla igual que una lista."""
    costes = cost_matrix((det("D1", 0, 0, SIGMA_DET),), (ais(A1, 10, 0, SIGMA_AIS),))
    assert costes[0, 0] == pytest.approx(1.0)


# --- Paso 2: reparto con barrera -----------------------------------------------------
K_GATE = CONFIG.k_gate  # 3,0


@pytest.mark.parametrize("coste, esperado", [
    (0.5, [(0, 0)]),   # dentro de la barrera
    (3.0, [(0, 0)]),   # justo en la barrera: válido (solo se excluye c > k_gate)
    (3.01, []),        # justo fuera: la pareja forzada se deshace
    (7.1, []),         # muy fuera (como CP-02)
])
def test_assign_un_par(coste, esperado):
    """Con un solo par, se empareja si y solo si c <= k_gate."""
    assert assign(np.array([[coste]]), K_GATE) == esperado


def test_assign_reparto_global_no_voraz():
    """Matriz de CP-03: el par más barato (0,0) no entra en el reparto óptimo.

    Un reparto voraz cogería (0,0) con coste 1,0 y dejaría la fila 1 sin
    pareja válida (3,2 > 3). El óptimo es (0,1) + (1,0), con coste 2,3.
    """
    costes = np.array([[1.0, 1.2],
                       [1.1, 3.2]])
    assert assign(costes, K_GATE) == [(0, 1), (1, 0)]


def test_assign_maximiza_primero_las_parejas_validas():
    """Dos parejas válidas valen más que una sola más barata.

    Con los costes tal cual, la diagonal suma 4,0 y la cruzada 5,8: SciPy
    elegiría la diagonal, y al deshacer (1,1) (4,0 > 3) quedaría una sola
    pareja. Con el coste prohibido, la diagonal pasa a costar 1e6 y gana la
    cruzada, con dos parejas válidas. Este test falla si se le pasan a SciPy
    los costes sin el coste prohibido.
    """
    costes = np.array([[0.0, 2.9],
                       [2.9, 4.0]])
    assert assign(costes, K_GATE) == [(0, 1), (1, 0)]


def test_assign_ninguna_pareja_valida():
    """Si todos los pares están fuera de la barrera, no hay ninguna pareja."""
    costes = np.array([[5.0, 6.0],
                       [7.0, 8.0]])
    assert assign(costes, K_GATE) == []


@pytest.mark.parametrize("costes, esperado", [
    (np.array([[5.0, 0.5, 2.0]]), [(0, 1)]),        # 1 detección, 3 AIS
    (np.array([[5.0], [0.5], [2.0]]), [(1, 0)]),    # 3 detecciones, 1 AIS
])
def test_assign_matriz_no_cuadrada(costes, esperado):
    """Con más AIS que detecciones (o al revés) se elige el par más barato."""
    assert assign(costes, K_GATE) == esperado


@pytest.mark.parametrize("forma", [(0, 2), (2, 0), (0, 0)])
def test_assign_matriz_vacia(forma):
    """Sin detecciones o sin AIS, no hay parejas (y no se lanza ningún error)."""
    assert assign(np.zeros(forma), K_GATE) == []


def test_assign_devuelve_enteros_de_python_ordenados_por_fila():
    """Las parejas son tuplas de int (no enteros de NumPy), ordenadas por fila."""
    costes = np.array([[9.0, 0.1, 9.0],
                       [0.2, 9.0, 9.0],
                       [9.0, 9.0, 0.3]])
    parejas = assign(costes, K_GATE)
    assert parejas == [(0, 1), (1, 0), (2, 2)]
    assert all(type(i) is int and type(j) is int for i, j in parejas)


# --- Paso 3: criterio de ambigüedad de una pareja ------------------------------------
# Las matrices de coste se escriben a mano: aquí solo importa el criterio.


def lista_ais(m, obsoleto=None):
    """m posiciones AIS (columnas de la matriz); la de índice `obsoleto` es stale."""
    return [ais(A1 + j, 0, 0, SIGMA_AIS, stale=(j == obsoleto)) for j in range(m)]


def notas_de(costes, i=0, j=0, config=CONFIG, obsoleto=None):
    """Llama a pair_notes con una matriz escrita a mano."""
    costes = np.array(costes)
    return pair_notes(i, j, costes, lista_ais(costes.shape[1], obsoleto), config)


def test_pair_notes_sin_motivos():
    """Pareja barata y alternativa claramente peor (1,5 más): compatible."""
    assert notas_de([[0.5, 2.0]]) == []


def test_pair_notes_la_propia_pareja_no_es_alternativa():
    """Con un solo par no hay alternativas (si contase, 0,5 − 0,5 = 0 < 1 sería ambigua)."""
    assert notas_de([[0.5]]) == []


@pytest.mark.parametrize("costes, i, j, esperado", [
    ([[1.0, 1.6]], 0, 0, [NOTA_ALTERNATIVA]),             # otro AIS para la detección
    ([[1.0], [1.6]], 0, 0, [NOTA_ALTERNATIVA]),           # otra detección para el AIS
    ([[2.0, 0.5]], 0, 0, [NOTA_ALTERNATIVA]),             # alternativa más barata (CP-18)
    ([[0.5, 1.5]], 0, 0, []),                             # diferencia = delta: no cuenta
    ([[2.4, 3.0]], 0, 0, [NOTA_ALTERNATIVA]),             # alternativa justo en la barrera
    ([[2.4, 3.1]], 0, 0, []),                             # alternativa fuera de la barrera
    ([[1.0, 1.2], [1.1, 3.2]], 0, 1, [NOTA_ALTERNATIVA]),  # CP-03: D1–A2, alternativa A1
    ([[1.0, 1.2], [1.1, 3.2]], 1, 0, [NOTA_ALTERNATIVA]),  # CP-03: D2–A1, alternativa D1
    ([[0.5, 9.0], [9.0, 0.6]], 0, 0, []),                 # 0,6 está en otra fila y columna
], ids=["otro_ais", "otra_deteccion", "mas_barata", "diferencia_igual_a_delta",
        "alternativa_en_la_barrera", "alternativa_fuera_de_barrera",
        "cp03_d1_a2", "cp03_d2_a1", "solo_su_fila_y_columna"])
def test_pair_notes_alternativa(costes, i, j, esperado):
    """Cuentan las alternativas de su fila y su columna, dentro de la barrera, con c₂ − c₁ < 1."""
    assert notas_de(costes, i, j) == esperado


@pytest.mark.parametrize("coste, esperado", [
    (2.5, []),               # igual a k_borde: no basta (c₁ > k_borde)
    (2.7, [NOTA_BARRERA]),   # como CP-05
    (3.0, [NOTA_BARRERA]),   # en la propia barrera (como CP-14)
])
def test_pair_notes_cerca_de_la_barrera(coste, esperado):
    """Una pareja con c₁ > k_borde (2,5) es ambigua por estar cerca de la barrera."""
    assert notas_de([[coste]]) == esperado


def test_pair_notes_ais_obsoleto():
    """Una pareja barata con AIS stale es ambigua (como CP-06)."""
    assert notas_de([[0.5]], obsoleto=0) == [NOTA_OBSOLETO]


def test_pair_notes_solo_mira_su_propio_ais():
    """Que otro AIS (columna 1, no emparejado aquí) sea stale no afecta a la pareja."""
    assert notas_de([[0.5, 9.0]], obsoleto=1) == []


def test_pair_notes_varios_motivos_en_orden():
    """Si se cumplen los tres criterios, salen los tres en orden: alternativa, barrera, obsoleto."""
    assert notas_de([[2.7, 3.0]], obsoleto=0) == [NOTA_ALTERNATIVA, NOTA_BARRERA, NOTA_OBSOLETO]


@pytest.mark.parametrize("costes, esperado", [
    ([[1.0, 1.0]], []),                   # empate: 0 < 0 es falso
    ([[1.0, 0.5]], [NOTA_ALTERNATIVA]),   # más barata: −0,5 < 0 (regla con signo)
])
def test_pair_notes_delta_cero(costes, esperado):
    """Con delta_ambiguedad = 0 solo cuentan las alternativas estrictamente más baratas."""
    assert notas_de(costes, config=replace(CONFIG, delta_ambiguedad=0.0)) == esperado


def test_pair_notes_k_borde_igual_a_k_gate():
    """Con k_borde = k_gate el criterio de barrera queda desactivado (c₁ ≤ k_gate siempre)."""
    assert notas_de([[3.0]], config=replace(CONFIG, k_borde=3.0)) == []


# --- Paso 4: notas de un AIS sin pareja ----------------------------------------------
# Huella de los casos: x en [−100, 100], y en [−75, 75].


@pytest.mark.parametrize("x, y, sigma, stale, esperado", [
    (0, 0, 8, False, []),                          # centro, reciente (como CP-08)
    (0, 0, 8, True, [NOTA_OBSOLETO_SIN_PAREJA]),   # centro, obsoleto
    (95, 0, 20, False, [NOTA_BORDE]),              # 5 m al borde < σ 20 (CP-11 b)
    (92, 0, 8, False, []),                         # σ = distancia (8 m): solo toca, sin nota
    (92, 0, 8.5, False, [NOTA_BORDE]),             # σ apenas mayor que la distancia: cruza
    (0, 70, 8, False, [NOTA_BORDE]),               # cerca del borde de arriba: 5 m < 8
    (100, 0, 8, False, [NOTA_BORDE]),              # centro sobre el borde: distancia 0
    (0, 0, 130, True, [NOTA_OBSOLETO_SIN_PAREJA, NOTA_BORDE]),  # CP-10: los dos, en orden
], ids=["reciente_en_el_centro", "obsoleto", "cerca_del_borde", "sigma_igual_a_distancia",
        "sigma_mayor_que_distancia", "cerca_del_borde_norte", "sobre_el_borde", "cp10"])
def test_unpaired_ais_notes(x, y, sigma, stale, esperado):
    """Nota de obsoleto si es stale; nota de borde si σ > distancia al borde."""
    assert unpaired_ais_notes(ais(A1, x, y, sigma, stale=stale), HUELLA) == esperado


def test_unpaired_ais_notes_centro_fuera():
    """Un AIS con el centro fuera no debe llegar aquí: se lanza ValueError."""
    with pytest.raises(ValueError):
        unpaired_ais_notes(ais(A1, 105, 0, 20), HUELLA)


# --- Paso 5: correlate (lo que no cubren los casos CP) -------------------------------


def en_orden(resultados):
    """Lista (no Counter) de (categoría, det_id, mmsi): aquí sí importa el orden."""
    return [(r.category,
             r.detection.detection_id if r.detection else None,
             r.ais.mmsi if r.ais else None) for r in resultados]


def test_correlate_orden_de_salida():
    """Parejas por det_id, luego detecciones sin AIS por det_id, luego AIS por MMSI.

    La entrada llega desordenada y las parejas se cruzan (D1–A3, D3–A1) para
    que ordenar por MMSI en lugar de por det_id no pase el test. Todos los
    puntos están a más de 30 m de los demás salvo sus parejas (a 5 m).
    """
    detecciones = [det("D4", 0, -60, SIGMA_DET), det("D2", 60, 0, SIGMA_DET),
                   det("D3", -60, 0, SIGMA_DET), det("D1", 0, 0, SIGMA_DET)]
    posiciones = [ais(A4, 60, 60, SIGMA_AIS), ais(A2, -60, 60, SIGMA_AIS),
                  ais(A1, -55, 0, SIGMA_AIS), ais(A3, 5, 0, SIGMA_AIS)]

    assert en_orden(correlar(detecciones, posiciones)) == [
        ("compatible", "D1", A3),
        ("compatible", "D3", A1),
        ("deteccion_sin_ais", "D2", None),
        ("deteccion_sin_ais", "D4", None),
        ("ais_sin_deteccion", None, A2),
        ("ais_sin_deteccion", None, A4),
    ]


def test_correlate_candidatos_ordenados_por_coste():
    """candidates va de menor a mayor coste, no por MMSI.

    D(0,0) se empareja con A1(10,0) (1,0). Las alternativas son A3(−18,0)
    con 1,8 y A2(0,25) con 2,5: deben salir A3 y luego A2, aunque A2 < A3.
    """
    resultados = correlar([det("D1", 0, 0, SIGMA_DET)],
                          [ais(A1, 10, 0, SIGMA_AIS), ais(A2, 0, 25, SIGMA_AIS),
                           ais(A3, -18, 0, SIGMA_AIS)])
    pareja = buscar(resultados, "D1", A1)
    assert ids_candidatos(pareja) == [A3, A2]
    assert [c.normalized_cost for c in pareja.candidates] == pytest.approx([1.8, 2.5])


def test_correlate_varias_notas_unidas_con_separador():
    """Una pareja con dos motivos los une con SEPARADOR_NOTAS, en orden."""
    resultados = correlar([det("D1", 0, 0, SIGMA_DET)],
                          [ais(A1, 27, 0, SIGMA_AIS, age_s=90, stale=True)])
    assert resultados[0].note == NOTA_BARRERA + SEPARADOR_NOTAS + NOTA_OBSOLETO


def test_correlate_deteccion_sin_pareja_con_candidato():
    """Dos detecciones cerca de un solo AIS: la que queda sin pareja lo lleva en candidates.

    D1(0,0)–A1(2,0) cuesta 0,2 y D2(12,0)–A1 cuesta 1,0. A1 se empareja con
    D1; D2 queda sin AIS, con A1 como candidato (emparejado con otra).
    """
    resultados = correlar([det("D1", 0, 0, SIGMA_DET), det("D2", 12, 0, SIGMA_DET)],
                          [ais(A1, 2, 0, SIGMA_AIS)])
    assert resumen(resultados) == Counter([
        ("ambigua", "D1", A1),          # D2 es una alternativa cercana (1,0 − 0,2 < 1)
        ("deteccion_sin_ais", "D2", None),
    ])
    sin_pareja = buscar(resultados, "D2", None)
    assert ids_candidatos(sin_pareja) == [A1]
    assert sin_pareja.note == ""


def test_correlate_empate_no_depende_del_orden_de_entrada():
    """Dos detecciones exactamente a la misma distancia de un AIS (empate de coste).

    SciPy desempata por la posición en la matriz; como correlate ordena la
    entrada, el resultado es el mismo sea cual sea el orden de las listas.
    """
    d1, d2 = det("D1", -5, 0, SIGMA_DET), det("D2", 5, 0, SIGMA_DET)
    a1 = ais(A1, 0, 0, SIGMA_AIS)
    assert en_orden(correlar([d1, d2], [a1])) == en_orden(correlar([d2, d1], [a1]))


@pytest.mark.parametrize("detecciones, posiciones, mensaje", [
    ([det("D1", 0, 0, SIGMA_DET), det("D1", 50, 0, SIGMA_DET)], [], r"det_id.*'D1'"),
    ([], [ais(A1, 0, 0, SIGMA_AIS), ais(A1, 50, 0, SIGMA_AIS)], rf"mmsi.*{A1}"),
], ids=["det_id", "mmsi"])
def test_correlate_repetidos_dice_cual(detecciones, posiciones, mensaje):
    """El mensaje de error nombra el campo y el valor repetido."""
    with pytest.raises(ValueError, match=mensaje):
        correlar(detecciones, posiciones)


def test_correlate_umbral_fijo_excluye_ais_obsoleto_lejano():
    """Modo de umbral fijo (subpaso e): un AIS obsoleto con σ grande a 40 m.

    D(0,0) σ6 y A(40,0) σ50, 240 s, stale.
    - Coste normalizado: 40 / √(6² + 50²) ≈ 0,79 → pareja (ambigua por obsoleta).
    - Umbral fijo de 10 m: 40 / 10 = 4,0 > 3 → ya no es candidato; quedan los
      dos sin pareja (el AIS tiene el centro dentro de la huella).
    """
    d = det("D1", 0, 0, SIGMA_DET)
    a = ais(A1, 40, 0, 50, age_s=240, stale=True)

    normalizado = correlar([d], [a])
    assert resumen(normalizado) == Counter([("ambigua", "D1", A1)])
    assert motivos(normalizado[0].note) == {NOTA_OBSOLETO}

    fijo = correlate([d], [a], HUELLA, replace(CONFIG, fixed_scale_m=10.0))
    assert resumen(fijo) == Counter([
        ("deteccion_sin_ais", "D1", None),
        ("ais_sin_deteccion", None, A1),
    ])
    assert buscar(fijo, "D1", None).candidates == ()  # fuera de la barrera: no es candidato
    assert motivos(buscar(fijo, None, A1).note) == {NOTA_OBSOLETO_SIN_PAREJA}


# --- Casos de prueba ---------------------------------------------------------------


def test_cp01_pareja_clara():
    """CP-01: D(0,0) σ10 y A(5,0) σ10, coste ≈ 0,35. Una sola pareja compatible."""
    d, a = det("D1", 0, 0, 10), ais(A1, 5, 0, 10)
    resultados = correlar([d], [a])

    assert resumen(resultados) == Counter([("compatible", "D1", A1)])
    r = resultados[0]
    assert r.note == ""
    assert r.distance_m == pytest.approx(5.0)
    assert r.normalized_cost == pytest.approx(5 / math.sqrt(200))  # ≈ 0,354


def test_cp02_fuera_de_barrera_nunca_compatible():
    """CP-02: D(0,0) σ5 y A(50,0) σ5, coste ≈ 7,1 > 3. Quedan los dos sin pareja."""
    d, a = det("D1", 0, 0, 5), ais(A1, 50, 0, 5)
    resultados = correlar([d], [a])

    assert resumen(resultados) == Counter([
        ("deteccion_sin_ais", "D1", None),
        ("ais_sin_deteccion", None, A1),
    ])


def test_cp03_reparto_global():
    """CP-03: el reparto óptimo global no es el voraz.

    A1(0,0), A2(20,45; 5,89), D1(10,0), D2(−11,0), duda 10. D1–A1 es el par
    más barato (1,0), pero elegirlo deja a D2 sin pareja (D2–A2 = 3,2 > 3).
    El reparto debe dar D1–A2 (1,2) y D2–A1 (1,1), y las dos parejas son
    ambiguas porque cada una tiene una alternativa cercana (D1–A1).
    """
    d1, d2 = det("D1", 10, 0, SIGMA_DET), det("D2", -11, 0, SIGMA_DET)
    a1, a2 = ais(A1, 0, 0, SIGMA_AIS), ais(A2, 20.45, 5.89, SIGMA_AIS)
    # Comprobación de los datos del caso (no depende de correlate).
    assert coste(d1, a1) == pytest.approx(1.0, abs=0.01)
    assert coste(d1, a2) == pytest.approx(1.2, abs=0.01)
    assert coste(d2, a1) == pytest.approx(1.1, abs=0.01)
    assert coste(d2, a2) == pytest.approx(3.2, abs=0.01)

    resultados = correlar([d1, d2], [a1, a2])

    assert resumen(resultados) == Counter([
        ("ambigua", "D1", A2),
        ("ambigua", "D2", A1),
    ])
    d1_a2 = buscar(resultados, "D1", A2)
    d2_a1 = buscar(resultados, "D2", A1)
    assert motivos(d1_a2.note) == {NOTA_ALTERNATIVA}
    assert motivos(d2_a1.note) == {NOTA_ALTERNATIVA}
    # Alternativas dentro de la barrera: A1 para D1, D1 para A1 (D2–A2 queda fuera).
    assert ids_candidatos(d1_a2) == [A1]
    assert ids_candidatos(d2_a1) == ["D1"]


def test_cp04_alternativa_cercana():
    """CP-04: D(0,0); A1(10,0) coste 1,0; A2(0,16) coste 1,6; duda 10.

    D se empareja con A1, pero A2 solo cuesta 0,6 más (< 1): ambigua. A2 queda
    sin pareja dentro de la huella y conserva a D como candidato.
    """
    d = det("D1", 0, 0, SIGMA_DET)
    a1, a2 = ais(A1, 10, 0, SIGMA_AIS), ais(A2, 0, 16, SIGMA_AIS)
    resultados = correlar([d], [a1, a2])

    assert resumen(resultados) == Counter([
        ("ambigua", "D1", A1),
        ("ais_sin_deteccion", None, A2),
    ])
    assert motivos(buscar(resultados, "D1", A1).note) == {NOTA_ALTERNATIVA}
    sin_pareja = buscar(resultados, None, A2)
    assert ids_candidatos(sin_pareja) == ["D1"]
    assert sin_pareja.candidates[0].normalized_cost == pytest.approx(1.6)


def test_cp05_cerca_de_la_barrera():
    """CP-05: D(0,0); A(27,0), coste 2,7 (entre k_borde 2,5 y k_gate 3). Ambigua."""
    resultados = correlar([det("D1", 0, 0, SIGMA_DET)], [ais(A1, 27, 0, SIGMA_AIS)])

    assert resumen(resultados) == Counter([("ambigua", "D1", A1)])
    assert motivos(resultados[0].note) == {NOTA_BARRERA}


def test_cp06_ais_obsoleto():
    """CP-06: D(0,0); A(5,0), coste 0,5, pero el AIS tiene 90 s y es stale. Ambigua."""
    resultados = correlar([det("D1", 0, 0, SIGMA_DET)],
                          [ais(A1, 5, 0, SIGMA_AIS, age_s=90, stale=True)])

    assert resumen(resultados) == Counter([("ambigua", "D1", A1)])
    assert motivos(resultados[0].note) == {NOTA_OBSOLETO}


def test_cp07_ais_fuera_sin_pareja_no_se_informa():
    """CP-07: D(90,0); A(135,0) fuera de la huella, coste 4,5 > 3.

    D queda como detección sin AIS; A, con el centro fuera y sin pareja, no aparece.
    """
    resultados = correlar([det("D1", 90, 0, SIGMA_DET)], [ais(A1, 135, 0, SIGMA_AIS)])

    assert resumen(resultados) == Counter([("deteccion_sin_ais", "D1", None)])


def test_cp08_ais_sin_deteccion():
    """CP-08: A(0,0) σ8, reciente, sin detecciones. AIS sin detección y sin nota."""
    resultados = correlar([], [ais(A1, 0, 0, SIGMA_AIS)])

    assert resumen(resultados) == Counter([("ais_sin_deteccion", None, A1)])
    assert resultados[0].note == ""


def test_cp09_ais_fuera_de_la_huella():
    """CP-09: A(150,0) σ8, 50 m fuera de la huella, sin detecciones. No se informa."""
    assert correlar([], [ais(A1, 150, 0, SIGMA_AIS)]) == []


def test_cp10_ais_obsoleto_sin_pareja():
    """CP-10: A(0,0) σ130, 240 s, stale, sin detecciones.

    Se informa como AIS sin detección, con dos notas: obsoleto (puede haber
    salido de la foto) y cerca del borde (σ 130 m > 75 m hasta el borde).
    """
    resultados = correlar([], [ais(A1, 0, 0, 130, age_s=240, stale=True)])

    assert resumen(resultados) == Counter([("ais_sin_deteccion", None, A1)])
    assert motivos(resultados[0].note) == {NOTA_OBSOLETO_SIN_PAREJA, NOTA_BORDE}


def test_cp11a_ais_con_centro_fuera_y_circulo_dentro():
    """CP-11 (a): A(105,0) σ20; el centro está fuera aunque el círculo entre. No se informa."""
    assert correlar([], [ais(A1, 105, 0, 20)]) == []


def test_cp11b_ais_con_centro_dentro_cerca_del_borde():
    """CP-11 (b): A(95,0) σ20; centro dentro, a 5 m del borde (< 20). Nota de borde."""
    resultados = correlar([], [ais(A1, 95, 0, 20)])

    assert resumen(resultados) == Counter([("ais_sin_deteccion", None, A1)])
    assert motivos(resultados[0].note) == {NOTA_BORDE}


def test_cp12_varias_parejas_independientes():
    """CP-12: D1(−60,0), D2(0,0), D3(60,0); A1(−55,0), A2(5,0); duda 10.

    D1–A1 y D2–A2 (coste 0,5 cada una, sin alternativas) son compatibles; D3
    no tiene AIS dentro de la barrera.
    """
    detecciones = [det("D1", -60, 0, SIGMA_DET), det("D2", 0, 0, SIGMA_DET),
                   det("D3", 60, 0, SIGMA_DET)]
    posiciones = [ais(A1, -55, 0, SIGMA_AIS), ais(A2, 5, 0, SIGMA_AIS)]
    resultados = correlar(detecciones, posiciones)

    assert resumen(resultados) == Counter([
        ("compatible", "D1", A1),
        ("compatible", "D2", A2),
        ("deteccion_sin_ais", "D3", None),
    ])


def test_cp13a_sin_datos():
    """CP-13 (a): sin detecciones ni AIS. Lista vacía."""
    assert correlar([], []) == []


def test_cp13b_solo_deteccion():
    """CP-13 (b): solo D(0,0). Una detección sin AIS."""
    resultados = correlar([det("D1", 0, 0, SIGMA_DET)], [])

    assert resumen(resultados) == Counter([("deteccion_sin_ais", "D1", None)])


def test_cp13c_solo_ais():
    """CP-13 (c): solo A(0,0) σ8. Un AIS sin detección."""
    resultados = correlar([], [ais(A1, 0, 0, SIGMA_AIS)])

    assert resumen(resultados) == Counter([("ais_sin_deteccion", None, A1)])


@pytest.mark.parametrize("detecciones, posiciones", [
    # det_id repetido
    ([det("D1", 0, 0, SIGMA_DET), det("D1", 50, 0, SIGMA_DET)], []),
    # MMSI repetido (caso límite conocido: dos barcos con el mismo MMSI)
    ([], [ais(A1, 0, 0, SIGMA_AIS), ais(A1, 50, 0, SIGMA_AIS)]),
], ids=["det_id_repetido", "mmsi_repetido"])
def test_cp13d_identificadores_repetidos(detecciones, posiciones):
    """CP-13 (d): un det_id o un MMSI repetido en la entrada lanza ValueError."""
    with pytest.raises(ValueError):
        correlar(detecciones, posiciones)


def test_cp14_coste_igual_a_la_barrera():
    """CP-14: D(0,0); A(30,0), coste 3,0 exacto. La barrera incluye el límite.

    El par es válido (solo se excluye c > k_gate) y, por estar por encima de
    k_borde, es ambiguo.
    """
    d, a = det("D1", 0, 0, SIGMA_DET), ais(A1, 30, 0, SIGMA_AIS)
    assert coste(d, a) == 3.0  # exacto: 30 / √100, sin redondeo

    resultados = correlar([d], [a])

    assert resumen(resultados) == Counter([("ambigua", "D1", A1)])
    assert resultados[0].normalized_cost == 3.0
    assert motivos(resultados[0].note) == {NOTA_BARRERA}


def test_cp15_alternativa_claramente_peor():
    """CP-15: D(0,0); A1(5,0) coste 0,5; A2(0,20) coste 2,0; duda 10.

    La alternativa cuesta 1,5 más (≥ 1): D–A1 es compatible, con A2 en
    candidates. A2 queda sin pareja dentro de la huella.
    """
    d = det("D1", 0, 0, SIGMA_DET)
    a1, a2 = ais(A1, 5, 0, SIGMA_AIS), ais(A2, 0, 20, SIGMA_AIS)
    resultados = correlar([d], [a1, a2])

    assert resumen(resultados) == Counter([
        ("compatible", "D1", A1),
        ("ais_sin_deteccion", None, A2),
    ])
    pareja = buscar(resultados, "D1", A1)
    assert pareja.note == ""
    assert ids_candidatos(pareja) == [A2]


def test_cp16_la_huella_no_impide_emparejar():
    """CP-16: D(95,0); A(103,0) con el centro fuera de la huella, coste 0,8.

    Para emparejar se usan todos los AIS: la pareja es compatible.
    """
    resultados = correlar([det("D1", 95, 0, SIGMA_DET)], [ais(A1, 103, 0, SIGMA_AIS)])

    assert resumen(resultados) == Counter([("compatible", "D1", A1)])
    assert resultados[0].note == ""


def test_cp17_el_orden_de_entrada_no_cambia_el_resultado():
    """CP-17: los datos de CP-03 con las listas en orden inverso dan lo mismo."""
    detecciones = [det("D1", 10, 0, SIGMA_DET), det("D2", -11, 0, SIGMA_DET)]
    posiciones = [ais(A1, 0, 0, SIGMA_AIS), ais(A2, 20.45, 5.89, SIGMA_AIS)]

    directo = correlar(detecciones, posiciones)
    inverso = correlar(detecciones[::-1], posiciones[::-1])

    assert resumen(inverso) == resumen(directo)
    assert resumen(inverso) == Counter([("ambigua", "D1", A2), ("ambigua", "D2", A1)])


def test_cp18_alternativa_mas_barata_que_la_pareja():
    """CP-18: el reparto da a D1 su segunda opción; la diferencia con signo lo detecta.

    A1(0,0), A2(−25,0), D1(−5,0), D2(6,0), duda 10. Costes: D1–A1 0,5;
    D1–A2 2,0; D2–A1 0,6; D2–A2 3,1 (> 3). El reparto da D1–A2 y D2–A1. D1
    tiene una alternativa más barata que su pareja (0,5 − 2,0 < 1): con valor
    absoluto saldría «compatible», que sería el error peligroso. Las dos son
    ambiguas.
    """
    d1, d2 = det("D1", -5, 0, SIGMA_DET), det("D2", 6, 0, SIGMA_DET)
    a1, a2 = ais(A1, 0, 0, SIGMA_AIS), ais(A2, -25, 0, SIGMA_AIS)
    # Comprobación de los datos del caso (no depende de correlate).
    assert coste(d1, a1) == pytest.approx(0.5)
    assert coste(d1, a2) == pytest.approx(2.0)
    assert coste(d2, a1) == pytest.approx(0.6)
    assert coste(d2, a2) == pytest.approx(3.1)

    resultados = correlar([d1, d2], [a1, a2])

    assert resumen(resultados) == Counter([
        ("ambigua", "D1", A2),
        ("ambigua", "D2", A1),
    ])
    assert motivos(buscar(resultados, "D1", A2).note) == {NOTA_ALTERNATIVA}
    assert motivos(buscar(resultados, "D2", A1).note) == {NOTA_ALTERNATIVA}
