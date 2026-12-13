# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de las métricas de la validación de la georreferenciación (A7): MET-01 a MET-20.

MET-01 a MET-14 son los casos de la propuesta de la A7, aprobados por el autor
el 13/12. MET-15 a MET-18 (intervalo bootstrap por fotograma) se añadieron al
escribir los tests: el autor decidió (duda 2) que el bootstrap vaya al lado del
criterio, así que necesita sus propios casos. MET-19 y MET-20 se añadieron
tras las mutaciones.
"""

import math

import numpy as np
import pytest

from tfg_uas_ais.evaluation.georef_validation import (
    STATUS_IMPOSSIBLE_TELEMETRY,
    STATUS_REJECTED_MIN_ANGLE,
    STATUS_SITUATED,
    STATUS_UNRELIABLE,
    compute_expected_coverage,
    compute_frame_bootstrap_interval,
    compute_mahalanobis_distance,
    compute_wilson_interval,
    count_within,
    decompose_error_along_ray,
    meets_three_sigma_criterion,
    summarize_trials,
)

# Tolerancia para lo que debe salir exacto: solo absorbe redondeos.
EXACT_TOLERANCE = 1e-9
SEED = 20261213
# Remuestreos del bootstrap en los tests: pocos, para que sean rápidos; los
# casos no dependen de la cifra exacta.
TEST_N_RESAMPLES = 2000


# --- MET-01 a MET-03: error en la dirección del rayo y transversal ------------------------


@pytest.mark.parametrize(
    "error_m, ray_azimuth_deg, expected_components_m",
    [((0.0, 5.0), 0.0, (5.0, 0.0)),     # MET-01: rayo al norte, error hacia el norte
     ((3.0, 4.0), 90.0, (3.0, -4.0)),   # MET-02: rayo al este; el norte queda a la izquierda
     ((0.0, -2.0), 0.0, (-2.0, 0.0)),   # MET-03: error hacia el dron: negativo
     ((1.0, 0.0), 0.0, (0.0, 1.0))],    # rayo al norte, error al este: a la derecha
)
def test_met01_a_03_decompose_error_along_ray(error_m, ray_azimuth_deg, expected_components_m):
    """MET-01 a MET-03: componente en la dirección del rayo (+ = la estimación queda
    más lejos que la verdad) y transversal (+ = a la derecha del rayo)."""
    assert decompose_error_along_ray(*error_m, ray_azimuth_deg) == pytest.approx(
        expected_components_m, abs=EXACT_TOLERANCE)


# --- MET-04 a MET-07: distancia de Mahalanobis --------------------------------------------


def build_covariance_from_axes(major_sigma_m, minor_sigma_m, major_axis_azimuth_deg):
    """Covarianza (var_e, var_n, cov) de una elipse con esos semiejes y orientación."""
    azimuth_rad = math.radians(major_axis_azimuth_deg)
    major_axis = np.array([math.sin(azimuth_rad), math.cos(azimuth_rad)])
    minor_axis = np.array([math.cos(azimuth_rad), -math.sin(azimuth_rad)])
    covariance = (major_sigma_m ** 2 * np.outer(major_axis, major_axis)
                  + minor_sigma_m ** 2 * np.outer(minor_axis, minor_axis))
    return covariance[0, 0], covariance[1, 1], covariance[0, 1]


@pytest.mark.parametrize(
    "error_m, covariance, expected_distance",
    [((3.0, 4.0), (25.0, 25.0, 0.0), 1.0),     # MET-04: círculo de σ = 5, error de 5 m
     ((10.0, 0.0), (100.0, 1.0, 0.0), 1.0),    # MET-05: elipse alargada al este, error al este
     ((0.0, 1.0), (100.0, 1.0, 0.0), 1.0),     # MET-05: la misma, error de 1 m al norte
     ((0.0, 10.0), (100.0, 1.0, 0.0), 10.0)],  # MET-05: 10 m al norte son 10 σ menores
)
def test_met04_05_mahalanobis_con_covarianzas_conocidas(error_m, covariance, expected_distance):
    """MET-04 y MET-05: el mismo error de 10 m vale 1 σ en el eje largo y 10 σ en el
    corto: por eso la elipse y el círculo dan coberturas distintas."""
    assert compute_mahalanobis_distance(*error_m, *covariance) == pytest.approx(
        expected_distance, abs=EXACT_TOLERANCE)


def test_met06_mahalanobis_con_la_elipse_girada():
    """MET-06: elipse de σ 10 y 2 m con el eje largo hacia el noreste (45°); un
    error de 10 m sobre ese eje vale 1, y uno de 2 m en la perpendicular también."""
    covariance = build_covariance_from_axes(10.0, 2.0, 45.0)
    along_major_m = (10.0 * math.sin(math.radians(45.0)), 10.0 * math.cos(math.radians(45.0)))
    along_minor_m = (2.0 * math.cos(math.radians(45.0)), -2.0 * math.sin(math.radians(45.0)))
    assert compute_mahalanobis_distance(*along_major_m, *covariance) == pytest.approx(
        1.0, abs=EXACT_TOLERANCE)
    assert compute_mahalanobis_distance(*along_minor_m, *covariance) == pytest.approx(
        1.0, abs=EXACT_TOLERANCE)


@pytest.mark.parametrize(
    "covariance",
    [(math.nan, math.nan, math.nan),   # sin nube (detección no fiable sin σ)
     (4.0, 1.0, 2.0),                  # singular: determinante 4 · 1 − 2² = 0
     (0.0, 0.0, 0.0)],                 # nube de un solo punto
)
def test_met07_mahalanobis_sin_covarianza_invertible_da_nan(covariance):
    """MET-07: sin covarianza invertible devuelve NaN, sin excepción."""
    assert math.isnan(compute_mahalanobis_distance(1.0, 1.0, *covariance))


# --- MET-08: recuento dentro de k σ (frontera) ----------------------------------------------


def test_met08_count_within_el_limite_cuenta_como_dentro():
    """MET-08: un error de exactamente k σ cuenta como dentro; uno justo mayor, fuera."""
    assert count_within([0.5, 1.0, 1.0 + 1e-9, 2.5], 1.0) == (2, 4)


def test_met08_count_within_rechaza_valores_no_finitos():
    """MET-08: un error normalizado NaN no se cuenta en silencio como «fuera»: ValueError."""
    with pytest.raises(ValueError):
        count_within([0.5, math.nan], 1.0)


# --- MET-09 y MET-10: intervalo de Wilson y cobertura esperada -------------------------------


@pytest.mark.parametrize(
    "successes, trials, expected_interval",
    [(0, 100, (0.0, 0.0370)),         # 0 de 100: el límite superior no es 0
     (10, 100, (0.0552, 0.1744))],    # 10 de 100 (Wilson, 1927; calculado a mano)
)
def test_met09_intervalo_de_wilson(successes, trials, expected_interval):
    """MET-09: intervalo de Wilson al 95 % con valores calculados a mano (4 decimales)."""
    assert compute_wilson_interval(successes, trials) == pytest.approx(expected_interval,
                                                                      abs=1e-4)


def test_met09_wilson_sin_pruebas_lanza_error():
    """MET-09: sin pruebas no hay proporción: ValueError."""
    with pytest.raises(ValueError):
        compute_wilson_interval(0, 0)


@pytest.mark.parametrize(
    "sigma_multiple, expected_coverage",
    [(1.0, 0.3935), (2.0, 0.8647), (3.0, 0.9889)],
)
def test_met10_cobertura_esperada_chi2_con_dos_grados(sigma_multiple, expected_coverage):
    """MET-10: con error normal en dos ejes, dentro de k σ queda 1 − e^(−k²/2)."""
    assert compute_expected_coverage(sigma_multiple) == pytest.approx(expected_coverage, abs=1e-4)


# --- MET-11 a MET-13: resumen de un grupo de pruebas -----------------------------------------


def make_row(status, frame_key, error_m=None, normalized_error=None, mahalanobis_distance=None,
             along_ray_error_m=None, across_ray_error_m=None):
    """Fila de una prueba con los campos que lee summarize_trials."""
    return dict(status=status, frame_key=frame_key, error_m=error_m,
                normalized_error=normalized_error, mahalanobis_distance=mahalanobis_distance,
                along_ray_error_m=along_ray_error_m, across_ray_error_m=across_ray_error_m)


MIXED_ROWS = [
    make_row(STATUS_SITUATED, "f1", 1.0, 0.5, 0.4, 1.0, 0.0),
    make_row(STATUS_SITUATED, "f1", 2.0, 1.5, 1.2, -1.0, 1.0),
    make_row(STATUS_SITUATED, "f2", 3.0, 2.5, 2.0, 3.0, -1.0),
    make_row(STATUS_UNRELIABLE, "f2", 50.0, 9.0, 9.0, 50.0, 0.0),
    make_row(STATUS_REJECTED_MIN_ANGLE, "f3"),
    make_row(STATUS_IMPOSSIBLE_TELEMETRY, "f4"),
]


def summarize(rows):
    """summarize_trials con un rng fijo y pocos remuestreos."""
    return summarize_trials(rows, rng=np.random.default_rng(SEED), n_resamples=TEST_N_RESAMPLES)


def test_met11_las_no_fiables_y_las_rechazadas_quedan_fuera_de_la_cobertura():
    """MET-11: la cobertura y el error se miden solo con las situadas (3); la no fiable
    tiene su error aparte (50 m) y las rechazadas y la telemetría imposible solo
    cuentan en los porcentajes (1 de 6 cada una)."""
    summary = summarize(MIXED_ROWS)
    assert summary["n_trials"] == 6
    assert summary["n_situated"] == 3
    assert summary["pct_unreliable"] == pytest.approx(100 / 6)
    assert summary["pct_rejected_min_angle"] == pytest.approx(100 / 6)
    assert summary["pct_impossible_telemetry"] == pytest.approx(100 / 6)
    assert summary["circle_within_1sigma"] == pytest.approx(1 / 3)
    assert summary["circle_within_2sigma"] == pytest.approx(2 / 3)
    assert summary["circle_within_3sigma"] == pytest.approx(1.0)
    assert summary["mahalanobis_within_1sigma"] == pytest.approx(1 / 3)
    assert summary["mahalanobis_within_2sigma"] == pytest.approx(1.0)
    assert summary["error_mean_m"] == pytest.approx(2.0)
    assert summary["unreliable_error_median_m"] == pytest.approx(50.0)
    assert summary["expected_within_3sigma"] == pytest.approx(0.9889, abs=1e-4)


def test_met12_un_grupo_vacio_da_valores_vacios():
    """MET-12: sin pruebas (o sin ninguna situada) los valores son None, sin excepción."""
    for rows in ([], [make_row(STATUS_REJECTED_MIN_ANGLE, "f1")]):
        summary = summarize(rows)
        assert summary["error_mean_m"] is None
        assert summary["circle_within_1sigma"] is None
        assert summary["circle_within_1sigma_bootstrap_low"] is None
        assert summary["meets_three_sigma_criterion"] is None


def test_met13_media_mediana_percentil_90_y_sesgo_en_el_rayo():
    """MET-13: errores 1, 2, 3 y 10 m: media 4, mediana 2,5 y p90 (interpolación
    lineal de NumPy) 3 + 0,7 · 7 = 7,9. Sesgo en el rayo: media de 1, −1, 3 y 9 = 3."""
    rows = [make_row(STATUS_SITUATED, f"f{index}", error_m, 0.1, 0.1, along_m, 0.0)
            for index, (error_m, along_m) in enumerate([(1.0, 1.0), (2.0, -1.0), (3.0, 3.0),
                                                        (10.0, 9.0)])]
    summary = summarize(rows)
    assert summary["error_mean_m"] == pytest.approx(4.0)
    assert summary["error_median_m"] == pytest.approx(2.5)
    assert summary["error_p90_m"] == pytest.approx(7.9)
    assert summary["along_ray_error_mean_m"] == pytest.approx(3.0)


# --- MET-14: criterio de aprobado ------------------------------------------------------------


@pytest.mark.parametrize(
    "outside_count, trials, expected_pass",
    [(11, 1000, True),    # exactamente 1,1 % fuera de 3 σ: aprueba
     (12, 1000, False)],  # 1,2 %: no aprueba
)
def test_met14_criterio_de_3_sigma_frontera(outside_count, trials, expected_pass):
    """MET-14: aprueba si fuera de 3 σ queda como mucho el 1,1 % (decisión del autor)."""
    assert meets_three_sigma_criterion(outside_count, trials) == expected_pass


# --- MET-15 a MET-18: intervalo bootstrap por fotograma ---------------------------------------


def bootstrap(inside_by_frame, total_by_frame, seed=SEED):
    """compute_frame_bootstrap_interval con un rng nuevo y pocos remuestreos."""
    return compute_frame_bootstrap_interval(inside_by_frame, total_by_frame,
                                            rng=np.random.default_rng(seed),
                                            n_resamples=TEST_N_RESAMPLES)


def test_met15_si_todos_los_fotogramas_dan_lo_mismo_el_intervalo_es_un_punto():
    """MET-15: 4 fotogramas de tamaños distintos (10, 100, 50 y 20 cajas) con el 10 %
    dentro en cada uno: remuestreando fotogramas enteros sale siempre 0,1, así que
    el intervalo es (0,1; 0,1). Los tamaños distintos comprueban el emparejamiento:
    si se mezclaran los «dentro» de unos fotogramas con los totales de otros, la
    proporción variaría y el intervalo se abriría."""
    assert bootstrap([1, 10, 5, 2], [10, 100, 50, 20]) == pytest.approx((0.1, 0.1),
                                                                        abs=EXACT_TOLERANCE)


def test_met16_con_cajas_correladas_el_bootstrap_es_mas_ancho_que_wilson():
    """MET-16: 20 fotogramas de 50 cajas; en 18 están todas dentro y en 2 todas fuera
    (las cajas de un fotograma comparten el error de la telemetría). Proporción
    0,9 en los dos casos, pero Wilson trata las 1.000 cajas como independientes
    (anchura ≈ 0,04) y el bootstrap ve que solo hay 20 fotogramas (anchura ≈ 0,25).
    Se exige que sea al menos 3 veces más ancho y que contenga 0,9."""
    inside_by_frame = [50] * 18 + [0] * 2
    total_by_frame = [50] * 20
    bootstrap_low, bootstrap_high = bootstrap(inside_by_frame, total_by_frame)
    wilson_low, wilson_high = compute_wilson_interval(900, 1000)
    assert bootstrap_low <= 0.9 <= bootstrap_high
    assert bootstrap_high - bootstrap_low > 3 * (wilson_high - wilson_low)


def test_met17_bootstrap_reproducible_con_la_misma_semilla():
    """MET-17: misma semilla, mismo intervalo; la aleatoriedad sale solo del rng."""
    inside_by_frame, total_by_frame = [3, 5, 9, 2, 7], [10, 10, 10, 10, 10]
    assert bootstrap(inside_by_frame, total_by_frame) == bootstrap(inside_by_frame,
                                                                   total_by_frame)


@pytest.mark.parametrize(
    "inside_by_frame, total_by_frame",
    [([1, 2], [3]),       # longitudes distintas
     ([], []),            # sin fotogramas
     ([5], [10]),         # un solo fotograma: no hay nada que remuestrear
     ([0, 0], [0, 0]),    # ninguna prueba en ningún fotograma
     ([4], [3])],         # más dentro que pruebas
)
def test_met18_bootstrap_rechaza_entradas_no_validas(inside_by_frame, total_by_frame):
    """MET-18: entradas imposibles lanzan ValueError."""
    with pytest.raises(ValueError):
        bootstrap(inside_by_frame, total_by_frame)


# --- MET-19 y MET-20: criterio y bootstrap dentro del resumen (añadidos tras las mutaciones) --


@pytest.mark.parametrize(
    "circle_outside_count, mahalanobis_outside_count, expected_pass",
    [(0, 2, True),    # el círculo cubre todo; Mahalanobis dejaría fuera el 2 %
     (2, 0, False)],  # el círculo deja fuera el 2 %; Mahalanobis cubriría todo
)
def test_met19_el_criterio_del_resumen_se_aplica_al_circulo(circle_outside_count,
                                                            mahalanobis_outside_count,
                                                            expected_pass):
    """MET-19: 100 cajas situadas en 10 fotogramas. El criterio de aprobado del resumen
    se decide con el círculo (error / σ), no con Mahalanobis (decisión del autor).
    Añadido tras las mutaciones (13/12): sin él, calcularlo con Mahalanobis no se notaba."""
    rows = [make_row(STATUS_SITUATED, f"f{index % 10}", 1.0,
                     5.0 if index < circle_outside_count else 0.5,
                     5.0 if index < mahalanobis_outside_count else 0.5, 0.0, 0.0)
            for index in range(100)]
    assert summarize(rows)["meets_three_sigma_criterion"] == expected_pass


def test_met20_con_un_solo_fotograma_no_hay_bootstrap_pero_si_wilson():
    """MET-20: si todas las cajas situadas son del mismo fotograma, el intervalo
    bootstrap queda vacío (None) y el de Wilson se calcula igual."""
    rows = [make_row(STATUS_SITUATED, "f1", 1.0, 0.5, 0.5, 0.0, 0.0) for _ in range(5)]
    summary = summarize(rows)
    assert summary["circle_within_1sigma_bootstrap_low"] is None
    assert summary["circle_within_1sigma_wilson_low"] is not None
