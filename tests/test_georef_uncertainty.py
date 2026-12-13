# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la incertidumbre por Monte Carlo (D21): casos U-01 a U-20.

U-01 a U-10 parten de las ideas del autor; Claude les dio valores esperados y
el autor los validó el 12/12. U-11 a U-15 los propuso Claude y el autor los
validó también el 12/12. U-16 a U-20 (covarianza completa de la nube, que la
validación A7 necesita para la distancia de Mahalanobis) los propuso Claude y
el autor aprobó el diseño el 13/12 (casos UNC-C1 a UNC-C6 de la propuesta).

Datos comunes, salvo que el caso diga otra cosa: imagen de 3840 × 2160 px con
65° de campo de visión horizontal, ángulo mínimo 5°, semilla fija. Cada caso
activa solo los errores que nombra; los demás valen 0.

Los márgenes de los casos con azar se calcularon aparte con miles de semillas
(10.000 en U-02, 2.000 en U-05) o con la desviación de la binomial (U-06, U-11),
de modo que el resultado no dependa de la suerte de la semilla y una
implementación equivocada quede fuera del margen.
"""

import math

import numpy as np
import pytest

from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig, project_pixel_to_water
from tfg_uas_ais.georef.uncertainty import (
    GeorefErrorConfig,
    GeorefEstimate,
    compute_cloud_covariance,
    decide_reliable,
    estimate_georef_uncertainty,
    project_perturbed_samples,
    summarize_sample_cloud,
)

CAMERA = CameraConfig()
GEOREF_CONFIG = GeorefConfig()
# Semilla fija de los tests (cualquier valor vale: los márgenes se calcularon
# con miles de semillas distintas).
SEED = 20261212
# m, tolerancia para lo que debe salir exacto: solo absorbe redondeos.
EXACT_TOLERANCE_M = 1e-9
# Detección típica de los casos sin vista especial: 50 m, pitch 45°, rumbo 30°,
# roll 0° y un píxel algo a la derecha y por debajo del centro.
TYPICAL_FLIGHT = dict(camera_height_m=50.0, pitch_below_horizon_deg=45.0,
                      heading_deg=30.0, roll_deg=0.0)
TYPICAL_PIXEL_PX = (2500.0, 1500.0)
# Centro de la imagen.
CENTER_PIXEL_PX = (1920.0, 1080.0)


def make_error_config(**overrides):
    """GeorefErrorConfig con todos los errores a 0 salvo los que se pasan."""
    zero_errors = dict(pitch_sigma_deg=0.0, roll_sigma_deg=0.0, heading_sigma_deg=0.0,
                       horizontal_fov_sigma_deg=0.0, height_sigma_m=0.0,
                       gps_sigma_per_axis_m=0.0)
    return GeorefErrorConfig(**{**zero_errors, **overrides})


def estimate_with_defaults(pixel_px, *, error_config, seed=SEED, **flight):
    """Llama a estimate_georef_uncertainty con los datos comunes y un rng nuevo."""
    return estimate_georef_uncertainty(
        pixel_px[0], pixel_px[1], **flight, camera=CAMERA, georef_config=GEOREF_CONFIG,
        error_config=error_config, rng=np.random.default_rng(seed))


def project_samples_with_defaults(pixel_px, *, error_config, seed=SEED, **flight):
    """Llama a project_perturbed_samples con los datos comunes y un rng nuevo."""
    return project_perturbed_samples(
        pixel_px[0], pixel_px[1], **flight, camera=CAMERA, georef_config=GEOREF_CONFIG,
        error_config=error_config, rng=np.random.default_rng(seed))


def compute_normal_cdf(z):
    """Probabilidad de que una normal estándar quede por debajo de z (Φ(z))."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# --- U-01 a U-04: valores conocidos ------------------------------------------------------


def test_u01_sin_errores_la_sigma_es_cero_y_la_posicion_la_nominal():
    """U-01: con todos los errores a 0 todas las muestras caen en el punto nominal."""
    estimate = estimate_with_defaults(TYPICAL_PIXEL_PX, error_config=make_error_config(),
                                      **TYPICAL_FLIGHT)
    nominal_x_m, nominal_y_m = project_pixel_to_water(
        *TYPICAL_PIXEL_PX, **TYPICAL_FLIGHT, camera=CAMERA, min_angle_below_horizon_deg=5.0)
    assert estimate.x_m == pytest.approx(nominal_x_m, abs=EXACT_TOLERANCE_M)
    assert estimate.y_m == pytest.approx(nominal_y_m, abs=EXACT_TOLERANCE_M)
    assert estimate.sigma_m == pytest.approx(0.0, abs=EXACT_TOLERANCE_M)
    assert estimate.minor_sigma_m == pytest.approx(0.0, abs=EXACT_TOLERANCE_M)
    assert estimate.rejected_fraction == 0.0
    assert estimate.is_reliable


def test_u02_solo_gps_da_sigma_de_unos_2_m_en_los_dos_ejes():
    """U-02: con solo el error de GPS (2 m por eje) la nube es un círculo de σ ≈ 2 m.

    Con 10.000 semillas sale σ mayor entre 1,915 y 2,193 y σ menor entre 1,803 y
    2,092; se admite [1,8; 2,3]. Falla si el GPS no se aplica (0), si se aplica
    dos veces (4) o solo en un eje (σ menor ≈ 0).
    """
    estimate = estimate_with_defaults(TYPICAL_PIXEL_PX,
                                      error_config=make_error_config(gps_sigma_per_axis_m=2.0),
                                      **TYPICAL_FLIGHT)
    assert 1.8 <= estimate.sigma_m <= 2.3
    assert 1.8 <= estimate.minor_sigma_m <= 2.3


def test_u03_cenital_solo_altura_el_centro_no_se_mueve():
    """U-03: mirando en vertical, el centro de la imagen cae siempre justo debajo del
    UAS, sea cual sea la altura: σ = 0."""
    estimate = estimate_with_defaults(
        CENTER_PIXEL_PX, error_config=make_error_config(height_sigma_m=4.0),
        camera_height_m=50.0, pitch_below_horizon_deg=90.0, heading_deg=0.0, roll_deg=0.0)
    assert estimate.sigma_m == pytest.approx(0.0, abs=EXACT_TOLERANCE_M)


def test_u04_cenital_solo_altura_la_sigma_crece_con_la_distancia_al_centro():
    """U-04: mirando en vertical, el punto está a altura · desplazamiento / focal del
    punto bajo el UAS: proporcional a la altura y al desplazamiento en píxeles. Con
    la misma semilla, el píxel al doble de distancia del centro tiene el doble de σ
    (exacto), y la nube es una recta (σ menor ≈ 0)."""
    flight = dict(camera_height_m=50.0, pitch_below_horizon_deg=90.0, heading_deg=0.0,
                  roll_deg=0.0)
    error_config = make_error_config(height_sigma_m=4.0)
    near_estimate = estimate_with_defaults((1920.0 + 960.0, 1080.0), error_config=error_config,
                                           **flight)
    far_estimate = estimate_with_defaults((1920.0 + 1920.0, 1080.0), error_config=error_config,
                                          **flight)
    # Valor de la σ del píxel cercano, calculado por otro camino: está a
    # altura · 960 / focal del punto bajo el UAS, así que su σ es
    # 4 m · 960 / 3013,796 px = 1,274 m. Se admite ±10 %: la desviación típica de
    # 1.000 muestras varía de una semilla a otra un 2,2 % (1 / √2.000), así que
    # el 10 % son 4,5 veces esa variación. Sin esta comprobación, devolver la σ
    # menor (≈ 0 en esta nube) como sigma_m pasaría el test.
    assert near_estimate.sigma_m == pytest.approx(4.0 * 960.0 / 3013.796, rel=0.10)
    assert far_estimate.sigma_m == pytest.approx(2 * near_estimate.sigma_m, rel=1e-9)
    assert near_estimate.minor_sigma_m == pytest.approx(0.0, abs=EXACT_TOLERANCE_M)
    assert far_estimate.minor_sigma_m == pytest.approx(0.0, abs=EXACT_TOLERANCE_M)


# --- U-05 y U-06: forma de la nube y muestras rechazadas --------------------------------


def test_u05_con_vista_rasante_la_nube_se_alarga_hacia_el_fondo():
    """U-05: 36 m, pitch 15°, píxel central, rumbo 0°, solo error de pitch (1,5°).

    La distancia es D = 36 / tan(pitch), que crece siempre al bajar el pitch, así
    que los percentiles de la distancia salen de los del pitch:
    (p84 − D0) / (D0 − p16) = (D(13,5°) − D(15°)) / (D(15°) − D(16,5°)) ≈ 1,217.
    Se usan 20.000 muestras: con 2.000 semillas el cociente sale entre 1,136 y
    1,286 (con 1.000 muestras bajaba hasta 0,94 y el test dependería de la
    suerte). Se admite ±0,10; una nube simétrica daría 1,0.
    """
    height_m, pitch_deg, pitch_sigma_deg = 36.0, 15.0, 1.5
    valid_points_m, n_rejected = project_samples_with_defaults(
        CENTER_PIXEL_PX,
        error_config=make_error_config(pitch_sigma_deg=pitch_sigma_deg, n_samples=20_000),
        camera_height_m=height_m, pitch_below_horizon_deg=pitch_deg, heading_deg=0.0,
        roll_deg=0.0)
    assert n_rejected == 0
    # Con rumbo 0° y el píxel central, la distancia al UAS es la coordenada norte.
    distances_m = valid_points_m[:, 1]
    nominal_m = height_m / math.tan(math.radians(pitch_deg))
    upper_percentile = 100 * compute_normal_cdf(1.0)  # 84,13 %
    upper_m, lower_m = np.percentile(distances_m, [upper_percentile, 100 - upper_percentile])
    expected_ratio = (
        (height_m / math.tan(math.radians(pitch_deg - pitch_sigma_deg)) - nominal_m)
        / (nominal_m - height_m / math.tan(math.radians(pitch_deg + pitch_sigma_deg))))
    assert (upper_m - nominal_m) / (nominal_m - lower_m) == pytest.approx(expected_ratio, abs=0.10)


def test_u06_cerca_del_angulo_minimo_se_rechaza_la_fraccion_esperada():
    """U-06: píxel central con pitch 6,5° (1,5° por encima del ángulo mínimo) y solo
    error de pitch (1,5°). Con roll 0 el rayo central baja exactamente el pitch, así
    que se rechaza la muestra si el pitch perturbado baja de 5°: probabilidad
    Φ(−1) = 0,1587. Con 1.000 muestras la binomial da una desviación de 0,0116; se
    admiten 5 desviaciones (±0,058). Con más del 5 % rechazado, no es fiable."""
    estimate = estimate_with_defaults(
        CENTER_PIXEL_PX, error_config=make_error_config(pitch_sigma_deg=1.5),
        camera_height_m=50.0, pitch_below_horizon_deg=6.5, heading_deg=0.0, roll_deg=0.0)
    assert estimate.rejected_fraction == pytest.approx(compute_normal_cdf(-1.0), abs=0.058)
    assert not estimate.is_reliable


# --- U-07 a U-09: semilla, umbral y proyección nominal rechazada ------------------------


def test_u07_misma_semilla_mismo_resultado_y_semilla_distinta_resultado_distinto():
    """U-07: la aleatoriedad sale solo del rng que se pasa: con la misma semilla el
    resultado es idéntico; con otra, la σ cambia."""
    first_estimate = estimate_with_defaults(TYPICAL_PIXEL_PX, error_config=GeorefErrorConfig(),
                                            **TYPICAL_FLIGHT)
    repeated_estimate = estimate_with_defaults(TYPICAL_PIXEL_PX, error_config=GeorefErrorConfig(),
                                               **TYPICAL_FLIGHT)
    other_seed_estimate = estimate_with_defaults(TYPICAL_PIXEL_PX,
                                                 error_config=GeorefErrorConfig(),
                                                 seed=SEED + 1, **TYPICAL_FLIGHT)
    assert repeated_estimate == first_estimate
    assert other_seed_estimate.sigma_m != first_estimate.sigma_m


@pytest.mark.parametrize(
    "n_rejected, expected_reliable",
    [(50, True),    # 50 de 1.000 = 5 %: justo en el límite, fiable
     (51, False)],  # 51 de 1.000: supera el 5 %, no fiable
)
def test_u08_decide_reliable_frontera_del_5_por_ciento(n_rejected, expected_reliable):
    """U-08: «no fiable» solo si se supera el 5 % (decisión del autor)."""
    assert decide_reliable(n_rejected, 1000, 0.05) == expected_reliable


def test_u09_si_la_proyeccion_nominal_se_rechaza_no_se_sortea_nada():
    """U-09: con pitch −20° y 10 m la proyección nominal se rechaza: devuelve None y el
    rng queda como estaba (no se ha hecho Monte Carlo)."""
    rng = np.random.default_rng(SEED)
    state_before = rng.bit_generator.state
    estimate = estimate_georef_uncertainty(
        *CENTER_PIXEL_PX, camera_height_m=10.0, pitch_below_horizon_deg=-20.0, heading_deg=0.0,
        roll_deg=0.0, camera=CAMERA, georef_config=GEOREF_CONFIG,
        error_config=GeorefErrorConfig(), rng=rng)
    assert estimate is None
    assert rng.bit_generator.state == state_before


# --- U-10: validación de la configuración -----------------------------------------------


@pytest.mark.parametrize(
    "field_name, invalid_value",
    [("pitch_sigma_deg", -0.1), ("pitch_sigma_deg", math.nan),
     ("roll_sigma_deg", -0.1), ("heading_sigma_deg", -0.1),
     ("horizontal_fov_sigma_deg", -0.1), ("height_sigma_m", -0.1),
     ("gps_sigma_per_axis_m", -0.1), ("gps_sigma_per_axis_m", math.inf),
     ("n_samples", 1), ("n_samples", 0), ("n_samples", 1000.5),
     ("max_rejected_fraction", -0.01), ("max_rejected_fraction", 1.01),
     ("max_rejected_fraction", math.nan)],
)
def test_u10_georef_error_config_rechaza_valores_no_validos(field_name, invalid_value):
    """U-10: σ negativa o no finita, menos de 2 muestras (o no entero) y fracción
    fuera de [0, 1] lanzan ValueError."""
    with pytest.raises(ValueError):
        GeorefErrorConfig(**{field_name: invalid_value})


# --- U-11 a U-15: altura no positiva, números comunes y funciones auxiliares ------------


def test_u11_altura_perturbada_no_positiva_cuenta_como_rechazada():
    """U-11: 1 m de altura, vista cenital, píxel central y solo error de
    altura de 10 m. La altura perturbada es ≤ 0 con probabilidad Φ(−0,1) = 0,4602;
    esas muestras se rechazan sin lanzar ValueError (decisión del autor). Mirando en
    vertical ninguna se rechaza por el ángulo. Binomial con 1.000 muestras:
    desviación 0,0158; se admiten 5 (±0,079)."""
    estimate = estimate_with_defaults(
        CENTER_PIXEL_PX, error_config=make_error_config(height_sigma_m=10.0),
        camera_height_m=1.0, pitch_below_horizon_deg=90.0, heading_deg=0.0, roll_deg=0.0)
    assert estimate.rejected_fraction == pytest.approx(compute_normal_cdf(-0.1), abs=0.079)


def test_u12_cambiar_un_error_no_cambia_los_numeros_aleatorios_de_los_demas():
    """U-12: vista cenital y píxel central, donde la altura no mueve el
    punto (U-03). Con solo GPS o con GPS y altura, la nube debe ser la misma: el GPS
    recibe los mismos números aleatorios aunque se active otro error."""
    flight = dict(camera_height_m=50.0, pitch_below_horizon_deg=90.0, heading_deg=0.0,
                  roll_deg=0.0)
    gps_only_points_m, _ = project_samples_with_defaults(
        CENTER_PIXEL_PX, error_config=make_error_config(gps_sigma_per_axis_m=2.0), **flight)
    gps_and_height_points_m, _ = project_samples_with_defaults(
        CENTER_PIXEL_PX,
        error_config=make_error_config(gps_sigma_per_axis_m=2.0, height_sigma_m=4.0), **flight)
    np.testing.assert_allclose(gps_and_height_points_m, gps_only_points_m,
                               atol=EXACT_TOLERANCE_M)


def test_u13_summarize_sample_cloud_con_una_nube_conocida():
    """U-13: puntos (±1, 0) y (0, ±2). Covarianza dividiendo entre N − 1 = 3:
    varianza este 2/3, norte 8/3, sin correlación. σ mayor = √(8/3) ≈ 1,633;
    σ menor = √(2/3) ≈ 0,816."""
    points_m = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    major_sigma_m, minor_sigma_m = summarize_sample_cloud(points_m)
    assert major_sigma_m == pytest.approx(math.sqrt(8 / 3), abs=EXACT_TOLERANCE_M)
    assert minor_sigma_m == pytest.approx(math.sqrt(2 / 3), abs=EXACT_TOLERANCE_M)


@pytest.mark.parametrize("n_points", [0, 1])
def test_u13_summarize_sample_cloud_sin_nube_da_nan(n_points):
    """U-13: con menos de 2 puntos no hay covarianza: (NaN, NaN)."""
    major_sigma_m, minor_sigma_m = summarize_sample_cloud(np.zeros((n_points, 2)))
    assert math.isnan(major_sigma_m) and math.isnan(minor_sigma_m)


# Covarianza válida para los casos de GeorefEstimate que no prueban la covarianza
# (varianza este 1 m², norte 1 m², sin correlación), y la que corresponde a «sin nube».
VALID_COVARIANCE_FIELDS = dict(east_variance_m2=1.0, north_variance_m2=1.0,
                               east_north_covariance_m2=0.0)
NAN_COVARIANCE_FIELDS = dict(east_variance_m2=math.nan, north_variance_m2=math.nan,
                             east_north_covariance_m2=math.nan)


@pytest.mark.parametrize(
    "fields",
    [dict(sigma_m=1.0, minor_sigma_m=2.0, rejected_fraction=0.0, is_reliable=True),
     dict(sigma_m=-1.0, minor_sigma_m=-2.0, rejected_fraction=0.0, is_reliable=True),
     dict(sigma_m=math.nan, minor_sigma_m=math.nan, rejected_fraction=0.0, is_reliable=True),
     dict(sigma_m=1.0, minor_sigma_m=0.5, rejected_fraction=1.1, is_reliable=False)],
)
def test_u14_georef_estimate_rechaza_valores_no_validos(fields):
    """U-14: σ menor > σ mayor, σ negativa, σ NaN en una detección fiable y
    fracción fuera de [0, 1] lanzan ValueError."""
    covariance_fields = (NAN_COVARIANCE_FIELDS if math.isnan(fields["sigma_m"])
                         else VALID_COVARIANCE_FIELDS)
    with pytest.raises(ValueError):
        GeorefEstimate(x_m=0.0, y_m=0.0, **fields, **covariance_fields)


def test_u14_georef_estimate_admite_sigma_nan_si_no_es_fiable():
    """U-14: sin nube (todas las muestras rechazadas) las σ son NaN, y eso
    solo se admite en una detección no fiable, que no entra en la correlación."""
    estimate = GeorefEstimate(x_m=0.0, y_m=0.0, sigma_m=math.nan, minor_sigma_m=math.nan,
                              **NAN_COVARIANCE_FIELDS, rejected_fraction=1.0, is_reliable=False)
    assert not estimate.is_reliable


def test_u15_validas_mas_rechazadas_suman_todas_las_muestras():
    """U-15: con los errores por defecto, el número de puntos válidos más
    el de rechazados es n_samples, y cada punto tiene dos coordenadas."""
    valid_points_m, n_rejected = project_samples_with_defaults(
        TYPICAL_PIXEL_PX, error_config=GeorefErrorConfig(), **TYPICAL_FLIGHT)
    assert valid_points_m.shape[1] == 2
    assert valid_points_m.shape[0] + n_rejected == 1000


@pytest.mark.parametrize(
    "n_rejected, n_samples",
    [(1001, 1000),  # más rechazadas que muestras
     (-1, 1000),    # rechazadas negativas
     (0, 0)],       # sin muestras
)
def test_u15_decide_reliable_rechaza_recuentos_imposibles(n_rejected, n_samples):
    """U-15: recuentos imposibles lanzan ValueError."""
    with pytest.raises(ValueError):
        decide_reliable(n_rejected, n_samples, 0.05)


# --- U-16 a U-20: covarianza completa de la nube (para Mahalanobis en la A7) -----------


@pytest.mark.parametrize(
    "points, expected_covariance",
    [
        # UNC-C1: (±1, 0) y (0, ±2), dividiendo entre N − 1 = 3: este (1 + 1) / 3,
        # norte (4 + 4) / 3 y covarianza 0 (cada punto tiene una coordenada a 0).
        ([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]], (2 / 3, 8 / 3, 0.0)),
        # UNC-C2: puntos sobre la diagonal (este = norte), dividiendo entre N − 1 = 2:
        # varianza (1 + 0 + 1) / 2 = 1 en cada eje y covarianza igual a la varianza.
        ([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]], (1.0, 1.0, 1.0)),
        # Diagonal descendente (norte = −este): la covarianza cambia de signo.
        ([[-1.0, 1.0], [0.0, 0.0], [1.0, -1.0]], (1.0, 1.0, -1.0)),
    ],
)
def test_u16_compute_cloud_covariance_con_nubes_conocidas(points, expected_covariance):
    """U-16: varianza este, varianza norte y covarianza de nubes calculadas a mano."""
    covariance = compute_cloud_covariance(np.array(points))
    assert covariance == pytest.approx(expected_covariance, abs=EXACT_TOLERANCE_M)


@pytest.mark.parametrize("n_points", [0, 1])
def test_u17_compute_cloud_covariance_sin_nube_da_nan(n_points):
    """U-17 (UNC-C3): con menos de 2 puntos no hay covarianza: tres NaN."""
    covariance = compute_cloud_covariance(np.zeros((n_points, 2)))
    assert len(covariance) == 3
    assert all(math.isnan(value) for value in covariance)


@pytest.mark.parametrize(
    "sigma_m, covariance_fields",
    [
        (1.0, dict(VALID_COVARIANCE_FIELDS, east_variance_m2=-1.0)),        # varianza negativa
        (1.0, dict(VALID_COVARIANCE_FIELDS, north_variance_m2=-1.0)),       # varianza negativa
        (1.0, dict(VALID_COVARIANCE_FIELDS, north_variance_m2=math.inf)),   # varianza infinita
        (1.0, dict(VALID_COVARIANCE_FIELDS, east_north_covariance_m2=math.nan)),  # NaN con σ
        (math.nan, VALID_COVARIANCE_FIELDS),                                # covarianza sin σ
    ],
)
def test_u18_georef_estimate_rechaza_covarianzas_no_validas(sigma_m, covariance_fields):
    """U-18 (UNC-C4): varianzas negativas o no finitas, covarianza NaN en una nube
    con σ, y covarianza finita sin σ (sin nube) lanzan ValueError."""
    with pytest.raises(ValueError):
        GeorefEstimate(x_m=0.0, y_m=0.0, sigma_m=sigma_m, minor_sigma_m=sigma_m,
                       **covariance_fields, rejected_fraction=1.0, is_reliable=False)


def test_u18_georef_estimate_admite_covarianza_negativa():
    """U-18: una covarianza negativa es válida (la nube se alarga de noroeste a
    sureste); solo las varianzas tienen que ser ≥ 0."""
    estimate = GeorefEstimate(x_m=0.0, y_m=0.0, sigma_m=1.2, minor_sigma_m=0.7,
                              **dict(VALID_COVARIANCE_FIELDS, east_north_covariance_m2=-0.5),
                              rejected_fraction=0.0, is_reliable=True)
    assert estimate.east_north_covariance_m2 == -0.5


def test_u19_la_covarianza_es_coherente_con_las_dos_sigma():
    """U-19 (UNC-C5): las σ son las raíces de los autovalores de la covarianza, así
    que su suma de cuadrados es la suma de las varianzas (la traza) y su producto
    de cuadrados es el determinante. Falla si la covarianza no es la de la misma
    nube o si se guarda con el signo cambiado y la σ se calcula aparte."""
    estimate = estimate_with_defaults(TYPICAL_PIXEL_PX, error_config=GeorefErrorConfig(),
                                      **TYPICAL_FLIGHT)
    trace_m2 = estimate.east_variance_m2 + estimate.north_variance_m2
    determinant_m4 = (estimate.east_variance_m2 * estimate.north_variance_m2
                      - estimate.east_north_covariance_m2 ** 2)
    assert estimate.sigma_m ** 2 + estimate.minor_sigma_m ** 2 == pytest.approx(trace_m2, rel=1e-9)
    assert (estimate.sigma_m * estimate.minor_sigma_m) ** 2 == pytest.approx(determinant_m4,
                                                                           rel=1e-9)


@pytest.mark.parametrize(
    "heading_deg, expected_sign",
    [(45.0, 1.0),     # mirando al noreste: este y norte crecen a la vez
     (135.0, -1.0)],  # mirando al sureste: al crecer el este, el norte baja
)
def test_u19_el_signo_de_la_covarianza_sigue_la_direccion_de_la_vista(heading_deg, expected_sign):
    """U-19: 36 m, pitch 15°, píxel central y solo error de pitch: todas las muestras
    caen sobre la recta del rumbo, así que |este| = |norte| en cada una y la
    covarianza es ± la varianza de cada eje (exacto), con el signo de la dirección.
    El caso anterior no ve el signo (el determinante usa el cuadrado de la
    covarianza); este sí."""
    estimate = estimate_with_defaults(
        CENTER_PIXEL_PX, error_config=make_error_config(pitch_sigma_deg=1.5),
        camera_height_m=36.0, pitch_below_horizon_deg=15.0, heading_deg=heading_deg,
        roll_deg=0.0)
    assert estimate.east_variance_m2 > 0
    assert estimate.north_variance_m2 == pytest.approx(estimate.east_variance_m2, rel=1e-9)
    assert estimate.east_north_covariance_m2 == pytest.approx(
        expected_sign * estimate.east_variance_m2, rel=1e-9)


def test_u20_la_covarianza_no_cambia_la_posicion_ni_las_sigma():
    """U-20 (UNC-C6): añadir la covarianza no cambia el sorteo ni los resultados que
    ya había. Valores obtenidos con el código anterior al cambio (commit 2823c6c),
    con los errores por defecto, la detección típica y la semilla de los tests."""
    estimate = estimate_with_defaults(TYPICAL_PIXEL_PX, error_config=GeorefErrorConfig(),
                                      **TYPICAL_FLIGHT)
    assert estimate.x_m == pytest.approx(29.22785744054064, abs=EXACT_TOLERANCE_M)
    assert estimate.y_m == pytest.approx(26.73675718076133, abs=EXACT_TOLERANCE_M)
    assert estimate.sigma_m == pytest.approx(4.199508777599413, abs=EXACT_TOLERANCE_M)
    assert estimate.minor_sigma_m == pytest.approx(2.9513322212781277, abs=EXACT_TOLERANCE_M)
    assert estimate.rejected_fraction == 0.0
