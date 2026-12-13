# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de los barcos del experimento híbrido (scenarios/hybrid.py): HYB-01 a HYB-07."""

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from tfg_uas_ais.datamodel import Detection, Footprint
from tfg_uas_ais.kinematics import compute_velocity_components
from tfg_uas_ais.scenarios.camera import CameraPose, backproject_pixel_to_water
from tfg_uas_ais.scenarios.generator import (
    ScenarioConfig,
    assign_ais_identities,
    generate_ais_messages,
)
from tfg_uas_ais.scenarios.hybrid import (
    OUT_OF_PHOTO_MMSI_PREFIX,
    ObservedVessel,
    build_hybrid_vessels,
    build_observed_vessels,
    build_out_of_photo_vessels,
    compute_expected_out_of_photo_count,
    draw_georef_error,
    sample_out_of_photo_positions,
)

CONFIG = ScenarioConfig()
IMAGE_SIZE = dict(image_width_px=3840, image_height_px=2160)
# Huella cuadrada de 100 × 100 m centrada en el origen (vértices en orden).
SQUARE_VERTICES_M = ((-50.0, -50.0), (50.0, -50.0), (50.0, 50.0), (-50.0, 50.0))


def make_observed(count, *, with_covariance=True, offset_m=0.0):
    """``count`` barcos observados en fila, con covarianza diag(4, 1) o sin ella."""
    return [ObservedVessel(vessel_key=f"b{index}", x_m=10.0 * index + offset_m, y_m=5.0,
                           covariance_m2=(4.0, 1.0, 0.0) if with_covariance else None)
            for index in range(count)]


def build_image_vessels(observed, first_vessel_id, identities, *, seed, add_georef_error=True):
    """build_hybrid_vessels con un rng de movimiento y otro de error de la semilla dada."""
    ais_class_by_vessel_id, mmsi_by_vessel_id = identities
    return build_hybrid_vessels(
        observed, first_vessel_id=first_vessel_id, ais_class_by_vessel_id=ais_class_by_vessel_id,
        mmsi_by_vessel_id=mmsi_by_vessel_id, config=CONFIG,
        motion_rng=np.random.default_rng([seed, 1]), error_rng=np.random.default_rng([seed, 2]),
        add_georef_error=add_georef_error)


# --- HYB-01 a HYB-03: error de georreferenciación sorteado -------------------------------


def test_hyb01_error_es_cholesky_por_dos_normales():
    """HYB-01: el error es L · z, con L la de Cholesky de la covarianza y z las dos
    primeras normales del rng. Con diag(4, 1), L = diag(2, 1)."""
    standard_normals = np.random.default_rng(5).standard_normal(2)
    assert draw_georef_error(4.0, 1.0, 0.0, np.random.default_rng(5)) == pytest.approx(
        (2.0 * standard_normals[0], 1.0 * standard_normals[1]), abs=1e-12)
    lower_triangle = np.linalg.cholesky([[4.0, 1.5], [1.5, 2.0]])
    assert draw_georef_error(4.0, 2.0, 1.5, np.random.default_rng(5)) == pytest.approx(
        tuple(lower_triangle @ standard_normals), abs=1e-12)


@pytest.mark.parametrize("variances_and_covariance", [
    (0.0, 1.0, 0.0),           # varianza este nula
    (4.0, 1.0, 2.0),           # determinante 0: todo en una recta
    (4.0, 1.0, 3.0),           # determinante negativo: no es una covarianza
    (math.nan, 1.0, 0.0),      # NaN
    (4.0, math.inf, 0.0),      # infinito
])
def test_hyb02_covarianza_no_valida_lanza_error(variances_and_covariance):
    """HYB-02: la covarianza debe ser finita y definida positiva."""
    with pytest.raises(ValueError, match="covarianza"):
        draw_georef_error(*variances_and_covariance, np.random.default_rng(0))


def test_hyb03_los_errores_tienen_la_covarianza_pedida():
    """HYB-03: 20.000 errores con [[4, 1,5], [1,5, 2]] tienen esa covarianza
    (tolerancia 0,1 m², unas 4 veces el error típico de la estimación). Con Lᵀ en
    vez de L saldría [[4,56, 0,90], [0,90, 1,44]]: el test lo detecta."""
    rng = np.random.default_rng(11)
    errors_m = np.array([draw_georef_error(4.0, 2.0, 1.5, rng) for _ in range(20_000)])
    assert np.cov(errors_m, rowvar=False) == pytest.approx(np.array([[4.0, 1.5], [1.5, 2.0]]),
                                                           abs=0.1)


# --- HYB-04 y HYB-05: barcos del híbrido -------------------------------------------------


def test_hyb04_numero_exacto_global_y_posiciones():
    """HYB-04: tres fotos con 1, 4 y 5 barcos (10 en total) e identidades sorteadas
    una vez para las 10: exactamente 2 sin AIS en total. Sin error añadido, cada
    barco está en su posición observada; velocidad en [0, 8) y rumbo en [0, 360)."""
    counts_by_image = (1, 4, 5)
    identities = assign_ais_identities(sum(counts_by_image), CONFIG, np.random.default_rng(3))
    all_vessels = []
    first_vessel_id = 0
    for image_index, count in enumerate(counts_by_image):
        observed = make_observed(count, offset_m=1000.0 * image_index)
        vessels = build_image_vessels(observed, first_vessel_id, identities, seed=image_index,
                                      add_georef_error=False)
        assert [(vessel.x_m, vessel.y_m) for vessel in vessels] == [
            (vessel.x_m, vessel.y_m) for vessel in observed]
        all_vessels.extend(vessels)
        first_vessel_id += count
    assert [vessel.vessel_id for vessel in all_vessels] == list(range(10))
    assert sum(not vessel.has_ais for vessel in all_vessels) == 2  # round(10 × 0,2)
    assert sum(vessel.ais_class == "B" for vessel in all_vessels) == 4  # round(8 × 0,5)
    assert all(0.0 <= vessel.sog_mps < 8.0 and 0.0 <= vessel.cog_deg < 360.0
               for vessel in all_vessels)


def test_hyb04_con_error_la_posicion_es_la_observada_mas_el_error():
    """HYB-04: con error, cada barco con covarianza se desplaza draw_georef_error con
    el rng de error (dos normales por barco, en orden); sin covarianza, no se mueve,
    pero sus dos normales se extraen igual: el barco siguiente usa la tercera pareja."""
    observed = (make_observed(1) + make_observed(1, with_covariance=False, offset_m=500.0)
                + make_observed(1, offset_m=900.0))
    identities = assign_ais_identities(3, CONFIG, np.random.default_rng(0))
    vessels = build_image_vessels(observed, 0, identities, seed=4)
    error_rng = np.random.default_rng([4, 2])
    first_error_m = draw_georef_error(4.0, 1.0, 0.0, error_rng)
    error_rng.standard_normal(2)  # las del barco sin covarianza
    third_error_m = draw_georef_error(4.0, 1.0, 0.0, error_rng)
    for observed_vessel, vessel, (east_error_m, north_error_m) in (
            (observed[0], vessels[0], first_error_m), (observed[2], vessels[2], third_error_m)):
        assert (vessel.x_m, vessel.y_m) == pytest.approx(
            (observed_vessel.x_m + east_error_m, observed_vessel.y_m + north_error_m))
    assert (vessels[1].x_m, vessels[1].y_m) == (observed[1].x_m, observed[1].y_m)


def test_hyb05_numeros_aleatorios_comunes():
    """HYB-05: con y sin error añadido, las identidades, velocidades y rumbos son los
    mismos; con retraso 0 y 30 s, los mensajes AIS solo se distinguen en la edad:
    la posición se desplaza exactamente −v · 30 s (el mismo ruido)."""
    observed = make_observed(6)
    identities = assign_ais_identities(6, CONFIG, np.random.default_rng(9))
    with_error = build_image_vessels(observed, 0, identities, seed=1)
    without_error = build_image_vessels(observed, 0, identities, seed=1, add_georef_error=False)
    for vessel, other in zip(with_error, without_error):
        assert (vessel.sog_mps, vessel.cog_deg, vessel.mmsi, vessel.ais_class) == (
            other.sog_mps, other.cog_deg, other.mmsi, other.ais_class)
        assert (vessel.x_m, vessel.y_m) != (other.x_m, other.y_m)

    messages_now = generate_ais_messages(with_error, CONFIG, np.random.default_rng(2))
    messages_late = generate_ais_messages(
        with_error, dataclasses.replace(CONFIG, ais_delay_s=30.0), np.random.default_rng(2))
    sog_and_cog_by_mmsi = {vessel.mmsi: (vessel.sog_mps, vessel.cog_deg) for vessel in with_error}
    for message_now, message_late in zip(messages_now, messages_late):
        east_velocity_mps, north_velocity_mps = compute_velocity_components(
            *sog_and_cog_by_mmsi[message_now.mmsi])
        assert message_late.x_m - message_now.x_m == pytest.approx(-30.0 * east_velocity_mps,
                                                                   abs=1e-9)
        assert message_late.y_m - message_now.y_m == pytest.approx(-30.0 * north_velocity_mps,
                                                                   abs=1e-9)
        assert (message_now.sog_mps, message_now.cog_deg) == (message_late.sog_mps,
                                                              message_late.cog_deg)


# --- HYB-06: barcos de fuera de la foto --------------------------------------------------


def test_hyb06_posiciones_en_la_banda():
    """HYB-06: 200 posiciones, todas fuera de la huella y a 40 m o menos de ella."""
    positions_m = sample_out_of_photo_positions(SQUARE_VERTICES_M, 200, 40.0,
                                                np.random.default_rng(6))
    footprint = Footprint(east_extent_m=100.0, north_extent_m=100.0)
    polygon = Polygon(SQUARE_VERTICES_M)
    assert len(positions_m) == 200
    assert not any(footprint.contains(x_m, y_m) for x_m, y_m in positions_m)
    assert all(polygon.distance(Point(x_m, y_m)) <= 40.0 for x_m, y_m in positions_m)
    # La banda se llena entera: hay puntos en los cuatro lados.
    assert {(x_m > 50) - (x_m < -50) for x_m, _ in positions_m} == {-1, 0, 1}


def test_hyb06_numero_esperado_con_la_densidad_de_la_foto():
    """HYB-06: 2 barcos en 100 × 100 m y banda de 40 m: 2 / 10.000 × (16.000 +
    π · 1.600) ≈ 4,2 barcos (las esquinas de la banda son cuartos de círculo)."""
    assert compute_expected_out_of_photo_count(2, SQUARE_VERTICES_M, 40.0) == pytest.approx(
        2 / 10_000 * (16_000 + math.pi * 1_600), rel=0.01)
    assert compute_expected_out_of_photo_count(0, SQUARE_VERTICES_M, 40.0) == 0.0


def test_hyb06_barcos_de_fuera_con_prefijo_225():
    """HYB-06: sin barcos dentro no hay barcos de fuera; con barcos dentro, los de
    fuera están en la banda, llevan MMSI con prefijo 225 y número exacto sin AIS."""
    assert build_out_of_photo_vessels(SQUARE_VERTICES_M, 0, 40.0, first_vessel_id=100,
                                      config=CONFIG, rng=np.random.default_rng(1)) == ()
    vessels = build_out_of_photo_vessels(SQUARE_VERTICES_M, 50, 40.0, first_vessel_id=100,
                                         config=CONFIG, rng=np.random.default_rng(1))
    assert len(vessels) > 50  # media ≈ 105 con 50 barcos dentro
    assert [vessel.vessel_id for vessel in vessels] == list(range(100, 100 + len(vessels)))
    assert OUT_OF_PHOTO_MMSI_PREFIX == 225_000_000
    assert all(225_000_000 <= vessel.mmsi < 226_000_000 for vessel in vessels if vessel.has_ais)
    assert sum(not vessel.has_ais for vessel in vessels) == round(len(vessels) * 0.2)
    polygon = Polygon(SQUARE_VERTICES_M)
    assert all(0 < polygon.distance(Point(vessel.x_m, vessel.y_m)) <= 40.0 for vessel in vessels)


def test_hyb06_numero_de_barcos_de_fuera_de_poisson():
    """HYB-06: con 2 barcos dentro (media ≈ 4,2), en 300 semillas el número de barcos
    de fuera varía (Poisson: varianza ≈ media) y su media se acerca a 4,2 (el error
    típico de la media es √(4,2 / 300) ≈ 0,12; tolerancia 0,5). Redondear la media
    daría siempre 4."""
    counts = [len(build_out_of_photo_vessels(SQUARE_VERTICES_M, 2, 40.0, first_vessel_id=0,
                                             config=CONFIG, rng=np.random.default_rng(seed)))
              for seed in range(300)]
    assert np.mean(counts) == pytest.approx(4.2, abs=0.5)
    assert np.var(counts) > 2.0


# --- HYB-07: barcos observados a partir de las cajas -------------------------------------


def make_box(detection_id, column_px, bottom_px):
    """Caja de 40 × 20 px con el centro del borde inferior en (columna, fila)."""
    return Detection(detection_id=detection_id, frame_id="f.jpg", left_px=column_px - 20,
                     top_px=bottom_px - 20, right_px=column_px + 20, bottom_px=bottom_px,
                     confidence=None)


def test_hyb07_barcos_observados():
    """HYB-07: una caja con estimación usa su posición y su covarianza; una descartada
    por el ángulo mínimo (10 m, pitch 10°, fila 700) usa la vuelta del simulador
    sin covarianza y queda más allá del arco de 5° (10 / tan 5° ≈ 114 m); una que
    mira por encima del horizonte (fila 100) se quita y se cuenta; una estimación
    con covarianza NaN queda sin covarianza y se cuenta."""
    pose = CameraPose(east_m=0.0, north_m=0.0, height_m=10.0, pitch_below_horizon_deg=10.0,
                      heading_deg=0.0, roll_deg=0.0, horizontal_fov_deg=65.0)
    estimate = SimpleNamespace(x_m=3.0, y_m=40.0, east_variance_m2=4.0, north_variance_m2=9.0,
                               east_north_covariance_m2=1.0)
    nan_estimate = SimpleNamespace(x_m=1.0, y_m=50.0, east_variance_m2=math.nan,
                                   north_variance_m2=math.nan, east_north_covariance_m2=math.nan)
    boxes = [make_box("situada", 1920.0, 2000.0), make_box("descartada", 1920.0, 700.0),
             make_box("horizonte", 1920.0, 100.0), make_box("sin_covarianza", 1000.0, 1900.0)]
    observed, above_horizon_ids, without_covariance_ids = build_observed_vessels(
        boxes, {"situada": estimate, "sin_covarianza": nan_estimate}, pose, **IMAGE_SIZE)
    assert [vessel.vessel_key for vessel in observed] == ["situada", "descartada", "sin_covarianza"]
    assert observed[0] == ObservedVessel("situada", 3.0, 40.0, (4.0, 9.0, 1.0))
    expected_point_m = backproject_pixel_to_water(1920.0, 700.0, pose, **IMAGE_SIZE)
    assert (observed[1].x_m, observed[1].y_m) == expected_point_m
    assert observed[1].covariance_m2 is None
    assert math.hypot(observed[1].x_m, observed[1].y_m) > 10.0 / math.tan(math.radians(5.0))
    assert observed[2] == ObservedVessel("sin_covarianza", 1.0, 50.0, None)
    assert above_horizon_ids == ["horizonte"]
    assert without_covariance_ids == ["sin_covarianza"]


@pytest.mark.parametrize("fields", [
    dict(x_m=math.nan), dict(y_m=math.inf), dict(covariance_m2=(4.0, 1.0)),
    dict(covariance_m2=(4.0, math.nan, 0.0)),
])
def test_hyb07_observed_vessel_rechaza_valores_no_validos(fields):
    """HYB-07: ObservedVessel exige posición finita y, si hay covarianza, tres valores finitos."""
    arguments = dict(vessel_key="b", x_m=1.0, y_m=2.0, covariance_m2=(4.0, 1.0, 0.0)) | fields
    with pytest.raises(ValueError):
        ObservedVessel(**arguments)
