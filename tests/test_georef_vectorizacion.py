# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la vectorización del Monte Carlo de georef/: casos V-01 a V-07.

El Monte Carlo proyectaba las 1.000 muestras de cada detección una a una, con un
bucle de Python (≈ 23 ms por caja). La versión vectorizada las proyecta todas a
la vez con operaciones de NumPy y SciPy sobre arrays. Tiene que dar lo mismo,
muestra a muestra: así lo exigió el autor (13/12) al aprobarla.

Referencia: las funciones ``reference_*`` de este fichero son una copia literal
del código anterior a la vectorización (commit b2a770d). Se copian aquí,
y no se importan, para que la comparación no sea consigo misma: después del
cambio, las funciones de georef/ usarán el código vectorizado también para un
solo píxel.

V-01, V-02 y V-06 prueban las funciones nuevas y fallan mientras no existan.
V-03 y V-04 comparan con la referencia y ya pasan antes del cambio: vigilan que
la vectorización no cambie ningún resultado (como U-20).

Casos propuestos por Claude; diseño aprobado por el autor el 13/12.
"""

import dataclasses
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tfg_uas_ais.georef.projection import (
    CameraConfig,
    GeorefConfig,
    compute_ray_directions_enu,
    intersect_rays_with_water,
    project_pixel_to_water,
)
from tfg_uas_ais.georef.uncertainty import GeorefErrorConfig, project_perturbed_samples

CAMERA = CameraConfig()
GEOREF_CONFIG = GeorefConfig()
# Semilla fija de los tests (cualquier valor vale: las comparaciones son exactas,
# no dependen de la suerte).
SEED = 20261213
# m, tolerancia al comparar posiciones con la referencia: solo absorbe redondeos
# (la exigió el autor: 1e-9 m).
EXACT_TOLERANCE_M = 1e-9
# Sin unidad: tolerancia para las componentes de un vector unitario.
UNIT_VECTOR_TOLERANCE = 1e-12
# Píxeles de prueba: centro, las cuatro esquinas y dos puntos cualesquiera.
TEST_PIXELS_PX = [(1920.0, 1080.0), (0.0, 0.0), (3840.0, 0.0), (0.0, 2160.0),
                  (3840.0, 2160.0), (2500.0, 1500.0), (700.0, 300.0)]


# --- Referencia: copia literal del código anterior a la vectorización --------------------

# Copia de CAMERA_TO_LEVEL_NORTH (projection.py).
REFERENCE_CAMERA_TO_LEVEL_NORTH = Rotation.from_matrix([[1, 0, 0], [0, 0, 1], [0, -1, 0]])


def reference_ray_direction_enu(column_px, row_px, *, pitch_below_horizon_deg, heading_deg,
                                roll_deg, camera):
    """Copia de compute_ray_direction_enu (un solo rayo)."""
    focal_px = (camera.image_width_px / 2) / math.tan(math.radians(camera.horizontal_fov_deg / 2))
    ray_camera = np.array([column_px - camera.image_width_px / 2,
                           row_px - camera.image_height_px / 2, focal_px])
    ray_level_north = REFERENCE_CAMERA_TO_LEVEL_NORTH.apply(ray_camera)
    camera_attitude = Rotation.from_euler(
        "yxz", [roll_deg, -pitch_below_horizon_deg, -heading_deg], degrees=True)
    ray_enu = camera_attitude.apply(ray_level_north)
    return ray_enu / np.linalg.norm(ray_enu)


def reference_project_pixel_to_water(column_px, row_px, *, camera_height_m,
                                     pitch_below_horizon_deg, heading_deg, roll_deg, camera,
                                     min_angle_below_horizon_deg):
    """Copia de los pasos 2 a 4 de project_pixel_to_water (sin las validaciones)."""
    east_component, north_component, up_component = reference_ray_direction_enu(
        column_px, row_px, pitch_below_horizon_deg=pitch_below_horizon_deg,
        heading_deg=heading_deg, roll_deg=roll_deg, camera=camera)
    horizontal_component = math.hypot(east_component, north_component)
    angle_below_horizon_deg = math.degrees(math.atan2(-up_component, horizontal_component))
    if angle_below_horizon_deg < min_angle_below_horizon_deg:
        return None
    distance_along_ray_m = -camera_height_m / up_component
    return (float(distance_along_ray_m * east_component),
            float(distance_along_ray_m * north_component))


def reference_project_perturbed_samples(column_px, row_px, *, camera_height_m,
                                        pitch_below_horizon_deg, heading_deg, roll_deg, camera,
                                        georef_config, error_config, rng):
    """Copia del bucle de project_perturbed_samples (una muestra cada vez)."""
    n_samples = error_config.n_samples
    standard_normals = rng.standard_normal((n_samples, 7))
    pitch_samples_deg = pitch_below_horizon_deg + error_config.pitch_sigma_deg * standard_normals[:, 0]
    roll_samples_deg = roll_deg + error_config.roll_sigma_deg * standard_normals[:, 1]
    heading_samples_deg = heading_deg + error_config.heading_sigma_deg * standard_normals[:, 2]
    fov_samples_deg = (camera.horizontal_fov_deg
                       + error_config.horizontal_fov_sigma_deg * standard_normals[:, 3])
    height_samples_m = camera_height_m + error_config.height_sigma_m * standard_normals[:, 4]
    gps_east_errors_m = error_config.gps_sigma_per_axis_m * standard_normals[:, 5]
    gps_north_errors_m = error_config.gps_sigma_per_axis_m * standard_normals[:, 6]
    valid_points_m = []
    n_rejected = 0
    for sample_index in range(n_samples):
        sample_height_m = float(height_samples_m[sample_index])
        if sample_height_m <= 0:
            n_rejected += 1
            continue
        sample_camera = dataclasses.replace(
            camera, horizontal_fov_deg=float(fov_samples_deg[sample_index]))
        sample_point_m = reference_project_pixel_to_water(
            column_px, row_px, camera_height_m=sample_height_m,
            pitch_below_horizon_deg=float(pitch_samples_deg[sample_index]),
            heading_deg=float(heading_samples_deg[sample_index]),
            roll_deg=float(roll_samples_deg[sample_index]), camera=sample_camera,
            min_angle_below_horizon_deg=georef_config.min_angle_below_horizon_deg)
        if sample_point_m is None:
            n_rejected += 1
            continue
        valid_points_m.append((sample_point_m[0] + gps_east_errors_m[sample_index],
                               sample_point_m[1] + gps_north_errors_m[sample_index]))
    return np.array(valid_points_m, dtype=float).reshape(-1, 2), n_rejected


def draw_random_attitudes(n_samples, seed):
    """Orientaciones y campos de visión al azar, también fuera de lo habitual (pitch
    por encima del horizonte o más allá de la vertical)."""
    rng = np.random.default_rng(seed)
    return dict(
        pitch_below_horizon_deg=rng.uniform(-10.0, 100.0, n_samples),  # grados
        heading_deg=rng.uniform(0.0, 360.0, n_samples),                # grados
        roll_deg=rng.normal(0.0, 2.0, n_samples),                      # grados
        horizontal_fov_deg=rng.normal(65.0, 1.0, n_samples),           # grados
    )


# --- V-01: rayos vectorizados --------------------------------------------------------------


@pytest.mark.parametrize("pixel_px", TEST_PIXELS_PX)
def test_v01_rayos_vectorizados_iguales_a_la_version_anterior(pixel_px):
    """V-01: 200 orientaciones al azar por píxel; cada fila del resultado vectorizado
    es el rayo que daba la versión anterior con esa orientación y ese campo de visión."""
    attitudes = draw_random_attitudes(200, SEED)
    ray_directions = compute_ray_directions_enu(
        *pixel_px, **attitudes, image_width_px=CAMERA.image_width_px,
        image_height_px=CAMERA.image_height_px)
    assert ray_directions.shape == (200, 3)
    for sample_index in range(200):
        sample_camera = dataclasses.replace(
            CAMERA, horizontal_fov_deg=float(attitudes["horizontal_fov_deg"][sample_index]))
        expected_direction = reference_ray_direction_enu(
            *pixel_px, pitch_below_horizon_deg=attitudes["pitch_below_horizon_deg"][sample_index],
            heading_deg=attitudes["heading_deg"][sample_index],
            roll_deg=attitudes["roll_deg"][sample_index], camera=sample_camera)
        np.testing.assert_allclose(ray_directions[sample_index], expected_direction,
                                   atol=UNIT_VECTOR_TOLERANCE)


# --- V-02: corte de los rayos con el agua ---------------------------------------------------


def make_ray_below_horizon(angle_below_horizon_deg, azimuth_deg=0.0):
    """Vector unitario que baja ese ángulo por debajo del horizonte, hacia ese rumbo."""
    angle_rad = math.radians(angle_below_horizon_deg)
    azimuth_rad = math.radians(azimuth_deg)
    return (math.cos(angle_rad) * math.sin(azimuth_rad),
            math.cos(angle_rad) * math.cos(azimuth_rad), -math.sin(angle_rad))


def test_v02_intersect_rays_with_water_casos_conocidos():
    """V-02: varios rayos a la vez, aceptados y rechazados mezclados. Ángulo mínimo 5°.

    - hacia abajo desde 10 m → (0, 0);
    - 45° hacia el norte desde 10 m → (0, 10);  45° hacia el este desde 20 m → (20, 0);
    - 5,01° hacia el norte desde 10 m → (0, 10 / tan 5,01° ≈ 114,071), como P-11;
    - 4,99° (P-11), horizontal y hacia arriba → rechazados;
    - altura 0 y altura negativa (muestras del Monte Carlo) → rechazados.
    Los rechazados dan NaN en las dos coordenadas y False en la máscara.
    """
    ray_directions = np.array([
        (0.0, 0.0, -1.0), make_ray_below_horizon(45.0), make_ray_below_horizon(45.0, 90.0),
        make_ray_below_horizon(5.01), make_ray_below_horizon(4.99), (0.0, 1.0, 0.0),
        make_ray_below_horizon(-10.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0)])
    camera_heights_m = np.array([10.0, 10.0, 20.0, 10.0, 10.0, 10.0, 10.0, 0.0, -1.0])
    points_m, accepted = intersect_rays_with_water(ray_directions, camera_heights_m,
                                                   min_angle_below_horizon_deg=5.0)
    assert points_m.shape == (9, 2)
    assert accepted.dtype == bool
    assert accepted.tolist() == [True, True, True, True, False, False, False, False, False]
    np.testing.assert_allclose(points_m[:4], [(0.0, 0.0), (0.0, 10.0), (20.0, 0.0),
                                              (0.0, 10.0 / math.tan(math.radians(5.01)))],
                               atol=EXACT_TOLERANCE_M)
    assert np.isnan(points_m[4:]).all()


# --- V-03: el Monte Carlo vectorizado da las mismas muestras -------------------------------


@pytest.mark.parametrize(
    "case_name, pixel_px, flight, error_overrides",
    [
        # Detección típica de los tests de uncertainty.py, errores por defecto.
        ("típica", (2500.0, 1500.0),
         dict(camera_height_m=50.0, pitch_below_horizon_deg=45.0, heading_deg=30.0, roll_deg=0.0),
         {}),
        # Cerca del ángulo mínimo (U-06): muchas muestras rechazadas por el ángulo.
        ("cerca del ángulo mínimo", (1920.0, 1080.0),
         dict(camera_height_m=50.0, pitch_below_horizon_deg=6.5, heading_deg=0.0, roll_deg=0.0),
         {}),
        # Altura casi nula (U-11): muestras rechazadas por altura ≤ 0.
        ("altura no positiva", (1920.0, 1080.0),
         dict(camera_height_m=1.0, pitch_below_horizon_deg=90.0, heading_deg=0.0, roll_deg=0.0),
         dict(height_sigma_m=10.0)),
        # Cenital: la mitad de las muestras pasa de 90° de pitch.
        ("cenital", (3000.0, 400.0),
         dict(camera_height_m=36.0, pitch_below_horizon_deg=90.0, heading_deg=200.0,
              roll_deg=0.0),
         {}),
        # Vista rasante con roll y esquina superior: rechazos y roll a la vez.
        ("rasante con roll", (100.0, 200.0),
         dict(camera_height_m=36.0, pitch_below_horizon_deg=20.0, heading_deg=300.0,
              roll_deg=1.0),
         {}),
        # Todas las muestras rechazadas: el resultado es un array vacío de 2 columnas.
        ("todas rechazadas", (1920.0, 1080.0),
         dict(camera_height_m=10.0, pitch_below_horizon_deg=-20.0, heading_deg=0.0,
              roll_deg=0.0),
         {}),
    ],
)
def test_v03_muestras_iguales_a_la_version_anterior(case_name, pixel_px, flight, error_overrides):
    """V-03: con la misma semilla, los mismos puntos válidos (en el mismo orden, a
    menos de 1e-9 m) y el mismo número de rechazadas que la versión anterior."""
    error_config = GeorefErrorConfig(**error_overrides)
    common_arguments = dict(**flight, camera=CAMERA, georef_config=GEOREF_CONFIG,
                            error_config=error_config)
    valid_points_m, n_rejected = project_perturbed_samples(
        *pixel_px, **common_arguments, rng=np.random.default_rng(SEED))
    expected_points_m, expected_n_rejected = reference_project_perturbed_samples(
        *pixel_px, **common_arguments, rng=np.random.default_rng(SEED))
    assert n_rejected == expected_n_rejected
    assert valid_points_m.shape == expected_points_m.shape
    np.testing.assert_allclose(valid_points_m, expected_points_m, atol=EXACT_TOLERANCE_M)


# --- V-04: la proyección de un solo píxel no cambia ----------------------------------------


@pytest.mark.parametrize("pixel_px", TEST_PIXELS_PX)
def test_v04_project_pixel_to_water_no_cambia(pixel_px):
    """V-04: 200 vuelos al azar por píxel (alturas de 1 a 150 m); la proyección de un
    solo píxel (la que usan la posición nominal y la huella) da el mismo punto, o
    el mismo rechazo, que la versión anterior."""
    attitudes = draw_random_attitudes(200, SEED + 1)
    heights_m = np.random.default_rng(SEED + 2).uniform(1.0, 150.0, 200)
    for sample_index in range(200):
        sample_camera = dataclasses.replace(
            CAMERA, horizontal_fov_deg=float(attitudes["horizontal_fov_deg"][sample_index]))
        flight = dict(camera_height_m=float(heights_m[sample_index]),
                      pitch_below_horizon_deg=float(attitudes["pitch_below_horizon_deg"][sample_index]),
                      heading_deg=float(attitudes["heading_deg"][sample_index]),
                      roll_deg=float(attitudes["roll_deg"][sample_index]),
                      camera=sample_camera, min_angle_below_horizon_deg=5.0)
        point_m = project_pixel_to_water(*pixel_px, **flight)
        expected_point_m = reference_project_pixel_to_water(*pixel_px, **flight)
        if expected_point_m is None:
            assert point_m is None
        else:
            assert point_m == pytest.approx(expected_point_m, abs=EXACT_TOLERANCE_M)


# --- V-05: tipos del resultado --------------------------------------------------------------


def test_v05_project_pixel_to_water_sigue_devolviendo_floats():
    """V-05: la proyección de un píxel sigue devolviendo una tupla de dos float de
    Python (no arrays de NumPy), como antes: así se escriben igual en los CSV."""
    point_m = project_pixel_to_water(
        1920.0, 1500.0, camera_height_m=50.0, pitch_below_horizon_deg=45.0, heading_deg=0.0,
        roll_deg=0.0, camera=CAMERA, min_angle_below_horizon_deg=5.0)
    assert isinstance(point_m, tuple) and len(point_m) == 2
    assert all(type(coordinate) is float for coordinate in point_m)


# --- V-06: entradas de distinta longitud ----------------------------------------------------


def test_v06_compute_ray_directions_enu_rechaza_arrays_de_distinta_longitud():
    """V-06: si los arrays de orientación no tienen la misma longitud, ValueError
    (en lugar de un error de NumPy difícil de entender o de mezclar muestras)."""
    attitudes = draw_random_attitudes(10, SEED)
    attitudes["roll_deg"] = attitudes["roll_deg"][:9]
    with pytest.raises(ValueError):
        compute_ray_directions_enu(1920.0, 1080.0, **attitudes,
                                   image_width_px=CAMERA.image_width_px,
                                   image_height_px=CAMERA.image_height_px)


def test_v06_intersect_rays_with_water_rechaza_longitudes_distintas():
    """V-06: tantas alturas como rayos; si no, ValueError."""
    with pytest.raises(ValueError):
        intersect_rays_with_water(np.array([(0.0, 0.0, -1.0), (0.0, 0.0, -1.0)]),
                                  np.array([10.0]), min_angle_below_horizon_deg=5.0)


# --- V-07: frontera exacta del ángulo mínimo ------------------------------------------------

# Componente de un rayo que baja exactamente 45° hacia el norte: (0, s, −s) con
# s = 1/√2. Con las dos componentes iguales, el ángulo calculado sale 45,0 exacto
# también en coma flotante (comprobado con NumPy y con math el 13/12), así que el
# rayo está justo en el límite cuando el ángulo mínimo es 45°.
HALF_SQUARE_ROOT_OF_TWO = 1 / math.sqrt(2)


@pytest.mark.parametrize(
    "ray_direction, expected_accepted",
    [((0.0, HALF_SQUARE_ROOT_OF_TWO, -HALF_SQUARE_ROOT_OF_TWO), True),  # justo en el límite
     (make_ray_below_horizon(44.99), False)],                          # justo por debajo
)
def test_v07_angulo_minimo_exacto_se_acepta_y_justo_por_debajo_se_rechaza(ray_direction,
                                                                          expected_accepted):
    """V-07: con ángulo mínimo de 45°, un rayo que baja exactamente 45° se acepta
    (la regla es «se rechaza si baja menos del mínimo», igual que antes de
    vectorizar) y uno que baja 44,99° se rechaza. Desde 10 m, el aceptado corta el
    agua a 10 m hacia el norte."""
    points_m, accepted = intersect_rays_with_water(np.array([ray_direction]), np.array([10.0]),
                                                   min_angle_below_horizon_deg=45.0)
    assert accepted.tolist() == [expected_accepted]
    if expected_accepted:
        np.testing.assert_allclose(points_m[0], (0.0, 10.0), atol=EXACT_TOLERANCE_M)
