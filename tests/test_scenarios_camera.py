# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del modelo de dron y cámara del simulador (scenarios/camera.py).

CAM-01 a CAM-13: proyección mundo → píxel (OpenCV) y píxel → agua (NumPy),
escritas sin usar georef/. CAM-12 compara con georef/: es la prueba que
detecta una diferencia de convenio entre el simulador y la georreferenciación.
TEL-01 a TEL-11: telemetría con error (lo que diría el dron) a partir de la verdadera.

Casos propuestos por Claude y aprobados por el autor el 13/12 (propuesta de la
A7). TEL-07 a TEL-10 se añadieron al escribir los tests (consumo fijo de
números aleatorios, rangos, error de píxel y validación de la configuración);
el segundo caso de CAM-06 y TEL-11, tras las mutaciones.

Datos comunes, salvo que el caso diga otra cosa: imagen de 3840 × 2160 px con
65° de campo de visión horizontal (focal ≈ 3013,796 px; centro (1920, 1080)).
"""

import math

import numpy as np
import pytest

from tfg_uas_ais.georef.projection import CameraConfig, project_pixel_to_water
from tfg_uas_ais.scenarios.camera import (
    CameraPose,
    SimulatedTelemetryErrorConfig,
    backproject_pixel_to_water,
    build_camera_matrix,
    compute_angle_below_horizon_deg,
    draw_reported_pixel,
    draw_reported_pose,
    is_inside_image,
    project_water_point_to_pixel,
)

IMAGE_WIDTH_PX = 3840
IMAGE_HEIGHT_PX = 2160
IMAGE_SIZE = dict(image_width_px=IMAGE_WIDTH_PX, image_height_px=IMAGE_HEIGHT_PX)
# px, focal con 65° de campo de visión: 1920 / tan(32,5°).
FOCAL_PX = 1920 / math.tan(math.radians(32.5))
# px, tolerancia para lo que debe salir exacto: solo absorbe redondeos.
PIXEL_TOLERANCE_PX = 1e-6
# m, tolerancia para posiciones que deben salir exactas.
EXACT_TOLERANCE_M = 1e-9
SEED = 20261213


def make_pose(**overrides):
    """CameraPose con la cámara sobre el origen, 50 m, mirando abajo, rumbo 0 y 65°."""
    values = dict(east_m=0.0, north_m=0.0, height_m=50.0, pitch_below_horizon_deg=90.0,
                  heading_deg=0.0, roll_deg=0.0, horizontal_fov_deg=65.0)
    return CameraPose(**{**values, **overrides})


def project(east_m, north_m, pose):
    """project_water_point_to_pixel con el tamaño de imagen común."""
    return project_water_point_to_pixel(east_m, north_m, pose, **IMAGE_SIZE)


def backproject(column_px, row_px, pose):
    """backproject_pixel_to_water con el tamaño de imagen común."""
    return backproject_pixel_to_water(column_px, row_px, pose, **IMAGE_SIZE)


# --- CAM-01 a CAM-07: casos a mano ------------------------------------------------------


def test_cam01_nadir_el_punto_bajo_el_dron_cae_en_el_centro():
    """CAM-01: mirando hacia abajo, el punto del agua bajo el dron sale en el centro."""
    assert project(0.0, 0.0, make_pose()) == pytest.approx((1920.0, 1080.0),
                                                          abs=PIXEL_TOLERANCE_PX)


def test_cam02_nadir_con_rumbo_0_el_norte_queda_arriba():
    """CAM-02: mirando hacia abajo con rumbo 0, un punto 10 m al norte desde 50 m
    sale f · 10 / 50 ≈ 602,8 px por encima del centro: fila ≈ 477,2."""
    assert project(0.0, 10.0, make_pose()) == pytest.approx(
        (1920.0, 1080.0 - FOCAL_PX * 10 / 50), abs=PIXEL_TOLERANCE_PX)


def test_cam03_rayo_con_angulo_conocido_en_la_columna_central():
    """CAM-03: 10 m de altura, pitch 30°, rumbo 0. El punto 10 m al norte se ve 45°
    por debajo del horizonte, 15° por debajo del eje: fila = 1080 + f · tan 15° ≈ 1887,6."""
    pose = make_pose(height_m=10.0, pitch_below_horizon_deg=30.0)
    assert project(0.0, 10.0, pose) == pytest.approx(
        (1920.0, 1080.0 + FOCAL_PX * math.tan(math.radians(15.0))), abs=PIXEL_TOLERANCE_PX)


def test_cam04_con_rumbo_90_el_punto_del_este_cae_en_el_centro_y_el_norte_a_la_izquierda():
    """CAM-04: 10 m, pitch 45°, rumbo 90° (mirando al este). El punto (10, 0) está en
    el eje de la cámara: centro. El punto (10, 2) está algo al norte, que mirando
    al este queda a la izquierda: columna < 1920."""
    pose = make_pose(height_m=10.0, pitch_below_horizon_deg=45.0, heading_deg=90.0)
    assert project(10.0, 0.0, pose) == pytest.approx((1920.0, 1080.0), abs=PIXEL_TOLERANCE_PX)
    column_px, _ = project(10.0, 2.0, pose)
    assert column_px < 1920.0


def test_cam05_con_rumbo_0_el_este_queda_a_la_derecha():
    """CAM-05: mirando al norte, un punto con este > 0 sale a la derecha del centro."""
    pose = make_pose(height_m=10.0, pitch_below_horizon_deg=45.0)
    column_px, _ = project(2.0, 10.0, pose)
    assert column_px > 1920.0


@pytest.mark.parametrize(
    "pitch_below_horizon_deg, south_distance_m",
    [(30.0, 20.0),    # su reflejo caería fuera de la imagen
     (10.0, 100.0)],  # su reflejo caería dentro, en (1920, ≈ 232): solo lo para la comprobación de «detrás»
)
def test_cam06_un_punto_detras_de_la_camara_no_tiene_pixel(pitch_below_horizon_deg,
                                                           south_distance_m):
    """CAM-06: 10 m de altura, mirando al norte; un punto al sur está detrás.
    cv2.projectPoints daría un píxel reflejado: la función debe devolver None.

    El segundo caso se añadió tras las mutaciones (13/12): con el primero, quitar
    la comprobación de «detrás» no se notaba, porque el reflejo caía fuera de la
    imagen y lo rechazaba la comprobación de «dentro»."""
    pose = make_pose(height_m=10.0, pitch_below_horizon_deg=pitch_below_horizon_deg)
    assert project(0.0, -south_distance_m, pose) is None


def test_cam07_un_punto_fuera_del_campo_de_vision_no_tiene_pixel():
    """CAM-07: un punto 100 m al este y 10 m al norte queda muy fuera de los 65°."""
    pose = make_pose(height_m=10.0, pitch_below_horizon_deg=30.0)
    assert project(100.0, 10.0, pose) is None


# --- CAM-08: borde de la imagen (frontera) ------------------------------------------------


@pytest.mark.parametrize(
    "column_px, row_px, expected_inside",
    [(3840.0, 2160.0, True),      # esquina inferior derecha: el borde cuenta como dentro
     (3840.001, 1080.0, False),   # justo a la derecha del borde
     (0.0, 0.0, True),            # esquina superior izquierda
     (-0.001, 0.0, False),        # justo a la izquierda del borde
     (1920.0, 2160.001, False)],  # justo por debajo del borde inferior
)
def test_cam08_is_inside_image_frontera(column_px, row_px, expected_inside):
    """CAM-08: dentro de la imagen si 0 ≤ columna ≤ ancho y 0 ≤ fila ≤ alto."""
    assert is_inside_image(column_px, row_px, **IMAGE_SIZE) == expected_inside


# --- CAM-09: roll ----------------------------------------------------------------------------


def test_cam09_con_roll_el_eje_optico_no_se_mueve_y_el_lado_derecho_baja():
    """CAM-09: 10 m, pitch 20°, rumbo 0.

    - El punto del eje óptico (10 / tan 20° ≈ 27,47 m al norte) sigue en el
      centro con roll +5°: el roll gira la imagen alrededor de ese eje.
    - Un punto que sin roll sale a la derecha a la altura del centro (2500, 1080)
      sale más arriba (fila < 1080) con roll +5°: si el lado derecho de la cámara
      baja, lo que estaba a su altura queda por encima (convenio de georef/:
      roll positivo, el lado derecho de la imagen baja).
    """
    level_pose = make_pose(height_m=10.0, pitch_below_horizon_deg=20.0)
    rolled_pose = make_pose(height_m=10.0, pitch_below_horizon_deg=20.0, roll_deg=5.0)
    axis_distance_m = 10.0 / math.tan(math.radians(20.0))
    assert project(0.0, axis_distance_m, rolled_pose) == pytest.approx(
        (1920.0, 1080.0), abs=PIXEL_TOLERANCE_PX)
    right_point_m = backproject(2500.0, 1080.0, level_pose)
    _, rolled_row_px = project(*right_point_m, rolled_pose)
    assert rolled_row_px < 1080.0


# --- CAM-10 y CAM-11: ida y vuelta, y rayos que no bajan -----------------------------------


def draw_random_poses(n_poses, seed):
    """Poses al azar: cámara fuera del origen, alturas de 5 a 120 m, pitch de 10 a 90°,
    cualquier rumbo, roll de ±3° y campo de visión de 60 a 70°."""
    rng = np.random.default_rng(seed)
    return [CameraPose(east_m=float(rng.uniform(-500, 500)), north_m=float(rng.uniform(-500, 500)),
                       height_m=float(rng.uniform(5, 120)),
                       pitch_below_horizon_deg=float(rng.uniform(10, 90)),
                       heading_deg=float(rng.uniform(0, 360)), roll_deg=float(rng.uniform(-3, 3)),
                       horizontal_fov_deg=float(rng.uniform(60, 70)))
            for _ in range(n_poses)]


# Rejilla de píxeles de prueba (5 columnas × 5 filas, bordes incluidos).
GRID_PIXELS_PX = [(column_px, row_px) for column_px in np.linspace(0, IMAGE_WIDTH_PX, 5)
                  for row_px in np.linspace(0, IMAGE_HEIGHT_PX, 5)]
# La misma rejilla 1 px hacia dentro, para la ida y vuelta: un píxel justo en el
# borde puede volver como −1e-10 px por redondeo, que ya está fuera de la imagen.
INNER_GRID_PIXELS_PX = [(column_px, row_px)
                        for column_px in np.linspace(1, IMAGE_WIDTH_PX - 1, 5)
                        for row_px in np.linspace(1, IMAGE_HEIGHT_PX - 1, 5)]


def test_cam10_ida_y_vuelta_entre_opencv_y_la_vuelta_con_numpy():
    """CAM-10: para 20 poses y una rejilla de píxeles, píxel → agua (NumPy) → píxel
    (OpenCV) devuelve el mismo píxel. Las dos direcciones están escritas con
    librerías distintas, así que se comprueban entre sí."""
    n_checked = 0
    for pose in draw_random_poses(20, SEED):
        for pixel_px in INNER_GRID_PIXELS_PX:
            point_m = backproject(*pixel_px, pose)
            if point_m is None:
                continue  # por encima del horizonte: no hay punto del agua
            assert project(*point_m, pose) == pytest.approx(pixel_px, abs=PIXEL_TOLERANCE_PX)
            n_checked += 1
    assert n_checked > 300  # que la comprobación no quede vacía por error


def test_cam11_un_pixel_por_encima_del_horizonte_no_tiene_punto_del_agua():
    """CAM-11: con pitch 10°, el borde superior mira ≈ 9,7° por encima del horizonte."""
    assert backproject(1920.0, 0.0, make_pose(height_m=10.0, pitch_below_horizon_deg=10.0)) is None


# --- CAM-12: coherencia con georef/ ----------------------------------------------------------


def test_cam12_la_vuelta_del_simulador_coincide_con_georef():
    """CAM-12: para 20 poses (con roll, cualquier rumbo y campo de visión de 60 a 70°)
    y una rejilla de píxeles, el punto del agua del simulador coincide con el de
    project_pixel_to_water de georef/. georef/ da el punto respecto al dron, y el
    simulador en el plano del escenario: se resta la posición del dron.

    Se usa un ángulo mínimo de 1° en georef/ (a menos de 1° del horizonte los
    puntos están a kilómetros y solo se compararían redondeos); los píxeles que
    georef/ rechaza se comprueban aparte: el simulador da None o un rayo a menos de 1°.
    """
    min_angle_deg = 1.0
    n_compared = 0
    for pose in draw_random_poses(20, SEED + 1):
        camera = CameraConfig(horizontal_fov_deg=pose.horizontal_fov_deg)
        for pixel_px in GRID_PIXELS_PX:
            georef_point_m = project_pixel_to_water(
                *pixel_px, camera_height_m=pose.height_m,
                pitch_below_horizon_deg=pose.pitch_below_horizon_deg,
                heading_deg=pose.heading_deg, roll_deg=pose.roll_deg, camera=camera,
                min_angle_below_horizon_deg=min_angle_deg)
            simulator_point_m = backproject(*pixel_px, pose)
            if georef_point_m is None:
                assert (simulator_point_m is None
                        or compute_angle_below_horizon_deg(*simulator_point_m, pose)
                        < min_angle_deg + 1e-9)
                continue
            relative_point_m = (simulator_point_m[0] - pose.east_m,
                                simulator_point_m[1] - pose.north_m)
            assert relative_point_m == pytest.approx(georef_point_m, rel=1e-9, abs=1e-6)
            n_compared += 1
    assert n_compared > 300  # que la comprobación no quede vacía por error


# --- CAM-13: validación ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [dict(height_m=0.0), dict(height_m=-1.0), dict(height_m=math.nan),
     dict(pitch_below_horizon_deg=math.inf), dict(east_m=math.nan),
     dict(horizontal_fov_deg=0.0), dict(horizontal_fov_deg=180.0)],
)
def test_cam13_camera_pose_rechaza_valores_no_validos(overrides):
    """CAM-13: altura ≤ 0, valores no finitos y campo de visión fuera de (0, 180)° lanzan ValueError."""
    with pytest.raises(ValueError):
        make_pose(**overrides)


def test_cam13_backproject_rechaza_pixeles_fuera_de_la_imagen():
    """CAM-13: un píxel fuera de la imagen es un error de quien llama: ValueError."""
    with pytest.raises(ValueError):
        backproject(3841.0, 1080.0, make_pose())


def test_matriz_de_la_camara():
    """La matriz K tiene la focal en la diagonal y el centro de la imagen en la última columna."""
    camera_matrix = build_camera_matrix(65.0, **IMAGE_SIZE)
    np.testing.assert_allclose(camera_matrix, [[FOCAL_PX, 0, 1920], [0, FOCAL_PX, 1080], [0, 0, 1]],
                               atol=1e-9)


@pytest.mark.parametrize(
    "point_m, expected_angle_deg",
    [((0.0, 0.0), 90.0),     # justo debajo del dron: vertical
     ((50.0, 0.0), 45.0),    # a la misma distancia que la altura: 45°
     ((0.0, -50.0), 45.0)],  # el ángulo no depende de la dirección
)
def test_angulo_bajo_el_horizonte_de_un_punto(point_m, expected_angle_deg):
    """Ángulo con que se ve un punto desde un dron a 50 m sobre el origen."""
    assert compute_angle_below_horizon_deg(*point_m, make_pose()) == pytest.approx(
        expected_angle_deg, abs=1e-9)


# --- TEL-01 a TEL-10: telemetría con error --------------------------------------------------

TRUE_POSE = make_pose(east_m=0.0, north_m=0.0, height_m=40.0, pitch_below_horizon_deg=45.0,
                      heading_deg=180.0, roll_deg=0.0)
# Errores de prueba (los del Monte Carlo por defecto, más 3 px de píxel).
NOISY_ERRORS = dict(pitch_sigma_deg=1.5, roll_sigma_deg=1.0, heading_sigma_deg=3.0,
                    horizontal_fov_sigma_deg=1.0, height_sigma_m=4.0, gps_sigma_per_axis_m=2.0,
                    pixel_sigma_px=3.0)


def draw_pose(error_config, seed=SEED, true_pose=TRUE_POSE):
    """draw_reported_pose con un rng nuevo de esa semilla."""
    return draw_reported_pose(true_pose, error_config, np.random.default_rng(seed))


def test_tel01_sin_errores_la_telemetria_es_la_verdadera():
    """TEL-01: con todas las σ y sesgos a 0, la pose con error es la verdadera."""
    assert draw_pose(SimulatedTelemetryErrorConfig()) == TRUE_POSE


def test_tel02_un_sesgo_solo_mueve_su_valor():
    """TEL-02: solo sesgo de pitch (+1,5°) y de altura (+4 m): esos dos valores se
    desplazan exactamente eso y los demás no cambian."""
    reported_pose = draw_pose(SimulatedTelemetryErrorConfig(pitch_bias_deg=1.5, height_bias_m=4.0))
    assert reported_pose.pitch_below_horizon_deg == pytest.approx(46.5, abs=1e-12)
    assert reported_pose.height_m == pytest.approx(44.0, abs=1e-12)
    assert (reported_pose.heading_deg, reported_pose.roll_deg, reported_pose.horizontal_fov_deg,
            reported_pose.east_m, reported_pose.north_m) == (180.0, 0.0, 65.0, 0.0, 0.0)


def test_tel03_numeros_aleatorios_comunes_al_doblar_las_sigma():
    """TEL-03: con la misma semilla, doblar todas las σ dobla exactamente cada error
    (los escenarios S1 y S2 reciben los mismos números aleatorios)."""
    single_pose = draw_pose(SimulatedTelemetryErrorConfig(**NOISY_ERRORS))
    double_pose = draw_pose(SimulatedTelemetryErrorConfig(
        **{name: 2 * value for name, value in NOISY_ERRORS.items()}))
    for field_name in ("pitch_below_horizon_deg", "roll_deg", "heading_deg", "horizontal_fov_deg",
                       "height_m", "east_m", "north_m"):
        single_error = getattr(single_pose, field_name) - getattr(TRUE_POSE, field_name)
        double_error = getattr(double_pose, field_name) - getattr(TRUE_POSE, field_name)
        assert single_error != 0.0
        assert double_error == pytest.approx(2 * single_error, rel=1e-9)


def test_tel04_cambiar_un_error_no_cambia_los_demas():
    """TEL-04: el orden de los números aleatorios es fijo: cambiar solo la σ del pitch
    no cambia el error de los demás (como U-12 en georef/)."""
    base_pose = draw_pose(SimulatedTelemetryErrorConfig(**NOISY_ERRORS))
    other_pitch_pose = draw_pose(SimulatedTelemetryErrorConfig(
        **{**NOISY_ERRORS, "pitch_sigma_deg": 0.3}))
    assert other_pitch_pose.pitch_below_horizon_deg != base_pose.pitch_below_horizon_deg
    for field_name in ("roll_deg", "heading_deg", "horizontal_fov_deg", "height_m", "east_m",
                       "north_m"):
        assert getattr(other_pitch_pose, field_name) == getattr(base_pose, field_name)


@pytest.mark.parametrize(
    "height_bias_m, expect_pose",
    [(-40.0, False),          # altura con error exactamente 0: imposible
     (-40.0 + 1e-9, True)],   # justo por encima de 0: válida
)
def test_tel05_altura_con_error_no_positiva_es_telemetria_imposible(height_bias_m, expect_pose):
    """TEL-05: si la altura con error es ≤ 0, devuelve None (telemetría imposible,
    decisión del autor: se cuenta aparte y se excluye)."""
    reported_pose = draw_pose(SimulatedTelemetryErrorConfig(height_bias_m=height_bias_m))
    assert (reported_pose is not None) == expect_pose


@pytest.mark.parametrize(
    "true_pitch_deg, pitch_bias_deg, expected_pitch_deg",
    [(90.0, 1.0, 90.0),    # se pasaría de la vertical: se recorta a 90°
     (89.0, 0.5, 89.5)],   # por debajo de 90°: no se toca
)
def test_tel06_el_pitch_con_error_se_recorta_a_90(true_pitch_deg, pitch_bias_deg,
                                                  expected_pitch_deg):
    """TEL-06: el pitch con error no pasa de 90°, como en SeaDronesSee (solo admite
    0–90°; decisión del autor)."""
    reported_pose = draw_pose(SimulatedTelemetryErrorConfig(pitch_bias_deg=pitch_bias_deg),
                              true_pose=make_pose(pitch_below_horizon_deg=true_pitch_deg))
    assert reported_pose.pitch_below_horizon_deg == pytest.approx(expected_pitch_deg, abs=1e-12)


def test_tel07_siempre_se_consumen_los_mismos_numeros_aleatorios():
    """TEL-07: draw_reported_pose consume siempre 7 normales y draw_reported_pixel 2,
    aunque la telemetría sea imposible o las σ valgan 0. Así, lo que se sortea
    después (p. ej. el error de píxel de cada caja) no se desplaza."""
    rng = np.random.default_rng(SEED)
    assert draw_reported_pose(TRUE_POSE, SimulatedTelemetryErrorConfig(height_bias_m=-100.0),
                              rng) is None
    draw_reported_pixel(1920.0, 1080.0, SimulatedTelemetryErrorConfig(), rng)
    reference_rng = np.random.default_rng(SEED)
    reference_rng.standard_normal(7 + 2)
    assert rng.bit_generator.state == reference_rng.bit_generator.state


def test_tel08_rumbo_en_0_360_y_pitch_hasta_90_con_errores_grandes():
    """TEL-08: con rumbo verdadero 359,9°, pitch 89° y σ grandes, 2.000 sorteos dan
    siempre un rumbo en [0, 360) y un pitch ≤ 90° (los rangos de FrameMeta)."""
    rng = np.random.default_rng(SEED)
    true_pose = make_pose(heading_deg=359.9, pitch_below_horizon_deg=89.0)
    error_config = SimulatedTelemetryErrorConfig(pitch_sigma_deg=3.0, heading_sigma_deg=6.0)
    reported_poses = [draw_reported_pose(true_pose, error_config, rng) for _ in range(2000)]
    assert all(0.0 <= pose.heading_deg < 360.0 for pose in reported_poses)
    assert all(pose.pitch_below_horizon_deg <= 90.0 for pose in reported_poses)
    # Que el caso de verdad cruce los dos límites (si no, no probaría nada).
    assert any(pose.heading_deg < 180.0 for pose in reported_poses)
    assert any(pose.pitch_below_horizon_deg == 90.0 for pose in reported_poses)


def test_tel09_error_de_pixel():
    """TEL-09: sin σ de píxel el píxel no cambia; con la misma semilla, doblar la σ
    dobla exactamente el error en cada eje."""
    no_error_pixel_px = draw_reported_pixel(1000.0, 500.0, SimulatedTelemetryErrorConfig(),
                                            np.random.default_rng(SEED))
    assert no_error_pixel_px == (1000.0, 500.0)
    single_pixel_px = draw_reported_pixel(1000.0, 500.0,
                                          SimulatedTelemetryErrorConfig(pixel_sigma_px=3.0),
                                          np.random.default_rng(SEED))
    double_pixel_px = draw_reported_pixel(1000.0, 500.0,
                                          SimulatedTelemetryErrorConfig(pixel_sigma_px=6.0),
                                          np.random.default_rng(SEED))
    single_error_px = (single_pixel_px[0] - 1000.0, single_pixel_px[1] - 500.0)
    double_error_px = (double_pixel_px[0] - 1000.0, double_pixel_px[1] - 500.0)
    assert single_error_px[0] != 0.0 and single_error_px[1] != 0.0
    assert double_error_px == pytest.approx((2 * single_error_px[0], 2 * single_error_px[1]),
                                            rel=1e-12)


def test_tel11_cada_error_usa_su_numero_aleatorio_en_el_orden_fijo():
    """TEL-11: con σ = 1 en todo (sin sesgos ni recortes), el error de cada valor es
    el número aleatorio de su columna: pitch, roll, rumbo, campo de visión,
    altura, GPS este y GPS norte (el orden del Monte Carlo de georef/). Añadido
    tras las mutaciones (13/12): sin él, usar el mismo número para el GPS este y
    el norte no se notaba."""
    unit_errors = SimulatedTelemetryErrorConfig(
        pitch_sigma_deg=1.0, roll_sigma_deg=1.0, heading_sigma_deg=1.0,
        horizontal_fov_sigma_deg=1.0, height_sigma_m=1.0, gps_sigma_per_axis_m=1.0)
    reported_pose = draw_pose(unit_errors)
    expected_errors = np.random.default_rng(SEED).standard_normal(7)
    observed_errors = [reported_pose.pitch_below_horizon_deg - TRUE_POSE.pitch_below_horizon_deg,
                       reported_pose.roll_deg - TRUE_POSE.roll_deg,
                       reported_pose.heading_deg - TRUE_POSE.heading_deg,
                       reported_pose.horizontal_fov_deg - TRUE_POSE.horizontal_fov_deg,
                       reported_pose.height_m - TRUE_POSE.height_m,
                       reported_pose.east_m - TRUE_POSE.east_m,
                       reported_pose.north_m - TRUE_POSE.north_m]
    np.testing.assert_allclose(observed_errors, expected_errors, atol=1e-12)


@pytest.mark.parametrize(
    "overrides",
    [dict(pitch_sigma_deg=-0.1), dict(height_sigma_m=math.nan), dict(pixel_sigma_px=math.inf),
     dict(pitch_bias_deg=math.nan), dict(height_bias_m=math.inf)],
)
def test_tel10_la_configuracion_rechaza_valores_no_validos(overrides):
    """TEL-10: σ negativas o no finitas y sesgos no finitos lanzan ValueError."""
    with pytest.raises(ValueError):
        SimulatedTelemetryErrorConfig(**overrides)
