# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la proyección píxel → agua: casos P-01 a P-15 y comprobaciones auxiliares.

Los casos P-01 a P-14 los propuso Claude y los validó el autor el 12/12
(excepción a D14). P-15 (convenio del roll) lo pidió el autor. El resto
(otros lados de la imagen, rango del ángulo mínimo, argumentos por nombre,
funciones auxiliares y configuración) los propuso Claude y el autor los
validó también el 12/12.

Datos comunes, salvo que el caso diga otra cosa:

- Imagen de 3840 × 2160 px con campo de visión horizontal de 65°
  (distancia focal ≈ 3013,796 px). Centro de la imagen: (1920, 1080).
- Altura de la cámara 50 m, rumbo 0°, roll 0°, ángulo mínimo 5°.
- Resultado (x este, y norte) en metros, con origen en el agua bajo el UAS.
  «Rechazado» = None.
"""

import math

import pytest

from tfg_uas_ais.georef.projection import (
    CameraConfig,
    GeorefConfig,
    compute_focal_length_px,
    compute_ray_direction_enu,
    compute_reference_pixel,
    project_pixel_to_water,
)

CAMERA = CameraConfig()
# m, tolerancia al comparar posiciones: la tabla de casos da los valores
# esperados redondeados al milímetro (decisión del autor).
DISTANCE_TOLERANCE_M = 1e-3
# Tolerancia para las componentes de un vector unitario: sin unidad; solo
# absorbe errores de redondeo de la coma flotante.
UNIT_VECTOR_TOLERANCE = 1e-9


def project_with_defaults(column_px, row_px, *, pitch_below_horizon_deg, camera_height_m=50.0,
                          heading_deg=0.0, roll_deg=0.0, min_angle_below_horizon_deg=5.0):
    """Llama a project_pixel_to_water con los datos comunes de los casos (ver arriba)."""
    return project_pixel_to_water(
        column_px, row_px,
        camera_height_m=camera_height_m,
        pitch_below_horizon_deg=pitch_below_horizon_deg,
        heading_deg=heading_deg,
        roll_deg=roll_deg,
        camera=CAMERA,
        min_angle_below_horizon_deg=min_angle_below_horizon_deg,
    )


# --- Cámara mirando hacia abajo (pitch 90°) ------------------------------------------


def test_p01_centro_de_la_imagen_en_vertical_cae_bajo_el_uas():
    """P-01: con pitch 90°, el centro de la imagen es el punto justo debajo del UAS."""
    point = project_with_defaults(1920, 1080, pitch_below_horizon_deg=90)
    assert point == pytest.approx((0.0, 0.0), abs=DISTANCE_TOLERANCE_M)


def test_p02_borde_superior_en_vertical_queda_al_norte():
    """P-02: con pitch 90° y rumbo 0°, la parte de arriba de la imagen mira al norte."""
    point = project_with_defaults(1920, 0, pitch_below_horizon_deg=90)
    assert point == pytest.approx((0.0, 17.918), abs=DISTANCE_TOLERANCE_M)


def test_p03_borde_derecho_en_vertical_queda_al_este():
    """P-03: con pitch 90° y rumbo 0°, el lado derecho de la imagen mira al este."""
    point = project_with_defaults(3840, 1080, pitch_below_horizon_deg=90)
    assert point == pytest.approx((31.854, 0.0), abs=DISTANCE_TOLERANCE_M)


def test_p04_con_rumbo_90_el_borde_derecho_queda_al_sur():
    """P-04: con rumbo 90° (cámara hacia el este), el lado derecho mira al sur."""
    point = project_with_defaults(3840, 1080, pitch_below_horizon_deg=90, heading_deg=90)
    assert point == pytest.approx((0.0, -31.854), abs=DISTANCE_TOLERANCE_M)


# --- Vistas oblicuas -------------------------------------------------------------------


def test_p05_centro_con_pitch_45_queda_a_la_distancia_de_la_altura():
    """P-05: con pitch 45°, el centro cae al norte a la misma distancia que la altura."""
    point = project_with_defaults(1920, 1080, pitch_below_horizon_deg=45)
    assert point == pytest.approx((0.0, 50.0), abs=DISTANCE_TOLERANCE_M)


@pytest.mark.parametrize(
    "heading_deg, expected_point",
    [(90, (50.0, 0.0)), (180, (0.0, -50.0)), (270, (-50.0, 0.0))],
)
def test_p06_el_rumbo_gira_el_punto_en_sentido_horario(heading_deg, expected_point):
    """P-06: con pitch 45°, el centro cae al este, al sur o al oeste según el rumbo."""
    point = project_with_defaults(1920, 1080, pitch_below_horizon_deg=45, heading_deg=heading_deg)
    assert point == pytest.approx(expected_point, abs=DISTANCE_TOLERANCE_M)


def test_p07_vista_casi_horizontal_queda_lejos():
    """P-07: con pitch 10° y 10 m de altura, el centro cae a 10 / tan 10° ≈ 56,7 m."""
    point = project_with_defaults(1920, 1080, pitch_below_horizon_deg=10, camera_height_m=10)
    assert point == pytest.approx((0.0, 56.713), abs=DISTANCE_TOLERANCE_M)


def test_p08_borde_inferior_queda_mas_cerca_que_el_centro():
    """P-08: con pitch 30° y 20 m, el borde inferior mira unos 19,7° más abajo que el centro."""
    point = project_with_defaults(1920, 2160, pitch_below_horizon_deg=30, camera_height_m=20)
    assert point == pytest.approx((0.0, 16.952), abs=DISTANCE_TOLERANCE_M)


def test_p14_dos_pixeles_simetricos_dan_puntos_simetricos():
    """P-14: dos píxeles a la misma distancia del centro, uno a cada lado, dan la misma y
    y x opuestas (el izquierdo al oeste, el derecho al este)."""
    left_point = project_with_defaults(1420, 1500, pitch_below_horizon_deg=30)
    right_point = project_with_defaults(2420, 1500, pitch_below_horizon_deg=30)
    assert left_point[1] == pytest.approx(right_point[1], abs=DISTANCE_TOLERANCE_M)
    assert left_point[0] == pytest.approx(-right_point[0], abs=DISTANCE_TOLERANCE_M)
    assert left_point[0] < 0 < right_point[0]


def test_p15_roll_positivo_baja_el_lado_derecho():
    """P-15: con roll positivo el lado derecho de la imagen baja, así que su rayo mira
    más abajo y corta el agua más cerca: la y del borde derecho disminuye."""
    level_point = project_with_defaults(3840, 1080, pitch_below_horizon_deg=45)
    rolled_point = project_with_defaults(3840, 1080, pitch_below_horizon_deg=45, roll_deg=5)
    assert rolled_point[1] < level_point[1]


# --- Rayos rechazados ------------------------------------------------------------------


def test_p09_pixel_por_encima_del_horizonte_se_rechaza():
    """P-09: con pitch 10°, el borde superior mira unos 9,7° por encima del horizonte."""
    assert project_with_defaults(1920, 0, pitch_below_horizon_deg=10) is None


def test_p10_rayo_horizontal_se_rechaza():
    """P-10: con pitch 0°, el rayo del centro es paralelo al agua y no la corta."""
    assert project_with_defaults(1920, 1080, pitch_below_horizon_deg=0) is None


def test_p11_angulo_minimo_justo_por_debajo_se_rechaza():
    """P-11: con 4,99° bajo el horizonte (mínimo 5°) se rechaza."""
    assert project_with_defaults(1920, 1080, pitch_below_horizon_deg=4.99,
                                 camera_height_m=10) is None


@pytest.mark.parametrize(
    "pitch_below_horizon_deg, expected_point",
    [(5.01, (0.0, 114.071)), (6.0, (0.0, 95.144))],
)
def test_p11_angulo_minimo_justo_por_encima_se_acepta(pitch_below_horizon_deg, expected_point):
    """P-11: con 5,01° y con 6° bajo el horizonte (mínimo 5°) se acepta."""
    point = project_with_defaults(1920, 1080, pitch_below_horizon_deg=pitch_below_horizon_deg,
                                  camera_height_m=10)
    assert point == pytest.approx(expected_point, abs=DISTANCE_TOLERANCE_M)


# --- Valores no válidos ----------------------------------------------------------------


@pytest.mark.parametrize("invalid_height_m", [0.0, -10.0])
def test_p12_altura_no_positiva_lanza_error(invalid_height_m):
    """P-12: una cámara a 0 m o por debajo del agua no tiene sentido."""
    with pytest.raises(ValueError):
        project_with_defaults(1920, 1080, pitch_below_horizon_deg=45,
                              camera_height_m=invalid_height_m)


@pytest.mark.parametrize("non_finite_value", [math.nan, math.inf])
@pytest.mark.parametrize(
    "argument_name",
    ["column_px", "row_px", "camera_height_m", "pitch_below_horizon_deg", "heading_deg",
     "roll_deg", "min_angle_below_horizon_deg"],
)
def test_p12_valor_no_finito_lanza_error(argument_name, non_finite_value):
    """P-12: NaN o infinito en cualquier dato de entrada se rechaza con ValueError."""
    arguments = {"column_px": 1920, "row_px": 1080, "pitch_below_horizon_deg": 45}
    arguments[argument_name] = non_finite_value
    column_px = arguments.pop("column_px")
    row_px = arguments.pop("row_px")
    with pytest.raises(ValueError):
        project_with_defaults(column_px, row_px, **arguments)


@pytest.mark.parametrize(
    "column_px, row_px",
    # Los dos primeros son los de P-12; los otros dos prueban los otros dos lados.
    [(-1, 1080), (1920, 2161), (3841, 1080), (1920, -1)],
)
def test_p12_pixel_fuera_de_la_imagen_lanza_error(column_px, row_px):
    """P-12: un píxel fuera de la imagen no puede salir de ninguna caja."""
    with pytest.raises(ValueError):
        project_with_defaults(column_px, row_px, pitch_below_horizon_deg=45)


def test_pixel_en_la_esquina_superior_izquierda_se_acepta():
    """El borde cuenta como dentro de la imagen; la esquina (0, 0) no da error.

    Con pitch 90° la esquina (0, 0) cae al noroeste: x negativa e y positiva.
    """
    point = project_with_defaults(0, 0, pitch_below_horizon_deg=90)
    assert point[0] < 0 < point[1]


@pytest.mark.parametrize("invalid_min_angle_deg", [0.0, -1.0, 90.0])
def test_angulo_minimo_fuera_de_0_a_90_lanza_error(invalid_min_angle_deg):
    """El ángulo mínimo debe estar estrictamente entre 0 y 90°.

    Con 0° o menos se aceptarían rayos horizontales o por encima del horizonte,
    que nunca cortan el agua; con 90° solo se aceptaría el centro mirando en vertical.
    """
    with pytest.raises(ValueError):
        project_with_defaults(1920, 1080, pitch_below_horizon_deg=45,
                              min_angle_below_horizon_deg=invalid_min_angle_deg)


def test_los_angulos_y_la_altura_solo_se_pasan_por_nombre():
    """Pasar altura, pitch, rumbo… por posición da TypeError, para que no
    se puedan cruzar dos valores sin que salte un error (decisión del autor)."""
    with pytest.raises(TypeError):
        project_pixel_to_water(1920, 1080, 50.0, 45.0, 0.0, 0.0, CAMERA, 5.0)


# --- Píxel de referencia de una caja ----------------------------------------------------


def test_p13_pixel_de_referencia_es_el_centro_del_borde_inferior():
    """P-13: caja de (100, 200) a (300, 400): el centro del borde inferior es (200, 400)."""
    assert compute_reference_pixel(100, 200, 300, 400) == pytest.approx((200.0, 400.0))


# --- Funciones auxiliares --------------------------------------------------------------


def test_focal_de_la_camara_por_defecto():
    """Con 3840 px de ancho y 65°, la focal es 1920 / tan 32,5° ≈ 3013,796 px."""
    assert compute_focal_length_px(CAMERA) == pytest.approx(3013.796, abs=1e-3)


@pytest.mark.parametrize(
    "pitch_below_horizon_deg, expected_direction",
    # 90°: hacia abajo; 0°: horizontal hacia el norte (rumbo 0°).
    [(90, (0.0, 0.0, -1.0)), (0, (0.0, 1.0, 0.0))],
)
def test_rayo_del_centro_de_la_imagen(pitch_below_horizon_deg, expected_direction):
    """El rayo del centro sigue el eje de la cámara."""
    direction = compute_ray_direction_enu(
        1920, 1080, pitch_below_horizon_deg=pitch_below_horizon_deg, heading_deg=0,
        roll_deg=0, camera=CAMERA)
    assert direction == pytest.approx(expected_direction, abs=UNIT_VECTOR_TOLERANCE)


def test_rayo_del_centro_con_pitch_y_rumbo_a_la_vez():
    """Con pitch 45° y rumbo 90°, el rayo del centro va hacia el este y baja a 45°:
    (cos 45°, 0, −sen 45°) ≈ (0,7071, 0, −0,7071).

    Es el único test del rayo que combina pitch y rumbo distintos de cero: así
    detecta por sí mismo un signo equivocado en el rumbo o un orden de giros
    equivocado, sin depender de project_pixel_to_water (comprobado con
    mutaciones el 12/12).
    """
    direction = compute_ray_direction_enu(
        1920, 1080, pitch_below_horizon_deg=45, heading_deg=90, roll_deg=0, camera=CAMERA)
    # Sin unidad: el valor esperado está redondeado a 4 decimales (decisión del autor).
    assert direction == pytest.approx((0.7071, 0.0, -0.7071), abs=1e-4)


def test_rayo_de_una_esquina_es_unitario():
    """La dirección devuelta mide 1 también fuera del centro."""
    direction = compute_ray_direction_enu(
        3840, 2160, pitch_below_horizon_deg=30, heading_deg=123, roll_deg=2, camera=CAMERA)
    assert math.sqrt(sum(component ** 2 for component in direction)) == pytest.approx(
        1.0, abs=UNIT_VECTOR_TOLERANCE)


# --- Configuración ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_value",
    [{"image_width_px": 0}, {"image_height_px": -1}, {"horizontal_fov_deg": 0.0},
     {"horizontal_fov_deg": 180.0}, {"horizontal_fov_deg": math.nan}],
)
def test_camera_config_rechaza_valores_fuera_de_rango(invalid_value):
    """Tamaño de imagen positivo y campo de visión entre 0 y 180° (sin incluirlos)."""
    with pytest.raises(ValueError):
        CameraConfig(**invalid_value)


@pytest.mark.parametrize("invalid_min_angle_deg", [0.0, 90.0, math.nan])
def test_georef_config_rechaza_angulo_minimo_fuera_de_rango(invalid_min_angle_deg):
    """El mismo rango que acepta project_pixel_to_water (entre 0 y 90°)."""
    with pytest.raises(ValueError):
        GeorefConfig(min_angle_below_horizon_deg=invalid_min_angle_deg)
