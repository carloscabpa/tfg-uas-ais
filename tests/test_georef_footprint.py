# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la huella de la cámara: casos H-01 a H-12 y funciones auxiliares.

Los casos H-01 a H-11 los propuso Claude y los validó el autor el 12/12
(excepción a D14). El resto (H-04 con rumbo 90°, H-05 con rumbo y roll, el paso
del arco en H-11 y las funciones auxiliares) los propuso Claude y el autor los
validó también el 12/12. H-12 (dos esquinas recortadas) y el cambio del arco al
camino más corto los pidió el autor el 12/12, tras fallar dos imágenes reales.

Datos comunes, salvo que el caso diga otra cosa: imagen de 3840 × 2160 px con
65° de campo de visión horizontal, rumbo 0°, roll 0°, ángulo mínimo 5°, paso
de 40 px en el borde y de 0,1° en el arco. Los valores esperados salen de
trigonometría directa (sin Rotation) y se comparan con 1 mm de tolerancia.
"""

import math
from datetime import datetime, timedelta, timezone

import pytest
from shapely.geometry import Point, Polygon

from tfg_uas_ais.correlation.correlate import NOTE_NEAR_IMAGE_EDGE, CorrelationConfig, correlate
from tfg_uas_ais.datamodel import AISPosition, Footprint, GeoDetection
from tfg_uas_ais.georef.footprint import (
    ProjectedFootprint,
    build_arc_points,
    build_perimeter_pixels,
    compute_camera_footprint,
    find_limit_pixel,
)
from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig, project_pixel_to_water

CAMERA = CameraConfig()
CONFIG = GeorefConfig()
# px, distancia focal calculada aparte: mitad del ancho (1920 px) / tan(mitad del
# campo de visión, 32,5°) ≈ 3013,796 px.
CAMERA_FOCAL_LENGTH_PX = 1920 / math.tan(math.radians(32.5))
# m, tolerancia al comparar posiciones: los valores esperados están
# redondeados al milímetro (decisión del autor).
DISTANCE_TOLERANCE_M = 1e-3
# m, cuánto puede quedar un punto aceptado por fuera de la huella porque el
# arco se dibuja con segmentos rectos cada 0,1°: como mucho R · (1 − cos 0,05°),
# 0,04 mm con R = 114 m. Se admite 1 mm (decisión del autor).
ARC_DRAWING_TOLERANCE_M = 1e-3
# Grados, tolerancia al comparar ángulos del arco: solo absorbe redondeos.
ANGLE_TOLERANCE_DEG = 1e-9

# Huella rectangular de los casos de la correlación (200 × 150 m) y la misma
# como polígono, para probar las dos clases con los mismos casos.
RECTANGULAR_FOOTPRINT = Footprint(east_extent_m=200.0, north_extent_m=150.0)
RECTANGLE_VERTICES_M = ((-100.0, -75.0), (100.0, -75.0), (100.0, 75.0), (-100.0, 75.0))


def compute_footprint_with_defaults(*, pitch_below_horizon_deg, camera_height_m=50.0,
                                    heading_deg=0.0, roll_deg=0.0):
    """Llama a compute_camera_footprint con los datos comunes de los casos."""
    return compute_camera_footprint(
        camera_height_m=camera_height_m, pitch_below_horizon_deg=pitch_below_horizon_deg,
        heading_deg=heading_deg, roll_deg=roll_deg, camera=CAMERA, config=CONFIG)


def assert_same_vertices(actual_vertices, expected_vertices):
    """Comprueba que dos listas de vértices son las mismas, sin que importe el orden ni
    por cuál se empiece (se ordenan antes de comparar).

    Se ordenan por el valor redondeado al milímetro: dos vértices con la misma x
    salvo en el último decimal no deben cambiar de orden por esa diferencia.
    """

    def round_to_millimetre(vertex):
        """Clave de orden: el vértice redondeado a 3 decimales (milímetros)."""
        return (round(vertex[0], 3), round(vertex[1], 3))

    assert len(actual_vertices) == len(expected_vertices)
    for actual_vertex, expected_vertex in zip(sorted(actual_vertices, key=round_to_millimetre),
                                              sorted(expected_vertices, key=round_to_millimetre)):
        assert actual_vertex == pytest.approx(expected_vertex, abs=DISTANCE_TOLERANCE_M)


def compute_area_m2(footprint):
    """Área de la huella en m², calculada con Shapely a partir de sus vértices."""
    return Polygon(footprint.vertices_m).area


def compute_azimuth_deg(point_m):
    """Dirección de un punto vista desde el origen: grados desde el norte, sentido horario."""
    return math.degrees(math.atan2(point_m[0], point_m[1])) % 360


def make_ais_position(mmsi, x_m, y_m, sigma_m):
    """Posición AIS reciente en (x_m, y_m) con incertidumbre sigma_m (lo demás se fija)."""
    image_timestamp_utc = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    age_s = 5.0  # s, edad cualquiera: no influye en estos casos
    return AISPosition(
        mmsi=mmsi, x_m=x_m, y_m=y_m, sigma_m=sigma_m,
        sog_mps=0.0, cog_deg=0.0, ais_class="A", length_m=None,
        message_timestamp_utc=image_timestamp_utc - timedelta(seconds=age_s), age_s=age_s,
        is_stale=False, is_extrapolated=True,
    )


# --- H-01 a H-03: sin horizonte, el trapecio de las cuatro esquinas -------------------


def test_h01_huella_cenital_es_un_rectangulo():
    """H-01: con pitch 90° y 50 m, rectángulo de 2·50·1920/f × 2·50·1080/f."""
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=90)
    assert_same_vertices(footprint.vertices_m,
                         [(-31.854, -17.918), (31.854, -17.918),
                          (31.854, 17.918), (-31.854, 17.918)])
    assert compute_area_m2(footprint) == pytest.approx(2282.954, abs=DISTANCE_TOLERANCE_M)


def test_h02_huella_cenital_con_rumbo_90_gira_el_rectangulo():
    """H-02: con rumbo 90°, el lado largo del rectángulo queda de norte a sur."""
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=90, heading_deg=90)
    assert_same_vertices(footprint.vertices_m,
                         [(-17.918, -31.854), (17.918, -31.854),
                          (17.918, 31.854), (-17.918, 31.854)])
    assert compute_area_m2(footprint) == pytest.approx(2282.954, abs=DISTANCE_TOLERANCE_M)


def test_h03_huella_oblicua_sin_horizonte_es_un_trapecio():
    """H-03: con pitch 45° y 50 m, trapecio más ancho por el lado lejano (norte)."""
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=45)
    assert_same_vertices(footprint.vertices_m,
                         [(-70.206, 105.849), (70.206, 105.849),
                          (33.163, 23.619), (-33.163, 23.619)])
    assert compute_area_m2(footprint) == pytest.approx(8500.097, abs=DISTANCE_TOLERANCE_M)


# --- H-04 y H-05: con horizonte, recortada por el arco ----------------------------------

# m, radio del arco con 10 m de altura y ángulo mínimo 5°: 10 / tan 5°.
ARC_RADIUS_10M = 10 / math.tan(math.radians(5))


def test_h04_huella_con_horizonte_queda_recortada_por_el_arco():
    """H-04: con pitch 10° y 10 m, la huella llega hasta R = 10 / tan 5° ≈ 114,3 m y no más."""
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=10, camera_height_m=10)
    distances_m = [math.hypot(x_m, y_m) for x_m, y_m in footprint.vertices_m]
    assert max(distances_m) == pytest.approx(ARC_RADIUS_10M, abs=DISTANCE_TOLERANCE_M)
    assert max(distances_m) <= ARC_RADIUS_10M + DISTANCE_TOLERANCE_M
    assert footprint.contains(0.0, 56.713)  # centro de la imagen (P-07)
    assert footprint.contains(0.0, 114.2)  # 0,1 m antes del arco
    assert not footprint.contains(0.0, 114.4)  # 0,1 m después del arco


def test_h04_con_rumbo_90_el_arco_queda_al_este():
    """Igual que H-04 con rumbo 90°: el arco va por el este, hacia donde mira
    la cámara, y no da la vuelta por el otro lado (el norte queda fuera)."""
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=10, camera_height_m=10,
                                                heading_deg=90)
    assert footprint.contains(114.2, 0.0)
    assert not footprint.contains(114.4, 0.0)
    assert not footprint.contains(0.0, 114.2)


@pytest.mark.parametrize(
    "camera_height_m, pitch_below_horizon_deg, heading_deg, roll_deg",
    [(10.0, 10.0, 0.0, 0.0),   # el caso de H-04
     (10.0, 12.0, 30.0, 8.0)],  # con rumbo y roll: el límite corta la imagen inclinado
)
def test_h05_todo_punto_aceptado_cae_dentro_de_la_huella(camera_height_m, pitch_below_horizon_deg,
                                                         heading_deg, roll_deg):
    """H-05: los píxeles de una rejilla cada 40 px que project_pixel_to_water acepta caen
    dentro de la huella. Se admite ARC_DRAWING_TOLERANCE_M (1 mm) por fuera, porque el
    arco se dibuja con segmentos rectos."""
    footprint = compute_footprint_with_defaults(
        pitch_below_horizon_deg=pitch_below_horizon_deg, camera_height_m=camera_height_m,
        heading_deg=heading_deg, roll_deg=roll_deg)
    polygon = Polygon(footprint.vertices_m)
    n_accepted = 0
    for column_px in range(0, CAMERA.image_width_px + 1, 40):
        for row_px in range(0, CAMERA.image_height_px + 1, 40):
            point_m = project_pixel_to_water(
                column_px, row_px, camera_height_m=camera_height_m,
                pitch_below_horizon_deg=pitch_below_horizon_deg, heading_deg=heading_deg,
                roll_deg=roll_deg, camera=CAMERA,
                min_angle_below_horizon_deg=CONFIG.min_angle_below_horizon_deg)
            if point_m is None:
                continue
            n_accepted += 1
            assert (polygon.covers(Point(point_m))
                    or polygon.exterior.distance(Point(point_m)) <= ARC_DRAWING_TOLERANCE_M), (
                f"el píxel ({column_px}, {row_px}) cae en {point_m}, fuera de la huella")
    assert n_accepted > 0  # el test no debe pasar sin comprobar nada


# --- H-06: sin huella -------------------------------------------------------------------


def test_h06_sin_huella_util_devuelve_none():
    """H-06: con pitch −20° y 10 m todo el borde de la imagen queda por encima del
    ángulo mínimo (5° bajo el horizonte): no se acepta ningún punto y no hay huella."""
    assert compute_footprint_with_defaults(pitch_below_horizon_deg=-20.0,
                                           camera_height_m=10) is None


def test_h06_franja_junto_al_borde_inferior_es_un_segmento_circular():
    """H-06: con pitch −14,5° y 10 m solo se acepta un trozo del borde inferior de la
    imagen, que sobre el agua es la recta y = 109,559 m. La huella es la franja entre
    esa recta y el arco de radio R = 10 / tan 5° ≈ 114,301 m: un segmento circular
    de ≈ 206,9 m² (con cuerda no tendría área; con arco, sí: decisión del autor, 12/12).
    """
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=-14.5,
                                                camera_height_m=10)
    assert footprint is not None
    # Área de un segmento circular con esa cuerda, calculada aparte: 206,9 m²
    # (decimal redondeado: se admite 0,1 m²).
    assert compute_area_m2(footprint) == pytest.approx(206.9, abs=0.1)
    arc_radius_m = 10 / math.tan(math.radians(5))
    for x_m, y_m in footprint.vertices_m:
        assert math.hypot(x_m, y_m) <= arc_radius_m + ARC_DRAWING_TOLERANCE_M
        assert y_m >= 109.559 - ARC_DRAWING_TOLERANCE_M


@pytest.mark.parametrize(
    "pitch_below_horizon_deg, has_footprint",
    # Frontera: el centro del borde inferior queda justo a 5° bajo el horizonte con
    # pitch = 5° − 19,7152° (mitad del campo vertical) = −14,7152°.
    [(-14.714, True),    # justo antes: queda una franja muy pequeña (≈ 0,07 m²)
     (-14.717, False)],  # justo después: ningún punto del borde se acepta
)
def test_h06_frontera_entre_huella_y_sin_huella(pitch_below_horizon_deg, has_footprint):
    """H-06: la huella desaparece al pasar el pitch frontera (−14,7152° con 10 m)."""
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=pitch_below_horizon_deg,
                                                camera_height_m=10)
    assert (footprint is not None) == has_footprint


# --- H-07 y H-08: el contrato, con las dos clases ---------------------------------------


@pytest.fixture(params=["rectangular", "proyectada"])
def footprint_200_by_150(request):
    """La huella de 200 × 150 m de la correlación, con cada una de las dos clases."""
    if request.param == "rectangular":
        return RECTANGULAR_FOOTPRINT
    return ProjectedFootprint(vertices_m=RECTANGLE_VERTICES_M)


@pytest.mark.parametrize(
    "x_m, y_m, expected_inside",
    [(0.0, 0.0, True),         # centro
     (100.0, 0.0, True),       # en el borde derecho
     (100.0, 75.0, True),      # en una esquina
     (100.001, 0.0, False),    # justo fuera
     (math.nan, 0.0, False),   # NaN: False, sin error
     (0.0, math.nan, False)],
)
def test_h07_contains_igual_en_las_dos_clases(footprint_200_by_150, x_m, y_m, expected_inside):
    """H-07: contains incluye el borde y devuelve False con NaN, en las dos huellas."""
    assert footprint_200_by_150.contains(x_m, y_m) is expected_inside


@pytest.mark.parametrize(
    "x_m, y_m, expected_distance_m",
    [(0.0, 0.0, 75.0),    # centro: el borde más cercano es el de arriba o el de abajo
     (92.0, 0.0, 8.0),    # el punto de la frontera de la nota de borde
     (100.0, 0.0, 0.0)],  # en el borde
)
def test_h07_distance_to_edge_m_igual_en_las_dos_clases(footprint_200_by_150, x_m, y_m,
                                                        expected_distance_m):
    """H-07: distancia al borde más cercano, en las dos huellas."""
    assert footprint_200_by_150.distance_to_edge_m(x_m, y_m) == pytest.approx(
        expected_distance_m, abs=DISTANCE_TOLERANCE_M)


@pytest.mark.parametrize("x_m, y_m", [(101.0, 0.0), (math.nan, 0.0)])
def test_h07_distance_to_edge_m_fuera_o_nan_lanza_error(footprint_200_by_150, x_m, y_m):
    """H-07: con un punto de fuera o NaN, ValueError en las dos huellas."""
    with pytest.raises(ValueError):
        footprint_200_by_150.distance_to_edge_m(x_m, y_m)


def test_h08_distancia_a_un_lado_inclinado():
    """H-08: trapecio (−50, 0), (50, 0), (25, 50), (−25, 50); desde (40, 10), el lado
    inclinado (recta 50x + 25y = 2500) está a 250 / √3125 ≈ 4,472 m, más cerca que el
    borde inferior (10 m)."""
    footprint = ProjectedFootprint(vertices_m=((-50.0, 0.0), (50.0, 0.0), (25.0, 50.0),
                                               (-25.0, 50.0)))
    assert footprint.distance_to_edge_m(40.0, 10.0) == pytest.approx(
        250 / math.sqrt(3125), abs=DISTANCE_TOLERANCE_M)


# --- H-09: la correlación da lo mismo con las dos clases ----------------------------------


def test_h09_cp16_da_lo_mismo_con_las_dos_huellas():
    """H-09: CP-16 (D(95, 0), A(103, 0) fuera de la huella): compatible con las dos."""
    detections = [GeoDetection(detection_id="D1", x_m=95.0, y_m=0.0, sigma_m=6.0)]
    ais_positions = [make_ais_position(224000001, 103.0, 0.0, 8.0)]
    rectangular_results = correlate(detections, ais_positions, RECTANGULAR_FOOTPRINT,
                                    CorrelationConfig())
    projected_results = correlate(detections, ais_positions,
                                  ProjectedFootprint(vertices_m=RECTANGLE_VERTICES_M),
                                  CorrelationConfig())
    assert projected_results == rectangular_results
    assert [result.category for result in projected_results] == ["compatible"]


@pytest.mark.parametrize("sigma_m, expected_note", [(8.0, ""), (8.5, NOTE_NEAR_IMAGE_EDGE)])
def test_h09_nota_de_borde_da_lo_mismo_con_las_dos_huellas(sigma_m, expected_note):
    """H-09: AIS sin pareja en (92, 0), a 8 m del borde: con σ = 8 solo toca el borde
    (sin nota) y con σ = 8,5 lo cruza (nota), con las dos huellas."""
    ais_positions = [make_ais_position(224000001, 92.0, 0.0, sigma_m)]
    rectangular_results = correlate([], ais_positions, RECTANGULAR_FOOTPRINT, CorrelationConfig())
    projected_results = correlate([], ais_positions,
                                  ProjectedFootprint(vertices_m=RECTANGLE_VERTICES_M),
                                  CorrelationConfig())
    assert projected_results == rectangular_results
    assert [result.note for result in projected_results] == [expected_note]


# --- H-10 y H-11: valores no válidos ------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_vertices_m",
    [((0.0, 0.0), (10.0, 0.0)),                            # solo 2 vértices
     ((0.0, 0.0), (10.0, 0.0), (math.nan, 10.0)),          # un vértice con NaN
     ((0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0))],  # «pajarita»: se cruza consigo
)
def test_h10_vertices_no_validos_lanzan_error(invalid_vertices_m):
    """H-10: la huella necesita al menos 3 vértices finitos que formen un polígono válido."""
    with pytest.raises(ValueError):
        ProjectedFootprint(vertices_m=invalid_vertices_m)


@pytest.mark.parametrize(
    "invalid_value",
    [{"edge_step_px": 0.0}, {"edge_step_px": -40.0}, {"edge_step_px": math.nan},
     # Las mismas comprobaciones para el paso del arco.
     {"arc_step_deg": 0.0}, {"arc_step_deg": math.nan}],
)
def test_h11_georef_config_rechaza_pasos_no_validos(invalid_value):
    """H-11: los pasos del borde y del arco deben ser finitos y mayores que 0."""
    with pytest.raises(ValueError):
        GeorefConfig(**invalid_value)


# --- H-12: dos tramos rechazados (las dos esquinas de arriba) ---------------------------


def test_h12_dos_esquinas_recortadas_dan_dos_arcos_cortos():
    """H-12: telemetría de 12020.jpg de SeaDronesSee (17,4 m, pitch 25,5°, rumbo 100,2°).

    El centro del borde superior baja 25,5 − atan(1080 / 3013,796) ≈ 5,78° (más de 5°):
    se acepta y queda a 17,4 / tan 5,78° ≈ 171,6 m, antes del arco (R ≈ 198,9 m). Las
    dos esquinas de arriba bajan menos de 5° y se recortan: hay dos tramos rechazados,
    uno a cada lado del rumbo, y cada uno se cierra con un arco corto (< 1°). Con la
    regla anterior (por el lado del rumbo) los dos arcos daban casi la vuelta entera y
    el polígono no era válido. Caso propuesto por el autor el 12/12.
    """
    camera_height_m = 17.4
    heading_deg = 100.2
    footprint = compute_footprint_with_defaults(pitch_below_horizon_deg=25.5,
                                                camera_height_m=camera_height_m,
                                                heading_deg=heading_deg)
    assert footprint is not None  # al crearla se comprueba que el polígono es válido

    # Los vértices sobre el arco forman dos grupos estrechos, uno a cada lado del rumbo.
    arc_radius_m = camera_height_m / math.tan(math.radians(5))
    arc_azimuths_deg = [compute_azimuth_deg(vertex_m) for vertex_m in footprint.vertices_m
                        if abs(math.hypot(*vertex_m) - arc_radius_m) < DISTANCE_TOLERANCE_M]
    left_azimuths_deg = [azimuth_deg for azimuth_deg in arc_azimuths_deg if azimuth_deg < heading_deg]
    right_azimuths_deg = [azimuth_deg for azimuth_deg in arc_azimuths_deg
                          if azimuth_deg > heading_deg]
    assert left_azimuths_deg and right_azimuths_deg
    assert len(left_azimuths_deg) + len(right_azimuths_deg) == len(arc_azimuths_deg)
    # Cada grupo abarca menos de 1° (el tramo de la esquina) y queda a menos de 45° del
    # rumbo (la mitad del campo de visión, 32,5°, con margen).
    for azimuths_deg in (left_azimuths_deg, right_azimuths_deg):
        assert max(azimuths_deg) - min(azimuths_deg) < 1.0
        assert all(abs(azimuth_deg - heading_deg) < 45 for azimuth_deg in azimuths_deg)

    # En la dirección del rumbo, el borde de la huella es el lado de arriba de la
    # imagen (≈ 171,6 m), no el arco.
    top_depression_deg = 25.5 - math.degrees(math.atan(1080 / CAMERA_FOCAL_LENGTH_PX))
    top_distance_m = camera_height_m / math.tan(math.radians(top_depression_deg))
    heading_rad = math.radians(heading_deg)
    for distance_m, expected_inside in ((top_distance_m - 0.1, True),
                                        (top_distance_m + 0.1, False)):
        assert footprint.contains(distance_m * math.sin(heading_rad),
                                  distance_m * math.cos(heading_rad)) == expected_inside


# --- Funciones auxiliares ---------------------------------------------------------------


@pytest.mark.parametrize("edge_step_px", [40.0, 1000.0])
def test_perimetro_incluye_las_esquinas_en_orden(edge_step_px):
    """Las cuatro esquinas están, en orden (arriba-izquierda, arriba-derecha,
    abajo-derecha, abajo-izquierda), y dos puntos seguidos (también el último y el
    primero) están como mucho a edge_step_px. 1000 px no divide los lados: comprueba
    que las esquinas no se pierden."""
    pixels = build_perimeter_pixels(CAMERA, edge_step_px)
    corners = [(0, 0), (3840, 0), (3840, 2160), (0, 2160)]
    corner_positions = [pixels.index(corner) for corner in corners]
    assert corner_positions == sorted(corner_positions)
    assert corner_positions[0] == 0
    for index, pixel in enumerate(pixels):
        next_pixel = pixels[(index + 1) % len(pixels)]
        assert math.dist(pixel, next_pixel) <= edge_step_px + DISTANCE_TOLERANCE_M


def test_perimetro_con_paso_40_tiene_300_puntos():
    """3840 / 40 = 96 tramos arriba y abajo, 2160 / 40 = 54 a cada lado: 300."""
    assert len(build_perimeter_pixels(CAMERA, 40.0)) == 300


def test_limite_por_biseccion_separa_aceptado_de_rechazado():
    """En el lado izquierdo con pitch 10° y 10 m, el píxel devuelto se acepta y
    uno 0,001 px más arriba (hacia el rechazado) ya no."""
    projection_arguments = dict(camera_height_m=10.0, pitch_below_horizon_deg=10.0,
                                heading_deg=0.0, roll_deg=0.0, camera=CAMERA,
                                min_angle_below_horizon_deg=5.0)
    limit_column_px, limit_row_px = find_limit_pixel((0.0, 2160.0), (0.0, 0.0),
                                                     **projection_arguments)
    assert limit_column_px == pytest.approx(0.0)
    assert project_pixel_to_water(limit_column_px, limit_row_px, **projection_arguments) is not None
    assert project_pixel_to_water(limit_column_px, limit_row_px - 0.001,
                                  **projection_arguments) is None


# Extremos del arco de los tests: a 100 m del origen, en las direcciones 330° y 30°.
ARC_START_330_M = (100 * math.sin(math.radians(330)), 100 * math.cos(math.radians(330)))
ARC_END_30_M = (100 * math.sin(math.radians(30)), 100 * math.cos(math.radians(30)))


def test_arco_va_por_el_camino_mas_corto():
    """De 330° a 30°, el arco va por el camino corto (60°, por el norte): todos los
    puntos a 100 m, entre 330° y 30°, en orden y separados como mucho 0,1°."""
    arc_points = build_arc_points(ARC_START_330_M, ARC_END_30_M, radius_m=100.0,
                                  arc_step_deg=0.1)
    assert arc_points  # no vacío
    for point_m in arc_points:
        assert math.hypot(*point_m) == pytest.approx(100.0, abs=DISTANCE_TOLERANCE_M)
    # Ángulos medidos desde 330° para que crezcan sin saltar de 359° a 0°.
    angles_from_start_deg = [(compute_azimuth_deg(point_m) - 330) % 360 for point_m in arc_points]
    assert all(0 < angle_deg < 60 for angle_deg in angles_from_start_deg)
    assert angles_from_start_deg == sorted(angles_from_start_deg)
    steps_deg = [later - earlier for earlier, later in
                 zip([0.0] + angles_from_start_deg, angles_from_start_deg + [60.0])]
    assert max(steps_deg) <= 0.1 + ANGLE_TOLERANCE_DEG


def test_arco_al_reves_tambien_va_por_el_norte():
    """Los mismos extremos al revés (de 30° a 330°): el camino corto sigue siendo el del
    norte, ahora en sentido antihorario visto desde arriba. Sustituye al test que, con
    la regla anterior (por el lado del rumbo) y rumbo 180°, esperaba el camino largo
    por el sur (cambio aprobado por el autor el 12/12)."""
    arc_points = build_arc_points(ARC_END_30_M, ARC_START_330_M, radius_m=100.0,
                                  arc_step_deg=0.1)
    # Ángulos medidos desde 30° hacia atrás para que crezcan sin saltar de 0° a 359°.
    angles_from_start_deg = [(30 - compute_azimuth_deg(point_m)) % 360 for point_m in arc_points]
    assert all(0 < angle_deg < 60 for angle_deg in angles_from_start_deg)
    assert angles_from_start_deg == sorted(angles_from_start_deg)
    assert not any(abs(compute_azimuth_deg(point_m) - 180) < 1 for point_m in arc_points)


@pytest.mark.parametrize(
    "end_azimuth_deg, expected_middle_azimuth_deg",
    [(180.0, 90.0),     # justo media vuelta: en sentido horario, por el este
     (180.2, 270.1)])   # 0,2° más: el horario ya es el largo; antihorario, por el oeste
def test_arco_frontera_de_media_vuelta(end_azimuth_deg, expected_middle_azimuth_deg):
    """Frontera de la regla del camino corto: de 0° a 180° (los dos caminos miden lo
    mismo) se gira en sentido horario; de 0° a 180,2°, en el antihorario. Se mira el
    punto central del arco."""
    end_point_m = (100 * math.sin(math.radians(end_azimuth_deg)),
                   100 * math.cos(math.radians(end_azimuth_deg)))
    arc_points = build_arc_points((0.0, 100.0), end_point_m, radius_m=100.0, arc_step_deg=0.1)
    middle_point_m = arc_points[len(arc_points) // 2]
    assert compute_azimuth_deg(middle_point_m) == pytest.approx(expected_middle_azimuth_deg,
                                                                abs=0.1)
