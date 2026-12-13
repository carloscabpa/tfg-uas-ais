# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de la validación de la georreferenciación (A7): SCR-01 a SCR-15.

SCR-01 a SCR-07 son los casos de la propuesta de la A7 (aprobados por el autor
el 13/12); SCR-08 a SCR-15 se añadieron al escribir el script (telemetría
imposible, dirección del rayo, intervalos de ángulo, configuración de los
escenarios, selección de las cajas de la parte B, S0 en la parte B, error de
píxel y estado de cada caja).

Configuración pequeña para que los tests sean rápidos: una o dos celdas, rejilla
de 3 × 3, 2 repeticiones y 200 remuestreos del bootstrap.
"""

import csv
import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import validacion_georef as validation
from tfg_uas_ais.evaluation.georef_validation import (
    STATUS_IMPOSSIBLE_TELEMETRY,
    STATUS_REJECTED_MIN_ANGLE,
    STATUS_SITUATED,
    STATUS_UNRELIABLE,
)
from tfg_uas_ais.georef.frame import georeference_frame
from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig
from tfg_uas_ais.georef.uncertainty import GeorefErrorConfig
from tfg_uas_ais.ingest.seadronessee import parse_frame_meta, read_vessel_boxes
from tfg_uas_ais.scenarios.camera import (
    CameraPose,
    SimulatedTelemetryErrorConfig,
    backproject_pixel_to_water,
    project_water_point_to_pixel,
)

IMAGE_SIZE = dict(image_width_px=3840, image_height_px=2160)
# m, tolerancia de la ida y vuelta sin errores: solo redondeos.
ROUND_TRIP_TOLERANCE_M = 1e-6
SMALL_CONFIG = validation.ValidationConfig(
    heights_m=(40.0,), pitches_deg=(36.0,), grid_columns=3, grid_rows=3, grid_repetitions=2,
    real_repetitions=2, n_bootstrap_resamples=200)
SCENARIO_BY_NAME = {scenario.name: scenario for scenario in validation.ERROR_SCENARIOS}


def make_true_pose(height_m=40.0, pitch_deg=36.0):
    """Pose verdadera de una celda de la rejilla (rumbo de la configuración)."""
    return CameraPose(east_m=0.0, north_m=0.0, height_m=height_m,
                      pitch_below_horizon_deg=pitch_deg, heading_deg=SMALL_CONFIG.heading_deg,
                      roll_deg=0.0, horizontal_fov_deg=65.0)


def run_frame(simulated_errors, *, seed=5, pixels=((1920.0, 1500.0), (800.0, 1800.0),
                                                   (3000.0, 1200.0))):
    """run_synthetic_frame de una celda de 40 m y 36° con unos pocos píxeles."""
    true_pose = make_true_pose()
    trials = validation.build_grid_trials(true_pose, list(pixels), 5.0, **IMAGE_SIZE)
    return validation.run_synthetic_frame(
        true_pose=true_pose, trials=trials, simulated_errors=simulated_errors,
        height_sigma_m=4.0, site="mar_del_norte", frame_key="prueba",
        georef_config=GeorefConfig(), error_config=GeorefErrorConfig(),
        error_rng=np.random.default_rng(seed), monte_carlo_rng=np.random.default_rng(seed + 1),
        nadir_radius_m=1.0, angle_bin_edges_deg=SMALL_CONFIG.angle_bin_edges_deg,
        extra_columns={})


# --- SCR-01 y SCR-02: rejilla de píxeles ------------------------------------------------


def test_scr01_rejilla_de_pixeles_con_margen():
    """SCR-01: 9 × 7 = 63 píxeles, todos a 20 px o más del borde, en 9 columnas
    y 7 filas distintas."""
    pixels = validation.build_pixel_grid(9, 7, 20.0, **IMAGE_SIZE)
    columns = sorted({column_px for column_px, _ in pixels})
    rows = sorted({row_px for _, row_px in pixels})
    assert len(pixels) == 63
    assert (len(columns), len(rows)) == (9, 7)
    assert (columns[0], columns[-1], rows[0], rows[-1]) == (20.0, 3820.0, 20.0, 2140.0)


def test_scr02_se_quitan_los_pixeles_a_menos_del_angulo_minimo():
    """SCR-02: con pitch 10° las filas de arriba quedan a menos de 5° (o por encima
    del horizonte) y se quitan; con pitch 90° no se quita ninguno."""
    pixels = validation.build_pixel_grid(9, 7, 20.0, **IMAGE_SIZE)
    shallow_trials = validation.build_grid_trials(make_true_pose(pitch_deg=10.0), pixels, 5.0,
                                                  **IMAGE_SIZE)
    nadir_trials = validation.build_grid_trials(make_true_pose(pitch_deg=90.0), pixels, 5.0,
                                                **IMAGE_SIZE)
    assert 0 < len(shallow_trials) < 63
    assert all(trial.angle_below_horizon_deg >= 5.0 for trial in shallow_trials)
    assert len(nadir_trials) == 63


# --- SCR-03 y SCR-04: de extremo a extremo con una imagen ----------------------------------


def test_scr03_sin_errores_la_ida_y_vuelta_da_error_cero():
    """SCR-03 (S0): sin errores simulados, la cadena píxel verdadero → georef/ da la
    posición verdadera (error < 1e-6 m) y todas las cajas quedan situadas."""
    rows = run_frame(SimulatedTelemetryErrorConfig())
    assert [row["status"] for row in rows] == [STATUS_SITUATED] * 3
    assert all(row["error_m"] < ROUND_TRIP_TOLERANCE_M for row in rows)


def test_scr04_el_error_de_gps_desplaza_la_posicion_entera():
    """SCR-04: con solo error de GPS (σ 2 m), el error de cada caja es exactamente el
    error del GPS: georef/ sitúa el punto respecto a donde dice el GPS que está el
    dron. Los números aleatorios del GPS son las columnas 5 y 6 del sorteo."""
    rows = run_frame(SimulatedTelemetryErrorConfig(gps_sigma_per_axis_m=2.0))
    expected_east_m, expected_north_m = 2.0 * np.random.default_rng(5).standard_normal(7)[5:7]
    for row in rows:
        assert row["error_east_m"] == pytest.approx(expected_east_m, abs=ROUND_TRIP_TOLERANCE_M)
        assert row["error_north_m"] == pytest.approx(expected_north_m, abs=ROUND_TRIP_TOLERANCE_M)
        # El error normalizado es el del círculo de la correlación: error / σ mayor.
        assert row["normalized_error"] == pytest.approx(row["error_m"] / row["sigma_m"],
                                                        rel=1e-12)


def test_scr14_el_error_de_pixel_llega_a_georef():
    """SCR-14: con solo error de píxel (3 px), cada caja se sitúa donde cae el píxel
    con error con la telemetría verdadera. El sorteo del fotograma son 7 números de
    la pose y después 2 por caja, en orden."""
    pixels = ((1920.0, 1500.0), (800.0, 1800.0), (3000.0, 1200.0))
    rows = run_frame(SimulatedTelemetryErrorConfig(pixel_sigma_px=3.0), pixels=pixels)
    random_numbers = np.random.default_rng(5).standard_normal(7 + 2 * len(pixels))
    for box_index, ((column_px, row_px), row) in enumerate(zip(pixels, rows)):
        column_error_px, row_error_px = 3.0 * random_numbers[7 + 2 * box_index:9 + 2 * box_index]
        expected_east_m, expected_north_m = backproject_pixel_to_water(
            column_px + column_error_px, row_px + row_error_px, make_true_pose(), **IMAGE_SIZE)
        assert row["error_m"] > 0.01
        assert row["true_east_m"] + row["error_east_m"] == pytest.approx(expected_east_m, abs=1e-6)
        assert row["true_north_m"] + row["error_north_m"] == pytest.approx(expected_north_m,
                                                                         abs=1e-6)


def test_scr16_un_pixel_en_la_ultima_fila_tiene_verdad():
    """SCR-16: una caja con el borde inferior justo en la fila 2160 (las hay en
    SeaDronesSee) tiene verdad, aunque por redondeo la vuelta caiga una milésima
    de píxel fuera de la imagen. Telemetría de 9274.jpg (caja 9274_gt_62641), la
    única de la validación en que pasa."""
    pose = CameraPose(east_m=0.0, north_m=0.0, height_m=37.598166412679056,
                      pitch_below_horizon_deg=34.9, heading_deg=334.7, roll_deg=0.0,
                      horizontal_fov_deg=65.0)
    assert project_water_point_to_pixel(
        *backproject_pixel_to_water(1932.0, 2160.0, pose, **IMAGE_SIZE), pose,
        **IMAGE_SIZE) is None  # el caso del redondeo sigue existiendo
    trial = validation.build_trial("borde", 1932.0, 2160.0, pose, **IMAGE_SIZE)
    assert trial is not None
    assert trial.angle_below_horizon_deg > 34.9  # la última fila mira por debajo del pitch


def test_scr16_vuelta_que_no_coincide_lanza_error(monkeypatch):
    """SCR-16: si la vuelta cae fuera y el píxel no está en el borde, es un error
    del simulador y el script se para."""
    monkeypatch.setattr(validation, "project_water_point_to_pixel", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="no está en el borde"):
        validation.build_trial("centro", 1920.0, 1500.0, make_true_pose(), **IMAGE_SIZE)


def test_scr15_decide_status_segun_el_grupo_de_georef():
    """SCR-15: el estado sale del grupo en que georeference_frame dejó la caja."""
    georeferenced_frame = SimpleNamespace(rejected_by_min_angle_ids={"a"}, unreliable_ids={"b"})
    assert validation.decide_status(georeferenced_frame, "a") == STATUS_REJECTED_MIN_ANGLE
    assert validation.decide_status(georeferenced_frame, "b") == STATUS_UNRELIABLE
    assert validation.decide_status(georeferenced_frame, "c") == STATUS_SITUATED


# --- SCR-05: ejecución pequeña completa ------------------------------------------------------


def make_image(image_id, *, latitude, height, pitch):
    """Imagen con el formato completo de SeaDronesSee, rumbo 0° (como en el test del
    script de georreferenciación de ayer)."""
    return {
        "id": image_id, "file_name": f"{image_id}.jpg", "width": 3840, "height": 2160,
        "source": {"drone": "mavic", "folder_name": "DJI_0001", "video": "DJI_0001.MP4",
                   "frame_no": 15},
        "meta": {"datetime(utc)": "2020-08-25 12:19:22", "latitude": latitude,
                 "longitude": 7.0, "height_above_takeoff(meter)": height,
                 "gimbal_pitch(degrees)": pitch, "gimbal_heading(degrees)": 0.0,
                 "compass_heading(degrees)": 0.0},
    }


def make_annotation(annotation_id, image_id, category_id, bottom_row_px):
    """Caja de 40 × 20 px centrada en la columna 1920 con el borde inferior dado."""
    return {"id": annotation_id, "image_id": image_id, "category_id": category_id,
            "bbox": [1900, bottom_row_px - 20, 40, 20]}


def make_small_coco():
    """Lago (10 m, pitch 10°) y mar del Norte (60 m, pitch 45°), con cajas situadas,
    una descartada por el ángulo mínimo y un nadador (no es embarcación)."""
    lake_image = make_image(3464, latitude=47.67209, height=10.0, pitch=10.0)
    sea_image = make_image(7172, latitude=53.7211, height=60.0, pitch=45.0)
    annotations = [
        make_annotation(10, 3464, 2, 2000),  # boat
        make_annotation(11, 3464, 2, 843),   # boat no fiable: rayo a ≈ 5,5°, > 30 % rechazadas
        make_annotation(12, 3464, 3, 700),   # jetski por encima del ángulo mínimo
        make_annotation(13, 3464, 1, 1500),  # nadador: no es embarcación
        make_annotation(20, 7172, 2, 2000),  # boat
        make_annotation(21, 7172, 2, 900),   # boat
    ]
    return {"images": [lake_image, sea_image], "annotations": annotations, "categories": []}


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """Ejecuta la validación completa con la configuración pequeña (la comparten varios tests)."""
    output_dir = tmp_path_factory.mktemp("validacion_georef")
    return output_dir, validation.run_validation(make_small_coco(), output_dir, SMALL_CONFIG)


def test_scr05_escribe_todas_las_salidas(small_run):
    """SCR-05: CSV de pruebas y de resúmenes, las tres figuras en PNG y PDF y los
    parámetros, que dicen que la A7 es evaluación (decisión del autor)."""
    output_dir, result = small_run
    for path in result["path_by_output"].values():
        assert path.exists(), path
    expected_names = {"pruebas_rejilla.csv", "pruebas_geometria_real.csv",
                      "resumen_escenarios.csv", "resumen_celdas.csv", "resumen_angulos.csv",
                      "resumen_sitios.csv", "parametros.json"}
    for stem in ("figura_error_angulo", "figura_cobertura", "figura_sigma_error"):
        expected_names |= {f"{stem}.png", f"{stem}.pdf"}
    assert expected_names <= {path.name for path in output_dir.iterdir()}
    parameters = json.loads((output_dir / "parametros.json").read_text(encoding="utf-8"))
    assert "evaluación" in parameters["note"]
    assert parameters["config"]["seed"] == SMALL_CONFIG.seed


def test_scr05_un_resumen_por_parte_y_escenario(small_run):
    """SCR-05: resumen_escenarios.csv tiene una fila por parte (A y B) y escenario."""
    output_dir, _ = small_run
    with open(output_dir / "resumen_escenarios.csv", newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [(row["part"], row["scenario"]) for row in rows] == [
        (part, scenario.name) for part in ("A", "B") for scenario in validation.ERROR_SCENARIOS]


# --- SCR-06 y SCR-07: reproducibilidad y números aleatorios comunes ---------------------------


def sort_rows(rows):
    """Filas en un orden que no depende del orden de las celdas."""
    return sorted(rows, key=lambda row: (row["scenario"], row["frame_key"], row["detection_id"]))


def test_scr06_misma_semilla_mismas_filas_y_el_orden_de_las_celdas_no_importa():
    """SCR-06: dos ejecuciones iguales dan las mismas filas, y con las celdas en otro
    orden cada celda da lo mismo (la semilla de cada fotograma sale de su celda y
    su repetición, no de su posición en la lista)."""
    config = dataclasses.replace(SMALL_CONFIG, heights_m=(20.0, 60.0), grid_repetitions=1)
    reversed_config = dataclasses.replace(config, heights_m=(60.0, 20.0))
    first_rows = validation.run_grid_part(config)
    assert sort_rows(validation.run_grid_part(config)) == sort_rows(first_rows)
    assert sort_rows(validation.run_grid_part(reversed_config)) == sort_rows(first_rows)


def test_scr07_s1_y_s2_reciben_los_mismos_numeros_aleatorios():
    """SCR-07: en la misma celda y repetición, el error del pitch de S2 es exactamente
    el doble que el de S1 (S2 dobla las σ con los mismos números aleatorios)."""
    rows = validation.run_grid_part(dataclasses.replace(SMALL_CONFIG, grid_repetitions=1))
    pitch_error_by_scenario = {}
    for row in rows:
        if row["scenario"] in ("S1", "S2"):
            pitch_error_by_scenario[row["scenario"]] = row["reported_pitch_deg"] - 36.0
    assert pitch_error_by_scenario["S1"] != 0.0
    assert pitch_error_by_scenario["S2"] == pytest.approx(2 * pitch_error_by_scenario["S1"],
                                                          rel=1e-9)


# --- SCR-08 a SCR-11: telemetría imposible, dirección del rayo, ángulos y escenarios ----------


def test_scr08_telemetria_imposible_se_cuenta_sin_excepcion():
    """SCR-08: si la altura con error es ≤ 0, todas las cajas del fotograma quedan
    como telemetría imposible, sin posición ni error."""
    rows = run_frame(SimulatedTelemetryErrorConfig(height_bias_m=-1000.0))
    assert [row["status"] for row in rows] == [STATUS_IMPOSSIBLE_TELEMETRY] * 3
    assert all(row["error_m"] is None for row in rows)


@pytest.mark.parametrize(
    "point_m, expected_azimuth_deg",
    [((0.5, 0.5), 30.0),     # a menos de 1 m del punto bajo el dron: rumbo de la cámara
     ((10.0, 0.0), 90.0),    # al este
     ((0.0, -10.0), 180.0),  # al sur
     ((-10.0, 0.0), 270.0)],  # al oeste
)
def test_scr09_direccion_del_rayo(point_m, expected_azimuth_deg):
    """SCR-09: rumbo de la línea dron → punto verdadero; junto al nadir no hay
    dirección y se usa el rumbo de la cámara (30°)."""
    assert validation.compute_ray_azimuth_deg(*point_m, make_true_pose(),
                                              nadir_radius_m=1.0) == pytest.approx(
        expected_azimuth_deg, abs=1e-9)


@pytest.mark.parametrize(
    "angle_deg, expected_label",
    [(5.0, "5-10"), (9.999, "5-10"), (10.0, "10-15"), (90.0, "60-90")],
)
def test_scr10_intervalos_de_angulo(angle_deg, expected_label):
    """SCR-10: cada intervalo incluye su límite inferior; el último incluye los 90°."""
    assert validation.assign_angle_bin(angle_deg, SMALL_CONFIG.angle_bin_edges_deg) == expected_label


def test_scr10_angulo_por_debajo_del_primer_intervalo_lanza_error():
    """SCR-10: un ángulo por debajo del mínimo no debería llegar aquí: ValueError."""
    with pytest.raises(ValueError):
        validation.assign_angle_bin(4.99, SMALL_CONFIG.angle_bin_edges_deg)


def test_scr11_los_escenarios_toman_las_sigma_del_monte_carlo():
    """SCR-11: S0 sin errores; S1 con las σ del Monte Carlo (y la σ de altura del
    sitio); S2 con el doble y 3 px de píxel; S3a y S3b con los sesgos."""
    error_config = GeorefErrorConfig()
    build = validation.build_simulated_error_config
    assert build(error_config, 4.0, SCENARIO_BY_NAME["S0"]) == SimulatedTelemetryErrorConfig()
    s1_errors = build(error_config, 4.0, SCENARIO_BY_NAME["S1"])
    assert (s1_errors.pitch_sigma_deg, s1_errors.heading_sigma_deg, s1_errors.height_sigma_m,
            s1_errors.gps_sigma_per_axis_m, s1_errors.pixel_sigma_px) == (1.5, 3.0, 4.0, 2.0, 0.0)
    s2_errors = build(error_config, 1.5, SCENARIO_BY_NAME["S2"])
    assert (s2_errors.pitch_sigma_deg, s2_errors.height_sigma_m, s2_errors.pixel_sigma_px) == (
        3.0, 3.0, 3.0)
    assert build(error_config, 4.0, SCENARIO_BY_NAME["S3a"]).pitch_bias_deg == 1.5
    assert build(error_config, 4.0, SCENARIO_BY_NAME["S3b"]).height_bias_m == 4.0


# --- SCR-12 y SCR-13: parte B ------------------------------------------------------------------


def test_scr12_la_parte_b_usa_solo_las_cajas_situadas_con_la_telemetria_verdadera():
    """SCR-12: las pruebas de la parte B son las cajas que georef/ sitúa con la
    telemetría tal cual (con el mismo rng que georreferenciar_seadronessee), ni
    las descartadas ni las no fiables ni las que no son embarcaciones."""
    coco = make_small_coco()
    real_frames = validation.select_real_frames(coco, SMALL_CONFIG)
    selected_ids = {trial.detection_id for real_frame in real_frames
                    for trial in real_frame.trials}
    expected_ids = set()
    for image in coco["images"]:
        georeferenced_frame = georeference_frame(
            parse_frame_meta(image), read_vessel_boxes(coco, image), camera=CameraConfig(),
            georef_config=GeorefConfig(), error_config=GeorefErrorConfig(),
            rng=validation.make_selection_rng(image["id"]))
        expected_ids |= {detection.detection_id for detection in georeferenced_frame.detections}
    assert selected_ids == expected_ids
    assert "3464_gt_10" in selected_ids
    for excluded_id in ("3464_gt_11", "3464_gt_12", "3464_gt_13"):  # no fiable, descartada, nadador
        assert excluded_id not in selected_ids


def test_scr13_parte_b_sin_errores_da_error_cero(small_run):
    """SCR-13 (S0 en la parte B): la verdad sale de la vuelta del simulador y la
    estimación de georef/; sin errores coinciden (error < 1e-6 m)."""
    output_dir, _ = small_run
    with open(output_dir / "pruebas_geometria_real.csv", newline="", encoding="utf-8") as csv_file:
        s0_rows = [row for row in csv.DictReader(csv_file) if row["scenario"] == "S0"]
    assert s0_rows
    assert all(row["status"] == STATUS_SITUATED for row in s0_rows)
    assert all(float(row["error_m"]) < ROUND_TRIP_TOLERANCE_M for row in s0_rows)
    assert not any(math.isnan(float(row["sigma_m"])) for row in s0_rows)
