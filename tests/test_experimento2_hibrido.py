# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script del experimento 2 (híbrido): EXP-01 a EXP-06.

Usan un JSON pequeño escrito aquí y predicciones inventadas (no el dataset ni
YOLO). Geometría (rumbo 0°, roll 0, columna central 1920): con 10 m y pitch
10°, la fila 2000 queda situada, la 843 no fiable, la 700 descartada por el
ángulo mínimo y la 100, por encima del horizonte (fila ≈ 549); con 60 m y
pitch 45°, las filas 1500 y 2000 quedan situadas.
"""

import csv
import dataclasses
import json

import numpy as np
import pytest
from PIL import Image

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import experimento2_hibrido as experiment
from tfg_uas_ais.scenarios.generator import ScenarioConfig, assign_ais_identities

SEEDS = (0, 1)
N_RESAMPLES = 200  # pocos remuestreos: los tests solo comprueban la estructura


def read_csv_rows(path):
    """Lee un CSV como lista de diccionarios (todos los valores son texto)."""
    with open(path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def make_image(image_id, *, latitude, longitude, height, pitch):
    """Imagen con el formato completo de SeaDronesSee, rumbo 0°."""
    return {
        "id": image_id, "file_name": f"{image_id}.jpg", "width": 3840, "height": 2160,
        "source": {"drone": "mavic", "folder_name": "DJI_0001", "video": "DJI_0001.MP4",
                   "frame_no": 15},
        "meta": {"datetime(utc)": "2020-08-25 12:19:22", "latitude": latitude,
                 "longitude": longitude, "height_above_takeoff(meter)": height,
                 "gimbal_pitch(degrees)": pitch, "gimbal_heading(degrees)": 0.0,
                 "compass_heading(degrees)": 0.0},
    }


def make_annotation(annotation_id, image_id, category_id, bottom_row_px, column_px=1920):
    """Caja de 40 × 20 px centrada en la columna dada, con el borde inferior dado."""
    return {"id": annotation_id, "image_id": image_id, "category_id": category_id,
            "bbox": [column_px - 20, bottom_row_px - 20, 40, 20]}


def make_small_coco():
    """Lago (10 m, pitch 10°) con 4 embarcaciones y un nadador; mar del Norte (60 m,
    pitch 45°) con 2 embarcaciones separadas; otra del mar sin barcos; y una sin
    metadatos (la quita el filtro)."""
    images = [
        make_image(3464, latitude=47.67209, longitude=9.267889, height=10.0, pitch=10.0),
        make_image(7172, latitude=53.7211, longitude=7.1612, height=60.0, pitch=45.0),
        make_image(7173, latitude=53.7211, longitude=7.1612, height=60.0, pitch=45.0),
        {"id": 1, "file_name": "1.jpg", "width": 3840, "height": 2160,
         "source": {"drone": "mavic", "folder_name": "x", "video": "x.MP4", "frame_no": 0}},
    ]
    annotations = [
        make_annotation(10, 3464, 2, 2000),  # boat, situada
        make_annotation(11, 3464, 2, 843),   # boat, no fiable
        make_annotation(12, 3464, 3, 700),   # jetski, descartada por el ángulo mínimo
        make_annotation(14, 3464, 2, 100),   # boat, por encima del horizonte
        make_annotation(13, 3464, 1, 1500),  # nadador: no es embarcación
        make_annotation(20, 7172, 2, 2000, column_px=1000),  # boat, situada
        make_annotation(21, 7172, 2, 2000, column_px=2900),  # boat, situada, a ~40 m de la otra
    ]
    return {"images": images, "annotations": annotations, "categories": []}


def make_prediction(image_id, bbox, score):
    """Predicción guardada en formato COCO."""
    return {"image_id": image_id, "category_id": 1, "bbox": bbox, "score": score}


def make_predictions_by_image_id():
    """YOLO acierta el boat 10 y el 20, da un falso positivo en 3464 y otro en 7173, y
    una caja por debajo del umbral."""
    return {
        3464: [make_prediction(3464, [1901, 1981, 40, 20], 0.9),   # boat 10
               make_prediction(3464, [2980, 1780, 40, 20], 0.5),   # falso positivo
               make_prediction(3464, [500, 1500, 40, 20], 0.1)],   # por debajo de 0,25
        7172: [make_prediction(7172, [981, 1980, 40, 20], 0.8)],   # boat 20
        7173: [make_prediction(7173, [1500, 1480, 40, 20], 0.6)],  # falso positivo
    }


def write_small_photos(images_dir):
    """Fotos pequeñas grises para la figura de ejemplo (el script las escala)."""
    images_dir.mkdir()
    for image_id in (3464, 7172, 7173):
        Image.new("RGB", (96, 54), color=(90, 110, 130)).save(images_dir / f"{image_id}.jpg")


@pytest.fixture(scope="module")
def experiment_result(tmp_path_factory):
    """Ejecuta el experimento una vez con el JSON pequeño (lo comparten varios tests)."""
    base_dir = tmp_path_factory.mktemp("experimento2")
    write_small_photos(base_dir / "fotos")
    return experiment.run_experiment(make_small_coco(), {"yolo": make_predictions_by_image_id()},
                                     base_dir / "salida", SEEDS, images_dir=base_dir / "fotos",
                                     n_resamples=N_RESAMPLES)


@pytest.fixture(scope="module")
def prepared_image_by_id():
    """Las tres imágenes utilizables preparadas (georef de los dos detectores)."""
    coco = make_small_coco()
    detectors = experiment.build_detectors({"yolo": make_predictions_by_image_id()})
    usable_images = [image for image in coco["images"] if image["id"] != 1]
    return {image["id"]: experiment.prepare_image(coco, image, detectors)
            for image in usable_images}


def run_seed(prepared_image_by_id, image_id, seed, **options):
    """run_image_seed de una imagen, con las identidades globales de la semilla."""
    prepared_images = [prepared_image_by_id[key] for key in sorted(prepared_image_by_id)]
    first_vessel_id_by_image_id, n_observed_total = (
        experiment.compute_first_vessel_id_by_image_id(prepared_images))
    scenario_config = options.get("scenario_config", experiment.SCENARIO_CONFIG)
    ais_class_by_vessel_id, mmsi_by_vessel_id = assign_ais_identities(
        n_observed_total, scenario_config, experiment.make_rng(experiment.IDENTITY_STREAM, seed))
    return experiment.run_image_seed(
        prepared_image_by_id[image_id], seed=seed,
        first_vessel_id=first_vessel_id_by_image_id[image_id],
        out_of_photo_first_vessel_id=n_observed_total,
        ais_class_by_vessel_id=ais_class_by_vessel_id, mmsi_by_vessel_id=mmsi_by_vessel_id,
        **options)


# --- EXP-01: salidas y recuentos ---------------------------------------------------------


def test_exp01_escribe_todas_las_salidas(experiment_result):
    """EXP-01: los cuatro CSV, parametros.json y las cuatro figuras en PNG y PDF."""
    path_by_output = experiment_result["path_by_output"]
    for name in ("resultados", "detecciones", "resumen", "diferencias", "parametros"):
        assert path_by_output[name].exists()
    figure_names = [name for name in path_by_output if name.startswith("figura_")]
    assert sorted(figure_names) == sorted(
        f"figura_{figure}.{suffix}" for figure in ("grupos", "por_barco", "ais_sin_deteccion",
                                                   "ejemplo_foto") for suffix in ("png", "pdf"))
    assert all(path_by_output[name].exists() for name in figure_names)


def test_exp01_una_fila_por_imagen_semilla_detector_edad_y_variante(experiment_result):
    """EXP-01: 3 imágenes × 2 semillas × 2 detectores × 2 edades × 2 variantes = 48 filas,
    sin repetir ninguna combinación."""
    rows = read_csv_rows(experiment_result["path_by_output"]["resultados"])
    keys = {(row["image_id"], row["seed"], row["detector"], row["ais_delay_s"], row["variant"])
            for row in rows}
    assert len(rows) == len(keys) == 48


def test_exp01_recuentos_coherentes(experiment_result):
    """EXP-01: en cada fila, los 7 casos y los 3 grupos suman las detecciones, y el
    desglose de los falsos positivos, su recuento. El perfecto no tiene falsos
    positivos; YOLO tiene uno en 7173 y otro en 3464. Los barcos observables
    (situados o no fiables) son 2 en 3464, 2 en 7172 y 0 en 7173."""
    observable_count_by_image_id = {"3464": 2, "7172": 2, "7173": 0}
    yolo_false_positives_by_image_id = {"3464": 1, "7172": 0, "7173": 1}
    for row in read_csv_rows(experiment_result["path_by_output"]["resultados"]):
        counts = {column: int(row[column]) for column in experiment.COUNT_COLUMNS}
        assert sum(counts[outcome] for outcome in experiment.HYBRID_OUTCOMES) == counts[
            "n_detections"]
        assert sum(counts[group] for group in experiment.OUTCOME_GROUPS) == counts["n_detections"]
        assert sum(counts[column] for column
                   in experiment.FALSE_POSITIVE_COLUMN_BY_CATEGORY.values()) == counts[
            "detector_false_positive"]
        expected_false_positives = (0 if row["detector"] == "perfecto"
                                    else yolo_false_positives_by_image_id[row["image_id"]])
        assert counts["detector_false_positive"] == expected_false_positives
        assert counts["n_with_ais"] + counts["n_without_ais"] == observable_count_by_image_id[
            row["image_id"]]
        if row["variant"] == "without_out_of_photo":
            assert counts["n_out_of_photo_vessels"] == 0


def test_exp01_parametros(experiment_result):
    """EXP-01: 5 barcos observados (la caja por encima del horizonte se quita y se
    cuenta): 1 sin AIS, 2 de clase A y 2 de clase B por semilla; umbral 0,25."""
    with open(experiment_result["path_by_output"]["parametros"], encoding="utf-8") as file:
        parameters = json.load(file)
    assert parameters["min_confidence"] == 0.25
    assert parameters["n_observed_vessels"] == 5
    assert parameters["n_observable_vessels"] == 4
    assert parameters["n_above_horizon_boxes"] == 1
    assert parameters["identities_per_seed"] == {"without_ais": 1, "class_a": 2, "class_b": 2}
    assert parameters["n_images_by_site"] == {"mar_del_norte": 2, "lago_constanza": 1}


def test_exp01_resumen_con_pareja_correcta_y_b_menos_a(experiment_result):
    """EXP-01: cada grupo del resumen tiene la pareja correcta por barco y la diferencia
    B − A, que es la resta de los valores de las dos clases."""
    summary_rows = experiment_result["summary_rows"]
    for row in summary_rows:
        if row["metric"] != "vessel_pair_right_class_b_minus_a":
            continue
        group = (row["site"], row["detector"], row["ais_delay_s"], row["variant"])
        class_b_row = experiment.find_summary_row(summary_rows, *group,
                                                  "vessel_pair_right_class_b")
        class_a_row = experiment.find_summary_row(summary_rows, *group,
                                                  "vessel_pair_right_class_a")
        if class_a_row["value_pct"] is not None and class_b_row["value_pct"] is not None:
            assert row["value_pct"] == pytest.approx(class_b_row["value_pct"]
                                                     - class_a_row["value_pct"])
    metrics = {row["metric"] for row in summary_rows}
    assert {"vessel_pair_right", "vessel_compatible_right_class_b_minus_a"} <= metrics


def test_exp01_diferencias_pareadas(experiment_result):
    """EXP-01: YOLO − perfecto por edad y 30 s − 0 s por detector; la diferencia es la
    resta de los valores de los dos brazos."""
    difference_rows = experiment_result["difference_rows"]
    assert {row["comparison"] for row in difference_rows} == {"yolo_minus_perfecto",
                                                             "delay_30_minus_0"}
    for row in difference_rows:
        if row["difference_pp"] is not None:
            assert row["difference_pp"] == pytest.approx(row["value_a_pct"] - row["value_b_pct"])
    # «yolo_minus_perfecto»: el brazo A es YOLO (el valor del resumen de YOLO).
    row = next(row for row in difference_rows
               if (row["comparison"], row["site"], row["ais_delay_s"], row["variant"],
                   row["metric"]) == ("yolo_minus_perfecto", "total", 0.0, "with_out_of_photo",
                                      "vessel_pair_right"))
    assert row["value_a_pct"] == pytest.approx(experiment.find_summary_row(
        experiment_result["summary_rows"], "total", "yolo", 0.0, "with_out_of_photo",
        "vessel_pair_right")["value_pct"])
    row = next(row for row in difference_rows
               if (row["comparison"], row["site"], row["detector"], row["variant"],
                   row["metric"]) == ("delay_30_minus_0", "total", "yolo", "with_out_of_photo",
                                      "vessel_pair_right"))
    assert row["value_a_pct"] == pytest.approx(experiment.find_summary_row(
        experiment_result["summary_rows"], "total", "yolo", 30.0, "with_out_of_photo",
        "vessel_pair_right")["value_pct"])


def test_exp01_identidades_con_numero_exacto_entre_todas_las_fotos(prepared_image_by_id,
                                                                   tmp_path):
    """EXP-01: tres copias de la foto 7172 (2 barcos observables cada una, 6 en total):
    en cada semilla hay exactamente round(6 × 0,2) = 1 barco sin AIS entre las tres.
    Sorteando foto a foto saldrían round(2 × 0,2) = 0 en cada una."""
    sea_image = prepared_image_by_id[7172]
    copies = [dataclasses.replace(sea_image, image=sea_image.image | {"id": image_id})
              for image_id in (1, 2, 3)]
    experiment.run_simulations(copies, (0, 1, 2), (0.0,), ("without_out_of_photo",),
                               tmp_path / "resultados.csv")
    rows = [row for row in read_csv_rows(tmp_path / "resultados.csv")
            if row["detector"] == "perfecto"]
    for seed in ("0", "1", "2"):
        assert sum(int(row["n_without_ais"]) for row in rows if row["seed"] == seed) == 1


def test_exp01_detecciones_solo_de_la_primera_semilla(experiment_result):
    """EXP-01: detecciones_semilla0.csv tiene solo filas de la semilla 0, de los dos
    detectores, con los «AIS sin detección» (sin detección) incluidos."""
    rows = read_csv_rows(experiment_result["path_by_output"]["detecciones"])
    assert {row["seed"] for row in rows} == {"0"}
    assert {row["detector"] for row in rows} == {"perfecto", "yolo"}
    assert all(row["detection_id"] == "" for row in rows
               if row["category"] == "ais_sin_deteccion")


# --- EXP-02: cadena sin ruido -------------------------------------------------------------


def test_exp02_sin_ruido_todas_las_detecciones_aciertan(prepared_image_by_id):
    """EXP-02: detector perfecto, sin ruido AIS, sin error de georreferenciación, retraso
    0 y sin barcos de fuera, con barcos separados: cada detección es acierto (barco
    con AIS) o discrepancia correcta (sin AIS). En 10 semillas salen los dos casos."""
    noiseless_config = dataclasses.replace(ScenarioConfig(), gps_noise_sigma_m=0.0,
                                           sog_noise_sigma_mps=0.0, cog_noise_sigma_deg=0.0)
    total_by_outcome = {"compatible_right": 0, "no_ais_right": 0}
    for seed in range(10):
        for image_id in (3464, 7172):
            runs = run_seed(prepared_image_by_id, image_id, seed, ais_delays_s=(0.0,),
                            variants=("without_out_of_photo",), scenario_config=noiseless_config,
                            add_georef_error=False)
            counts = next(run.counts for run in runs if run.detector == "perfecto")
            assert counts["compatible_right"] + counts["no_ais_right"] == counts["n_detections"]
            for outcome in total_by_outcome:
                total_by_outcome[outcome] += counts[outcome]
    assert all(total > 0 for total in total_by_outcome.values())


def simulate_vessels(prepared, seed):
    """simulate_image_vessels con todos los barcos con AIS de clase A (las identidades
    no importan aquí) y el error de georreferenciación activado."""
    n_vessels = len(prepared.observed_vessels)
    return experiment.simulate_image_vessels(
        prepared, seed=seed, first_vessel_id=0, out_of_photo_first_vessel_id=100,
        ais_class_by_vessel_id={index: "A" for index in range(n_vessels)},
        mmsi_by_vessel_id={index: 224_000_001 + index for index in range(n_vessels)},
        scenario_config=experiment.SCENARIO_CONFIG, add_georef_error=True)


def test_exp02_error_de_georreferenciacion_y_densidad_de_fuera(prepared_image_by_id):
    """EXP-02: con el error activado, los barcos con covarianza (situado y no fiable) se
    desplazan de su posición observada y el descartado no; y la densidad de los
    barcos de fuera sale de las cajas observables: si no hubiera ninguna, no habría
    barcos de fuera aunque haya barcos observados (en 20 semillas)."""
    lake_image = prepared_image_by_id[3464]
    inside_vessels, _ = simulate_vessels(lake_image, seed=0)
    moved = [(vessel.x_m, vessel.y_m) != (observed.x_m, observed.y_m)
             for observed, vessel in zip(lake_image.observed_vessels, inside_vessels)]
    assert moved == [True, True, False]
    without_observable = dataclasses.replace(lake_image, observable_keys=frozenset())
    assert all(simulate_vessels(without_observable, seed)[1] == () for seed in range(20))


# --- EXP-03: números aleatorios comunes ---------------------------------------------------


def test_exp03_mismo_ais_para_los_dos_detectores_y_las_dos_variantes(prepared_image_by_id):
    """EXP-03: con la misma imagen y semilla, los dos detectores reciben el mismo AIS; el
    AIS de los barcos de la foto es el mismo con y sin barcos de fuera; y con 30 s de
    retraso cada mensaje es 30 s más viejo."""
    runs = run_seed(prepared_image_by_id, 7172, 3)
    ais_by_arm = {}
    for run in runs:
        ais_by_arm.setdefault((run.ais_delay_s, run.variant), []).append(run.ais_positions)
    for positions_by_detector in ais_by_arm.values():
        assert positions_by_detector[0] == positions_by_detector[1]

    def inside_positions(ais_delay_s, variant):
        """Posiciones AIS de los barcos de la foto (MMSI con prefijo 224)."""
        return [position for position in ais_by_arm[(ais_delay_s, variant)][0]
                if position.mmsi < 225_000_000]

    with_out_of_photo = inside_positions(0.0, "with_out_of_photo")
    assert with_out_of_photo == inside_positions(0.0, "without_out_of_photo")
    assert len(ais_by_arm[(0.0, "with_out_of_photo")][0]) > len(with_out_of_photo)
    for position_now, position_late in zip(with_out_of_photo,
                                           inside_positions(30.0, "with_out_of_photo")):
        assert position_late.age_s - position_now.age_s == pytest.approx(30.0, abs=1e-5)


def test_exp03_los_barcos_de_fuera_no_cambian_el_ais_de_los_de_dentro(prepared_image_by_id):
    """EXP-03: los mensajes de los barcos de la foto son los mismos si no se genera
    ningún barco de fuera (cada grupo tiene su flujo de emisión)."""
    sea_image = prepared_image_by_id[7172]
    inside_vessels, out_of_photo_vessels = simulate_vessels(sea_image, seed=4)
    assert out_of_photo_vessels  # con 2 barcos dentro, en esta semilla hay barcos de fuera
    options = dict(seed=4, ais_delay_s=0.0, scenario_config=experiment.SCENARIO_CONFIG)
    inside_messages, _ = experiment.simulate_ais_messages(sea_image, inside_vessels,
                                                          out_of_photo_vessels, **options)
    alone_messages, no_messages = experiment.simulate_ais_messages(sea_image, inside_vessels,
                                                                   (), **options)
    assert inside_messages == alone_messages
    assert no_messages == ()


# --- EXP-04: identidad de las cajas de YOLO -----------------------------------------------


def test_exp04_caja_de_yolo_de_una_anotada_descartada_toma_su_barco(prepared_image_by_id):
    """EXP-04: una caja de YOLO emparejada con la anotada descartada por el ángulo mínimo
    (3464_gt_12, que es un barco del escenario) toma ese barco; sin pareja, falso
    positivo; emparejada con la que mira por encima del horizonte (quitada), error."""
    lake_image = prepared_image_by_id[3464]
    observed_keys = [vessel.vessel_key for vessel in lake_image.observed_vessels]
    assert observed_keys == ["3464_gt_10", "3464_gt_11", "3464_gt_12"]
    assert lake_image.n_above_horizon == 1
    vessel_id_by_box_key = {"3464_gt_10": 5, "3464_gt_11": 6, "3464_gt_12": 7}
    assert experiment.build_true_vessel_id_by_detection(
        ["y0", "y1"], {"y0": "3464_gt_12", "y1": None}, vessel_id_by_box_key) == ({"y0": 7},
                                                                                 {"y1"})
    with pytest.raises(ValueError, match="horizonte"):
        experiment.build_true_vessel_id_by_detection(["y0"], {"y0": "3464_gt_14"},
                                                     vessel_id_by_box_key)


def test_exp04_identidad_de_las_cajas_de_yolo_preparadas(prepared_image_by_id):
    """EXP-04: en 3464, la caja de 0,9 es del boat 10 y la de 0,5 es un falso positivo;
    la de 0,1 no pasa el umbral."""
    assert prepared_image_by_id[3464].box_key_by_detection_by_detector["yolo"] == {
        "3464_yolo_000": "3464_gt_10", "3464_yolo_001": None}


# --- EXP-05: reproducible y sin depender del orden ----------------------------------------


def test_exp05_otra_ejecucion_con_las_imagenes_en_otro_orden_da_lo_mismo(experiment_result,
                                                                         tmp_path):
    """EXP-05: con las imágenes del JSON en orden inverso, resultados.csv, resumen.csv y
    diferencias_pareadas.csv salen idénticos byte a byte."""
    coco = make_small_coco()
    coco["images"] = coco["images"][::-1]
    write_small_photos(tmp_path / "fotos")
    other_result = experiment.run_experiment(coco, {"yolo": make_predictions_by_image_id()},
                                             tmp_path / "salida", SEEDS,
                                             images_dir=tmp_path / "fotos",
                                             n_resamples=N_RESAMPLES)
    for name in ("resultados", "resumen", "diferencias", "detecciones"):
        assert (other_result["path_by_output"][name].read_bytes()
                == experiment_result["path_by_output"][name].read_bytes())


# --- EXP-06: imagen de ejemplo ------------------------------------------------------------


def make_detection_row(image_id, site, category, detector="yolo"):
    """Fila mínima de detecciones_semilla0 para la regla de la imagen de ejemplo."""
    return {"image_id": image_id, "site": site, "category": category, "detector": detector,
            "ais_delay_s": 0.0, "variant": "with_out_of_photo"}


def test_exp06_regla_de_la_imagen_de_ejemplo():
    """EXP-06: gana la imagen con más categorías; a igualdad, el mar del Norte y después
    el id menor. Las filas de otro detector no cuentan."""
    all_categories = ("compatible", "ambigua", "deteccion_sin_ais", "ais_sin_deteccion")
    rows = ([make_detection_row(9, "lago_constanza", category) for category in all_categories]
            + [make_detection_row(30, "mar_del_norte", category) for category in all_categories]
            + [make_detection_row(20, "mar_del_norte", category) for category in all_categories]
            + [make_detection_row(5, "mar_del_norte", "compatible")]
            + [make_detection_row(1, "mar_del_norte", category, detector="perfecto")
               for category in all_categories])
    choose = experiment.choose_example_image_id
    assert choose(rows, detector="yolo", ais_delay_s=0.0, variant="with_out_of_photo") == 20
    assert choose(rows[:4] + rows[-5:], detector="yolo", ais_delay_s=0.0,
                  variant="with_out_of_photo") == 9
    assert choose([], detector="yolo", ais_delay_s=0.0, variant="with_out_of_photo") is None


# --- EXP-07: cuatro detectores (SAHI con NMS y con GREEDYNMM) -----------------------------


def make_four_detector_predictions():
    """YOLO como siempre; «sahi», lo de YOLO más un trozo del boat 10 (falso positivo,
    IoU 0,3 con él); «sahi_greedynmm», el boat 10 y un falso positivo en 3464 (el boat 20
    se le escapa). Con estas cajas, la regla de la foto de ejemplo daría la 7172 con
    YOLO y la 3464 con «sahi_greedynmm» (dos categorías en ella; comprobado al escribir
    el test): así se ve de qué detector sale la foto."""
    yolo_predictions = make_predictions_by_image_id()
    sahi_predictions = {image_id: list(predictions)
                        for image_id, predictions in yolo_predictions.items()}
    sahi_predictions[3464] = sahi_predictions[3464] + [
        make_prediction(3464, [1901, 1981, 12, 20], 0.7)]  # trozo del boat 10
    greedynmm_predictions = {3464: [make_prediction(3464, [1901, 1981, 40, 20], 0.9),   # boat 10
                                    make_prediction(3464, [3700, 1000, 40, 20], 0.9)]}  # falso p.
    return {"yolo": yolo_predictions, "sahi": sahi_predictions,
            "sahi_greedynmm": greedynmm_predictions}


@pytest.fixture(scope="module")
def four_detector_result(tmp_path_factory):
    """El experimento con los cuatro detectores (mismo JSON pequeño y mismas semillas)."""
    base_dir = tmp_path_factory.mktemp("experimento2_cuatro")
    write_small_photos(base_dir / "fotos")
    return experiment.run_experiment(make_small_coco(), make_four_detector_predictions(),
                                     base_dir / "salida", SEEDS, images_dir=base_dir / "fotos",
                                     n_resamples=N_RESAMPLES)


def test_exp07_anadir_detectores_no_cambia_perfecto_ni_yolo(experiment_result,
                                                           four_detector_result):
    """EXP-07: las filas de resultados.csv del perfecto y de YOLO son idénticas con dos y
    con cuatro detectores: los detectores nuevos van al final y no mueven los números
    aleatorios de los anteriores."""
    def read_rows_of(result, detectors):
        return [row for row in read_csv_rows(result["path_by_output"]["resultados"])
                if row["detector"] in detectors]
    two_detector_rows = read_rows_of(experiment_result, {"perfecto", "yolo"})
    assert read_rows_of(four_detector_result, {"perfecto", "yolo"}) == two_detector_rows
    assert {row["detector"] for row in read_csv_rows(
        four_detector_result["path_by_output"]["resultados"])} == {
        "perfecto", "yolo", "sahi", "sahi_greedynmm"}


def test_exp07_yolo_conserva_su_flujo_aleatorio_de_georef(prepared_image_by_id):
    """EXP-07a2: las estimaciones de georef/ de las cajas de YOLO (que salen del Monte
    Carlo con el flujo de su posición) son las mismas con dos y con cuatro detectores.
    Los recuentos enteros del JSON pequeño no bastan para verlo. Se compara su repr
    porque alguna covarianza puede ser NaN (y NaN no es igual a NaN)."""
    coco = make_small_coco()
    four_detectors = experiment.build_detectors(make_four_detector_predictions())
    for image_id, two_detector_prepared in prepared_image_by_id.items():
        image = next(image for image in coco["images"] if image["id"] == image_id)
        four_detector_prepared = experiment.prepare_image(coco, image, four_detectors)
        assert (repr(four_detector_prepared.georeferenced_frame_by_detector["yolo"])
                == repr(two_detector_prepared.georeferenced_frame_by_detector["yolo"]))


def test_exp07_falsos_positivos_de_cada_detector(four_detector_result):
    """EXP-07b: «sahi» tiene en 3464 el falso positivo de YOLO más el trozo del boat 10;
    «sahi_greedynmm», solo el suyo de 3464."""
    false_positives_by_detector_and_image = {
        "sahi": {"3464": 2, "7172": 0, "7173": 1},
        "sahi_greedynmm": {"3464": 1, "7172": 0, "7173": 0},
    }
    for row in read_csv_rows(four_detector_result["path_by_output"]["resultados"]):
        if row["detector"] in false_positives_by_detector_and_image:
            assert int(row["detector_false_positive"]) == false_positives_by_detector_and_image[
                row["detector"]][row["image_id"]]


def test_exp07_comparaciones_entre_detectores(four_detector_result):
    """EXP-07c: las seis comparaciones entre detectores más 30 s − 0 s; en «sahi_minus_yolo»
    el brazo A es SAHI y el B, YOLO."""
    difference_rows = four_detector_result["difference_rows"]
    assert {row["comparison"] for row in difference_rows} == {
        "yolo_minus_perfecto", "sahi_minus_perfecto", "sahi_greedynmm_minus_perfecto",
        "sahi_minus_yolo", "sahi_greedynmm_minus_yolo", "sahi_greedynmm_minus_sahi",
        "delay_30_minus_0"}
    row = next(row for row in difference_rows
               if (row["comparison"], row["site"], row["ais_delay_s"], row["variant"],
                   row["metric"]) == ("sahi_minus_yolo", "total", 0.0, "with_out_of_photo",
                                      "vessel_pair_right"))
    summary_rows = four_detector_result["summary_rows"]
    assert row["value_a_pct"] == pytest.approx(experiment.find_summary_row(
        summary_rows, "total", "sahi", 0.0, "with_out_of_photo", "vessel_pair_right")["value_pct"])
    assert row["value_b_pct"] == pytest.approx(experiment.find_summary_row(
        summary_rows, "total", "yolo", 0.0, "with_out_of_photo", "vessel_pair_right")["value_pct"])


def test_exp07_figuras_de_ejemplo_con_la_misma_foto(experiment_result, four_detector_result):
    """EXP-07d: una figura de ejemplo por detector real, con la misma foto que con dos
    detectores (la regla se aplica a YOLO); la de YOLO conserva su nombre."""
    path_by_output = four_detector_result["path_by_output"]
    example_names = sorted(name for name in path_by_output if name.startswith("figura_ejemplo"))
    assert example_names == sorted(
        f"figura_ejemplo_foto{suffix}.{extension}" for suffix in ("", "_sahi", "_sahi_greedynmm")
        for extension in ("png", "pdf"))
    assert four_detector_result["example_image_id"] == experiment_result["example_image_id"]
    assert four_detector_result["example_image_id"] == 7172


def test_exp07_parametros_con_los_cuatro_detectores(four_detector_result):
    """EXP-07e: parametros.json lista los detectores en orden y la ruta de las
    predicciones de cada detector real."""
    with open(four_detector_result["path_by_output"]["parametros"], encoding="utf-8") as file:
        parameters = json.load(file)
    assert parameters["detectors"] == ["perfecto", "yolo", "sahi", "sahi_greedynmm"]
    assert list(parameters["predictions_path_by_detector"]) == ["yolo", "sahi", "sahi_greedynmm"]


# --- Resúmenes ----------------------------------------------------------------------------


def test_summarize_ratio_agregada_y_sin_casos():
    """Proporción agregada Σ aciertos / Σ casos (1 + 2 de 2 + 2 = 75 %) con intervalo;
    sin casos, todo None; con una sola imagen, valor sin intervalo."""
    row = experiment.summarize_ratio([1, 2], [2, 2], rng=np.random.default_rng(0),
                                     n_resamples=100)
    assert row["value_pct"] == pytest.approx(75.0)
    assert row["ci_low_pct"] <= 75.0 <= row["ci_high_pct"]
    assert row["ci_width_pp"] == pytest.approx(row["ci_high_pct"] - row["ci_low_pct"])
    empty_row = experiment.summarize_ratio([0, 0], [0, 0], rng=np.random.default_rng(0),
                                           n_resamples=100)
    assert (empty_row["value_pct"], empty_row["ci_low_pct"]) == (None, None)
    single_row = experiment.summarize_ratio([1], [4], rng=np.random.default_rng(0),
                                            n_resamples=100)
    assert (single_row["value_pct"], single_row["ci_low_pct"]) == (25.0, None)


def test_imagenes_sin_casos_no_entran_en_el_bootstrap():
    """Dos imágenes con casos y dos sin ninguno: se remuestrean solo las dos primeras y
    el intervalo es finito. Si entrasen todas, uno de cada 16 remuestreos tendría solo
    imágenes sin casos (0 / 0) y el intervalo saldría NaN."""
    ratio_row = experiment.summarize_ratio([1, 2, 0, 0], [2, 2, 0, 0],
                                           rng=np.random.default_rng(0), n_resamples=300)
    assert ratio_row["n_images_with_cases"] == 2
    assert np.isfinite([ratio_row["ci_low_pct"], ratio_row["ci_high_pct"]]).all()
    difference_row = experiment.summarize_difference(
        [1, 2, 0, 0], [2, 2, 0, 0], [0, 1, 0, 0], [2, 2, 0, 0], rng=np.random.default_rng(0),
        n_resamples=300)
    assert difference_row["n_images_with_cases"] == 2
    assert np.isfinite([difference_row["ci_low_pp"], difference_row["ci_high_pp"]]).all()


def test_summarize_difference_sin_casos_en_un_brazo_da_none():
    """Si un brazo no tiene casos, no hay diferencia (todo None)."""
    row = experiment.summarize_difference([1, 1], [2, 2], [0, 0], [0, 0],
                                          rng=np.random.default_rng(0), n_resamples=100)
    assert row["difference_pp"] is None and row["is_significant"] is None


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_summarize_difference_cuenta_imagenes_con_casos_en_un_solo_brazo():
    """Una imagen con casos solo en el brazo B se queda (cuenta en ese brazo); una sin
    casos en ninguno, no. Solo se comprueban el recuento y la diferencia: con dos
    imágenes, algunos remuestreos tienen solo la segunda y el brazo A da 0 / 0, así
    que el intervalo puede salir NaN (con cientos de imágenes con casos no pasa)."""
    row = experiment.summarize_difference([1, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0],
                                          rng=np.random.default_rng(0), n_resamples=100)
    assert row["n_images_with_cases"] == 2
    assert row["difference_pp"] == pytest.approx(50.0 - 100 / 3)
