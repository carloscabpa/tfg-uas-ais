# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script que georreferencia las anotaciones de SeaDronesSee.

Usan un JSON pequeño escrito aquí (no el dataset real). En la columna central
(1920) y con roll 0, el rayo de la fila r baja pitch + atan((r − 1080) / 3013,796)
grados bajo el horizonte; con 10 m y pitch 10° (como I-07): la fila 2000 queda
situada (27°), la 843 no fiable (5,5°) y la 700 descartada (2,8° < 5°).
"""

import csv
import math

import numpy as np
import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import georreferenciar_seadronessee as georef_script
from tfg_uas_ais.georef.frame import georeference_frame
from tfg_uas_ais.ingest.seadronessee import parse_frame_meta, read_vessel_boxes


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


def make_annotation(annotation_id, image_id, category_id, bottom_row_px):
    """Caja de 40 × 20 px centrada en la columna 1920 con el borde inferior dado."""
    return {"id": annotation_id, "image_id": image_id, "category_id": category_id,
            "bbox": [1900, bottom_row_px - 20, 40, 20]}


def make_small_coco():
    """Lago (10 m, pitch 10°) con 3 cajas, mar del Norte (60 m, pitch 45°) con 1 caja y
    una imagen sin metadatos (la quita el filtro de formato completo)."""
    lake_image = make_image(3464, latitude=47.67209, longitude=9.267889, height=10.0, pitch=10.0)
    sea_image = make_image(7172, latitude=53.7211, longitude=7.1612, height=60.0, pitch=45.0)
    image_without_meta = {"id": 1, "file_name": "1.jpg", "width": 3840, "height": 2160,
                          "source": {"drone": "mavic", "folder_name": "x", "video": "x.MP4",
                                     "frame_no": 0}}
    annotations = [
        make_annotation(10, 3464, 2, 2000),  # boat, situada
        make_annotation(11, 3464, 2, 843),   # boat, no fiable
        make_annotation(12, 3464, 3, 700),   # jetski, descartada por el ángulo mínimo
        make_annotation(13, 3464, 1, 1500),  # nadador: no es embarcación
        make_annotation(20, 7172, 2, 2000),  # boat, situada
    ]
    return {"images": [lake_image, sea_image, image_without_meta], "annotations": annotations,
            "categories": []}


@pytest.fixture(scope="module")
def output_paths_and_result(tmp_path_factory):
    """Ejecuta el script una vez con el JSON pequeño (lo comparten varios tests)."""
    output_dir = tmp_path_factory.mktemp("georef_seadronessee")
    return georef_script.run_georeferencing(make_small_coco(), output_dir, seed=1)


def test_escribe_las_cinco_salidas(output_paths_and_result):
    """Se escriben los tres CSV y la figura en PNG y PDF."""
    for path in output_paths_and_result["path_by_output"].values():
        assert path.exists()


def test_cada_caja_tiene_su_estado_y_su_categoria(output_paths_and_result):
    """Las 4 cajas de embarcación (no el nadador) salen con su estado y categoría; la
    descartada no tiene posición ni σ."""
    rows = read_csv_rows(output_paths_and_result["path_by_output"]["detecciones"])
    status_by_detection_id = {row["detection_id"]: row["status"] for row in rows}
    assert status_by_detection_id == {"3464_gt_10": "situada", "3464_gt_11": "no_fiable",
                                      "3464_gt_12": "descartada_angulo_minimo",
                                      "7172_gt_20": "situada"}
    row_by_detection_id = {row["detection_id"]: row for row in rows}
    assert row_by_detection_id["3464_gt_12"]["category"] == "jetski"
    assert row_by_detection_id["3464_gt_12"]["x_m"] == ""
    assert row_by_detection_id["3464_gt_12"]["sigma_m"] == ""
    assert row_by_detection_id["7172_gt_20"]["site"] == "mar_del_norte"


def test_distancia_es_la_del_punto_al_origen(output_paths_and_result):
    """distance_m = √(x_m² + y_m²) (distancia al punto del agua bajo el UAS)."""
    rows = read_csv_rows(output_paths_and_result["path_by_output"]["detecciones"])
    situated_row = next(row for row in rows if row["detection_id"] == "3464_gt_10")
    assert float(situated_row["distance_m"]) == pytest.approx(
        math.hypot(float(situated_row["x_m"]), float(situated_row["y_m"])))


def test_resumen_por_sitio_y_total(output_paths_and_result):
    """Resumen en el orden mar del Norte, lago, total; recuentos y porcentajes correctos."""
    summary_rows = output_paths_and_result["summary_rows"]
    assert [row["site"] for row in summary_rows] == ["mar_del_norte", "lago_constanza", "total"]
    total_row = summary_rows[2]
    assert total_row["n_images"] == 2
    assert total_row["n_boxes"] == 4
    assert total_row["n_situated"] == 2
    assert total_row["pct_situated"] == pytest.approx(50.0)
    lake_row = summary_rows[1]
    assert (lake_row["n_situated"], lake_row["n_rejected_min_angle"],
            lake_row["n_unreliable"]) == (1, 1, 1)
    assert output_paths_and_result["removed_count_by_filter"] == {
        "sin_formato_completo": 1, "pitch_cero": 0, "m210": 0}


def test_summarize_mediana_percentil_y_porcentajes():
    """Con σ de las situadas 1, 2, 3 y 4 m: mediana 2,5 y percentil 90 = 3,7 (interpolación
    lineal: posición 0,9 · 3 = 2,7, entre 3 y 4). La caja descartada cuenta en los
    porcentajes pero no en la mediana."""
    detection_rows = [{"site": "mar_del_norte", "status": "situada", "sigma_m": sigma_m,
                       "distance_m": 10 * sigma_m} for sigma_m in (1.0, 2.0, 3.0, 4.0)]
    detection_rows.append({"site": "mar_del_norte", "status": "descartada_angulo_minimo",
                           "sigma_m": None, "distance_m": None})
    image_rows = [{"site": "mar_del_norte", "footprint_area_m2": None, "georef_time_s": 0.5},
                  {"site": "mar_del_norte", "footprint_area_m2": 100.0, "georef_time_s": 0.5}]
    north_sea_row = georef_script.summarize(detection_rows, image_rows)[0]
    assert north_sea_row["sigma_median_m"] == pytest.approx(2.5)
    assert north_sea_row["sigma_p90_m"] == pytest.approx(3.7)
    assert north_sea_row["distance_median_m"] == pytest.approx(25.0)
    assert north_sea_row["pct_situated"] == pytest.approx(80.0)
    assert north_sea_row["pct_rejected_min_angle"] == pytest.approx(20.0)
    assert north_sea_row["n_images_without_footprint"] == 1
    assert north_sea_row["mean_time_per_box_ms"] == pytest.approx(1000 * 1.0 / 5)


def test_summarize_sitio_sin_cajas_da_vacio():
    """Un sitio sin cajas no divide entre 0: porcentajes, medianas y tiempo en None."""
    image_rows = [{"site": "lago_constanza", "footprint_area_m2": 50.0, "georef_time_s": 0.1}]
    lake_row = georef_script.summarize([], image_rows)[1]
    assert lake_row["n_boxes"] == 0
    assert lake_row["pct_situated"] is None
    assert lake_row["sigma_median_m"] is None
    assert lake_row["mean_time_per_box_ms"] is None


def test_format_cell_deja_vacio_none_y_nan():
    """None y NaN se escriben como celda vacía; los números, tal cual."""
    assert georef_script.format_cell(None) == ""
    assert georef_script.format_cell(math.nan) == ""
    assert georef_script.format_cell(1.5) == 1.5


def test_format_thousands_usa_punto_de_millares():
    """Los enteros de la figura llevan punto de millares."""
    assert georef_script.format_thousands(1000) == "1.000"
    assert georef_script.format_thousands(20000) == "20.000"
    assert georef_script.format_thousands(999) == "999"


def test_make_frame_rng_depende_de_la_semilla_y_de_la_imagen():
    """Misma semilla e imagen: mismos números; otra imagen: otros números."""
    first_draw = georef_script.make_frame_rng(1, 3464).standard_normal(3)
    repeated_draw = georef_script.make_frame_rng(1, 3464).standard_normal(3)
    other_image_draw = georef_script.make_frame_rng(1, 7172).standard_normal(3)
    assert np.array_equal(first_draw, repeated_draw)
    assert not np.array_equal(first_draw, other_image_draw)


def test_detecciones_csv_copia_la_estimacion_completa(output_paths_and_result):
    """x_m, y_m, sigma_m, minor_sigma_m y rejected_fraction de detecciones.csv son los de
    la estimación que guarda georeference_frame (misma semilla: [1, id de la imagen])."""
    coco = make_small_coco()
    lake_image = coco["images"][0]
    georeferenced_frame = georeference_frame(
        parse_frame_meta(lake_image), read_vessel_boxes(coco, lake_image),
        camera=georef_script.CAMERA, georef_config=georef_script.GEOREF_CONFIG,
        error_config=georef_script.ERROR_CONFIG,
        rng=georef_script.make_frame_rng(1, lake_image["id"]))
    rows = read_csv_rows(output_paths_and_result["path_by_output"]["detecciones"])
    for detection_id in ("3464_gt_10", "3464_gt_11"):  # la situada y la no fiable
        row = next(row for row in rows if row["detection_id"] == detection_id)
        estimate = georeferenced_frame.estimate_by_detection_id[detection_id]
        for column in ("x_m", "y_m", "sigma_m", "minor_sigma_m", "rejected_fraction"):
            # El CSV guarda el número completo (repr de Python): sale idéntico.
            assert float(row[column]) == getattr(estimate, column)
    # La no fiable lo es por superar el 5 % de muestras rechazadas.
    unreliable_row = next(row for row in rows if row["detection_id"] == "3464_gt_11")
    assert float(unreliable_row["rejected_fraction"]) > 0.05


def test_build_category_by_detection_id():
    """Solo boat y jetski de esa imagen, con el mismo identificador que las cajas."""
    coco = make_small_coco()
    category_by_detection_id = georef_script.build_category_by_detection_id(coco,
                                                                            coco["images"][0])
    assert category_by_detection_id == {"3464_gt_10": "boat", "3464_gt_11": "boat",
                                        "3464_gt_12": "jetski"}


def test_load_annotations_sin_fichero_avisa(tmp_path):
    """Si falta el JSON, se detiene con un error que dice qué fichero falta."""
    with pytest.raises(FileNotFoundError, match="no_existe.json"):
        georef_script.load_annotations(tmp_path / "no_existe.json")
