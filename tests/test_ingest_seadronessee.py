# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del adaptador de SeaDronesSee: casos I-01 a I-06.

Usan un JSON pequeño escrito aquí, con la misma forma que instances_val.json
(no el dataset real): dos imágenes utilizables (lago y mar del Norte) y tres
que quita cada filtro. Casos propuestos por Claude y validados por el autor
(12/12).
"""

import copy
from datetime import datetime, timezone

import pytest

from tfg_uas_ais.datamodel import Detection
from tfg_uas_ais.ingest.seadronessee import (
    LAKE_CONSTANCE_SITE,
    NORTH_SEA_SITE,
    build_annotation_detection_id,
    classify_site,
    parse_frame_meta,
    read_vessel_boxes,
    select_usable_images,
)


def make_complete_meta(*, latitude, longitude, pitch, heading, height, utc_text):
    """Metadatos con el formato completo de SeaDronesSee (los campos que existen en el JSON)."""
    return {
        "datetime(utc)": utc_text,
        "latitude": latitude,
        "longitude": longitude,
        "height_above_takeoff(meter)": height,
        "gimbal_pitch(degrees)": pitch,
        "gimbal_heading(degrees)": heading,
        "compass_heading(degrees)": (heading + 17.0) % 360,  # distinto a propósito: no se usa
        "image_name": "DJI_0000.JPG",
        "speed(m/s)": 0.0,
    }


LAKE_IMAGE = {
    "id": 3464, "file_name": "3464.jpg", "width": 3840, "height": 2160, "date_time": None,
    "source": {"drone": "mavic", "folder_name": "DJI_0032", "video": "DJI_0032.MP4",
               "frame_no": 5415},
    "meta": make_complete_meta(latitude=47.67209, longitude=9.267889, pitch=13.7, heading=99.3,
                               height=9.999512343797623, utc_text="2020-08-25 12:19:22"),
}
NORTH_SEA_IMAGE = {
    "id": 7172, "file_name": "7172.jpg", "width": 3840, "height": 2160, "date_time": None,
    "source": {"drone": "mavic", "folder_name": "NorthSea_Fri_DJI_0115",
               "video": "NorthSea_Fri_DJI_0115.MP4", "frame_no": 300},
    "meta": make_complete_meta(latitude=53.7211, longitude=7.1612, pitch=10.0, heading=250.0,
                               height=60.0, utc_text="2021-06-04 09:30:05"),
}
# Sin metadatos: la quita el filtro de formato completo.
IMAGE_WITHOUT_META = {
    "id": 1, "file_name": "1.jpg", "width": 3840, "height": 2160,
    "source": {"drone": "mavic", "folder_name": "DJI_0001", "video": "DJI_0001.MP4",
               "frame_no": 15},
}
# Pitch exactamente 0: la quita el segundo filtro.
PITCH_ZERO_IMAGE = {**copy.deepcopy(LAKE_IMAGE), "id": 2, "file_name": "2.jpg"}
PITCH_ZERO_IMAGE["meta"]["gimbal_pitch(degrees)"] = 0.0
# Dron M210: la quita el tercer filtro.
M210_IMAGE = {**copy.deepcopy(LAKE_IMAGE), "id": 3, "file_name": "3.jpg"}
M210_IMAGE["source"]["drone"] = "m210"

ALL_IMAGES = [LAKE_IMAGE, IMAGE_WITHOUT_META, NORTH_SEA_IMAGE, PITCH_ZERO_IMAGE, M210_IMAGE]

ANNOTATIONS = [
    {"id": 14811, "image_id": 3464, "category_id": 3, "bbox": [400, 500, 30, 10]},  # jetski
    {"id": 14810, "image_id": 3464, "category_id": 2, "bbox": [100, 200, 50, 20]},  # boat
    {"id": 14812, "image_id": 3464, "category_id": 1, "bbox": [10, 10, 5, 5]},      # swimmer
    {"id": 14813, "image_id": 3464, "category_id": 5, "bbox": [20, 20, 5, 5]},      # buoy
    {"id": 14814, "image_id": 7172, "category_id": 2, "bbox": [0, 654, 138, 38]},   # otra imagen
]
COCO = {"images": ALL_IMAGES, "annotations": ANNOTATIONS,
        "categories": [{"id": 1, "name": "swimmer"}, {"id": 2, "name": "boat"},
                       {"id": 3, "name": "jetski"}, {"id": 5, "name": "buoy"}]}


# --- I-01 e I-02: filtros -----------------------------------------------------------


def test_i01_cada_filtro_quita_su_imagen():
    """I-01: quedan las dos imágenes utilizables, en el orden de entrada, y cada filtro
    quita una."""
    usable_images, removed_count_by_filter = select_usable_images(ALL_IMAGES)
    assert [image["id"] for image in usable_images] == [3464, 7172]
    assert removed_count_by_filter == {"sin_formato_completo": 1, "pitch_cero": 1, "m210": 1}


def test_i01_formato_antiguo_cuenta_como_sin_formato_completo():
    """I-01: una imagen con metadatos del formato antiguo (sin altura) también la quita
    el filtro de formato completo (63 imágenes así en la validación)."""
    old_format_image = {**copy.deepcopy(IMAGE_WITHOUT_META),
                        "meta": {"altitude": 30.0, "gimbal_pitch": 20.0, "date_time": "x"}}
    usable_images, removed_count_by_filter = select_usable_images([old_format_image])
    assert usable_images == []
    assert removed_count_by_filter == {"sin_formato_completo": 1, "pitch_cero": 0, "m210": 0}


def test_i02_pitch_menos_cero_cuenta_como_pitch_cero():
    """I-02: el JSON real tiene un pitch guardado como −0,0; también es pitch 0."""
    negative_zero_image = copy.deepcopy(PITCH_ZERO_IMAGE)
    negative_zero_image["meta"]["gimbal_pitch(degrees)"] = -0.0
    _, removed_count_by_filter = select_usable_images([negative_zero_image])
    assert removed_count_by_filter["pitch_cero"] == 1


# --- I-03 a I-05: telemetría, lugar y rumbo ----------------------------------------


def test_i03_parse_frame_meta_lee_la_telemetria():
    """I-03: hora en UTC, posición, altura, pitch, rumbo de gimbal_heading, roll 0, vídeo
    y número de fotograma salen del JSON."""
    frame = parse_frame_meta(LAKE_IMAGE)
    assert frame.frame_id == "3464.jpg"
    assert frame.timestamp_utc == datetime(2020, 8, 25, 12, 19, 22, tzinfo=timezone.utc)
    assert frame.latitude_deg == 47.67209
    assert frame.longitude_deg == 9.267889
    assert frame.camera_height_m == 9.999512343797623
    assert frame.pitch_below_horizon_deg == 13.7
    assert frame.heading_deg == 99.3  # gimbal_heading, no compass_heading (116,3)
    assert frame.roll_deg == 0.0
    assert frame.drone == "mavic"
    assert frame.video_id == "DJI_0032.MP4"
    assert frame.frame_index == 5415


@pytest.mark.parametrize(
    "image, expected_site, expected_height_sigma_m",
    [(LAKE_IMAGE, LAKE_CONSTANCE_SITE, 1.5),
     (NORTH_SEA_IMAGE, NORTH_SEA_SITE, 4.0)],
)
def test_i04_el_lugar_elige_la_sigma_de_altura(image, expected_site, expected_height_sigma_m):
    """I-04: el lago lleva σ de altura 1,5 m y el mar del Norte 4 m (decisión del autor)."""
    frame = parse_frame_meta(image)
    assert frame.site == expected_site
    assert frame.height_sigma_m == expected_height_sigma_m


@pytest.mark.parametrize(
    "latitude_deg, expected_site",
    [(47.672, LAKE_CONSTANCE_SITE), (53.721, NORTH_SEA_SITE),
     # Fronteras de los rangos: el extremo cuenta como dentro.
     (47.0, LAKE_CONSTANCE_SITE), (48.5, LAKE_CONSTANCE_SITE),
     (53.0, NORTH_SEA_SITE), (54.5, NORTH_SEA_SITE)],
)
def test_i04_classify_site(latitude_deg, expected_site):
    """I-04: el lugar sale de la latitud."""
    assert classify_site(latitude_deg) == expected_site


@pytest.mark.parametrize("latitude_deg", [40.0, 46.999, 48.501, 52.999, 54.501])
def test_i04_latitud_desconocida_lanza_error(latitude_deg):
    """I-04: fuera de los dos lugares no se asigna σ en silencio: ValueError."""
    with pytest.raises(ValueError):
        classify_site(latitude_deg)


@pytest.mark.parametrize("heading_in_json, expected_heading_deg",
                         [(360.0, 0.0), (359.1, 359.1), (0.0, 0.0)])
def test_i05_el_rumbo_se_pasa_a_0_360(heading_in_json, expected_heading_deg):
    """I-05: el rumbo se pasa a [0, 360) con % 360 (decisión del autor)."""
    image = copy.deepcopy(LAKE_IMAGE)
    image["meta"]["gimbal_heading(degrees)"] = heading_in_json
    assert parse_frame_meta(image).heading_deg == pytest.approx(expected_heading_deg, abs=1e-9)


# --- I-06: cajas de embarcación -------------------------------------------------


def test_i06_solo_las_embarcaciones_de_esa_imagen():
    """I-06: de la imagen 3464 salen su boat y su jetski (no el nadador, ni la boya, ni la
    caja de otra imagen), ordenadas por id de anotación, con [x, y, ancho, alto] pasado
    a izquierda, arriba, derecha y abajo."""
    boxes = read_vessel_boxes(COCO, LAKE_IMAGE)
    assert boxes == [
        Detection(detection_id="3464_gt_14810", frame_id="3464.jpg", left_px=100.0,
                  top_px=200.0, right_px=150.0, bottom_px=220.0, confidence=None),
        Detection(detection_id="3464_gt_14811", frame_id="3464.jpg", left_px=400.0,
                  top_px=500.0, right_px=430.0, bottom_px=510.0, confidence=None),
    ]


def test_build_annotation_detection_id():
    """El identificador de una anotación es {nombre sin extensión}_gt_{id}."""
    assert build_annotation_detection_id(LAKE_IMAGE, ANNOTATIONS[1]) == "3464_gt_14810"
