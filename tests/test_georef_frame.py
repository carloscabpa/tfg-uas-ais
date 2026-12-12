# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la georreferenciación de una imagen completa: casos I-07 a I-09, I-12, I-14 e I-15.

Casos propuestos por Claude y validados por el autor (12/12; excepción a D14).
I-15 (la estimación completa de cada caja queda en el resultado) lo pidió el
autor el 12/12.
Las imágenes se construyen aquí como FrameMeta, sin pasar por el adaptador:
georef/ no depende de ningún dataset. Imagen de 3840 × 2160 px con 65° de campo
de visión, ángulo mínimo 5°. En la columna central (1920) y con roll 0, el rayo
de la fila r baja pitch + atan((r − 1080) / 3013,796) grados bajo el horizonte.
"""

import dataclasses
from datetime import datetime, timezone

import numpy as np
import pytest

from tfg_uas_ais.datamodel import Detection, FrameMeta
from tfg_uas_ais.georef.footprint import compute_camera_footprint
from tfg_uas_ais.georef.frame import georeference_frame
from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig, project_pixel_to_water
from tfg_uas_ais.georef.uncertainty import GeorefErrorConfig, estimate_georef_uncertainty

CAMERA = CameraConfig()
GEOREF_CONFIG = GeorefConfig()
# Semilla fija de los tests.
SEED = 20261212
# m, tolerancia para lo que debe salir exacto: solo absorbe redondeos.
EXACT_TOLERANCE_M = 1e-9

# Imagen del lago: 10 m, pitch 10°, rumbo 0°, roll 0° (se ve el horizonte).
LAKE_FRAME_FIELDS = dict(
    frame_id="3464.jpg", timestamp_utc=datetime(2020, 8, 25, 12, 19, 22, tzinfo=timezone.utc),
    latitude_deg=47.67209, longitude_deg=9.267889, camera_height_m=10.0, height_sigma_m=1.5,
    pitch_below_horizon_deg=10.0, heading_deg=0.0, roll_deg=0.0, drone="mavic",
    site="lago_constanza")


def make_frame(**changes):
    """FrameMeta de la imagen del lago con los cambios que se pasan."""
    return FrameMeta(**{**LAKE_FRAME_FIELDS, **changes})


def make_box(detection_id, *, center_column_px, bottom_row_px, frame_id="3464.jpg"):
    """Caja de 40 × 20 px cuyo píxel de referencia (centro del borde inferior) es el dado."""
    return Detection(detection_id=detection_id, frame_id=frame_id,
                     left_px=center_column_px - 20.0, top_px=bottom_row_px - 20.0,
                     right_px=center_column_px + 20.0, bottom_px=bottom_row_px, confidence=None)


def georeference_with_defaults(frame, boxes, *, error_config=None, seed=SEED):
    """Llama a georeference_frame con los datos comunes y un rng nuevo."""
    return georeference_frame(
        frame, boxes, camera=CAMERA, georef_config=GEOREF_CONFIG,
        error_config=GeorefErrorConfig() if error_config is None else error_config,
        rng=np.random.default_rng(seed))


# Tres cajas en la columna central de la imagen del lago (I-07):
# - fila 2000: el rayo baja 10 + atan(920 / 3013,796) = 27,0°: situada y fiable;
# - fila 843: baja 10 − atan(237 / 3013,796) = 5,5°; con 1,5° de error de pitch se
#   rechaza ≈ Φ(−0,34) = 37 % de las muestras (> 5 %): no fiable;
# - fila 700: baja 10 − atan(380 / 3013,796) = 2,8° (< 5°): descartada.
# La situada va primero: así consume los primeros números del rng, igual que una
# llamada suelta a estimate_georef_uncertainty con la misma semilla.


def make_three_boxes():
    """Las tres cajas de I-07, en este orden: situada, no fiable y descartada."""
    return [make_box("3464_gt_1", center_column_px=1920.0, bottom_row_px=2000.0),
            make_box("3464_gt_2", center_column_px=1920.0, bottom_row_px=843.0),
            make_box("3464_gt_3", center_column_px=1920.0, bottom_row_px=700.0)]


def test_i07_cada_caja_va_a_su_grupo():
    """I-07: la caja de la fila 2000 queda situada; la de la 843, no fiable; la de la
    700, descartada por el ángulo mínimo."""
    result = georeference_with_defaults(make_frame(), make_three_boxes())
    assert [detection.detection_id for detection in result.detections] == ["3464_gt_1"]
    assert result.unreliable_ids == ("3464_gt_2",)
    assert result.rejected_by_min_angle_ids == ("3464_gt_3",)


def test_i07_la_detection_situada_tiene_la_posicion_nominal_y_la_sigma_mayor():
    """I-07: x_m, y_m = proyección nominal del centro del borde inferior; sigma_m = σ mayor
    de estimate_georef_uncertainty con la σ de altura de la imagen (1,5 m) y la misma
    semilla."""
    frame = make_frame()
    result = georeference_with_defaults(frame, make_three_boxes())
    situated_detection = result.detections[0]
    nominal_x_m, nominal_y_m = project_pixel_to_water(
        1920.0, 2000.0, camera_height_m=10.0, pitch_below_horizon_deg=10.0, heading_deg=0.0,
        roll_deg=0.0, camera=CAMERA, min_angle_below_horizon_deg=5.0)
    expected_estimate = estimate_georef_uncertainty(
        1920.0, 2000.0, camera_height_m=10.0, pitch_below_horizon_deg=10.0, heading_deg=0.0,
        roll_deg=0.0, camera=CAMERA, georef_config=GEOREF_CONFIG,
        error_config=dataclasses.replace(GeorefErrorConfig(), height_sigma_m=1.5),
        rng=np.random.default_rng(SEED))
    assert situated_detection.x_m == pytest.approx(nominal_x_m, abs=EXACT_TOLERANCE_M)
    assert situated_detection.y_m == pytest.approx(nominal_y_m, abs=EXACT_TOLERANCE_M)
    assert situated_detection.sigma_m == pytest.approx(expected_estimate.sigma_m,
                                                       abs=EXACT_TOLERANCE_M)


def test_i08_la_sigma_de_altura_es_la_de_la_imagen():
    """I-08: misma geometría y semilla, solo error de altura, vista cenital y un píxel a
    960 px del centro: la σ es proporcional a la de la altura (como en U-04), así que
    σ del mar / σ del lago = 4 / 1,5 (exacto). La σ de altura de error_config (0 aquí)
    no se usa."""
    height_only = GeorefErrorConfig(pitch_sigma_deg=0.0, roll_sigma_deg=0.0,
                                    heading_sigma_deg=0.0, horizontal_fov_sigma_deg=0.0,
                                    height_sigma_m=0.0, gps_sigma_per_axis_m=0.0)
    box = [make_box("3464_gt_1", center_column_px=2880.0, bottom_row_px=1080.0)]
    cenital = dict(camera_height_m=50.0, pitch_below_horizon_deg=90.0)
    lake_result = georeference_with_defaults(
        make_frame(**cenital, height_sigma_m=1.5), box, error_config=height_only)
    sea_result = georeference_with_defaults(
        make_frame(**cenital, height_sigma_m=4.0, site="mar_del_norte"), box,
        error_config=height_only)
    # Valor de la σ del lago, calculado por otro camino (como en U-04): mirando en
    # vertical, el punto está a altura · 960 / focal del punto bajo el UAS, así
    # que su σ es 1,5 m · 960 / 3013,796 px = 0,478 m. Se admite ±10 %: la
    # desviación típica de 1.000 muestras varía de una semilla a otra un 2,2 %
    # (1 / √2.000), así que el 10 % son 4,5 veces esa variación. Sin esta
    # comprobación, usar la σ de altura de error_config (0 aquí) daría σ ≈ 10⁻¹³
    # en las dos imágenes y el cociente pasaría por la tolerancia de pytest.
    assert lake_result.detections[0].sigma_m == pytest.approx(1.5 * 960.0 / 3013.796, rel=0.10)
    assert sea_result.detections[0].sigma_m == pytest.approx(
        lake_result.detections[0].sigma_m * 4.0 / 1.5, rel=1e-9)


def test_i09_la_huella_es_la_de_compute_camera_footprint():
    """I-09: la huella de la imagen es la que da compute_camera_footprint con su telemetría
    (aquí, cerrada con arco porque se ve el horizonte)."""
    result = georeference_with_defaults(make_frame(), make_three_boxes())
    expected_footprint = compute_camera_footprint(
        camera_height_m=10.0, pitch_below_horizon_deg=10.0, heading_deg=0.0, roll_deg=0.0,
        camera=CAMERA, config=GEOREF_CONFIG)
    assert result.footprint == expected_footprint


def test_i09_el_lugar_queda_en_el_resultado():
    """I-09: el lugar de la imagen queda disponible para separar los resultados por sitio
    (decisión del autor: mar del Norte como resultado principal y lago como complemento)."""
    result = georeference_with_defaults(make_frame(site="mar_del_norte"), [])
    assert result.frame.site == "mar_del_norte"
    assert result.detections == ()


def test_i12_identificadores_repetidos_lanzan_error():
    """I-12: dos cajas con el mismo identificador: ValueError (la correlación también lo
    exige)."""
    boxes = [make_box("3464_gt_1", center_column_px=1920.0, bottom_row_px=2000.0),
             make_box("3464_gt_1", center_column_px=1000.0, bottom_row_px=2000.0)]
    with pytest.raises(ValueError):
        georeference_with_defaults(make_frame(), boxes)


def test_i12_caja_de_otra_imagen_lanza_error():
    """I-12: una caja cuyo frame_id no es el de la imagen: ValueError."""
    boxes = [make_box("7172_gt_1", center_column_px=1920.0, bottom_row_px=2000.0,
                      frame_id="7172.jpg")]
    with pytest.raises(ValueError):
        georeference_with_defaults(make_frame(), boxes)


def test_i14_misma_semilla_mismo_resultado():
    """I-14: con la misma semilla el resultado es idéntico."""
    first_result = georeference_with_defaults(make_frame(), make_three_boxes())
    repeated_result = georeference_with_defaults(make_frame(), make_three_boxes())
    assert repeated_result == first_result


def test_i15_guarda_la_estimacion_completa_de_situadas_y_no_fiables():
    """I-15: estimate_by_detection_id tiene la estimación de la caja situada y de la no
    fiable (no de la descartada), idéntica a la de estimate_georef_uncertainty con la
    misma semilla y en el mismo orden (primero la situada, después la no fiable)."""
    result = georeference_with_defaults(make_frame(), make_three_boxes())
    assert set(result.estimate_by_detection_id) == {"3464_gt_1", "3464_gt_2"}

    rng = np.random.default_rng(SEED)
    lake_error_config = dataclasses.replace(GeorefErrorConfig(), height_sigma_m=1.5)
    expected_estimate_by_detection_id = {
        detection_id: estimate_georef_uncertainty(
            1920.0, bottom_row_px, camera_height_m=10.0, pitch_below_horizon_deg=10.0,
            heading_deg=0.0, roll_deg=0.0, camera=CAMERA, georef_config=GEOREF_CONFIG,
            error_config=lake_error_config, rng=rng)
        for detection_id, bottom_row_px in (("3464_gt_1", 2000.0), ("3464_gt_2", 843.0))}
    assert result.estimate_by_detection_id == expected_estimate_by_detection_id
    assert result.estimate_by_detection_id["3464_gt_1"].is_reliable
    assert not result.estimate_by_detection_id["3464_gt_2"].is_reliable


@pytest.mark.parametrize("estimated_ids", [
    ("3464_gt_1",),                            # falta la no fiable
    ("3464_gt_1", "3464_gt_2", "3464_gt_3"),   # sobra la descartada
])
def test_i15_estimaciones_que_no_cuadran_con_los_grupos_lanzan_error(estimated_ids):
    """I-15: GeoreferencedFrame exige una estimación por cada caja situada o no fiable,
    y ninguna más."""
    result = georeference_with_defaults(make_frame(), make_three_boxes())
    any_estimate = result.estimate_by_detection_id["3464_gt_1"]
    with pytest.raises(ValueError):
        dataclasses.replace(result, estimate_by_detection_id={
            detection_id: any_estimate for detection_id in estimated_ids})
