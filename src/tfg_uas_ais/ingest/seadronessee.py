# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Adaptador de SeaDronesSee (D8: un adaptador por fuente de datos).

Convierte el fichero de anotaciones de SeaDronesSee (formato COCO, p. ej.
``instances_val.json``) en los tipos comunes del sistema:

- ``select_usable_images``: aplica los filtros de D23 y cuenta cuántas
  imágenes quita cada uno.
- ``parse_frame_meta``: la telemetría de una imagen como ``FrameMeta``, con el
  lugar (mar del Norte o lago de Constanza) y la σ de la altura que le toca.
- ``read_vessel_boxes``: las cajas de embarcación (``boat`` + ``jetski``) de
  una imagen como ``Detection``.

Lo propio de SeaDronesSee (nombres de los campos, lugares, σ de la altura)
está solo aquí: ``georef/`` no sabe qué es un lago. Este módulo no importa nada
del simulador (``scenarios``).
"""

from datetime import datetime, timezone
from pathlib import Path

from tfg_uas_ais.datamodel import Detection, FrameMeta
from tfg_uas_ais.detection.coco_eval import SEADRONESSEE_VESSEL_CATEGORY_IDS

# --- Campos del fichero de SeaDronesSee ---------------------------------------
# Campo que solo tienen las imágenes con el formato de metadatos completo
# (comprobado en instances_val.json: 1.030 de 1.547 imágenes lo tienen; las
# demás no tienen metadatos o tienen un formato antiguo sin altura).
COMPLETE_FORMAT_FIELD = "height_above_takeoff(meter)"
# Formato del texto de meta.datetime(utc), p. ej. «2020-08-25 12:19:22»
# (comprobado en instances_val.json). Es la hora válida (ver 4.1 de ARQUITECTURA):
# date_time está en hora local.
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# Dron que se excluye (D23): su pitch mínimo es 29° y no se pudo calibrar su
# campo de visión con el horizonte.
EXCLUDED_DRONE = "m210"

# --- Lugares ------------------------------------------------------------------
NORTH_SEA_SITE = "mar_del_norte"
LAKE_CONSTANCE_SITE = "lago_constanza"
# Grados de latitud de cada lugar. Las imágenes miden 53,7202–53,7222 (mar del
# Norte, costa alemana) y 47,6716–47,6737 (lago de Constanza), comprobado en
# instances_val.json. Se deja un margen amplio alrededor (supuesto nuestro): los
# dos lugares están a más de 600 km y una latitud fuera de los dos rangos es un
# lugar que no conocemos, así que se rechaza en lugar de asignarle una σ.
NORTH_SEA_LATITUDE_RANGE_DEG = (53.0, 54.5)
LAKE_CONSTANCE_LATITUDE_RANGE_DEG = (47.0, 48.5)
# m, σ de la altura de la cámara según el lugar. La altura de la telemetría se
# mide desde el punto de despegue, no desde el agua:
# - mar del Norte, 4 m: supuesto nuestro; no se sabe desde dónde despegó;
# - lago de Constanza, 1,5 m: supuesto nuestro; despegue desde la orilla o un
#   muelle, a poca altura sobre el agua.
HEIGHT_SIGMA_BY_SITE = {NORTH_SEA_SITE: 4.0, LAKE_CONSTANCE_SITE: 1.5}
# Roll de la cámara: SeaDronesSee no lo da (gimbal_roll no aparece en los
# metadatos), así que se toma 0; su error (1°) se tiene en cuenta en el
# Monte Carlo de georef/ (decisión del autor).
ASSUMED_ROLL_DEG = 0.0

# Nombres de los filtros, en el orden en que se aplican (D23).
FILTER_NAMES = ("sin_formato_completo", "pitch_cero", "m210")


def classify_site(latitude_deg: float) -> str:
    """Lugar de una imagen a partir de la latitud del UAS.

    Devuelve ``NORTH_SEA_SITE`` o ``LAKE_CONSTANCE_SITE`` (los extremos de cada
    rango cuentan como dentro). Con otra latitud lanza ValueError.
    """
    north_sea_minimum_deg, north_sea_maximum_deg = NORTH_SEA_LATITUDE_RANGE_DEG
    lake_minimum_deg, lake_maximum_deg = LAKE_CONSTANCE_LATITUDE_RANGE_DEG
    if north_sea_minimum_deg <= latitude_deg <= north_sea_maximum_deg:
        return NORTH_SEA_SITE
    if lake_minimum_deg <= latitude_deg <= lake_maximum_deg:
        return LAKE_CONSTANCE_SITE
    raise ValueError(
        f"latitud {latitude_deg}° fuera de los lugares conocidos de SeaDronesSee "
        f"(mar del Norte {NORTH_SEA_LATITUDE_RANGE_DEG}, lago de Constanza "
        f"{LAKE_CONSTANCE_LATITUDE_RANGE_DEG})"
    )


def _has_complete_format(image: dict) -> bool:
    """True si la imagen tiene metadatos con el formato completo (con la altura)."""
    return isinstance(image.get("meta"), dict) and COMPLETE_FORMAT_FIELD in image["meta"]


def select_usable_images(images: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Imágenes utilizables y cuántas quita cada filtro (D23).

    Filtros, en este orden (cada imagen cuenta solo en el primero que la quita):
    sin formato completo, pitch exactamente 0 (también −0,0) y dron M210.
    Devuelve ``(usable_images, removed_count_by_filter)``, con las imágenes en
    el orden de entrada y un recuento por cada nombre de ``FILTER_NAMES``.
    """
    removed_count_by_filter = {filter_name: 0 for filter_name in FILTER_NAMES}
    usable_images = []
    for image in images:
        if not _has_complete_format(image):
            removed_count_by_filter["sin_formato_completo"] += 1
        # «== 0» también es cierto con −0,0 (en coma flotante, −0,0 == 0,0).
        elif image["meta"]["gimbal_pitch(degrees)"] == 0:
            removed_count_by_filter["pitch_cero"] += 1
        elif image["source"]["drone"] == EXCLUDED_DRONE:
            removed_count_by_filter["m210"] += 1
        else:
            usable_images.append(image)
    return usable_images, removed_count_by_filter


def parse_frame_meta(image: dict) -> FrameMeta:
    """Telemetría de una imagen con formato completo como ``FrameMeta``.

    Hora de ``meta.datetime(utc)`` (en UTC), rumbo de ``gimbal_heading`` (no de
    ``compass_heading``) pasado a [0, 360) con ``% 360``, roll 0, lugar según la
    latitud y la σ de la altura que corresponde a ese lugar.
    """
    meta = image["meta"]
    # El texto no dice la zona horaria: se le pone UTC, que es lo que indica el
    # nombre del campo.
    timestamp_utc = datetime.strptime(meta["datetime(utc)"], DATETIME_FORMAT).replace(
        tzinfo=timezone.utc)
    site = classify_site(meta["latitude"])
    return FrameMeta(
        frame_id=image["file_name"],
        timestamp_utc=timestamp_utc,
        latitude_deg=meta["latitude"],
        longitude_deg=meta["longitude"],
        camera_height_m=meta["height_above_takeoff(meter)"],
        height_sigma_m=HEIGHT_SIGMA_BY_SITE[site],
        pitch_below_horizon_deg=meta["gimbal_pitch(degrees)"],
        # % 360 deja el rumbo en [0, 360): 360 pasa a 0 (en la validación ya
        # vienen todos entre 1 y 359,1).
        heading_deg=meta["gimbal_heading(degrees)"] % 360,
        roll_deg=ASSUMED_ROLL_DEG,
        drone=image["source"]["drone"],
        site=site,
        video_id=image["source"]["video"],
        frame_index=image["source"]["frame_no"],
    )


def build_annotation_detection_id(image: dict, annotation: dict) -> str:
    """Identificador de la caja de una anotación: ``{nombre sin extensión}_gt_{id}``.

    Por ejemplo, la anotación 14810 de ``3464.jpg`` da ``3464_gt_14810``. Está
    aparte para que quien necesite relacionar una caja con su anotación (p. ej.,
    para saber su categoría) use exactamente el mismo formato.
    """
    image_name = Path(image["file_name"]).stem  # «3464.jpg» → «3464»
    return f"{image_name}_gt_{annotation['id']}"


def read_vessel_boxes(coco: dict, image: dict) -> list[Detection]:
    """Cajas de embarcación (``boat`` y ``jetski``) de una imagen como ``Detection``.

    Las cajas de COCO son ``[x, y, ancho, alto]``: izquierda = x, arriba = y,
    derecha = x + ancho, abajo = y + alto. Identificador:
    ``{nombre sin extensión}_gt_{id de la anotación}`` (p. ej. ``3464_gt_14810``).
    Confianza None (es una anotación, no una predicción). Ordenadas por id de
    anotación.
    """
    vessel_annotations = sorted(
        (annotation for annotation in coco["annotations"]
         if annotation["image_id"] == image["id"]
         and annotation["category_id"] in SEADRONESSEE_VESSEL_CATEGORY_IDS),
        key=lambda annotation: annotation["id"])
    boxes = []
    for annotation in vessel_annotations:
        left_px, top_px, width_px, height_px = annotation["bbox"]
        boxes.append(Detection(
            detection_id=build_annotation_detection_id(image, annotation),
            frame_id=image["file_name"],
            left_px=float(left_px),
            top_px=float(top_px),
            right_px=float(left_px + width_px),
            bottom_px=float(top_px + height_px),
            confidence=None,
        ))
    return boxes
