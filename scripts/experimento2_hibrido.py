# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Experimento 2: cadena completa con fotos reales de SeaDronesSee y AIS simulado.

Cadena de extremo a extremo con las 931 imágenes utilizables de la validación:
detección → georreferenciación → estimación AIS → correlación → evaluación.

- **Barcos:** cada caja anotada (boat + jetski) es un barco. Su posición
  verdadera es la de georef/ con la telemetría tal cual más un error sorteado
  con su covarianza de Monte Carlo (``scenarios/hybrid.py``). Velocidad y
  rumbo, sorteados como en el experimento 1 (supuesto nuestro).
- **AIS:** la emisión del generador (``generate_ais_messages``). El 20 % sin AIS
  y la mitad de clase B se reparten con número exacto entre **todas** las
  fotos de una semilla. Barcos de fuera de la foto en una banda de 40 m con la
  densidad de la foto (variante principal) o sin ellos (sensibilidad).
- **Detectores:** «perfecto» (las cajas anotadas) y, con confianza ≥ 0,25 y
  las predicciones ya guardadas (no se ejecuta ningún modelo), YOLO26n a
  1280 px (``linea_base_yolo.py``) y YOLO26n por trozos con SAHI, juntando las
  cajas con NMS (``sahi``) o fundiéndolas con GREEDYNMM (``sahi_greedynmm``,
  sensibilidad) (``linea_base_sahi.py``). Cada caja de un detector toma la
  identidad de la anotada con la que se empareja por IoU ≥ 0,5; sin pareja, es
  un falso positivo del detector.
- **Evaluación** (``evaluation/hybrid_outcomes.py``): siete casos por detección,
  tres grupos para el operador, «AIS sin detección» y métricas por barco
  anotado observable (situado o no fiable).
- **Intervalos:** bootstrap por imagen (percentiles del 2,5 y 97,5): las
  semillas de una misma foto no son independientes. Las diferencias (entre
  detectores, 30 s − 0 s, clase B − A) son pareadas: las mismas imágenes en
  los dos brazos.

Números aleatorios: cada parte tiene su flujo, con semilla
``[EXPERIMENT_SEED, flujo, semilla, id de la imagen]``. Así, todos los
detectores, las dos edades y las dos variantes reciben exactamente los mismos
barcos y el mismo ruido AIS (números aleatorios comunes, D15: el generador
guarda la verdad como identidades y usa números aleatorios comunes), y el
resultado de una imagen no depende de las demás ni de su orden.

Limitaciones que hay que declarar:

- La covarianza de las cajas no fiables sale solo de las muestras aceptadas del
  Monte Carlo: probablemente se queda corta.
- El umbral de confianza de 0,25 es el valor por defecto de Ultralytics. En las
  616 imágenes de validación que no entran en el híbrido da una precisión de
  0,90, pero esas imágenes no se parecen a las del híbrido y no sirven para
  ajustar el umbral.

Salidas (en ``runs/experimento2_hibrido/``, carpeta no versionada):
``resultados.csv`` (una fila por imagen, semilla, detector, edad y variante),
``detecciones_semilla0.csv``, ``resumen.csv``, ``diferencias_pareadas.csv``,
``parametros.json`` y cuatro figuras (PNG y PDF).

Uso (desde la raíz del repo):
uv run --no-sync python scripts/experimento2_hibrido.py [--n-seeds 100] [--output-dir ...]
"""

import argparse
import csv
import dataclasses
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.patches import Polygon as PolygonPatch
from PIL import Image

# scripts/ está en las rutas de búsqueda al ejecutar desde la raíz (y en los
# tests, gracias a tests/conftest.py).
import georreferenciar_seadronessee as georef_script
from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.correlation.correlate import CorrelationConfig, correlate
from tfg_uas_ais.datamodel import Detection, FrameMeta
from tfg_uas_ais.detection.sources import (
    AnnotationSource,
    StoredPredictionsSource,
    build_true_box_by_detection,
    load_stored_predictions,
)
from tfg_uas_ais.evaluation.georef_validation import compute_frame_bootstrap_interval
from tfg_uas_ais.evaluation.hybrid_outcomes import (
    DETECTOR_FALSE_POSITIVE,
    FALSE_POSITIVE_CATEGORIES,
    HYBRID_OUTCOMES,
    OUTCOME_GROUPS,
    compute_paired_frame_bootstrap_difference,
    count_hybrid_detection_outcomes,
    count_outcome_groups,
    count_vessel_outcomes,
    evaluate_ais_without_detection,
)
from tfg_uas_ais.georef.footprint import ProjectedFootprint
from tfg_uas_ais.georef.frame import GeoreferencedFrame, georeference_frame
from tfg_uas_ais.ingest.seadronessee import (
    LAKE_CONSTANCE_SITE,
    NORTH_SEA_SITE,
    parse_frame_meta,
    read_vessel_boxes,
    select_usable_images,
)
from tfg_uas_ais.scenarios.camera import CameraPose, project_water_point_to_pixel
from tfg_uas_ais.scenarios.generator import (
    ScenarioConfig,
    Vessel,
    assign_ais_identities,
    generate_ais_messages,
)
from tfg_uas_ais.scenarios.hybrid import (
    ObservedVessel,
    build_hybrid_vessels,
    build_observed_vessels,
    build_out_of_photo_vessels,
)

# --- Parámetros del experimento --------------------------------------------------------

# Semilla del experimento: un valor fijo cualquiera (decisión nuestra), distinto
# del de la georreferenciación para no confundirlos. Aquí no se calibra ningún
# parámetro (correlación con sus valores por defecto; umbral de confianza por
# convención), así que no hacen falta semillas de calibración aparte.
EXPERIMENT_SEED = 20261214
# 100 repeticiones por imagen (decisión del autor, 13/12): con ellas, el ruido
# entre repeticiones de cada foto queda pequeño frente a la variación entre fotos.
SEEDS = tuple(range(100))
# s, retraso fijo de los mensajes AIS (D19: retraso fijo para controlar su
# edad): 0 s y 30 s. Con 30 s la edad máxima es 30 + 30 = 60 s y ningún mensaje
# llega a obsoleto (> 60 s); decisión del autor, 13/12.
AIS_DELAYS_S = (0.0, 30.0)
# Variantes de los barcos de fuera de la foto: con ellos (principal) y sin
# ellos (sensibilidad). Decisión del autor, 13/12.
MAIN_VARIANT = "with_out_of_photo"
VARIANTS = (MAIN_VARIANT, "without_out_of_photo")
# m, anchura de la banda de barcos de fuera alrededor de la huella: el margen
# entre la zona y la huella del experimento 1 (40 m este-oeste).
BAND_WIDTH_M = 40.0
# Confianza mínima de las cajas de YOLO: 0,25 es el valor por defecto de
# Ultralytics para predict; no está ajustado con nuestros datos. Medido en las
# 616 imágenes de validación que no entran en el híbrido: precisión 0,90.
MIN_CONFIDENCE = 0.25
# Remuestreos de cada intervalo bootstrap: los de la validación de la
# georreferenciación (A7); con 2.000, los extremos del intervalo del 95 % apenas
# cambian de una semilla a otra (decisión nuestra).
N_BOOTSTRAP_RESAMPLES = 2000

PREDICTIONS_PATH = Path("runs/linea_base_yolo/imgsz1280/predicciones.json")
# Predicciones guardadas de cada detector, en el orden en que entran en el
# experimento (después del perfecto). El orden fija su flujo aleatorio de
# georef/ (posición 1, 2, 3): añadir un detector al final no cambia los anteriores.
PREDICTIONS_PATH_BY_DETECTOR = {
    "yolo": PREDICTIONS_PATH,
    "sahi": Path("runs/linea_base_sahi/predicciones.json"),
    "sahi_greedynmm": Path("runs/linea_base_sahi_greedynmm/predicciones.json"),
}
# Diferencias pareadas entre detectores (brazo A − brazo B) que se calculan si los
# dos están en la ejecución: cada uno frente al perfecto, y SAHI frente a YOLO y
# entre sus dos formas de juntar las cajas.
DETECTOR_COMPARISONS = (("yolo", "perfecto"), ("sahi", "perfecto"),
                        ("sahi_greedynmm", "perfecto"), ("sahi", "yolo"),
                        ("sahi_greedynmm", "yolo"), ("sahi_greedynmm", "sahi"))
IMAGES_DIR = Path("data/SeaDronesSee_v2/Compressed Version/images/val")
OUTPUT_DIR = Path("runs/experimento2_hibrido")

# El resto, con los valores por defecto (los mismos que el experimento 1).
SCENARIO_CONFIG = ScenarioConfig()
AIS_CONFIG = AISConfig()
CORRELATION_CONFIG = CorrelationConfig()
CAMERA = georef_script.CAMERA
GEOREF_CONFIG = georef_script.GEOREF_CONFIG
ERROR_CONFIG = georef_script.ERROR_CONFIG

# Flujos de números aleatorios (segundo número de la semilla). Cada parte tiene el
# suyo para que añadir o quitar una no cambie las demás.
IDENTITY_STREAM = 0  # AIS sí o no, clase y MMSI de los barcos de las fotos (global por semilla)
MOTION_STREAM = 1  # velocidad y rumbo de los barcos de la foto
GEOREF_ERROR_STREAM = 2  # error de georreferenciación sumado a la verdad
OUT_OF_PHOTO_STREAM = 3  # número, posición, movimiento e identidad de los barcos de fuera
INSIDE_EMISSION_STREAM = 4  # emisión AIS de los barcos de la foto
OUT_OF_PHOTO_EMISSION_STREAM = 5  # emisión AIS de los barcos de fuera
DETECTOR_MONTE_CARLO_STREAM = 6  # Monte Carlo de georef/ de las cajas de YOLO
BOOTSTRAP_STREAM = 7  # remuestreos de los intervalos
# Códigos de las tablas de resultados en la semilla del bootstrap.
SUMMARY_TABLE_CODE = 0
DIFFERENCE_TABLE_CODE = 1

# Sitios del resumen: primero el resultado principal (decisión del autor) y el total.
TOTAL_LABEL = "total"
SITE_LABELS = (NORTH_SEA_SITE, LAKE_CONSTANCE_SITE, TOTAL_LABEL)

# --- Columnas de los resultados ----------------------------------------------------------

KEY_COLUMNS = ("image_id", "frame_id", "site", "seed", "detector", "ais_delay_s", "variant")
# Nombre de la columna de cada categoría de los falsos positivos (las categorías
# de la correlación siguen en español; las columnas, en inglés).
FALSE_POSITIVE_COLUMN_BY_CATEGORY = {"compatible": "false_positive_compatible",
                                     "ambigua": "false_positive_ambiguous",
                                     "deteccion_sin_ais": "false_positive_no_ais"}
AIS_WITHOUT_DETECTION_COLUMNS = ("n_reported", "n_should_be_reported", "true_positives",
                                 "false_positives_outside_footprint", "false_positives_detected",
                                 "false_negatives")
VESSEL_COLUMNS = ("n_with_ais", "n_compatible_right", "n_pair_right",
                  "n_with_ais_class_a", "n_compatible_right_class_a", "n_pair_right_class_a",
                  "n_with_ais_class_b", "n_compatible_right_class_b", "n_pair_right_class_b",
                  "n_without_ais", "n_no_ais_right")
CONTEXT_COLUMNS = ("n_inside_vessels", "n_out_of_photo_vessels", "n_ais_positions")
COUNT_COLUMNS = (("n_detections",) + HYBRID_OUTCOMES
                 + tuple(FALSE_POSITIVE_COLUMN_BY_CATEGORY[category]
                         for category in FALSE_POSITIVE_CATEGORIES)
                 + OUTCOME_GROUPS + AIS_WITHOUT_DETECTION_COLUMNS + VESSEL_COLUMNS
                 + CONTEXT_COLUMNS)

# Métricas del resumen: (columna del numerador, columna del denominador). Cada
# una es una proporción agregada: Σ numerador / Σ denominador.
RATIO_METRICS = (
    {outcome: (outcome, "n_detections") for outcome in HYBRID_OUTCOMES}
    | {group: (group, "n_detections") for group in OUTCOME_GROUPS}
    | {
        "ais_without_detection_precision": ("true_positives", "n_reported"),
        "ais_without_detection_recall": ("true_positives", "n_should_be_reported"),
        "vessel_compatible_right": ("n_compatible_right", "n_with_ais"),
        "vessel_pair_right": ("n_pair_right", "n_with_ais"),
        "vessel_compatible_right_class_a": ("n_compatible_right_class_a", "n_with_ais_class_a"),
        "vessel_compatible_right_class_b": ("n_compatible_right_class_b", "n_with_ais_class_b"),
        "vessel_pair_right_class_a": ("n_pair_right_class_a", "n_with_ais_class_a"),
        "vessel_pair_right_class_b": ("n_pair_right_class_b", "n_with_ais_class_b"),
        "vessel_no_ais_right": ("n_no_ais_right", "n_without_ais"),
    }
)
# Diferencias clase B − clase A (en el resumen): métrica → (brazo B, brazo A).
CLASS_DIFFERENCE_METRICS = {
    "vessel_compatible_right_class_b_minus_a": ("vessel_compatible_right_class_b",
                                                "vessel_compatible_right_class_a"),
    "vessel_pair_right_class_b_minus_a": ("vessel_pair_right_class_b",
                                          "vessel_pair_right_class_a"),
}
# Métricas de las diferencias entre detectores y entre edades: las métricas por
# barco, que tienen el mismo denominador en los dos brazos (decisión del autor).
PAIRED_METRICS = ("vessel_compatible_right", "vessel_pair_right", "vessel_no_ais_right")

# --- Estilo de las figuras ---------------------------------------------------------------

# Paleta Okabe-Ito (Okabe e Ito, 2008), que distinguen también las personas con
# daltonismo: un color por categoría de la correlación.
CATEGORY_STYLE = {
    "compatible": {"color": "#009E73", "label": "Compatible"},
    "ambigua": {"color": "#E69F00", "label": "Ambigua"},
    "deteccion_sin_ais": {"color": "#D55E00", "label": "Detección sin AIS"},
    "ais_sin_deteccion": {"color": "#0072B2", "label": "AIS sin detección"},
}
# Un color por grupo del operador, de la misma paleta.
GROUP_STYLE = {
    "resolved": {"color": "#009E73", "label": "Resuelto"},
    "review": {"color": "#E69F00", "label": "Revisión"},
    "silent_error": {"color": "#D55E00", "label": "Error sin aviso"},
}
# Un color por detector y un marcador por edad.
DETECTOR_COLOR = {"perfecto": "#0072B2", "yolo": "#CC79A7", "sahi": "#000000",
                  "sahi_greedynmm": "#56B4E9"}
# Nombre corto de cada detector en las figuras.
DETECTOR_LABEL = {"perfecto": "perfecto", "yolo": "YOLO", "sahi": "SAHI",
                  "sahi_greedynmm": "SAHI-GNMM"}
DELAY_MARKER = {0.0: "o", 30.0: "s"}
SITE_TITLE = {NORTH_SEA_SITE: "Mar del Norte", LAKE_CONSTANCE_SITE: "Lago de Constanza",
              TOTAL_LABEL: "Total"}
# Grises de las figuras de los demás scripts.
TEXT_COLOR = georef_script.TEXT_COLOR
SECONDARY_TEXT_COLOR = georef_script.SECONDARY_TEXT_COLOR
NEUTRAL_COLOR = "#898781"  # cajas que georef/ no sitúa y huella (gris de la paleta del exp. 1)
# Lado máximo (px) de la foto de fondo de la figura de ejemplo: basta para la
# memoria y el PDF no pesa demasiado (decisión nuestra).
MAX_BACKGROUND_SIDE_PX = 1600
PNG_DPI = georef_script.PNG_DPI


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


# --- Preparación de las imágenes ---------------------------------------------------------


@dataclass(frozen=True)
class PreparedImage:
    """Lo que no cambia entre semillas: telemetría, barcos observados y georef de
    las cajas de cada detector (se calcula una vez por imagen)."""

    image: dict  # la imagen tal como viene en el JSON de anotaciones
    frame: FrameMeta
    footprint: ProjectedFootprint
    observed_vessels: tuple[ObservedVessel, ...]  # un barco por caja anotada (salvo horizonte)
    observable_keys: frozenset[str]  # cajas anotadas situadas o no fiables
    n_above_horizon: int  # cajas anotadas que miran por encima del horizonte (quitadas)
    n_without_covariance: int  # cajas con estimación pero sin covarianza válida
    boxes_by_detector: dict[str, tuple[Detection, ...]]  # cajas de cada detector
    georeferenced_frame_by_detector: dict[str, GeoreferencedFrame]
    # Para cada detector, caja → caja anotada de la que es (None: falso positivo).
    box_key_by_detection_by_detector: dict[str, dict[str, str | None]]


def make_rng(stream: int, *keys: int) -> np.random.Generator:
    """Generador de un flujo: semilla del experimento, flujo y claves (semilla, imagen…).

    Las claves identifican la repetición y la imagen, no su posición en los
    bucles: el resultado de una imagen no cambia si se quitan o reordenan otras.
    """
    return np.random.default_rng([EXPERIMENT_SEED, stream, *keys])


def build_detectors(predictions_by_image_id_by_detector: dict[str, dict[int, list[dict]]]
                    ) -> list:
    """Los detectores del experimento: primero el perfecto y después uno por cada
    entrada de ``predictions_by_image_id_by_detector``, en su orden y con el umbral
    ``MIN_CONFIDENCE`` (0,25)."""
    return [AnnotationSource()] + [
        StoredPredictionsSource(name=detector_name, min_confidence=MIN_CONFIDENCE,
                                predictions_by_image_id=predictions_by_image_id)
        for detector_name, predictions_by_image_id in predictions_by_image_id_by_detector.items()]


def build_true_pose(frame: FrameMeta) -> CameraPose:
    """Pose de la cámara con la telemetría tal cual, el UAS en el origen y el campo
    de visión de la cámara calibrada (la verdad del híbrido)."""
    return CameraPose(east_m=0.0, north_m=0.0, height_m=frame.camera_height_m,
                      pitch_below_horizon_deg=frame.pitch_below_horizon_deg,
                      heading_deg=frame.heading_deg, roll_deg=frame.roll_deg,
                      horizontal_fov_deg=CAMERA.horizontal_fov_deg)


def build_box_key_by_detection(detector, image: dict, detections: list[Detection],
                               annotation_boxes: list[Detection]) -> dict[str, str | None]:
    """Caja anotada de la que es cada caja del detector (None si no es de ninguna).

    El detector perfecto da las propias cajas anotadas; uno de predicciones
    guardadas se empareja por IoU (``build_true_box_by_detection``).
    """
    if isinstance(detector, StoredPredictionsSource):
        return build_true_box_by_detection(detections, detector.kept_predictions(image),
                                           annotation_boxes)
    return {detection.detection_id: detection.detection_id for detection in detections}


def prepare_image(coco: dict, image: dict, detectors) -> PreparedImage:
    """Georreferencia las cajas anotadas y las de cada detector de una imagen.

    Las anotadas, con el mismo rng que ``georreferenciar_seadronessee`` (salen las
    mismas cajas situadas); las de los demás detectores, con su propio flujo.
    Lanza ValueError si la imagen no tiene huella (no pasa en la validación).
    """
    frame = parse_frame_meta(image)
    annotation_boxes = read_vessel_boxes(coco, image)
    annotation_georef = georeference_frame(
        frame, annotation_boxes, camera=CAMERA, georef_config=GEOREF_CONFIG,
        error_config=ERROR_CONFIG, rng=georef_script.make_frame_rng(georef_script.SEED,
                                                                    image["id"]))
    _require(annotation_georef.footprint is not None, f"la imagen {image['id']} no tiene huella")
    observed_vessels, above_horizon_ids, without_covariance_ids = build_observed_vessels(
        annotation_boxes, annotation_georef.estimate_by_detection_id, build_true_pose(frame),
        image_width_px=CAMERA.image_width_px, image_height_px=CAMERA.image_height_px)

    boxes_by_detector = {}
    georeferenced_frame_by_detector = {}
    box_key_by_detection_by_detector = {}
    for detector_index, detector in enumerate(detectors):
        if isinstance(detector, AnnotationSource):
            detections, georeferenced_frame = annotation_boxes, annotation_georef
        else:
            detections = detector.detect(coco, image)
            georeferenced_frame = georeference_frame(
                frame, detections, camera=CAMERA, georef_config=GEOREF_CONFIG,
                error_config=ERROR_CONFIG,
                rng=make_rng(DETECTOR_MONTE_CARLO_STREAM, detector_index, image["id"]))
        boxes_by_detector[detector.name] = tuple(detections)
        georeferenced_frame_by_detector[detector.name] = georeferenced_frame
        box_key_by_detection_by_detector[detector.name] = build_box_key_by_detection(
            detector, image, detections, annotation_boxes)
    return PreparedImage(
        image=image, frame=frame, footprint=annotation_georef.footprint,
        observed_vessels=tuple(observed_vessels),
        observable_keys=frozenset(annotation_georef.estimate_by_detection_id),
        n_above_horizon=len(above_horizon_ids), n_without_covariance=len(without_covariance_ids),
        boxes_by_detector=boxes_by_detector,
        georeferenced_frame_by_detector=georeferenced_frame_by_detector,
        box_key_by_detection_by_detector=box_key_by_detection_by_detector)


def compute_first_vessel_id_by_image_id(prepared_images: list[PreparedImage]
                                        ) -> tuple[dict[int, int], int]:
    """Primer ``vessel_id`` de los barcos de cada foto, numerados seguidos en el orden
    de las imágenes, y el número total de barcos observados."""
    first_vessel_id_by_image_id = {}
    n_observed_total = 0
    for prepared in prepared_images:
        first_vessel_id_by_image_id[prepared.image["id"]] = n_observed_total
        n_observed_total += len(prepared.observed_vessels)
    return first_vessel_id_by_image_id, n_observed_total


# --- Simulación de una imagen y una semilla ----------------------------------------------


@dataclass(frozen=True)
class ImageRun:
    """Resultado de una imagen con una semilla, un detector, una edad y una variante."""

    detector: str
    ais_delay_s: float
    variant: str
    ais_positions: tuple  # las posiciones AIS estimadas que recibió la correlación
    results: list  # la salida de correlate
    counts: dict  # los recuentos de COUNT_COLUMNS


def simulate_image_vessels(
    prepared: PreparedImage, *, seed: int, first_vessel_id: int, out_of_photo_first_vessel_id: int,
    ais_class_by_vessel_id: dict[int, str], mmsi_by_vessel_id: dict[int, int],
    scenario_config: ScenarioConfig, add_georef_error: bool,
) -> tuple[tuple[Vessel, ...], tuple[Vessel, ...]]:
    """Barcos de la foto (uno por barco observado) y barcos de fuera de la foto.

    Los de fuera se generan siempre (con su propio flujo); la variante sin ellos
    simplemente no los usa. Su densidad sale de las cajas situadas o no fiables.
    """
    image_id = prepared.image["id"]
    inside_vessels = build_hybrid_vessels(
        list(prepared.observed_vessels), first_vessel_id=first_vessel_id,
        ais_class_by_vessel_id=ais_class_by_vessel_id, mmsi_by_vessel_id=mmsi_by_vessel_id,
        config=scenario_config, motion_rng=make_rng(MOTION_STREAM, seed, image_id),
        error_rng=make_rng(GEOREF_ERROR_STREAM, seed, image_id),
        add_georef_error=add_georef_error)
    out_of_photo_vessels = build_out_of_photo_vessels(
        prepared.footprint.vertices_m, len(prepared.observable_keys), BAND_WIDTH_M,
        first_vessel_id=out_of_photo_first_vessel_id, config=scenario_config,
        rng=make_rng(OUT_OF_PHOTO_STREAM, seed, image_id))
    return inside_vessels, out_of_photo_vessels


def simulate_ais_messages(
    prepared: PreparedImage, inside_vessels, out_of_photo_vessels, *, seed: int,
    ais_delay_s: float, scenario_config: ScenarioConfig,
) -> tuple[tuple, tuple]:
    """Mensajes AIS de los barcos de la foto y de los de fuera, cada grupo con su flujo.

    Con flujos separados, el ruido de los barcos de la foto es el mismo con y sin
    barcos de fuera; y como el retraso no extrae números aleatorios, cambiarlo
    solo envejece los mensajes.
    """
    image_id = prepared.image["id"]
    config = dataclasses.replace(scenario_config, ais_delay_s=ais_delay_s,
                                 image_timestamp_utc=prepared.frame.timestamp_utc)
    inside_messages = generate_ais_messages(inside_vessels, config,
                                            make_rng(INSIDE_EMISSION_STREAM, seed, image_id))
    out_of_photo_messages = generate_ais_messages(
        out_of_photo_vessels, config, make_rng(OUT_OF_PHOTO_EMISSION_STREAM, seed, image_id))
    return inside_messages, out_of_photo_messages


def build_true_vessel_id_by_detection(
    situated_detection_ids: list[str], box_key_by_detection: dict[str, str | None],
    vessel_id_by_box_key: dict[str, int],
) -> tuple[dict[str, int], set[str]]:
    """Barco de cada detección situada y el conjunto de falsos positivos del detector.

    Una caja de YOLO emparejada con una anotada que georef/ descarta por el ángulo
    mínimo toma igualmente ese barco (que existe y tiene su AIS). Lanza
    ValueError si una caja es de una anotada que no es un barco del escenario (las
    que miran por encima del horizonte): no se puede situar una caja así, y no
    se deja pasar en silencio.
    """
    true_vessel_id_by_detection = {}
    false_positive_ids = set()
    for detection_id in situated_detection_ids:
        box_key = box_key_by_detection[detection_id]
        if box_key is None:
            false_positive_ids.add(detection_id)
            continue
        _require(box_key in vessel_id_by_box_key,
                 f"la detección {detection_id} es de la caja {box_key}, que no es un barco "
                 "del escenario (mira por encima del horizonte)")
        true_vessel_id_by_detection[detection_id] = vessel_id_by_box_key[box_key]
    return true_vessel_id_by_detection, false_positive_ids


def evaluate_run(results, *, prepared: PreparedImage, detector: str,
                 inside_vessels: tuple[Vessel, ...], vessels: tuple[Vessel, ...]) -> dict:
    """Recuentos de COUNT_COLUMNS (salvo los de contexto) de una corrida."""
    vessel_id_by_box_key = {observed.vessel_key: vessel.vessel_id
                            for observed, vessel in zip(prepared.observed_vessels, inside_vessels)}
    vessel_by_id = {vessel.vessel_id: vessel for vessel in vessels}
    situated_detection_ids = [detection.detection_id for detection
                              in prepared.georeferenced_frame_by_detector[detector].detections]
    true_vessel_id_by_detection, false_positive_ids = build_true_vessel_id_by_detection(
        situated_detection_ids, prepared.box_key_by_detection_by_detector[detector],
        vessel_id_by_box_key)

    # Siete casos por detección y tres grupos.
    true_mmsi_by_detection = {detection_id: vessel_by_id[vessel_id].mmsi
                              for detection_id, vessel_id in true_vessel_id_by_detection.items()}
    outcome_counts, false_positive_counts, n_detections = count_hybrid_detection_outcomes(
        results, true_mmsi_by_detection, false_positive_ids)
    group_counts = count_outcome_groups(outcome_counts, false_positive_counts)

    # «AIS sin detección», con la posición verdadera de cada barco.
    inside_footprint_mmsis = {vessel.mmsi for vessel in vessels
                              if vessel.has_ais and prepared.footprint.contains(vessel.x_m,
                                                                                vessel.y_m)}
    detected_mmsis = {vessel_by_id[vessel_id].mmsi
                      for vessel_id in true_vessel_id_by_detection.values()
                      if vessel_by_id[vessel_id].has_ais}
    ais_evaluation = evaluate_ais_without_detection(
        results, inside_footprint_mmsis=inside_footprint_mmsis, detected_mmsis=detected_mmsis)

    # Métricas por barco anotado observable (situado o no fiable con las anotaciones).
    observable_vessels = [vessel for observed, vessel
                          in zip(prepared.observed_vessels, inside_vessels)
                          if observed.vessel_key in prepared.observable_keys]
    observable_ids = {vessel.vessel_id for vessel in observable_vessels}
    vessel_counts = count_vessel_outcomes(
        results, {detection_id: vessel_id for detection_id, vessel_id
                  in true_vessel_id_by_detection.items() if vessel_id in observable_ids},
        observable_vessels)

    return ({"n_detections": n_detections} | outcome_counts
            | {FALSE_POSITIVE_COLUMN_BY_CATEGORY[category]: count
               for category, count in false_positive_counts.items()}
            | group_counts
            | {column: ais_evaluation[column] for column in AIS_WITHOUT_DETECTION_COLUMNS}
            | vessel_counts)


def run_image_seed(
    prepared: PreparedImage, *, seed: int, first_vessel_id: int, out_of_photo_first_vessel_id: int,
    ais_class_by_vessel_id: dict[int, str], mmsi_by_vessel_id: dict[int, int],
    ais_delays_s=AIS_DELAYS_S, variants=VARIANTS, scenario_config: ScenarioConfig = SCENARIO_CONFIG,
    ais_config: AISConfig = AIS_CONFIG, correlation_config: CorrelationConfig = CORRELATION_CONFIG,
    add_georef_error: bool = True,
) -> list[ImageRun]:
    """Todas las corridas de una imagen con una semilla: edades × variantes × detectores.

    Barcos y mensajes se generan una vez por edad y se comparten entre variantes y
    detectores (números aleatorios comunes).
    """
    _require(all(variant in VARIANTS for variant in variants),
             f"variantes desconocidas: {variants} (válidas: {VARIANTS})")
    inside_vessels, out_of_photo_vessels = simulate_image_vessels(
        prepared, seed=seed, first_vessel_id=first_vessel_id,
        out_of_photo_first_vessel_id=out_of_photo_first_vessel_id,
        ais_class_by_vessel_id=ais_class_by_vessel_id, mmsi_by_vessel_id=mmsi_by_vessel_id,
        scenario_config=scenario_config, add_georef_error=add_georef_error)
    runs = []
    for ais_delay_s in ais_delays_s:
        inside_messages, out_of_photo_messages = simulate_ais_messages(
            prepared, inside_vessels, out_of_photo_vessels, seed=seed, ais_delay_s=ais_delay_s,
            scenario_config=scenario_config)
        for variant in variants:
            if variant == MAIN_VARIANT:
                vessels = inside_vessels + out_of_photo_vessels
                messages = sorted(inside_messages + out_of_photo_messages,
                                  key=lambda message: message.mmsi)
            else:
                vessels, messages = inside_vessels, inside_messages
            ais_positions = estimate_positions(messages, prepared.frame.timestamp_utc, ais_config)
            for detector, georeferenced_frame in prepared.georeferenced_frame_by_detector.items():
                results = correlate(georeferenced_frame.detections, ais_positions,
                                    prepared.footprint, correlation_config)
                counts = evaluate_run(results, prepared=prepared, detector=detector,
                                      inside_vessels=inside_vessels, vessels=vessels)
                counts |= {"n_inside_vessels": len(inside_vessels),
                           "n_out_of_photo_vessels": len(vessels) - len(inside_vessels),
                           "n_ais_positions": len(ais_positions)}
                runs.append(ImageRun(detector=detector, ais_delay_s=ais_delay_s, variant=variant,
                                     ais_positions=ais_positions, results=results, counts=counts))
    return runs


def build_detection_rows(prepared: PreparedImage, seed: int, run: ImageRun) -> list[dict]:
    """Filas de ``detecciones_semilla0.csv`` de una corrida: una por resultado de la
    correlación (también los «AIS sin detección», sin detección)."""
    box_key_by_detection = prepared.box_key_by_detection_by_detector[run.detector]
    rows = []
    for result in run.results:
        detection, ais_position = result.detection, result.ais
        rows.append({
            "image_id": prepared.image["id"], "frame_id": prepared.frame.frame_id,
            "site": prepared.frame.site, "seed": seed, "detector": run.detector,
            "ais_delay_s": run.ais_delay_s, "variant": run.variant, "category": result.category,
            "detection_id": detection.detection_id if detection else None,
            "true_box_id": box_key_by_detection[detection.detection_id] if detection else None,
            "detection_x_m": detection.x_m if detection else None,
            "detection_y_m": detection.y_m if detection else None,
            "detection_sigma_m": detection.sigma_m if detection else None,
            "mmsi": ais_position.mmsi if ais_position else None,
            "ais_x_m": ais_position.x_m if ais_position else None,
            "ais_y_m": ais_position.y_m if ais_position else None,
            "ais_sigma_m": ais_position.sigma_m if ais_position else None,
            "ais_age_s": ais_position.age_s if ais_position else None,
            "normalized_cost": result.normalized_cost, "note": result.note,
        })
    return rows


# --- Bucle principal ---------------------------------------------------------------------


def run_simulations(prepared_images: list[PreparedImage], seeds, ais_delays_s, variants,
                    results_path: Path) -> tuple[dict, list[dict]]:
    """Todas las semillas e imágenes: escribe ``resultados.csv`` fila a fila.

    Devuelve los recuentos sumados entre semillas por (detector, edad, variante,
    imagen), que es todo lo que necesita el bootstrap por imagen, y las filas por
    detección de la primera semilla. No guarda todas las filas en memoria (con
    100 semillas son unas 745.000).
    """
    first_vessel_id_by_image_id, n_observed_total = compute_first_vessel_id_by_image_id(
        prepared_images)
    summed_counts_by_key = {}
    detection_rows = []
    with open(results_path, "w", newline="", encoding="utf-8") as results_file:
        csv_writer = csv.writer(results_file)
        csv_writer.writerow(KEY_COLUMNS + COUNT_COLUMNS)
        for seed in seeds:
            # Identidades de los barcos de todas las fotos a la vez: número exacto global.
            ais_class_by_vessel_id, mmsi_by_vessel_id = assign_ais_identities(
                n_observed_total, SCENARIO_CONFIG, make_rng(IDENTITY_STREAM, seed))
            for prepared in prepared_images:
                image_id = prepared.image["id"]
                runs = run_image_seed(
                    prepared, seed=seed, first_vessel_id=first_vessel_id_by_image_id[image_id],
                    out_of_photo_first_vessel_id=n_observed_total,
                    ais_class_by_vessel_id=ais_class_by_vessel_id,
                    mmsi_by_vessel_id=mmsi_by_vessel_id, ais_delays_s=ais_delays_s,
                    variants=variants)
                for run in runs:
                    key_values = [image_id, prepared.frame.frame_id, prepared.frame.site, seed,
                                  run.detector, run.ais_delay_s, run.variant]
                    csv_writer.writerow(key_values
                                        + [run.counts[column] for column in COUNT_COLUMNS])
                    key = (run.detector, run.ais_delay_s, run.variant, image_id)
                    summed_counts = summed_counts_by_key.setdefault(
                        key, {column: 0 for column in COUNT_COLUMNS})
                    for column in COUNT_COLUMNS:
                        summed_counts[column] += run.counts[column]
                    if seed == seeds[0]:
                        detection_rows.extend(build_detection_rows(prepared, seed, run))
    return summed_counts_by_key, detection_rows


# --- Resúmenes ---------------------------------------------------------------------------


def select_site_image_ids(image_ids: list[int], site_by_image_id: dict[int, str],
                          site: str) -> list[int]:
    """Imágenes de un sitio (todas si es el total), en el orden recibido."""
    return [image_id for image_id in image_ids
            if site == TOTAL_LABEL or site_by_image_id[image_id] == site]


def collect_metric_counts(summed_counts_by_key: dict, arm: tuple, image_ids: list[int],
                          metric: str) -> tuple[list[int], list[int]]:
    """Numerador y denominador de una métrica en cada imagen de un brazo
    (detector, edad, variante), sumados entre semillas."""
    numerator_column, denominator_column = RATIO_METRICS[metric]
    counts_by_image = [summed_counts_by_key[(*arm, image_id)] for image_id in image_ids]
    return ([counts[numerator_column] for counts in counts_by_image],
            [counts[denominator_column] for counts in counts_by_image])


def summarize_ratio(numerators: list[int], totals: list[int], *, rng: np.random.Generator,
                    n_resamples: int) -> dict:
    """Proporción agregada (en %) y su intervalo bootstrap por imagen.

    Antes de remuestrear se quitan las imágenes sin ningún caso: no cambian la
    proporción (no suman nada arriba ni abajo), y un remuestreo hecho solo de
    ellas daría 0 / 0. Sin casos, todo None; con menos de 2 imágenes con casos
    no hay nada que remuestrear y el intervalo queda en None.
    """
    numerator_sum, total_sum = int(sum(numerators)), int(sum(totals))
    images_with_cases = [(numerator, total) for numerator, total in zip(numerators, totals)
                         if total > 0]
    row = {"n_images_with_cases": len(images_with_cases), "numerator": numerator_sum,
           "denominator": total_sum, "value_pct": None, "ci_low_pct": None,
           "ci_high_pct": None, "ci_width_pp": None}
    if total_sum == 0:
        return row
    row["value_pct"] = 100 * numerator_sum / total_sum
    if len(images_with_cases) >= 2:
        numerators_with_cases, totals_with_cases = zip(*images_with_cases)
        low, high = compute_frame_bootstrap_interval(numerators_with_cases, totals_with_cases,
                                                     rng=rng, n_resamples=n_resamples)
        row |= {"ci_low_pct": 100 * low, "ci_high_pct": 100 * high,
                "ci_width_pp": 100 * (high - low)}
    return row


def summarize_difference(numerators_a, totals_a, numerators_b, totals_b, *,
                         rng: np.random.Generator, n_resamples: int) -> dict:
    """Diferencia de proporciones A − B (en puntos porcentuales) y su intervalo
    bootstrap pareado por imagen; None si algún brazo no tiene casos.

    Como en ``summarize_ratio``, antes de remuestrear se quitan las imágenes sin
    casos en **ninguno** de los dos brazos; una con casos en un solo brazo se
    queda, porque cuenta en ese brazo.
    """
    images_with_cases = [image_counts for image_counts
                         in zip(numerators_a, totals_a, numerators_b, totals_b)
                         if image_counts[1] + image_counts[3] > 0]
    row = {"n_images_with_cases": len(images_with_cases), "value_a_pct": None,
           "value_b_pct": None, "difference_pp": None, "ci_low_pp": None, "ci_high_pp": None,
           "ci_width_pp": None, "is_significant": None}
    if sum(totals_a) == 0 or sum(totals_b) == 0:
        return row
    value_a, value_b = sum(numerators_a) / sum(totals_a), sum(numerators_b) / sum(totals_b)
    row |= {"value_a_pct": 100 * value_a, "value_b_pct": 100 * value_b,
            "difference_pp": 100 * (value_a - value_b)}
    if len(images_with_cases) >= 2:
        low, high = compute_paired_frame_bootstrap_difference(
            *zip(*images_with_cases), rng=rng, n_resamples=n_resamples)
        row |= {"ci_low_pp": 100 * low, "ci_high_pp": 100 * high,
                "ci_width_pp": 100 * (high - low),
                # El intervalo no incluye el 0 si está entero por encima o por debajo.
                "is_significant": low > 0 or high < 0}
    return row


def summarize(summed_counts_by_key: dict, site_by_image_id: dict[int, str], image_ids: list[int],
              detectors: list[str], ais_delays_s, variants, n_resamples: int) -> list[dict]:
    """Filas de ``resumen.csv``: por sitio, detector, edad y variante, cada métrica de
    ``RATIO_METRICS`` y las diferencias clase B − A (pareadas por imagen)."""
    group_keys = [(site, detector, ais_delay_s, variant) for site in SITE_LABELS
                  for detector in detectors for ais_delay_s in ais_delays_s
                  for variant in variants]
    summary_rows = []
    for group_index, (site, detector, ais_delay_s, variant) in enumerate(group_keys):
        site_image_ids = select_site_image_ids(image_ids, site_by_image_id, site)
        arm = (detector, ais_delay_s, variant)
        group_columns = {"site": site, "detector": detector, "ais_delay_s": ais_delay_s,
                         "variant": variant, "n_images": len(site_image_ids)}
        for metric_index, metric in enumerate(RATIO_METRICS):
            numerators, totals = collect_metric_counts(summed_counts_by_key, arm, site_image_ids,
                                                       metric)
            summary_rows.append(group_columns | {"metric": metric} | summarize_ratio(
                numerators, totals, n_resamples=n_resamples,
                rng=make_rng(BOOTSTRAP_STREAM, SUMMARY_TABLE_CODE, group_index, metric_index)))
        for difference_index, (metric, (metric_b, metric_a)) in enumerate(
                CLASS_DIFFERENCE_METRICS.items()):
            numerators_b, totals_b = collect_metric_counts(summed_counts_by_key, arm,
                                                           site_image_ids, metric_b)
            numerators_a, totals_a = collect_metric_counts(summed_counts_by_key, arm,
                                                           site_image_ids, metric_a)
            difference = summarize_difference(
                numerators_b, totals_b, numerators_a, totals_a, n_resamples=n_resamples,
                rng=make_rng(BOOTSTRAP_STREAM, SUMMARY_TABLE_CODE, group_index,
                             len(RATIO_METRICS) + difference_index))
            # En el resumen, el valor de una diferencia va en puntos porcentuales.
            summary_rows.append(group_columns | {
                "metric": metric, "n_images_with_cases": difference["n_images_with_cases"],
                "numerator": None, "denominator": None,
                "value_pct": difference["difference_pp"], "ci_low_pct": difference["ci_low_pp"],
                "ci_high_pct": difference["ci_high_pp"], "ci_width_pp": difference["ci_width_pp"]})
    return summary_rows


def compute_paired_differences(summed_counts_by_key: dict, site_by_image_id: dict[int, str],
                               image_ids: list[int], detectors: list[str], ais_delays_s,
                               variants, n_resamples: int) -> list[dict]:
    """Filas de ``diferencias_pareadas.csv``: las comparaciones entre detectores de
    ``DETECTOR_COMPARISONS`` cuyos dos detectores están en la ejecución (p. ej.,
    YOLO − perfecto), por edad, y última edad − primera (30 s − 0 s) por detector,
    en cada sitio y variante, para las métricas por barco (``PAIRED_METRICS``)."""
    detector_pairs = [(detector_a, detector_b) for detector_a, detector_b in DETECTOR_COMPARISONS
                      if detector_a in detectors and detector_b in detectors]
    comparisons = []  # (nombre, detector, edad, variante, brazo A, brazo B)
    for variant in variants:
        for detector_a, detector_b in detector_pairs:
            for ais_delay_s in ais_delays_s:
                comparisons.append((f"{detector_a}_minus_{detector_b}", None, ais_delay_s,
                                    variant, (detector_a, ais_delay_s, variant),
                                    (detector_b, ais_delay_s, variant)))
        if len(ais_delays_s) >= 2:
            for detector in detectors:
                comparisons.append((
                    f"delay_{ais_delays_s[-1]:g}_minus_{ais_delays_s[0]:g}", detector, None,
                    variant, (detector, ais_delays_s[-1], variant),
                    (detector, ais_delays_s[0], variant)))
    difference_rows = []
    keys = [(comparison, site, metric) for comparison in comparisons for site in SITE_LABELS
            for metric in PAIRED_METRICS]
    for key_index, (comparison, site, metric) in enumerate(keys):
        name, detector, ais_delay_s, variant, arm_a, arm_b = comparison
        site_image_ids = select_site_image_ids(image_ids, site_by_image_id, site)
        numerators_a, totals_a = collect_metric_counts(summed_counts_by_key, arm_a,
                                                       site_image_ids, metric)
        numerators_b, totals_b = collect_metric_counts(summed_counts_by_key, arm_b,
                                                       site_image_ids, metric)
        difference_rows.append({"comparison": name, "site": site, "detector": detector,
                                "ais_delay_s": ais_delay_s, "variant": variant,
                                "metric": metric} | summarize_difference(
            numerators_a, totals_a, numerators_b, totals_b, n_resamples=n_resamples,
            rng=make_rng(BOOTSTRAP_STREAM, DIFFERENCE_TABLE_CODE, key_index)))
    return difference_rows


def choose_example_image_id(detection_rows: list[dict], *, detector: str, ais_delay_s: float,
                            variant: str) -> int | None:
    """Imagen de la figura de ejemplo, con una regla fija.

    Entre las filas del detector, la edad y la variante dados, la imagen con más
    categorías distintas; a igualdad, primero el mar del Norte y después la de id
    menor. Así, si alguna tiene las cuatro, sale la primera del mar del Norte que
    las tiene. None si no hay filas.
    """
    categories_by_image_id = {}
    site_by_image_id = {}
    for row in detection_rows:
        if (row["detector"], row["ais_delay_s"], row["variant"]) != (detector, ais_delay_s,
                                                                      variant):
            continue
        categories_by_image_id.setdefault(row["image_id"], set()).add(row["category"])
        site_by_image_id[row["image_id"]] = row["site"]
    if not categories_by_image_id:
        return None
    return min(categories_by_image_id,
               key=lambda image_id: (-len(categories_by_image_id[image_id]),
                                     site_by_image_id[image_id] != NORTH_SEA_SITE, image_id))


# --- Salida ------------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict]) -> None:
    """Escribe las filas en un CSV (columnas = claves de la primera fila; None, vacío)."""
    georef_script.write_csv(path, rows)


def style_panel(panel) -> None:
    """Estilo común de los paneles (el de las figuras de los demás scripts)."""
    panel.grid(color=georef_script.GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)  # la rejilla, por detrás de los datos
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(georef_script.AXIS_COLOR)
    panel.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=8)


def save_figure(figure: Figure, path_without_suffix: Path) -> list[Path]:
    """Guarda la figura en PNG y PDF y devuelve las dos rutas."""
    paths = [path_without_suffix.with_suffix(".png"), path_without_suffix.with_suffix(".pdf")]
    figure.savefig(paths[0], dpi=PNG_DPI)
    figure.savefig(paths[1])
    return paths


def find_summary_row(summary_rows: list[dict], site: str, detector: str, ais_delay_s: float,
                     variant: str, metric: str) -> dict:
    """La fila del resumen de un grupo y una métrica."""
    return next(row for row in summary_rows
                if (row["site"], row["detector"], row["ais_delay_s"], row["variant"],
                    row["metric"]) == (site, detector, ais_delay_s, variant, metric))


def draw_group_figure(summary_rows: list[dict], detectors, ais_delays_s,
                      path_without_suffix: Path) -> list[Path]:
    """Barras apiladas de los tres grupos del operador (% de las detecciones) por sitio,
    detector y edad, en la variante principal; encima, el % de falsos positivos."""
    # Tamaños, grosores, separaciones y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien en la memoria; no afectan a los datos.
    sites = SITE_LABELS[:2]
    bar_keys = [(detector, ais_delay_s) for detector in detectors for ais_delay_s in ais_delays_s]
    # Más ancha con más barras: 9 pulgadas hasta 4 barras por sitio y 1 más por cada barra.
    figure = Figure(figsize=(9.0 + max(0, len(bar_keys) - 4), 4.2))
    panels = figure.subplots(1, len(sites), sharey=True)
    for panel, site in zip(panels, sites):
        for bar_index, (detector, ais_delay_s) in enumerate(bar_keys):
            bottom_pct = 0.0
            for group, style in GROUP_STYLE.items():
                value_pct = find_summary_row(summary_rows, site, detector, ais_delay_s,
                                             MAIN_VARIANT, group)["value_pct"] or 0.0
                panel.bar(bar_index, value_pct, bottom=bottom_pct, color=style["color"],
                          width=0.7, label=style["label"] if bar_index == 0 else None)
                bottom_pct += value_pct
            false_positive_pct = find_summary_row(
                summary_rows, site, detector, ais_delay_s, MAIN_VARIANT,
                DETECTOR_FALSE_POSITIVE)["value_pct"] or 0.0
            panel.text(bar_index, 101, f"FP {false_positive_pct:.0f} %".replace(".", ","),
                       ha="center", fontsize=7, color=SECONDARY_TEXT_COLOR)
        panel.set_xticks(range(len(bar_keys)),
                         [f"{DETECTOR_LABEL.get(detector, detector)}\n{ais_delay_s:g} s"
                          for detector, ais_delay_s in bar_keys], fontsize=8)
        panel.set_title(SITE_TITLE[site], fontsize=10, color=TEXT_COLOR)
        panel.set_ylim(0, 108)
        style_panel(panel)
    panels[0].set_ylabel("% de las detecciones", color=SECONDARY_TEXT_COLOR)
    # Leyenda debajo de los paneles, para que no tape las barras.
    figure.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncol=3,
                  frameon=False, fontsize=8)
    figure.suptitle("Experimento 2: grupos del operador (con barcos de fuera de la foto)",
                    fontsize=11, color=TEXT_COLOR)
    figure.text(0.01, 0.01, "FP: falsos positivos del detector, incluidos en su grupo.",
                fontsize=7, color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.08, 1, 0.95))
    return save_figure(figure, path_without_suffix)


def draw_interval_figure(summary_rows: list[dict], metrics_and_titles, detectors, ais_delays_s,
                         title: str, path_without_suffix: Path) -> list[Path]:
    """Un panel por métrica: valor e intervalo del 95 % por sitio, detector y edad
    (variante principal)."""
    # Tamaños, separaciones y posiciones elegidos a ojo (decisión nuestra) para que
    # la figura se lea bien en la memoria; no afectan a los datos.
    sites = SITE_LABELS[:2]
    figure = Figure(figsize=(3.2 * len(metrics_and_titles), 3.8))
    panels = np.atleast_1d(figure.subplots(1, len(metrics_and_titles), sharey=True))
    point_keys = [(detector, ais_delay_s) for detector in detectors for ais_delay_s in ais_delays_s]
    for panel, (metric, panel_title) in zip(panels, metrics_and_titles):
        for site_index, site in enumerate(sites):
            for point_index, (detector, ais_delay_s) in enumerate(point_keys):
                row = find_summary_row(summary_rows, site, detector, ais_delay_s, MAIN_VARIANT,
                                       metric)
                if row["value_pct"] is None:
                    continue
                # Los puntos de un sitio ocupan como mucho 0,8 de la distancia entre sitios.
                point_spacing = min(0.15, 0.8 / len(point_keys))
                horizontal_position = site_index + point_spacing * (
                    point_index - (len(point_keys) - 1) / 2)
                # Sin intervalo (menos de 2 imágenes), barra de longitud 0.
                has_interval = row["ci_low_pct"] is not None
                error_low = row["value_pct"] - row["ci_low_pct"] if has_interval else 0.0
                error_high = row["ci_high_pct"] - row["value_pct"] if has_interval else 0.0
                panel.errorbar(horizontal_position, row["value_pct"],
                               yerr=[[error_low], [error_high]],
                               color=DETECTOR_COLOR.get(detector, TEXT_COLOR),
                               marker=DELAY_MARKER.get(ais_delay_s, "o"), markersize=5,
                               capsize=2, linewidth=1,
                               label=(f"{DETECTOR_LABEL.get(detector, detector)}, "
                                      f"{ais_delay_s:g} s" if site_index == 0 else None))
        panel.set_xticks(range(len(sites)), [SITE_TITLE[site] for site in sites])
        panel.set_title(panel_title, fontsize=9, color=TEXT_COLOR)
        panel.set_ylim(0, 100)
        style_panel(panel)
    panels[0].set_ylabel("%", color=SECONDARY_TEXT_COLOR)
    # Leyenda debajo de los paneles (para que no tape los puntos) y, debajo de
    # ella, la nota (para que no se monten en las figuras estrechas).
    # Con más de 4 puntos por sitio, la leyenda va en dos filas (4 columnas como mucho).
    legend_columns = min(len(point_keys), 4)
    legend_rows = -(-len(point_keys) // legend_columns)  # división redondeando hacia arriba
    figure.legend(*panels[0].get_legend_handles_labels(), loc="lower center",
                  bbox_to_anchor=(0.5, 0.05), ncol=legend_columns, frameon=False, fontsize=7)
    figure.suptitle(title, fontsize=10, color=TEXT_COLOR)
    figure.text(0.01, 0.01, "Barras: intervalo del 95 % (bootstrap por imagen).", fontsize=7,
                color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.08 + 0.06 * legend_rows, 1, 0.93))
    return save_figure(figure, path_without_suffix)


def draw_example_figure(prepared: PreparedImage, run: ImageRun, images_dir: Path,
                        path_without_suffix: Path) -> list[Path]:
    """Figura de ejemplo (la pidió el director): la foto con las cajas coloreadas por
    categoría y los «AIS sin detección» en su píxel, y la vista en planta con la
    huella, las detecciones, los AIS y sus círculos de σ.

    Si la foto no está en ``images_dir``, el panel de la foto se dibuja sin fondo.
    """
    # Tamaños, grosores, transparencias y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien en la memoria; no afectan a los datos.
    image = prepared.image
    image_width_px, image_height_px = image["width"], image["height"]
    true_pose = build_true_pose(prepared.frame)
    figure = Figure(figsize=(13.0, 5.2))
    photo_panel, plan_panel = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.6, 1]})

    # Panel 1: la foto.
    image_path = images_dir / image["file_name"]
    if image_path.exists():
        with Image.open(image_path) as original_image:
            background = original_image.convert("RGB")
        background.thumbnail((MAX_BACKGROUND_SIDE_PX, MAX_BACKGROUND_SIDE_PX))
        # extent: el fondo reducido ocupa las coordenadas de la imagen original.
        photo_panel.imshow(background, extent=(0, image_width_px, image_height_px, 0))
    else:
        photo_panel.text(image_width_px / 2, image_height_px / 2, "(foto no disponible)",
                         ha="center", color=SECONDARY_TEXT_COLOR)
    category_by_detection_id = {result.detection.detection_id: result.category
                                for result in run.results if result.detection is not None}
    for box in prepared.boxes_by_detector[run.detector]:
        category = category_by_detection_id.get(box.detection_id)
        photo_panel.add_patch(Rectangle(
            (box.left_px, box.top_px), box.right_px - box.left_px, box.bottom_px - box.top_px,
            fill=False, linewidth=1.6,
            edgecolor=CATEGORY_STYLE[category]["color"] if category else NEUTRAL_COLOR,
            linestyle="-" if category else "--"))
    for result in run.results:
        if result.category != "ais_sin_deteccion":
            continue
        pixel = project_water_point_to_pixel(result.ais.x_m, result.ais.y_m, true_pose,
                                             image_width_px=image_width_px,
                                             image_height_px=image_height_px)
        if pixel is not None:
            photo_panel.plot(*pixel, marker="x", markersize=10, markeredgewidth=2,
                             color=CATEGORY_STYLE["ais_sin_deteccion"]["color"])
    photo_panel.set_xlim(0, image_width_px)
    photo_panel.set_ylim(image_height_px, 0)
    photo_panel.axis("off")
    photo_panel.set_title(f"{image['file_name']} ({SITE_TITLE[prepared.frame.site]}), "
                          f"detector {run.detector}, retraso {run.ais_delay_s:g} s",
                          fontsize=9, color=TEXT_COLOR)

    # Panel 2: vista en planta (este, norte) con el UAS en el origen.
    plan_panel.add_patch(PolygonPatch(prepared.footprint.vertices_m, closed=True, fill=False,
                                      edgecolor=NEUTRAL_COLOR, linewidth=1.2))
    plan_panel.plot(0, 0, marker="^", color=TEXT_COLOR, markersize=7)
    for result in run.results:
        style = CATEGORY_STYLE[result.category]
        if result.detection is not None:
            detection = result.detection
            plan_panel.add_patch(Circle((detection.x_m, detection.y_m), detection.sigma_m,
                                        fill=False, edgecolor=style["color"], linewidth=0.8))
            plan_panel.plot(detection.x_m, detection.y_m, marker="o", color=style["color"],
                            markersize=5)
        if result.ais is not None:
            ais_position = result.ais
            plan_panel.add_patch(Circle((ais_position.x_m, ais_position.y_m),
                                        ais_position.sigma_m, fill=False, linestyle=":",
                                        edgecolor=style["color"], linewidth=0.8))
            plan_panel.plot(ais_position.x_m, ais_position.y_m, marker="s", markersize=5,
                            markerfacecolor="none", markeredgecolor=style["color"])
        if result.detection is not None and result.ais is not None:
            plan_panel.plot([result.detection.x_m, result.ais.x_m],
                            [result.detection.y_m, result.ais.y_m], color=style["color"],
                            linewidth=0.8)
    vertices_m = np.array(prepared.footprint.vertices_m)
    margin_m = BAND_WIDTH_M
    plan_panel.set_xlim(vertices_m[:, 0].min() - margin_m, vertices_m[:, 0].max() + margin_m)
    plan_panel.set_ylim(vertices_m[:, 1].min() - margin_m, vertices_m[:, 1].max() + margin_m)
    plan_panel.set_aspect("equal")
    plan_panel.set_xlabel("Este (m)", color=SECONDARY_TEXT_COLOR)
    plan_panel.set_ylabel("Norte (m)", color=SECONDARY_TEXT_COLOR)
    style_panel(plan_panel)
    plan_panel.set_title("Vista en planta: huella, detecciones (●) y AIS (□) con su σ",
                         fontsize=9, color=TEXT_COLOR)

    legend_handles = [Line2D([], [], color=style["color"], linewidth=2, label=style["label"])
                      for style in CATEGORY_STYLE.values()]
    legend_handles.append(Line2D([], [], color=NEUTRAL_COLOR, linestyle="--",
                                 label="Caja no situada por georef"))
    figure.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.07, 1, 0.96))
    return save_figure(figure, path_without_suffix)


def build_parameters(prepared_images: list[PreparedImage], seeds, ais_delays_s, variants,
                     detectors, timing_s: dict) -> dict:
    """Contenido de ``parametros.json``: lo necesario para reproducir y describir la
    ejecución, con los recuentos de barcos y los tiempos."""
    n_observed_total = sum(len(prepared.observed_vessels) for prepared in prepared_images)
    n_without_ais = round(n_observed_total * SCENARIO_CONFIG.fraction_without_ais)
    n_class_b = round((n_observed_total - n_without_ais) * SCENARIO_CONFIG.fraction_class_b)
    return {
        "experiment_seed": EXPERIMENT_SEED,
        "seeds": [seeds[0], seeds[-1]] if seeds else [],
        "n_seeds": len(seeds),
        "ais_delays_s": list(ais_delays_s),
        "variants": list(variants),
        "detectors": [detector.name for detector in detectors],
        "min_confidence": MIN_CONFIDENCE,
        "min_confidence_note": ("valor por defecto de Ultralytics; medido en las 616 imágenes de "
                                "validación que no entran en el híbrido (precisión 0,90)"),
        "predictions_path_by_detector": {
            detector.name: str(PREDICTIONS_PATH_BY_DETECTOR[detector.name])
            for detector in detectors if detector.name in PREDICTIONS_PATH_BY_DETECTOR},
        "band_width_m": BAND_WIDTH_M,
        "n_bootstrap_resamples": N_BOOTSTRAP_RESAMPLES,
        "n_images_by_site": {site: sum(1 for prepared in prepared_images
                                       if prepared.frame.site == site)
                             for site in SITE_LABELS[:2]},
        "n_observed_vessels": n_observed_total,
        "n_observable_vessels": sum(len(prepared.observable_keys)
                                    for prepared in prepared_images),
        "n_above_horizon_boxes": sum(prepared.n_above_horizon for prepared in prepared_images),
        "n_without_covariance_boxes": sum(prepared.n_without_covariance
                                          for prepared in prepared_images),
        "identities_per_seed": {"without_ais": n_without_ais,
                                "class_a": n_observed_total - n_without_ais - n_class_b,
                                "class_b": n_class_b},
        "limitations": [
            "la covarianza de las cajas no fiables sale solo de las muestras aceptadas del "
            "Monte Carlo: probablemente se queda corta",
            "el umbral de confianza se midió con las 616 imágenes que no entran en el híbrido",
        ],
        "scenario_config": dataclasses.asdict(SCENARIO_CONFIG),
        "ais_config": dataclasses.asdict(AIS_CONFIG),
        "correlation_config": dataclasses.asdict(CORRELATION_CONFIG),
        "timing_s": timing_s,
    }


def run_experiment(coco: dict, predictions_by_image_id_by_detector: dict[str, dict],
                   output_dir: Path, seeds, *, ais_delays_s=AIS_DELAYS_S, variants=VARIANTS,
                   images_dir: Path = IMAGES_DIR, example_image_id: int | None = None,
                   n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> dict:
    """Ejecuta el experimento 2 y escribe todas las salidas en ``output_dir``.

    ``predictions_by_image_id_by_detector``: las predicciones guardadas de cada
    detector real, en el orden en que entran (el perfecto se añade siempre el
    primero). Las imágenes se procesan por id creciente, así que el resultado no
    depende del orden del JSON. Devuelve las rutas escritas (``path_by_output``),
    las filas del resumen y de las diferencias, la imagen de ejemplo y los tiempos.
    """
    start_s = time.perf_counter()
    detectors = build_detectors(predictions_by_image_id_by_detector)
    detector_names = [detector.name for detector in detectors]
    usable_images, _ = select_usable_images(coco["images"])
    usable_images = sorted(usable_images, key=lambda image: image["id"])
    prepared_images = [prepare_image(coco, image, detectors) for image in usable_images]
    preparation_end_s = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    path_by_output = {"resultados": output_dir / "resultados.csv"}
    summed_counts_by_key, detection_rows = run_simulations(
        prepared_images, seeds, ais_delays_s, variants, path_by_output["resultados"])
    simulation_end_s = time.perf_counter()

    image_ids = [prepared.image["id"] for prepared in prepared_images]
    site_by_image_id = {prepared.image["id"]: prepared.frame.site for prepared in prepared_images}
    summary_rows = summarize(summed_counts_by_key, site_by_image_id, image_ids, detector_names,
                             ais_delays_s, variants, n_resamples)
    difference_rows = compute_paired_differences(summed_counts_by_key, site_by_image_id,
                                                 image_ids, detector_names, ais_delays_s,
                                                 variants, n_resamples)
    summary_end_s = time.perf_counter()

    path_by_output["detecciones"] = output_dir / f"detecciones_semilla{seeds[0]}.csv"
    path_by_output["resumen"] = output_dir / "resumen.csv"
    path_by_output["diferencias"] = output_dir / "diferencias_pareadas.csv"
    write_csv(path_by_output["detecciones"], detection_rows)
    write_csv(path_by_output["resumen"], summary_rows)
    write_csv(path_by_output["diferencias"], difference_rows)

    figure_paths = draw_group_figure(summary_rows, detector_names, ais_delays_s,
                                     output_dir / "figura_grupos")
    figure_paths += draw_interval_figure(
        summary_rows, (("vessel_compatible_right", "Acierto (barcos con AIS)"),
                       ("vessel_pair_right", "Pareja correcta (barcos con AIS)"),
                       ("vessel_no_ais_right", "Discrepancia correcta (barcos sin AIS)")),
        detector_names, ais_delays_s, "Experimento 2: resultado por barco anotado observable",
        output_dir / "figura_por_barco")
    figure_paths += draw_interval_figure(
        summary_rows, (("ais_without_detection_precision", "Precisión"),
                       ("ais_without_detection_recall", "Exhaustividad")),
        detector_names, ais_delays_s, "Experimento 2: «AIS sin detección»",
        output_dir / "figura_ais_sin_deteccion")
    # Figuras de ejemplo: una por detector real (todos menos el perfecto), con la
    # misma foto para poder compararlas (decisión del autor, 14/12), sin retraso,
    # variante principal y primera semilla. La foto, con la regla fija aplicada al
    # primer detector real (YOLO) o la que se pida. La de YOLO conserva el nombre
    # figura_ejemplo_foto; las demás llevan el nombre del detector detrás.
    example_detectors = detector_names[1:]
    if example_image_id is None and example_detectors:
        example_image_id = choose_example_image_id(detection_rows, detector=example_detectors[0],
                                                   ais_delay_s=ais_delays_s[0],
                                                   variant=variants[0])
    if example_image_id is not None:
        prepared_by_image_id = {prepared.image["id"]: prepared for prepared in prepared_images}
        first_vessel_id_by_image_id, n_observed_total = compute_first_vessel_id_by_image_id(
            prepared_images)
        ais_class_by_vessel_id, mmsi_by_vessel_id = assign_ais_identities(
            n_observed_total, SCENARIO_CONFIG, make_rng(IDENTITY_STREAM, seeds[0]))
        example_runs = run_image_seed(
            prepared_by_image_id[example_image_id], seed=seeds[0],
            first_vessel_id=first_vessel_id_by_image_id[example_image_id],
            out_of_photo_first_vessel_id=n_observed_total,
            ais_class_by_vessel_id=ais_class_by_vessel_id, mmsi_by_vessel_id=mmsi_by_vessel_id,
            ais_delays_s=ais_delays_s[:1], variants=variants[:1])
        for detector_index, example_detector in enumerate(example_detectors):
            example_run = next(run for run in example_runs if run.detector == example_detector)
            figure_name = ("figura_ejemplo_foto" if detector_index == 0
                           else f"figura_ejemplo_foto_{example_detector}")
            figure_paths += draw_example_figure(prepared_by_image_id[example_image_id],
                                                example_run, images_dir, output_dir / figure_name)
    end_s = time.perf_counter()

    n_image_seeds = len(prepared_images) * len(seeds)
    timing_s = {
        "preparation": preparation_end_s - start_s,
        "simulation": simulation_end_s - preparation_end_s,
        "simulation_per_image_seed_ms": (1000 * (simulation_end_s - preparation_end_s)
                                         / n_image_seeds if n_image_seeds else None),
        "summaries": summary_end_s - simulation_end_s,
        "outputs_and_figures": end_s - summary_end_s,
        "total": end_s - start_s,
    }
    path_by_output["parametros"] = output_dir / "parametros.json"
    with open(path_by_output["parametros"], "w", encoding="utf-8") as parameters_file:
        # default=str: la fecha de ScenarioConfig se escribe como texto.
        json.dump(build_parameters(prepared_images, seeds, ais_delays_s, variants, detectors,
                                   timing_s), parameters_file, ensure_ascii=False, indent=2,
                  default=str)
    for path in figure_paths:
        path_by_output[path.name] = path
    return {"path_by_output": path_by_output, "summary_rows": summary_rows,
            "difference_rows": difference_rows, "example_image_id": example_image_id,
            "timing_s": timing_s}


def format_interval(row: dict, value_column: str, low_column: str, high_column: str) -> str:
    """Valor e intervalo como texto, p. ej. «71,2 % [68,0; 74,1]»."""
    if row[value_column] is None:
        return "sin casos"
    text = f"{row[value_column]:.1f}"
    if row[low_column] is not None:
        text += f" [{row[low_column]:.1f}; {row[high_column]:.1f}]"
    return text.replace(".", ",")


def main() -> None:
    """Ejecuta el experimento 2 con los parámetros del principio (o los de la línea de
    órdenes) e imprime las métricas principales."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--n-seeds", type=int, default=len(SEEDS))
    argument_parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    argument_parser.add_argument("--example-image-id", type=int, default=None)
    arguments = argument_parser.parse_args()

    predictions_by_image_id_by_detector = {
        detector_name: load_stored_predictions(predictions_path)
        for detector_name, predictions_path in PREDICTIONS_PATH_BY_DETECTOR.items()}
    result = run_experiment(georef_script.load_annotations(georef_script.ANNOTATIONS_PATH),
                            predictions_by_image_id_by_detector, arguments.output_dir,
                            tuple(range(arguments.n_seeds)),
                            example_image_id=arguments.example_image_id)
    for row in result["summary_rows"]:
        if row["variant"] == MAIN_VARIANT and row["metric"].startswith("vessel_"):
            interval_text = format_interval(row, "value_pct", "ci_low_pct", "ci_high_pct")
            print(f"{row['site']:15} {row['detector']:14} {row['ais_delay_s']:4g} s "
                  f"{row['metric']:42} {interval_text}")
    print(f"Imagen de ejemplo: {result['example_image_id']}")
    for name, seconds in result["timing_s"].items():
        print(f"Tiempo {name}: {seconds:.2f}" if seconds is not None else f"Tiempo {name}: -")
    for path in result["path_by_output"].values():
        print(f"Escrito: {path}")


if __name__ == "__main__":
    main()
