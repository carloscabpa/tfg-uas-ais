# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Georreferenciación de las anotaciones de SeaDronesSee (validación).

Sitúa en el plano local cada caja de embarcación (``boat`` + ``jetski``) de las
imágenes utilizables y mide su incertidumbre por Monte Carlo (D21).

Diseño:

- Lectura con el adaptador (``ingest/seadronessee.py``): filtros de D23,
  telemetría como ``FrameMeta`` (con el lugar y su σ de altura) y cajas.
- ``georeference_frame`` a cada imagen, con un ``rng`` propio por imagen
  (``default_rng([SEED, id de la imagen])``): el resultado de una imagen no
  cambia si se quitan o reordenan otras. Solo esta llamada se cronometra; antes
  se hace una ejecución de calentamiento con la primera imagen, que se descarta.
- La σ menor y la fracción de muestras rechazadas de cada caja salen de la
  estimación completa que guarda ``GeoreferencedFrame``.
- Resultado principal: mar del Norte; el lago, como complemento (decisión del
  autor). Los dos salen de la misma ejecución, separados por sitio.

Salidas (en ``runs/georef_seadronessee/``, carpeta no versionada):

- ``detecciones.csv``: una fila por caja, con su estado (situada, descartada
  por el ángulo mínimo o no fiable).
- ``imagenes.csv``: una fila por imagen, con el área de la huella y las cajas
  por estado.
- ``resumen.csv``: por sitio y en total, cajas por estado, mediana y
  percentil 90 de σ y de la distancia (cajas situadas), imágenes sin huella y
  tiempos.
- ``figura_sigma_distancia`` (PNG y PDF): σ frente a la distancia al punto
  bajo el UAS, por sitio.

Uso (desde la raíz del repo): uv run --no-sync python scripts/georreferenciar_seadronessee.py
"""

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
# Figure (y no pyplot): crea la figura sin ventana ni sistema gráfico; solo
# se guarda en ficheros.
from matplotlib.figure import Figure
from shapely.geometry import Polygon

from tfg_uas_ais.detection.coco_eval import SEADRONESSEE_VESSEL_CATEGORY_IDS
from tfg_uas_ais.georef.frame import GeoreferencedFrame, georeference_frame
from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig
from tfg_uas_ais.georef.uncertainty import GeorefErrorConfig
from tfg_uas_ais.ingest.seadronessee import (
    LAKE_CONSTANCE_SITE,
    NORTH_SEA_SITE,
    build_annotation_detection_id,
    parse_frame_meta,
    read_vessel_boxes,
    select_usable_images,
)

# --- Parámetros ----------------------------------------------------------------------

# Semilla del Monte Carlo. Cualquier valor fijo vale: es la que da los números
# de la memoria. No se usa para calibrar ningún parámetro, así que no choca con
# la regla de semillas de calibración distintas de las de evaluación.
SEED = 20261213
ANNOTATIONS_PATH = Path("data/SeaDronesSee_v2/Compressed Version/annotations/instances_val.json")
OUTPUT_DIR = Path("runs/georef_seadronessee")
# Configuraciones por defecto de georef/ (cámara del Mavic calibrada, ángulo
# mínimo 5°, errores del Monte Carlo con 1.000 muestras); la σ de altura de
# cada imagen la pone el adaptador según el lugar.
CAMERA = CameraConfig()
GEOREF_CONFIG = GeorefConfig()
ERROR_CONFIG = GeorefErrorConfig()

# Estados de una caja (los valores quedan en español en los CSV).
STATUS_SITUATED = "situada"
STATUS_REJECTED_MIN_ANGLE = "descartada_angulo_minimo"
STATUS_UNRELIABLE = "no_fiable"
STATUSES = (STATUS_SITUATED, STATUS_REJECTED_MIN_ANGLE, STATUS_UNRELIABLE)
# Prefijo de las columnas de cada estado en imagenes.csv y resumen.csv.
COLUMN_BY_STATUS = {STATUS_SITUATED: "situated", STATUS_REJECTED_MIN_ANGLE: "rejected_min_angle",
                    STATUS_UNRELIABLE: "unreliable"}
# Orden de los sitios: primero el resultado principal (decisión del autor).
SITES = (NORTH_SEA_SITE, LAKE_CONSTANCE_SITE)
TOTAL_LABEL = "total"
# Percentil alto del resumen: el valor que no supera el 90 % de las cajas
# (decisión nuestra: describe la cola sin depender de un solo caso extremo).
HIGH_PERCENTILE = 90

# Colores de la paleta Okabe-Ito (Okabe e Ito, 2008), diseñada para que la
# distingan también las personas con daltonismo: azul #0072B2 para el mar del
# Norte y bermellón #D55E00 para el lago, como los dos modos del experimento 1.
# Cada sitio tiene además su propio marcador, por si se imprime en blanco y negro.
SITE_STYLE = {
    NORTH_SEA_SITE: {"color": "#0072B2", "marker": "o", "label": "Mar del Norte"},
    LAKE_CONSTANCE_SITE: {"color": "#D55E00", "marker": "s", "label": "Lago de Constanza"},
}
# Grises elegidos por nosotros para que los datos destaquen (los del experimento 1).
TEXT_COLOR = "#0b0b0b"
SECONDARY_TEXT_COLOR = "#52514e"
AXIS_COLOR = "#c3c2b7"
GRID_COLOR = "#e1e0d9"
# Puntos por pulgada de la imagen PNG: nitidez suficiente en pantalla; la
# memoria usa el PDF.
PNG_DPI = 200


# --- Lectura -----------------------------------------------------------------------------


def load_annotations(path: Path) -> dict:
    """Lee el JSON de anotaciones; si no existe, se detiene diciendo qué falta."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encuentra {path}. Descarga SeaDronesSee (Object Detection v2) y deja "
            "las anotaciones en esa ruta (ver «Datos» en CLAUDE.md).")
    with open(path, encoding="utf-8") as annotations_file:
        return json.load(annotations_file)


def build_category_by_detection_id(coco: dict, image: dict) -> dict[str, str]:
    """Categoría (``boat`` o ``jetski``) de cada caja de embarcación de una imagen."""
    return {
        build_annotation_detection_id(image, annotation):
            SEADRONESSEE_VESSEL_CATEGORY_IDS[annotation["category_id"]]
        for annotation in coco["annotations"]
        if annotation["image_id"] == image["id"]
        and annotation["category_id"] in SEADRONESSEE_VESSEL_CATEGORY_IDS
    }


# --- Cálculo -----------------------------------------------------------------------------


def make_frame_rng(seed: int, image_id: int) -> np.random.Generator:
    """Generador de números aleatorios propio de una imagen (semilla + id de la imagen)."""
    return np.random.default_rng([seed, image_id])


def decide_status(georeferenced_frame: GeoreferencedFrame, detection_id: str) -> str:
    """Estado de una caja según el grupo en que la dejó ``georeference_frame``."""
    if detection_id in georeferenced_frame.rejected_by_min_angle_ids:
        return STATUS_REJECTED_MIN_ANGLE
    if detection_id in georeferenced_frame.unreliable_ids:
        return STATUS_UNRELIABLE
    return STATUS_SITUATED


def build_detection_rows(georeferenced_frame: GeoreferencedFrame, boxes,
                         category_by_detection_id: dict[str, str]) -> list[dict]:
    """Filas de ``detecciones.csv`` de una imagen, en el orden de las cajas.

    Los datos de cada caja salen de su estimación completa
    (``estimate_by_detection_id``). Las cajas descartadas por el ángulo mínimo
    no tienen estimación, así que tampoco posición ni σ (None). Las no fiables
    tienen la posición nominal; sus σ pueden ser NaN si no quedó nube que medir.
    """
    frame = georeferenced_frame.frame
    rows = []
    for box in boxes:
        estimate = georeferenced_frame.estimate_by_detection_id.get(box.detection_id)
        has_position = estimate is not None
        rows.append({
            "frame_id": frame.frame_id,
            "site": frame.site,
            "category": category_by_detection_id[box.detection_id],
            "detection_id": box.detection_id,
            "status": decide_status(georeferenced_frame, box.detection_id),
            "x_m": estimate.x_m if has_position else None,
            "y_m": estimate.y_m if has_position else None,
            # Distancia al punto del agua bajo el UAS (el origen del plano local).
            "distance_m": math.hypot(estimate.x_m, estimate.y_m) if has_position else None,
            "sigma_m": estimate.sigma_m if has_position else None,
            "minor_sigma_m": estimate.minor_sigma_m if has_position else None,
            "rejected_fraction": estimate.rejected_fraction if has_position else None,
            "camera_height_m": frame.camera_height_m,
            "pitch_below_horizon_deg": frame.pitch_below_horizon_deg,
        })
    return rows


def build_image_row(georeferenced_frame, detection_rows, georef_time_s: float) -> dict:
    """Fila de ``imagenes.csv``: telemetría, área de la huella y cajas por estado."""
    frame = georeferenced_frame.frame
    footprint = georeferenced_frame.footprint
    row = {
        "frame_id": frame.frame_id,
        "site": frame.site,
        "camera_height_m": frame.camera_height_m,
        "pitch_below_horizon_deg": frame.pitch_below_horizon_deg,
        "footprint_area_m2": None if footprint is None else Polygon(footprint.vertices_m).area,
        "n_boxes": len(detection_rows),
    }
    for status in STATUSES:
        row[f"n_{COLUMN_BY_STATUS[status]}"] = sum(
            1 for detection_row in detection_rows if detection_row["status"] == status)
    row["georef_time_s"] = georef_time_s
    return row


def compute_percentage(count: int, total: int) -> float | None:
    """Porcentaje de ``count`` sobre ``total``; None si no hay total."""
    return 100 * count / total if total else None


def compute_percentile(values: list[float], percentile: float) -> float | None:
    """Percentil de una lista (interpolación lineal de NumPy); None si está vacía."""
    return float(np.percentile(values, percentile)) if values else None


def summarize(detection_rows: list[dict], image_rows: list[dict]) -> list[dict]:
    """Filas de ``resumen.csv``: una por sitio (en el orden de ``SITES``) y el total.

    σ y distancia se resumen solo con las cajas situadas: son las que entran
    en la correlación.
    """
    summary_rows = []
    for site in (*SITES, TOTAL_LABEL):
        site_detection_rows = [row for row in detection_rows
                               if site == TOTAL_LABEL or row["site"] == site]
        site_image_rows = [row for row in image_rows if site == TOTAL_LABEL or row["site"] == site]
        n_boxes = len(site_detection_rows)
        situated_rows = [row for row in site_detection_rows if row["status"] == STATUS_SITUATED]
        sigmas_m = [row["sigma_m"] for row in situated_rows]
        distances_m = [row["distance_m"] for row in situated_rows]
        georef_time_s = sum(row["georef_time_s"] for row in site_image_rows)
        summary_row = {"site": site, "n_images": len(site_image_rows),
                       "n_images_without_footprint": sum(
                           1 for row in site_image_rows if row["footprint_area_m2"] is None),
                       "n_boxes": n_boxes}
        for status in STATUSES:
            count = sum(1 for row in site_detection_rows if row["status"] == status)
            summary_row[f"n_{COLUMN_BY_STATUS[status]}"] = count
            summary_row[f"pct_{COLUMN_BY_STATUS[status]}"] = compute_percentage(count, n_boxes)
        summary_row.update({
            "sigma_median_m": compute_percentile(sigmas_m, 50),
            f"sigma_p{HIGH_PERCENTILE}_m": compute_percentile(sigmas_m, HIGH_PERCENTILE),
            "distance_median_m": compute_percentile(distances_m, 50),
            f"distance_p{HIGH_PERCENTILE}_m": compute_percentile(distances_m, HIGH_PERCENTILE),
            # Tiempo de georeference_frame (Monte Carlo de las cajas + huella) entre
            # el número de cajas, en milisegundos.
            "mean_time_per_box_ms": 1000 * georef_time_s / n_boxes if n_boxes else None,
            "total_time_s": georef_time_s,
        })
        summary_rows.append(summary_row)
    return summary_rows


# --- Salida ------------------------------------------------------------------------------


def format_cell(value):
    """Valor tal como se escribe en el CSV: vacío si es None o NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return value


def format_thousands(number: int) -> str:
    """Entero con punto de millares, como se escribe en español (1000 → «1.000»)."""
    return f"{number:,}".replace(",", ".")


def write_csv(path: Path, rows: list[dict]) -> None:
    """Escribe las filas en un CSV; las columnas son las claves de la primera fila."""
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: format_cell(value) for key, value in row.items()} for row in rows)


def draw_figure(detection_rows: list[dict], path_without_suffix: Path) -> None:
    """Dibuja σ frente a la distancia al punto bajo el UAS (cajas situadas), por sitio,
    y la guarda en PNG y PDF."""
    # Tamaños, grosores, transparencia, tamaños de letra y posiciones elegidos a
    # ojo (decisión nuestra) para que la figura se lea bien en la memoria; no
    # afectan a los datos.
    figure = Figure(figsize=(7.5, 5.0))  # pulgadas
    panel = figure.subplots()
    for site in SITES:
        site_rows = [row for row in detection_rows
                     if row["site"] == site and row["status"] == STATUS_SITUATED]
        style = SITE_STYLE[site]
        panel.scatter([row["distance_m"] for row in site_rows],
                      [row["sigma_m"] for row in site_rows],
                      color=style["color"], marker=style["marker"], s=14, alpha=0.6,
                      linewidths=0, label=f"{style['label']} ({len(site_rows)} cajas)")
    panel.set_xlabel("Distancia al punto del agua bajo el UAS (m)", color=SECONDARY_TEXT_COLOR)
    panel.set_ylabel("σ de la posición (m)", color=SECONDARY_TEXT_COLOR)
    panel.set_xlim(left=0)
    panel.set_ylim(bottom=0)
    panel.grid(color=GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)  # la rejilla, por detrás de los datos
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(AXIS_COLOR)
    panel.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=9)
    panel.legend(frameon=False, fontsize=9, labelcolor=TEXT_COLOR, loc="upper left")
    figure.suptitle("Incertidumbre de la posición frente a la distancia (SeaDronesSee, validación)",
                    fontsize=11, color=TEXT_COLOR)
    figure.text(
        0.01, 0.01,
        f"Solo cajas situadas (fiables). σ: raíz del autovalor mayor de la nube de Monte Carlo "
        f"({format_thousands(ERROR_CONFIG.n_samples)} muestras por caja).",
        fontsize=8, color=SECONDARY_TEXT_COLOR)
    # rect = (izquierda, abajo, derecha, arriba): deja sitio para el título y la nota.
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    figure.savefig(path_without_suffix.with_suffix(".png"), dpi=PNG_DPI)
    figure.savefig(path_without_suffix.with_suffix(".pdf"))


def run_georeferencing(coco: dict, output_dir: Path, seed: int) -> dict:
    """Georreferencia las cajas de todas las imágenes utilizables y escribe las salidas.

    Devuelve un diccionario con las rutas de los ficheros (``path_by_output``),
    los recuentos de los filtros y las filas del resumen.
    """
    usable_images, removed_count_by_filter = select_usable_images(coco["images"])
    frame_and_boxes_by_image_id = {
        image["id"]: (parse_frame_meta(image), read_vessel_boxes(coco, image))
        for image in usable_images}

    # Calentamiento: la primera llamada carga código y prepara memoria y tarda
    # más; se hace una vez con la primera imagen y no se cuenta.
    if usable_images:
        first_frame, first_boxes = frame_and_boxes_by_image_id[usable_images[0]["id"]]
        georeference_frame(first_frame, first_boxes, camera=CAMERA, georef_config=GEOREF_CONFIG,
                           error_config=ERROR_CONFIG,
                           rng=make_frame_rng(seed, usable_images[0]["id"]))

    detection_rows = []
    image_rows = []
    for image in usable_images:
        frame, boxes = frame_and_boxes_by_image_id[image["id"]]
        start_s = time.perf_counter()
        georeferenced_frame = georeference_frame(
            frame, boxes, camera=CAMERA, georef_config=GEOREF_CONFIG, error_config=ERROR_CONFIG,
            rng=make_frame_rng(seed, image["id"]))
        georef_time_s = time.perf_counter() - start_s

        image_detection_rows = build_detection_rows(
            georeferenced_frame, boxes, build_category_by_detection_id(coco, image))
        detection_rows.extend(image_detection_rows)
        image_rows.append(build_image_row(georeferenced_frame, image_detection_rows,
                                          georef_time_s))

    summary_rows = summarize(detection_rows, image_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    path_by_output = {
        "detecciones": output_dir / "detecciones.csv",
        "imagenes": output_dir / "imagenes.csv",
        "resumen": output_dir / "resumen.csv",
    }
    write_csv(path_by_output["detecciones"], detection_rows)
    write_csv(path_by_output["imagenes"], image_rows)
    write_csv(path_by_output["resumen"], summary_rows)
    figure_path_without_suffix = output_dir / "figura_sigma_distancia"
    draw_figure(detection_rows, figure_path_without_suffix)
    path_by_output["figura_png"] = figure_path_without_suffix.with_suffix(".png")
    path_by_output["figura_pdf"] = figure_path_without_suffix.with_suffix(".pdf")
    return {"path_by_output": path_by_output, "removed_count_by_filter": removed_count_by_filter,
            "summary_rows": summary_rows}


def main() -> None:
    """Georreferencia la validación de SeaDronesSee con los parámetros del principio."""
    start_s = time.perf_counter()
    result = run_georeferencing(load_annotations(ANNOTATIONS_PATH), OUTPUT_DIR, SEED)
    print(f"Imágenes quitadas por cada filtro: {result['removed_count_by_filter']}")
    for summary_row in result["summary_rows"]:
        print(summary_row)
    for path in result["path_by_output"].values():
        print(f"Escrito: {path}")
    print(f"Tiempo total del script: {time.perf_counter() - start_s:.1f} s")


if __name__ == "__main__":
    main()
