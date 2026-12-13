# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Comparación de los detectores: YOLO26n a 640 y a 1280 px, y con SAHI (NMS y GREEDYNMM).

Lee las predicciones ya guardadas por ``linea_base_yolo.py`` y
``linea_base_sahi.py`` (no vuelve a ejecutar ningún modelo) y las evalúa todas
con las mismas funciones de ``detection/coco_eval.py``:

- AP@0.5 y AP@0.5:0.95 de COCO, y AP por tamaño (small, medium, large).
- Recall a IoU 0,5 por tamaño, con todas las predicciones guardadas
  (confianza ≥ 0,001: el máximo que puede encontrar el detector) y con el
  umbral del experimento 2 (confianza ≥ 0,25: lo que de verdad le llega a la
  correlación).
- El mismo recall con el tamaño del barco **como lo ve la red a 1280 px**
  (columna informativa): los tamaños de COCO se miden en píxeles de la imagen
  original, y en una foto de 3840 px un barco «large» puede ocupar en la red
  menos que uno «small».
- Precisión con el umbral 0,25, y tiempo por imagen (de cada ``metricas.json``).

Cada métrica se calcula en tres grupos de imágenes: todas (1.547), las del
experimento híbrido (931) y las que no entran en él (616). En estas últimas se
mide la precisión con el umbral 0,25 solo como información: el umbral no se
ajusta con ellas.

Salidas (en ``runs/linea_base_sahi/``, carpeta no versionada):
``comparacion_detectores.csv`` (una fila por grupo y detector) y
``comparacion_detectores.md`` (las tablas que se imprimen).

Uso (desde la raíz del repo):
    uv run --no-sync python scripts/comparar_detectores.py
"""

import csv
import json
from pathlib import Path

from tfg_uas_ais.detection.coco_eval import (
    COCO_AREA_RANGE_PX2_BY_SIZE,
    compute_precision,
    compute_recall_by_size,
    evaluate_coco,
    merge_vessel_categories,
    scale_areas_to_network_input,
    select_ground_truth_images,
)
from tfg_uas_ais.ingest.seadronessee import select_usable_images

# --- Configuración (rutas relativas a la raíz del repo) ---
GROUND_TRUTH_PATH = Path("data/SeaDronesSee_v2/Compressed Version/annotations/instances_val.json")
# Carpeta de cada detector, con su predicciones.json y su metricas.json.
RUN_DIR_BY_DETECTOR = {
    "yolo_640": Path("runs/linea_base_yolo/imgsz640"),
    "yolo_1280": Path("runs/linea_base_yolo/imgsz1280"),
    "sahi": Path("runs/linea_base_sahi"),
    "sahi_greedynmm": Path("runs/linea_base_sahi_greedynmm"),
}
# Detectores que solo guardaron cajas con confianza ≥ 0,25 (la variante GREEDYNMM de
# linea_base_sahi.py): su AP y su recall «≥0,001» salen recortados y no se pueden
# comparar con los de los demás; sí su recall y su precisión con ≥ 0,25.
DETECTORS_SAVED_AT_OPERATING_CONFIDENCE = ("sahi_greedynmm",)
OUTPUT_DIR = Path("runs/linea_base_sahi")
# Confianza mínima con la que se usan las cajas en el experimento 2 (MIN_CONFIDENCE
# de experimento2_hibrido.py): el valor por defecto de Ultralytics para predecir.
OPERATING_CONFIDENCE = 0.25
# Lado largo con el que se mide el tamaño «como lo ve la red»: el de YOLO a 1280,
# el detector del experimento 2. Decisión nuestra: la misma referencia para los
# cuatro detectores, para que sus filas se puedan comparar.
NETWORK_VIEW_IMGSZ = 1280
# Grupos de imágenes, en el orden de las tablas.
ALL_IMAGES = "todas"
HYBRID_IMAGES = "hibrido"
OUTSIDE_HYBRID_IMAGES = "fuera_del_hibrido"
SIZES = tuple(COCO_AREA_RANGE_PX2_BY_SIZE)  # small, medium, large

# Columnas de cada tabla impresa: (columna del CSV, título). Los recall y la
# precisión se imprimen en %, la AP como fracción (como la da COCO).
AP_TABLE_COLUMNS = (("AP50", "AP@0.5"), ("AP", "AP@0.5:0.95"), ("AP_small", "AP small"),
                    ("AP_medium", "AP medium"), ("AP_large", "AP large"),
                    ("time_per_image_s", "s/imagen"))
RECALL_TABLE_COLUMNS = tuple(
    (f"recall_{size}", f"recall {size} (≥0,001)") for size in SIZES) + tuple(
    (f"operating_recall_{size}", f"recall {size} (≥0,25)") for size in SIZES)
NETWORK_RECALL_TABLE_COLUMNS = tuple(
    (f"network_recall_{size}", f"recall {size} a 1280 (≥0,001)") for size in SIZES) + tuple(
    (f"network_operating_recall_{size}", f"recall {size} a 1280 (≥0,25)") for size in SIZES)
PRECISION_TABLE_COLUMNS = (("operating_n_kept", "cajas ≥0,25"),
                           ("operating_precision", "precisión ≥0,25"))
PERCENT_COLUMN_PREFIXES = ("recall_", "operating_recall_", "network_recall_",
                           "network_operating_recall_", "operating_precision")


def load_detector_runs(run_dir_by_detector: dict) -> tuple[dict, dict]:
    """Predicciones y tiempo por imagen de cada detector.

    Devuelve ``(predictions_by_detector, time_per_image_s_by_detector)``.
    Lanza ``FileNotFoundError`` si falta algún fichero (el detector no se ha
    ejecutado todavía).
    """
    predictions_by_detector = {}
    time_per_image_s_by_detector = {}
    for detector, run_dir in run_dir_by_detector.items():
        for file_name in ("predicciones.json", "metricas.json"):
            if not (run_dir / file_name).is_file():
                raise FileNotFoundError(f"Falta {run_dir / file_name}: ejecuta antes ese detector")
        predictions_by_detector[detector] = json.loads(
            (run_dir / "predicciones.json").read_text(encoding="utf-8"))
        metrics_report = json.loads((run_dir / "metricas.json").read_text(encoding="utf-8"))
        time_per_image_s_by_detector[detector] = metrics_report["time_per_image_s"]
    return predictions_by_detector, time_per_image_s_by_detector


def split_image_ids(images: list[dict]) -> dict[str, list[int]]:
    """Ids de las imágenes de cada grupo: todas, las del híbrido y las que no entran.

    Las del híbrido son las que pasan los filtros de ``select_usable_images``
    (las mismas que usa el experimento 2). Cada lista, ordenada por id.
    """
    usable_ids = {image["id"] for image in select_usable_images(images)[0]}
    all_ids = sorted(image["id"] for image in images)
    return {
        ALL_IMAGES: all_ids,
        HYBRID_IMAGES: [image_id for image_id in all_ids if image_id in usable_ids],
        OUTSIDE_HYBRID_IMAGES: [image_id for image_id in all_ids if image_id not in usable_ids],
    }


def select_predictions(predictions: list[dict], image_ids) -> list[dict]:
    """Predicciones de las imágenes de ``image_ids`` (COCOeval rechaza predicciones
    de imágenes que no están en la verdad que recibe)."""
    wanted_ids = set(image_ids)
    return [prediction for prediction in predictions if prediction["image_id"] in wanted_ids]


def evaluate_detector(merged_ground_truth: dict, predictions: list[dict], *,
                      operating_confidence: float, network_view_imgsz: int) -> dict:
    """Métricas de un detector sobre una verdad (ya reducida al grupo de imágenes).

    Devuelve un diccionario con las columnas del CSV, salvo el grupo, el
    detector y el tiempo. Una AP de COCO que vale −1 (no hay barcos de ese
    tamaño) se guarda como ``None``; igual un recall o una precisión sin casos.
    """
    coco_metrics = evaluate_coco(merged_ground_truth, predictions)
    network_ground_truth = scale_areas_to_network_input(merged_ground_truth, network_view_imgsz)
    recall_by_size = compute_recall_by_size(merged_ground_truth, predictions)
    operating_recall_by_size = compute_recall_by_size(merged_ground_truth, predictions,
                                                      operating_confidence)
    network_recall_by_size = compute_recall_by_size(network_ground_truth, predictions)
    network_operating_recall_by_size = compute_recall_by_size(network_ground_truth, predictions,
                                                              operating_confidence)
    operating_precision = compute_precision(merged_ground_truth, predictions,
                                            operating_confidence)
    metrics = {"n_images": len(merged_ground_truth["images"]),
               "n_true": len(merged_ground_truth["annotations"])}
    for metric_name in ("AP50", "AP", "AP_small", "AP_medium", "AP_large"):
        metrics[metric_name] = coco_metrics[metric_name] if coco_metrics[metric_name] >= 0 else None
    for size in SIZES:
        metrics[f"n_true_{size}"] = recall_by_size[size]["n_true"]
        metrics[f"recall_{size}"] = recall_by_size[size]["recall"]
        metrics[f"operating_recall_{size}"] = operating_recall_by_size[size]["recall"]
        metrics[f"network_n_true_{size}"] = network_recall_by_size[size]["n_true"]
        metrics[f"network_recall_{size}"] = network_recall_by_size[size]["recall"]
        metrics[f"network_operating_recall_{size}"] = (
            network_operating_recall_by_size[size]["recall"])
    metrics["operating_n_kept"] = operating_precision["n_kept"]
    metrics["operating_precision"] = operating_precision["precision"]
    return metrics


def build_comparison_rows(merged_ground_truth: dict, predictions_by_detector: dict,
                          image_ids_by_subset: dict, time_per_image_s_by_detector: dict,
                          *, operating_confidence: float, network_view_imgsz: int) -> list[dict]:
    """Una fila por grupo de imágenes y detector, en el orden de los dos diccionarios.

    El tiempo por imagen solo se pone en el grupo de todas las imágenes (se
    midió con todas).
    """
    comparison_rows = []
    for subset, image_ids in image_ids_by_subset.items():
        subset_ground_truth = select_ground_truth_images(merged_ground_truth, image_ids)
        for detector, predictions in predictions_by_detector.items():
            comparison_rows.append({"subset": subset, "detector": detector} | evaluate_detector(
                subset_ground_truth, select_predictions(predictions, image_ids),
                operating_confidence=operating_confidence,
                network_view_imgsz=network_view_imgsz) | {
                "time_per_image_s": (time_per_image_s_by_detector[detector]
                                     if subset == ALL_IMAGES else None)})
    return comparison_rows


def format_cell(column: str, value) -> str:
    """Texto de una celda: «—» si no hay valor; recall y precisión en %, con una
    cifra decimal; el resto con tres cifras decimales, o entero si lo es."""
    if value is None:
        return "—"
    if column.startswith(PERCENT_COLUMN_PREFIXES):
        return f"{100 * value:.1f} %".replace(".", ",")
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}".replace(".", ",")


def format_markdown_table(comparison_rows: list[dict], subset: str, columns) -> str:
    """Tabla en Markdown de un grupo de imágenes: una fila por detector."""
    lines = ["| detector | " + " | ".join(title for _, title in columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    for row in comparison_rows:
        if row["subset"] == subset:
            lines.append(f"| {row['detector']} | " + " | ".join(
                format_cell(column, row[column]) for column, _ in columns) + " |")
    return "\n".join(lines)


def build_report(comparison_rows: list[dict]) -> str:
    """Las tablas que se imprimen y se guardan en ``comparacion_detectores.md``, con un
    aviso si hay detectores de ``DETECTORS_SAVED_AT_OPERATING_CONFIDENCE``."""
    sections = []
    truncated_detectors = [detector for detector in DETECTORS_SAVED_AT_OPERATING_CONFIDENCE
                           if any(row["detector"] == detector for row in comparison_rows)]
    if truncated_detectors:
        sections.append(f"Aviso: {', '.join(truncated_detectors)} solo guardó cajas con "
                        "confianza ≥ 0,25; su AP y su recall «≥0,001» están recortados y no "
                        "se comparan con los de los demás detectores.")
    for subset, title in ((ALL_IMAGES, "Todas las imágenes"),
                          (HYBRID_IMAGES, "Imágenes del experimento híbrido")):
        first_row = next(row for row in comparison_rows if row["subset"] == subset)
        sizes_text = ", ".join(f"{size} {first_row[f'n_true_{size}']}" for size in SIZES)
        network_sizes_text = ", ".join(f"{size} {first_row[f'network_n_true_{size}']}"
                                       for size in SIZES)
        sections += [
            f"## {title} ({first_row['n_images']} imágenes, {first_row['n_true']} barcos)",
            f"Barcos por tamaño de COCO: {sizes_text}. Como los ve la red a 1280 px: "
            f"{network_sizes_text}.",
            "### AP de COCO y tiempo", format_markdown_table(comparison_rows, subset,
                                                             AP_TABLE_COLUMNS),
            "### Recall a IoU 0,5 por tamaño de COCO",
            format_markdown_table(comparison_rows, subset, RECALL_TABLE_COLUMNS),
            "### Recall a IoU 0,5 por tamaño como lo ve la red a 1280 px (informativo)",
            format_markdown_table(comparison_rows, subset, NETWORK_RECALL_TABLE_COLUMNS),
        ]
    for subset in (ALL_IMAGES, HYBRID_IMAGES, OUTSIDE_HYBRID_IMAGES):
        sections += [f"### Precisión con confianza ≥ 0,25: {subset}",
                     format_markdown_table(comparison_rows, subset, PRECISION_TABLE_COLUMNS)]
    return "\n\n".join(sections) + "\n"


def write_csv(path: Path, rows: list[dict]) -> None:
    """Escribe ``rows`` en un CSV con las columnas de la primera fila."""
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def main():
    """Evalúa los detectores en los tres grupos de imágenes, imprime las
    tablas y guarda el CSV y el Markdown."""
    original_ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    merged_ground_truth, _ = merge_vessel_categories(original_ground_truth)
    predictions_by_detector, time_per_image_s_by_detector = load_detector_runs(
        RUN_DIR_BY_DETECTOR)
    comparison_rows = build_comparison_rows(
        merged_ground_truth, predictions_by_detector,
        split_image_ids(original_ground_truth["images"]), time_per_image_s_by_detector,
        operating_confidence=OPERATING_CONFIDENCE, network_view_imgsz=NETWORK_VIEW_IMGSZ)
    report = build_report(comparison_rows)
    print(report)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "comparacion_detectores.csv", comparison_rows)
    (OUTPUT_DIR / "comparacion_detectores.md").write_text(report, encoding="utf-8")
    print(f"Guardado en {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
