# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""De dónde salen los falsos positivos de los detectores, y cuántos barcos funde GREEDYNMM.

Lee las predicciones ya guardadas de YOLO26n a 1280 px y de SAHI con NMS y con
GREEDYNMM (no ejecuta ningún modelo) y se queda con las de confianza ≥ 0,25, el
umbral del experimento 2. Cada caja se empareja uno a uno con los barcos
anotados a IoU ≥ 0,5, con la misma regla que el experimento 2
(``match_predictions_to_true_boxes``). Después:

1. **Falsos positivos por tipo.** Cada caja sin pareja se clasifica, por este
   orden (la primera regla que se cumple):
   - ``duplicada``: IoU ≥ 0,5 con un barco que ya tiene su pareja (una segunda
     caja del mismo barco);
   - ``trozo_de_barco``: al menos la mitad de la caja cae dentro de un barco
     (lo típico de un barco cortado por el borde de un trozo de SAHI);
   - ``contiene_un_barco``: al menos la mitad de un barco cae dentro de la caja
     (una caja demasiado grande, p. ej. dos barcos juntos en una);
   - ``otra``: no se parece a ningún barco anotado (agua, nadadores, boyas…).
   Además se cuenta cuántas tocan un borde interior de un trozo de SAHI (a
   ≤ 2 px), con la rejilla de trozos de la propia SAHI (``get_slice_bboxes``).
   En YOLO no hay trozos: su recuento sirve de comparación (lo que tocaría un
   borde por casualidad).
2. **Riesgo de fundir barcos.** Una caja «fundida» es la que contiene al menos
   la mitad de dos o más barcos anotados. Un barco «absorbido» está dentro de
   una caja fundida y no tiene pareja: para la correlación, dos barcos se han
   convertido en una sola detección. Se cuentan también los absorbidos por
   GREEDYNMM que SAHI con NMS sí encuentra (los que se pierden por fundir).

Cada recuento se da en dos grupos de imágenes: todas las de la validación y
las del experimento híbrido (``select_usable_images``).

Salidas (en ``runs/linea_base_sahi/``, carpeta no versionada):
``analisis_falsos_positivos.csv`` (una fila por grupo y detector) y
``analisis_falsos_positivos.md`` (las tablas que se imprimen).

Uso (desde la raíz del repo):
    uv run --no-sync python scripts/analisis_falsos_positivos.py
"""

import csv
import json
from pathlib import Path

from pycocotools import mask as coco_mask
from sahi.slicing import get_slice_bboxes

import comparar_detectores as comparison_script
import linea_base_sahi as sahi_script
from tfg_uas_ais.detection.coco_eval import (
    RECALL_IOU_THRESHOLD,
    group_by_image,
    match_predictions_to_true_boxes,
    merge_vessel_categories,
)

# --- Configuración (rutas relativas a la raíz del repo) ---
GROUND_TRUTH_PATH = comparison_script.GROUND_TRUTH_PATH
# Predicciones de cada detector, con los nombres del experimento 2 (sin el perfecto,
# que no tiene falsos positivos): YOLO a 1280 px, SAHI con NMS y SAHI con GREEDYNMM.
PREDICTIONS_PATH_BY_DETECTOR = {
    "yolo": Path("runs/linea_base_yolo/imgsz1280/predicciones.json"),
    "sahi": sahi_script.SAHI_VARIANT_BY_NAME["nms"].output_dir / "predicciones.json",
    "sahi_greedynmm": sahi_script.SAHI_VARIANT_BY_NAME["greedynmm"].output_dir
    / "predicciones.json",
}
OUTPUT_DIR = Path("runs/linea_base_sahi")
# Confianza mínima de las cajas: la del experimento 2 (0,25, el valor por defecto
# de Ultralytics para predecir).
OPERATING_CONFIDENCE = comparison_script.OPERATING_CONFIDENCE
# Fracción de una caja que debe caer dentro de otra para decir que «cae dentro»
# (trozo de barco, caja que contiene un barco, barco dentro de una caja fundida).
# Supuesto nuestro: la mitad, el mismo valor que el IoU del emparejamiento.
INSIDE_FRACTION = 0.5
# Distancia máxima (px) a un borde interior de un trozo para decir que una caja
# lo toca. SAHI recorta en el trozo las cajas de los barcos cortados, así que
# acaban justo en el borde; supuesto nuestro: 2 px de margen por redondeos.
SLICE_EDGE_TOLERANCE_PX = 2
# Grupos de imágenes (los de comparar_detectores.py).
ALL_IMAGES = comparison_script.ALL_IMAGES
HYBRID_IMAGES = comparison_script.HYBRID_IMAGES
SUBSETS = (ALL_IMAGES, HYBRID_IMAGES)
# Tipos de falso positivo, en el orden en que se comprueban.
FALSE_POSITIVE_KINDS = ("duplicada", "trozo_de_barco", "contiene_un_barco", "otra")
MATCHED = "acierto"  # caja con pareja
# Comparación de los barcos absorbidos: (detector que funde, detector de referencia).
ABSORBED_COMPARISON = ("sahi_greedynmm", "sahi")


def compute_intersection_area_px2(box_a, box_b) -> float:
    """Área (px²) de la intersección de dos cajas COCO ``[x, y, ancho, alto]``."""
    intersection_width_px = (min(box_a[0] + box_a[2], box_b[0] + box_b[2])
                             - max(box_a[0], box_b[0]))
    intersection_height_px = (min(box_a[1] + box_a[3], box_b[1] + box_b[3])
                              - max(box_a[1], box_b[1]))
    return max(0.0, intersection_width_px) * max(0.0, intersection_height_px)


def compute_box_area_px2(box) -> float:
    """Área (px²) de una caja COCO ``[x, y, ancho, alto]``."""
    return box[2] * box[3]


def is_inside(inner_box, outer_box) -> bool:
    """¿Cae al menos ``INSIDE_FRACTION`` del área de ``inner_box`` dentro de ``outer_box``?"""
    return (compute_intersection_area_px2(inner_box, outer_box)
            >= INSIDE_FRACTION * compute_box_area_px2(inner_box))


def compute_iou(box_a, box_b) -> float:
    """IoU de dos cajas COCO, con la misma función que el emparejamiento
    (``pycocotools.mask.iou``, ``iscrowd = 0``)."""
    return float(coco_mask.iou([box_a], [box_b], [0])[0][0])


def find_interior_slice_edges(image_width_px: int, image_height_px: int
                              ) -> tuple[list[int], list[int]]:
    """Bordes interiores de los trozos de SAHI en una imagen: ``(x_edges_px, y_edges_px)``.

    La rejilla sale de la propia SAHI (``get_slice_bboxes``) con los parámetros de
    ``linea_base_sahi.py``. Interiores: sin los bordes de la imagen (0 y su lado).
    """
    slice_boxes = get_slice_bboxes(
        image_height=image_height_px, image_width=image_width_px,
        slice_height=sahi_script.SLICE_SIZE_PX, slice_width=sahi_script.SLICE_SIZE_PX,
        auto_slice_resolution=False,
        overlap_height_ratio=sahi_script.SLICE_OVERLAP_RATIO,
        overlap_width_ratio=sahi_script.SLICE_OVERLAP_RATIO)
    x_edges_px = {edge_px for left_px, _, right_px, _ in slice_boxes
                  for edge_px in (left_px, right_px)}
    y_edges_px = {edge_px for _, top_px, _, bottom_px in slice_boxes
                  for edge_px in (top_px, bottom_px)}
    return (sorted(edge_px for edge_px in x_edges_px if 0 < edge_px < image_width_px),
            sorted(edge_px for edge_px in y_edges_px if 0 < edge_px < image_height_px))


def touches_slice_edge(box, x_edges_px, y_edges_px) -> bool:
    """¿Está algún lado de la caja a ≤ ``SLICE_EDGE_TOLERANCE_PX`` de un borde interior
    de un trozo (los lados izquierdo y derecho, de un borde vertical; los de arriba y
    abajo, de uno horizontal)?"""
    left_px, top_px, width_px, height_px = box
    return (any(abs(side_px - edge_px) <= SLICE_EDGE_TOLERANCE_PX
                for side_px in (left_px, left_px + width_px) for edge_px in x_edges_px)
            or any(abs(side_px - edge_px) <= SLICE_EDGE_TOLERANCE_PX
                   for side_px in (top_px, top_px + height_px) for edge_px in y_edges_px))


def classify_false_positive(box, true_boxes: list[dict]) -> str:
    """Tipo de una caja sin pareja (``FALSE_POSITIVE_KINDS``): la primera regla que
    se cumple, por este orden: duplicada, trozo de barco, contiene un barco, otra."""
    if any(compute_iou(box, true_box["bbox"]) >= RECALL_IOU_THRESHOLD for true_box in true_boxes):
        return "duplicada"
    if any(is_inside(box, true_box["bbox"]) for true_box in true_boxes):
        return "trozo_de_barco"
    if any(is_inside(true_box["bbox"], box) for true_box in true_boxes):
        return "contiene_un_barco"
    return "otra"


def classify_image_predictions(predictions: list[dict], true_boxes: list[dict], x_edges_px,
                               y_edges_px) -> list[tuple[str, bool]]:
    """Para cada predicción de una imagen (en el orden recibido): ``(tipo, toca_borde)``,
    con tipo ``"acierto"`` si tiene pareja o uno de ``FALSE_POSITIVE_KINDS`` si no."""
    matched_prediction_indices = {prediction_index for prediction_index, _
                                  in match_predictions_to_true_boxes(predictions, true_boxes)}
    classified_predictions = []
    for prediction_index, prediction in enumerate(predictions):
        kind = (MATCHED if prediction_index in matched_prediction_indices
                else classify_false_positive(prediction["bbox"], true_boxes))
        classified_predictions.append(
            (kind, touches_slice_edge(prediction["bbox"], x_edges_px, y_edges_px)))
    return classified_predictions


def measure_fusion_in_image(predictions: list[dict], true_boxes: list[dict]) -> dict:
    """Cajas fundidas y barcos absorbidos de una imagen.

    Caja fundida: contiene al menos ``INSIDE_FRACTION`` de dos o más barcos.
    Barco absorbido: dentro de una caja fundida y sin pareja. Devuelve
    ``n_merged_boxes``, ``n_matched_merged_boxes`` (fundidas que tienen pareja
    con uno de sus barcos), ``n_vessels_in_merged_boxes`` (cada barco una vez),
    ``absorbed_vessel_ids`` y ``matched_vessel_ids`` (ids de las anotaciones).
    """
    pairs = match_predictions_to_true_boxes(predictions, true_boxes)
    matched_prediction_indices = {prediction_index for prediction_index, _ in pairs}
    matched_box_indices = {box_index for _, box_index in pairs}
    n_merged_boxes = 0
    n_matched_merged_boxes = 0
    box_indices_in_merged_boxes = set()
    for prediction_index, prediction in enumerate(predictions):
        inside_box_indices = {box_index for box_index, true_box in enumerate(true_boxes)
                              if is_inside(true_box["bbox"], prediction["bbox"])}
        if len(inside_box_indices) >= 2:
            n_merged_boxes += 1
            n_matched_merged_boxes += int(prediction_index in matched_prediction_indices)
            box_indices_in_merged_boxes |= inside_box_indices
    return {
        "n_merged_boxes": n_merged_boxes,
        "n_matched_merged_boxes": n_matched_merged_boxes,
        "n_vessels_in_merged_boxes": len(box_indices_in_merged_boxes),
        "absorbed_vessel_ids": {true_boxes[box_index]["id"]
                                for box_index in box_indices_in_merged_boxes - matched_box_indices},
        "matched_vessel_ids": {true_boxes[box_index]["id"] for box_index in matched_box_indices},
    }


def analyze_detector(merged_ground_truth: dict, predictions: list[dict], image_ids,
                     min_confidence: float) -> dict:
    """Falsos positivos por tipo y riesgo de fundir barcos de un detector en las
    imágenes de ``image_ids``, con las cajas de confianza ≥ ``min_confidence``.

    Devuelve los recuentos (``n_boxes``, ``n_matched``, ``n_false_positives``, uno
    por tipo y su parte que toca un borde de trozo, los de ``measure_fusion_in_image``)
    y los conjuntos de ids ``absorbed_vessel_ids`` y ``matched_vessel_ids``.
    """
    image_by_id = {image["id"]: image for image in merged_ground_truth["images"]}
    true_boxes_by_image_id = group_by_image(merged_ground_truth["annotations"])
    confident_predictions_by_image_id = group_by_image(
        prediction for prediction in predictions if prediction["score"] >= min_confidence)
    analysis = {"n_boxes": 0, "n_matched": 0, "n_false_positives": 0,
                "n_merged_boxes": 0, "n_matched_merged_boxes": 0, "n_vessels_in_merged_boxes": 0,
                "absorbed_vessel_ids": set(), "matched_vessel_ids": set()}
    for kind in FALSE_POSITIVE_KINDS:
        analysis[f"n_{kind}"] = 0
        analysis[f"n_{kind}_at_slice_edge"] = 0
    for image_id in image_ids:
        image_predictions = confident_predictions_by_image_id.get(image_id, [])
        true_boxes = true_boxes_by_image_id.get(image_id, [])
        x_edges_px, y_edges_px = find_interior_slice_edges(image_by_id[image_id]["width"],
                                                           image_by_id[image_id]["height"])
        for kind, is_at_slice_edge in classify_image_predictions(image_predictions, true_boxes,
                                                                 x_edges_px, y_edges_px):
            analysis["n_boxes"] += 1
            if kind == MATCHED:
                analysis["n_matched"] += 1
                continue
            analysis["n_false_positives"] += 1
            analysis[f"n_{kind}"] += 1
            analysis[f"n_{kind}_at_slice_edge"] += int(is_at_slice_edge)
        fusion = measure_fusion_in_image(image_predictions, true_boxes)
        for count_name in ("n_merged_boxes", "n_matched_merged_boxes",
                           "n_vessels_in_merged_boxes"):
            analysis[count_name] += fusion[count_name]
        analysis["absorbed_vessel_ids"] |= fusion["absorbed_vessel_ids"]
        analysis["matched_vessel_ids"] |= fusion["matched_vessel_ids"]
    return analysis


def build_analysis_rows(merged_ground_truth: dict, predictions_by_detector: dict,
                        image_ids_by_subset: dict, min_confidence: float) -> list[dict]:
    """Una fila por grupo de imágenes y detector, con los recuentos de
    ``analyze_detector`` y, si están los dos detectores de ``ABSORBED_COMPARISON``,
    cuántos barcos absorbidos por el primero encuentra el segundo."""
    rows = []
    for subset, image_ids in image_ids_by_subset.items():
        analysis_by_detector = {
            detector: analyze_detector(merged_ground_truth, predictions, image_ids,
                                       min_confidence)
            for detector, predictions in predictions_by_detector.items()}
        merging_detector, reference_detector = ABSORBED_COMPARISON
        for detector, analysis in analysis_by_detector.items():
            row = {"subset": subset, "detector": detector, "n_images": len(image_ids),
                   "min_confidence": min_confidence}
            row |= {name: value for name, value in analysis.items()
                    if not name.endswith("_vessel_ids")}
            row["n_absorbed_vessels"] = len(analysis["absorbed_vessel_ids"])
            row[f"n_absorbed_found_by_{reference_detector}"] = (
                len(analysis["absorbed_vessel_ids"]
                    & analysis_by_detector[reference_detector]["matched_vessel_ids"])
                if detector == merging_detector and reference_detector in analysis_by_detector
                else None)
            rows.append(row)
    return rows


def format_count_with_share(count: int, total: int) -> str:
    """Recuento con su porcentaje del total, p. ej. «564 (51 %)»; «0» si el total es 0."""
    if total == 0:
        return str(count)
    return f"{count} ({100 * count / total:.0f} %)"


def build_report(rows: list[dict]) -> str:
    """Las tablas en Markdown que se imprimen y se guardan: falsos positivos por tipo
    (con los que tocan un borde de trozo entre corchetes) y riesgo de fundir barcos."""
    reference_detector = ABSORBED_COMPARISON[1]
    lines = [f"# Falsos positivos y barcos fundidos (confianza ≥ {rows[0]['min_confidence']:g})"
             .replace(".", ","), ""]
    for subset in SUBSETS:
        subset_rows = [row for row in rows if row["subset"] == subset]
        if not subset_rows:
            continue
        lines += [f"## Imágenes: {subset} ({subset_rows[0]['n_images']})", "",
                  "Falsos positivos por tipo; entre corchetes, los que tocan un borde de trozo.",
                  "",
                  "| detector | cajas | aciertos | falsos positivos | "
                  + " | ".join(FALSE_POSITIVE_KINDS) + " |",
                  "|---" * (4 + len(FALSE_POSITIVE_KINDS)) + "|"]
        for row in subset_rows:
            kind_cells = [f"{format_count_with_share(row[f'n_{kind}'], row['n_false_positives'])}"
                          f" [{row[f'n_{kind}_at_slice_edge']}]" for kind in FALSE_POSITIVE_KINDS]
            lines.append(f"| {row['detector']} | {row['n_boxes']} | {row['n_matched']} | "
                         f"{row['n_false_positives']} | " + " | ".join(kind_cells) + " |")
        lines += ["", "Riesgo de fundir barcos (caja con ≥ 2 barcos dentro).", "",
                  "| detector | cajas fundidas | con pareja | barcos dentro | absorbidos | "
                  f"absorbidos que encuentra {reference_detector} |",
                  "|---" * 6 + "|"]
        for row in subset_rows:
            found_count = row[f"n_absorbed_found_by_{reference_detector}"]
            lines.append(f"| {row['detector']} | {row['n_merged_boxes']} | "
                         f"{row['n_matched_merged_boxes']} | {row['n_vessels_in_merged_boxes']} | "
                         f"{row['n_absorbed_vessels']} | "
                         f"{'—' if found_count is None else found_count} |")
        lines.append("")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Escribe ``rows`` en un CSV con las columnas de la primera fila."""
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Analiza los tres detectores en los dos grupos de imágenes, imprime las tablas y
    guarda el CSV y el Markdown."""
    original_ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    merged_ground_truth, _ = merge_vessel_categories(original_ground_truth)
    image_ids_by_subset = {subset: image_ids for subset, image_ids
                           in comparison_script.split_image_ids(original_ground_truth["images"])
                           .items() if subset in SUBSETS}
    predictions_by_detector = {}
    for detector, predictions_path in PREDICTIONS_PATH_BY_DETECTOR.items():
        if not predictions_path.is_file():
            raise FileNotFoundError(f"Falta {predictions_path}: ejecuta antes ese detector")
        predictions_by_detector[detector] = json.loads(predictions_path.read_text(encoding="utf-8"))
    rows = build_analysis_rows(merged_ground_truth, predictions_by_detector, image_ids_by_subset,
                               OPERATING_CONFIDENCE)
    report = build_report(rows)
    print(report)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "analisis_falsos_positivos.csv", rows)
    (OUTPUT_DIR / "analisis_falsos_positivos.md").write_text(report, encoding="utf-8")
    print(f"Guardado en {OUTPUT_DIR}/analisis_falsos_positivos.csv y .md")


if __name__ == "__main__":
    main()
