# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Figuras de ejemplo de la línea base del detector (no ejecuta el modelo).

Lee las predicciones guardadas por ``scripts/linea_base_yolo.py`` y dibuja tres
imágenes de la validación de SeaDronesSee, elegidas con un criterio fijo:

- ``aciertos``: la imagen con más embarcaciones detectadas (empate: menos
  perdidas; después, menor ``image_id``).
- ``pequenas_perdidas``: la imagen con más embarcaciones *small* de COCO
  (área ≤ 32² px²) sin detectar (empate: menor ``image_id``).
- ``falsos_positivos``: la imagen con más predicciones sin pareja (empate:
  menor ``image_id``).

Solo se dibujan y cuentan las predicciones con confianza ≥ ``DRAWING_CONFIDENCE_THRESHOLD``.
Una embarcación está «detectada» si se empareja con una de ellas según la
regla de ``coco_eval.match_one_to_one`` (IoU ≥ 0,5, uno a uno).

Colores: verdad en verde (continua si se detecta, discontinua si no) y
predicciones en rojo.

Salidas: ``runs/linea_base_yolo/imgsz<IMGSZ>/figuras/ejemplo_<criterio>.png`` y ``.pdf``.

Uso (desde la raíz del repo):
    uv run --no-sync python scripts/ejemplos_linea_base.py            # imgsz = 640
    uv run --no-sync python scripts/ejemplos_linea_base.py --imgsz 1280
"""

import argparse
import json

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

# scripts/ está en las rutas de búsqueda de Python al ejecutar un script de esa carpeta.
from linea_base_yolo import DEFAULT_IMGSZ, GROUND_TRUTH_PATH, IMAGES_DIR, OUTPUT_DIR
from tfg_uas_ais.detection.coco_eval import (
    group_by_image,
    match_one_to_one,
    merge_vessel_categories,
)

# Confianza mínima para dibujar: el valor por defecto de Ultralytics al predecir
# (default.yaml); por debajo, el dibujo se llenaría de cajas dudosas.
DRAWING_CONFIDENCE_THRESHOLD = 0.25
# COCOeval considera small un área en [0, 32²], con los dos extremos incluidos.
COCO_SMALL_MAX_AREA_PX2 = 32**2
# Lado más largo, en píxeles, al que se reduce la imagen de fondo para que el PDF
# no pese decenas de MB; las cajas se dibujan en píxeles de la imagen original
# (parámetro extent). 1920 px: el ancho de una pantalla Full HD, suficiente para
# ver los barcos a página completa (decisión nuestra).
MAX_BACKGROUND_SIDE_PX = 1920
# Colores de la paleta Colors de Ultralytics (ultralytics/utils/plotting.py). El
# verde #00F344 es el que Ultralytics usa para la clase boat (índice 8 de su
# paleta), el mismo con el que la app dibuja las detecciones. El magenta #FF6FDD
# es de la misma paleta (índice 5) y se elige porque contrasta con el agua y con
# el verde. Sustituyen a la pareja verde-rojo anterior.
GROUND_TRUTH_COLOR = "#FF6FDD"
PREDICTION_COLOR = "#00F344"
# Puntos por pulgada de la imagen PNG: nitidez suficiente en pantalla; la
# memoria usa el PDF. El mismo valor que las figuras del experimento 1.
PNG_DPI = 200


def summarize_by_image(merged_ground_truth, predictions, confidence_threshold):
    """Para cada imagen: qué cajas verdaderas se detectan y cuántos aciertos, pérdidas y FP hay.

    Devuelve ``{image_id: {"was_detected", "n_detected", "n_missed",
    "n_missed_small", "n_false_positives"}}`` para **todas** las imágenes
    de la verdad. ``was_detected`` es una lista de booleanos en el orden de las
    anotaciones de esa imagen.
    """
    true_boxes_by_image = group_by_image(merged_ground_truth["annotations"])
    confident_predictions = [
        prediction for prediction in predictions if prediction["score"] >= confidence_threshold
    ]
    predictions_by_image = group_by_image(confident_predictions)

    summary_by_image = {}
    for image in merged_ground_truth["images"]:
        image_id = image["id"]
        true_boxes = true_boxes_by_image.get(image_id, [])
        image_predictions = predictions_by_image.get(image_id, [])
        was_detected = match_one_to_one(image_predictions, true_boxes)
        n_detected = sum(was_detected)
        summary_by_image[image_id] = {
            "was_detected": was_detected,
            "n_detected": n_detected,
            "n_missed": len(true_boxes) - n_detected,
            "n_missed_small": sum(
                1
                for true_box, box_was_detected in zip(true_boxes, was_detected)
                if not box_was_detected and true_box["area"] <= COCO_SMALL_MAX_AREA_PX2
            ),
            # Uno a uno: cada acierto consume exactamente una predicción.
            "n_false_positives": len(image_predictions) - n_detected,
        }
    return summary_by_image


def choose_example_images(summary_by_image):
    """Elige el ``image_id`` de cada ejemplo según los criterios del docstring del módulo.

    ``max`` con una tupla compara primero el criterio principal y después los
    desempates; ``-image_id`` hace que, a igualdad, gane el id menor.
    """
    # Las claves de los criterios forman el nombre del fichero de la figura y la
    # memoria los usa: no traducirlas.
    return {
        "aciertos": max(
            summary_by_image,
            key=lambda image_id: (
                summary_by_image[image_id]["n_detected"],
                -summary_by_image[image_id]["n_missed"],
                -image_id,
            ),
        ),
        "pequenas_perdidas": max(
            summary_by_image,
            key=lambda image_id: (summary_by_image[image_id]["n_missed_small"], -image_id),
        ),
        "falsos_positivos": max(
            summary_by_image,
            key=lambda image_id: (summary_by_image[image_id]["n_false_positives"], -image_id),
        ),
    }


def draw_example(image_path, true_boxes, was_detected, predictions, title, path_without_suffix):
    """Dibuja la imagen con sus cajas y la guarda en PNG y PDF.

    ``true_boxes`` y ``predictions`` en formato COCO (``bbox`` = [x, y, ancho, alto]).
    """
    # Tamaños, grosores y posiciones elegidos a ojo (decisión nuestra) para que
    # la figura se lea bien en la memoria; no afectan a los datos. La caja de la
    # verdad (2,2 puntos), más gruesa que la de la predicción (1,5 puntos), para
    # que se vean las dos cuando coinciden; en la leyenda, cada muestra con el
    # grosor de su caja. Leyenda con fondo oscuro, para que se lean los colores
    # claros, y muestras más largas (handlelength), para que se vea la línea
    # discontinua.
    true_box_line_width = 2.2
    prediction_line_width = 1.5
    with Image.open(image_path) as original_image:
        image_width_px, image_height_px = original_image.size
        background = original_image.convert("RGB")
    background.thumbnail((MAX_BACKGROUND_SIDE_PX, MAX_BACKGROUND_SIDE_PX))

    figure = Figure(figsize=(12, 12 * image_height_px / image_width_px + 0.6))
    panel = figure.add_subplot()
    # extent: el fondo reducido ocupa las coordenadas de la imagen original.
    panel.imshow(background, extent=(0, image_width_px, image_height_px, 0))
    for true_box, box_was_detected in zip(true_boxes, was_detected):
        box_left_px, box_top_px, box_width_px, box_height_px = true_box["bbox"]
        panel.add_patch(
            Rectangle(
                (box_left_px, box_top_px),
                box_width_px,
                box_height_px,
                fill=False,
                edgecolor=GROUND_TRUTH_COLOR,
                linewidth=true_box_line_width,
                linestyle="-" if box_was_detected else "--",
            )
        )
    for prediction in predictions:
        box_left_px, box_top_px, box_width_px, box_height_px = prediction["bbox"]
        panel.add_patch(
            Rectangle(
                (box_left_px, box_top_px),
                box_width_px,
                box_height_px,
                fill=False,
                edgecolor=PREDICTION_COLOR,
                linewidth=prediction_line_width,
            )
        )
    panel.set_xlim(0, image_width_px)
    panel.set_ylim(image_height_px, 0)
    panel.axis("off")
    panel.set_title(title, fontsize=10)
    panel.legend(
        handles=[
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                linewidth=true_box_line_width,
                linestyle="-",
                label="Verdad detectada",
            ),
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                linewidth=true_box_line_width,
                linestyle="--",
                label="Verdad no detectada",
            ),
            Line2D(
                [],
                [],
                color=PREDICTION_COLOR,
                linewidth=prediction_line_width,
                label=f"Predicción (conf ≥ {DRAWING_CONFIDENCE_THRESHOLD})",
            ),
        ],
        loc="lower right",
        fontsize=8,
        facecolor="#333333",
        labelcolor="white",
        framealpha=0.9,
        handlelength=4,
    )
    figure.tight_layout()
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path_without_suffix.with_suffix(".png"), dpi=PNG_DPI)
    figure.savefig(path_without_suffix.with_suffix(".pdf"))


def main():
    """Lee la verdad y las predicciones guardadas, elige las tres imágenes de ejemplo
    y las dibuja.
    """
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    imgsz = argument_parser.parse_args().imgsz

    run_dir = OUTPUT_DIR / f"imgsz{imgsz}"
    ground_truth, _ = merge_vessel_categories(
        json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    )
    predictions = json.loads((run_dir / "predicciones.json").read_text(encoding="utf-8"))

    summary_by_image = summarize_by_image(ground_truth, predictions, DRAWING_CONFIDENCE_THRESHOLD)
    example_image_id_by_criterion = choose_example_images(summary_by_image)

    image_by_id = {image["id"]: image for image in ground_truth["images"]}
    true_boxes_by_image = group_by_image(ground_truth["annotations"])
    predictions_by_image = group_by_image(
        [
            prediction
            for prediction in predictions
            if prediction["score"] >= DRAWING_CONFIDENCE_THRESHOLD
        ]
    )
    for criterion, image_id in example_image_id_by_criterion.items():
        image_summary = summary_by_image[image_id]
        file_name = image_by_id[image_id]["file_name"]
        title = (
            f"{file_name} (imgsz {imgsz}) · embarcaciones: {len(image_summary['was_detected'])}, "
            f"detectadas {image_summary['n_detected']}, perdidas {image_summary['n_missed']} "
            f"(small {image_summary['n_missed_small']}) · falsos positivos: "
            f"{image_summary['n_false_positives']}"
        )
        print(f"{criterion}: {title}")
        draw_example(
            IMAGES_DIR / file_name,
            true_boxes_by_image.get(image_id, []),
            image_summary["was_detected"],
            predictions_by_image.get(image_id, []),
            title,
            run_dir / "figuras" / f"ejemplo_{criterion}",
        )
    print(f"Figuras en {run_dir / 'figuras'}/")


if __name__ == "__main__":
    main()
