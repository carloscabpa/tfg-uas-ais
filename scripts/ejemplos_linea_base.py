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

Solo se dibujan y cuentan las predicciones con confianza ≥ ``UMBRAL_CONF_DIBUJO``.
Una embarcación está «detectada» si se empareja con una de ellas según la
regla de ``coco_eval.emparejar_uno_a_uno`` (IoU ≥ 0,5, uno a uno).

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
from linea_base_yolo import CARPETA_IMAGENES, CARPETA_SALIDA, IMGSZ_POR_DEFECTO, RUTA_VERDAD
from tfg_uas_ais.detection.coco_eval import (
    agrupar_por_imagen,
    emparejar_uno_a_uno,
    fusionar_embarcaciones,
)

UMBRAL_CONF_DIBUJO = 0.25  # confianza mínima para dibujar (valor por defecto de Ultralytics)
# COCOeval considera small un área en [0, 32²], con los dos extremos incluidos.
AREA_MAXIMA_SMALL = 32**2
# La imagen de fondo se reduce a este ancho para que el PDF no pese decenas de MB;
# las cajas se dibujan en píxeles de la imagen original (parámetro extent).
ANCHO_MAXIMO_FONDO_PX = 1920
COLOR_VERDAD = "#1a9641"
COLOR_PREDICCION = "#d7191c"


def resumen_por_imagen(verdad_fusionada, predicciones, umbral_conf):
    """Para cada imagen: qué cajas verdaderas se detectan y cuántos aciertos, pérdidas y FP hay.

    Devuelve ``{image_id: {"detectada", "n_aciertos", "n_perdidas",
    "n_perdidas_small", "n_falsos_positivos"}}`` para **todas** las imágenes
    de la verdad. ``detectada`` es una lista de booleanos en el orden de las
    anotaciones de esa imagen.
    """
    verdad_por_imagen = agrupar_por_imagen(verdad_fusionada["annotations"])
    seguras = [p for p in predicciones if p["score"] >= umbral_conf]
    predicciones_por_imagen = agrupar_por_imagen(seguras)

    resumen = {}
    for imagen in verdad_fusionada["images"]:
        image_id = imagen["id"]
        cajas = verdad_por_imagen.get(image_id, [])
        predichas = predicciones_por_imagen.get(image_id, [])
        detectada = emparejar_uno_a_uno(predichas, cajas)
        n_aciertos = sum(detectada)
        resumen[image_id] = {
            "detectada": detectada,
            "n_aciertos": n_aciertos,
            "n_perdidas": len(cajas) - n_aciertos,
            "n_perdidas_small": sum(
                1 for caja, si in zip(cajas, detectada) if not si and caja["area"] <= AREA_MAXIMA_SMALL
            ),
            # Uno a uno: cada acierto consume exactamente una predicción.
            "n_falsos_positivos": len(predichas) - n_aciertos,
        }
    return resumen


def elegir_ejemplos(resumen):
    """Elige el ``image_id`` de cada ejemplo según los criterios del docstring del módulo.

    ``max`` con una tupla compara primero el criterio principal y después los
    desempates; ``-image_id`` hace que, a igualdad, gane el id menor.
    """
    return {
        "aciertos": max(
            resumen, key=lambda i: (resumen[i]["n_aciertos"], -resumen[i]["n_perdidas"], -i)
        ),
        "pequenas_perdidas": max(resumen, key=lambda i: (resumen[i]["n_perdidas_small"], -i)),
        "falsos_positivos": max(resumen, key=lambda i: (resumen[i]["n_falsos_positivos"], -i)),
    }


def dibujar_ejemplo(ruta_imagen, cajas_verdad, detectada, predicciones, titulo, ruta_sin_extension):
    """Dibuja la imagen con sus cajas y la guarda en PNG y PDF.

    ``cajas_verdad`` y ``predicciones`` en formato COCO (``bbox`` = [x, y, ancho, alto]).
    """
    with Image.open(ruta_imagen) as original:
        ancho, alto = original.size
        fondo = original.convert("RGB")
    fondo.thumbnail((ANCHO_MAXIMO_FONDO_PX, ANCHO_MAXIMO_FONDO_PX))

    figura = Figure(figsize=(12, 12 * alto / ancho + 0.6))
    ejes = figura.add_subplot()
    # extent: el fondo reducido ocupa las coordenadas de la imagen original.
    ejes.imshow(fondo, extent=(0, ancho, alto, 0))
    for caja, si in zip(cajas_verdad, detectada):
        x, y, w, h = caja["bbox"]
        ejes.add_patch(
            Rectangle((x, y), w, h, fill=False, edgecolor=COLOR_VERDAD, linewidth=1.8,
                      linestyle="-" if si else "--")
        )
    for prediccion in predicciones:
        x, y, w, h = prediccion["bbox"]
        ejes.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=COLOR_PREDICCION, linewidth=1.0))
    ejes.set_xlim(0, ancho)
    ejes.set_ylim(alto, 0)
    ejes.axis("off")
    ejes.set_title(titulo, fontsize=10)
    ejes.legend(
        handles=[
            Line2D([], [], color=COLOR_VERDAD, linestyle="-", label="Verdad detectada"),
            Line2D([], [], color=COLOR_VERDAD, linestyle="--", label="Verdad no detectada"),
            Line2D([], [], color=COLOR_PREDICCION, label=f"Predicción (conf ≥ {UMBRAL_CONF_DIBUJO})"),
        ],
        loc="lower right",
        fontsize=8,
    )
    figura.tight_layout()
    ruta_sin_extension.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta_sin_extension.with_suffix(".png"), dpi=150)
    figura.savefig(ruta_sin_extension.with_suffix(".pdf"))


def main():
    analizador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analizador.add_argument("--imgsz", type=int, default=IMGSZ_POR_DEFECTO)
    imgsz = analizador.parse_args().imgsz

    carpeta = CARPETA_SALIDA / f"imgsz{imgsz}"
    verdad, _ = fusionar_embarcaciones(json.loads(RUTA_VERDAD.read_text(encoding="utf-8")))
    predicciones = json.loads((carpeta / "predicciones.json").read_text(encoding="utf-8"))

    resumen = resumen_por_imagen(verdad, predicciones, UMBRAL_CONF_DIBUJO)
    ejemplos = elegir_ejemplos(resumen)

    imagenes = {imagen["id"]: imagen for imagen in verdad["images"]}
    verdad_por_imagen = agrupar_por_imagen(verdad["annotations"])
    predicciones_por_imagen = agrupar_por_imagen(
        [p for p in predicciones if p["score"] >= UMBRAL_CONF_DIBUJO]
    )
    for criterio, image_id in ejemplos.items():
        datos = resumen[image_id]
        nombre = imagenes[image_id]["file_name"]
        titulo = (
            f"{nombre} (imgsz {imgsz}) · embarcaciones: {len(datos['detectada'])}, "
            f"detectadas {datos['n_aciertos']}, perdidas {datos['n_perdidas']} "
            f"(small {datos['n_perdidas_small']}) · falsos positivos: {datos['n_falsos_positivos']}"
        )
        print(f"{criterio}: {titulo}")
        dibujar_ejemplo(
            CARPETA_IMAGENES / nombre,
            verdad_por_imagen.get(image_id, []),
            datos["detectada"],
            predicciones_por_imagen.get(image_id, []),
            titulo,
            carpeta / "figuras" / f"ejemplo_{criterio}",
        )
    print(f"Figuras en {carpeta / 'figuras'}/")


if __name__ == "__main__":
    main()
