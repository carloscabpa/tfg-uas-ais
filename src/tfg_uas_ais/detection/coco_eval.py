# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Evaluación de un detector con las métricas estándar de COCO (``pycocotools``).

Se usa para la línea base del detector sobre la validación de SeaDronesSee:

1. ``fusionar_embarcaciones``: la verdad de SeaDronesSee tiene ``boat`` y
   ``jetski`` por separado; se fusionan en una sola categoría «embarcación».
   El resto de categorías (nadadores, boyas, salvavidas) se descarta: si el
   detector marca una boya como barco, esa predicción no coincide con ninguna
   embarcación y cuenta como falso positivo.
2. ``ids_por_nombre`` y ``predicciones_a_coco``: pasan las cajas de
   Ultralytics al formato de resultados de COCO. El ``image_id`` se obtiene
   siempre buscando el nombre del fichero en el JSON de la verdad, nunca por
   el orden de lectura de las imágenes.
3. ``evaluar_coco``: ejecuta ``COCOeval`` (la implementación de referencia de
   la mAP de COCO) y devuelve sus 12 métricas en un diccionario.
4. ``recall_por_subcategoria``: qué fracción de los ``boat`` y de los
   ``jetski`` se detecta, con la regla de ``REGLA_RECALL_SUBCATEGORIA``.
   Una AP solo de ``jetski`` no tendría sentido (cada barco bien detectado
   contaría como falso positivo), por eso por subcategoría se da solo recall.

Formato de COCO: las cajas son ``[x, y, ancho, alto]`` en píxeles de la
imagen original, con ``(x, y)`` la esquina superior izquierda.
"""

import copy
import warnings

import numpy as np
from pycocotools import mask as mascaras_coco
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Ids de las categorías de SeaDronesSee que forman la clase «embarcación».
IDS_EMBARCACION_SEADRONESSEE = {2: "boat", 3: "jetski"}
# Categoría única de la verdad fusionada.
ID_EMBARCACION = 1
NOMBRE_EMBARCACION = "embarcacion"

# Nombres de las 12 métricas de COCOeval.stats, en su orden (ver
# COCOeval.summarize). AP = precisión media; AR = recall medio. Sin umbral,
# se promedia en IoU 0,50:0,05:0,95. small/medium/large: área de la caja
# verdadera < 32², entre 32² y 96², > 96² píxeles de la imagen original.
NOMBRES_METRICAS_COCO = (
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR1",
    "AR10",
    "AR100",
    "AR_small",
    "AR_medium",
    "AR_large",
)

UMBRAL_IOU_RECALL = 0.5

# Texto que se copia en metricas.json para saber exactamente qué cifra se cita.
REGLA_RECALL_SUBCATEGORIA = (
    "Por imagen, emparejamiento uno a uno: las predicciones se recorren por "
    "confianza descendente (con empate, en el orden en que llegan) y cada una "
    "se empareja con la caja verdadera aún libre de mayor IoU, si ese IoU es "
    f">= {UMBRAL_IOU_RECALL}. Se usan todas las predicciones guardadas (sin "
    "el límite de 100 por imagen de COCOeval), es decir, el recall máximo con "
    "el umbral de confianza de la inferencia. Recall de una subcategoría = "
    "cajas verdaderas emparejadas / cajas verdaderas de esa subcategoría."
)


def fusionar_embarcaciones(verdad, ids_origen=IDS_EMBARCACION_SEADRONESSEE):
    """Devuelve una copia de la verdad con ``boat`` y ``jetski`` fusionadas.

    - Se conservan **todas** las imágenes (también las que no tienen barcos:
      sus predicciones son falsos positivos).
    - Solo se conservan las anotaciones de ``ids_origen``; pasan a la
      categoría ``ID_EMBARCACION``. La categoría original se guarda en
      ``categoria_original`` para el recall por subcategoría.
    - Se añade ``iscrowd = 0``: COCOeval lo lee al calcular el IoU y
      SeaDronesSee no lo trae.
    - Si falta ``area``, se calcula como ancho × alto. COCOeval usa este
      campo (no la caja) para clasificar en small/medium/large.

    Devuelve ``(verdad_fusionada, n_areas_calculadas)``.
    """
    anotaciones = []
    n_areas_calculadas = 0
    for anotacion in verdad["annotations"]:
        if anotacion["category_id"] not in ids_origen:
            continue
        nueva = copy.deepcopy(anotacion)
        nueva["categoria_original"] = anotacion["category_id"]
        nueva["category_id"] = ID_EMBARCACION
        nueva["iscrowd"] = 0
        if "area" not in nueva:
            _, _, ancho, alto = nueva["bbox"]
            nueva["area"] = ancho * alto
            n_areas_calculadas += 1
        anotaciones.append(nueva)

    if n_areas_calculadas > 0:
        warnings.warn(
            f"{n_areas_calculadas} anotaciones sin 'area': se ha calculado como ancho × alto."
        )

    fusionada = {
        "images": copy.deepcopy(verdad["images"]),
        "annotations": anotaciones,
        "categories": [{"id": ID_EMBARCACION, "name": NOMBRE_EMBARCACION}],
    }
    return fusionada, n_areas_calculadas


def ids_por_nombre(verdad):
    """Diccionario ``file_name → image_id`` de la verdad.

    Lanza ``ValueError`` si dos imágenes tienen el mismo nombre: entonces el
    nombre no identificaría la imagen.
    """
    ids = {}
    for imagen in verdad["images"]:
        nombre = imagen["file_name"]
        if nombre in ids:
            raise ValueError(f"Nombre de imagen repetido en la verdad: {nombre}")
        ids[nombre] = imagen["id"]
    return ids


def indice_de_clase(nombres, nombre_buscado):
    """Índice de la clase ``nombre_buscado`` en ``model.names`` de Ultralytics.

    ``nombres`` es un diccionario ``índice → nombre``. Lanza ``ValueError`` si
    el nombre no aparece exactamente una vez (así no se usa un índice escrito
    a mano que podría no corresponder al modelo cargado).
    """
    indices = [indice for indice, nombre in nombres.items() if nombre == nombre_buscado]
    if len(indices) != 1:
        raise ValueError(
            f"La clase {nombre_buscado!r} aparece {len(indices)} veces en los nombres del modelo"
        )
    return indices[0]


def predicciones_a_coco(image_id, cajas_xyxy, confianzas, category_id=ID_EMBARCACION):
    """Convierte las cajas de una imagen al formato de resultados de COCO.

    ``cajas_xyxy``: una fila ``[x1, y1, x2, y2]`` por caja (esquinas superior
    izquierda e inferior derecha, como ``boxes.xyxy`` de Ultralytics).
    COCO quiere ``[x, y, ancho, alto]``: ``ancho = x2 − x1``, ``alto = y2 − y1``.

    Devuelve una lista de diccionarios ``{image_id, category_id, bbox, score}``.
    """
    cajas = np.asarray(cajas_xyxy, dtype=float).reshape(-1, 4)
    confianzas = np.asarray(confianzas, dtype=float).reshape(-1)
    if len(cajas) != len(confianzas):
        raise ValueError(f"{len(cajas)} cajas y {len(confianzas)} confianzas: deben coincidir")

    resultados = []
    for (x1, y1, x2, y2), confianza in zip(cajas, confianzas):
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Caja con la esquina final antes que la inicial: {[x1, y1, x2, y2]}")
        resultados.append(
            {
                "image_id": int(image_id),
                "category_id": int(category_id),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(confianza),
            }
        )
    return resultados


def evaluar_coco(verdad, resultados):
    """Ejecuta COCOeval (cajas) y devuelve sus 12 métricas en un diccionario.

    ``verdad``: diccionario de COCO (p. ej., el de ``fusionar_embarcaciones``).
    ``resultados``: lista de predicciones (p. ej., de ``predicciones_a_coco``).
    Se evalúan todas las imágenes de la verdad con los parámetros por defecto
    de COCO. Una métrica vale −1 si no hay cajas verdaderas de ese tamaño.
    COCOeval imprime su resumen por pantalla.
    """
    if len(resultados) == 0:
        # loadRes de pycocotools falla con un IndexError poco claro.
        raise ValueError("No hay predicciones: COCOeval no puede evaluar una lista vacía")

    coco_verdad = COCO()
    coco_verdad.dataset = copy.deepcopy(verdad)
    coco_verdad.createIndex()
    # loadRes modifica las predicciones (añade id, area…): se le pasa una copia.
    coco_predicciones = coco_verdad.loadRes(copy.deepcopy(resultados))

    evaluacion = COCOeval(coco_verdad, coco_predicciones, iouType="bbox")
    evaluacion.evaluate()
    evaluacion.accumulate()
    evaluacion.summarize()
    return {nombre: float(valor) for nombre, valor in zip(NOMBRES_METRICAS_COCO, evaluacion.stats)}


def agrupar_por_imagen(elementos):
    """Agrupa anotaciones o predicciones por ``image_id``: ``{image_id: [elementos]}``.

    Dentro de cada imagen se conserva el orden de llegada.
    """
    grupos = {}
    for elemento in elementos:
        grupos.setdefault(elemento["image_id"], []).append(elemento)
    return grupos


def emparejar_uno_a_uno(predicciones, cajas_verdad):
    """Empareja las predicciones y las cajas verdaderas de **una** imagen.

    Regla de ``REGLA_RECALL_SUBCATEGORIA``: predicciones por confianza
    descendente; cada una toma la caja verdadera aún libre de mayor IoU, si
    ese IoU es ≥ ``UMBRAL_IOU_RECALL``. El IoU se calcula con la misma función
    que usa COCOeval (``pycocotools.mask.iou``), con ``iscrowd = 0``.

    Devuelve una lista de booleanos, uno por caja verdadera y en su orden:
    ``True`` si se ha emparejado con alguna predicción. Como el emparejamiento
    es uno a uno, las predicciones emparejadas son tantas como los ``True``.
    """
    if len(predicciones) == 0 or len(cajas_verdad) == 0:
        return [False] * len(cajas_verdad)
    # sorted es estable: con la misma confianza se mantiene el orden de llegada.
    predicciones = sorted(predicciones, key=lambda p: p["score"], reverse=True)
    iou = mascaras_coco.iou(
        [p["bbox"] for p in predicciones],
        [a["bbox"] for a in cajas_verdad],
        [0] * len(cajas_verdad),  # iscrowd = 0 en todas
    )
    emparejada = [False] * len(cajas_verdad)
    for fila in iou:  # una fila por predicción, de mayor a menor confianza
        candidatas = [
            indice
            for indice in range(len(cajas_verdad))
            if not emparejada[indice] and fila[indice] >= UMBRAL_IOU_RECALL
        ]
        if candidatas:
            # max devuelve la primera si hay empate de IoU.
            mejor = max(candidatas, key=lambda indice: fila[indice])
            emparejada[mejor] = True
    return emparejada


def recall_por_subcategoria(verdad_fusionada, resultados, nombres=IDS_EMBARCACION_SEADRONESSEE):
    """Recall por subcategoría original (``boat``, ``jetski``) a IoU ≥ 0,5.

    Regla exacta en ``REGLA_RECALL_SUBCATEGORIA`` (``emparejar_uno_a_uno``).
    Se programa aparte porque COCOeval no informa por subcategoría de la verdad.

    Devuelve ``{nombre: {"n_verdad", "n_detectadas", "recall"}}``; ``recall``
    es ``None`` si no hay cajas verdaderas de esa subcategoría.
    """
    verdad_por_imagen = agrupar_por_imagen(verdad_fusionada["annotations"])
    predicciones_por_imagen = agrupar_por_imagen(resultados)

    n_verdad = {categoria: 0 for categoria in nombres}
    n_detectadas = {categoria: 0 for categoria in nombres}

    for image_id, cajas_verdad in verdad_por_imagen.items():
        predicciones = predicciones_por_imagen.get(image_id, [])
        emparejada = emparejar_uno_a_uno(predicciones, cajas_verdad)
        for anotacion, detectada in zip(cajas_verdad, emparejada):
            n_verdad[anotacion["categoria_original"]] += 1
            if detectada:
                n_detectadas[anotacion["categoria_original"]] += 1

    return {
        nombre: {
            "n_verdad": n_verdad[categoria],
            "n_detectadas": n_detectadas[categoria],
            "recall": n_detectadas[categoria] / n_verdad[categoria] if n_verdad[categoria] else None,
        }
        for categoria, nombre in nombres.items()
    }
