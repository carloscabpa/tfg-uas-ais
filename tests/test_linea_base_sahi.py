# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de la línea base con SAHI, con objetos falsos (sin SAHI, pesos ni red)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import experimento2_hibrido
import linea_base_sahi
import linea_base_yolo

# Índice de `boat` en las clases COCO de Ultralytics.
BOAT_CLASS_INDEX = 8


def make_fake_object_prediction(box_xyxy, confidence, class_name="boat"):
    """Una predicción con la forma de las de SAHI: ``.bbox.to_xyxy()``, ``.score.value``
    y ``.category.name``. La confianza llega como número de NumPy, igual que en SAHI."""
    return SimpleNamespace(bbox=SimpleNamespace(to_xyxy=lambda: list(box_xyxy)),
                           score=SimpleNamespace(value=np.float32(confidence)),
                           category=SimpleNamespace(name=class_name))


def make_image(image_id, file_name, width=100, height=50):
    """Una imagen de la verdad en formato COCO."""
    return {"id": image_id, "file_name": file_name, "width": width, "height": height}


class FakePredictImage:
    """Imita la predicción por trozos de una imagen: devuelve lo fijado para cada ruta
    y guarda las rutas con las que se la llama."""

    def __init__(self, result_by_path):
        self.result_by_path = result_by_path
        self.called_paths = []

    def __call__(self, image_path):
        self.called_paths.append(image_path)
        return self.result_by_path[image_path]


# --- Configuración (SAH-01, SAH-02) ---


@pytest.mark.parametrize("variant_name, postprocess_type, match_metric", [
    ("nms", "NMS", "IOU"),
    ("greedynmm", "GREEDYNMM", "IOS"),
])
def test_sah01_argumentos_de_sahi_explicitos(variant_name, postprocess_type, match_metric):
    """SAH-01: trozos de 512 px con solape 0,2, imagen entera, unión con solape 0,5 por
    clase, sin el cambio automático de SAHI; las dos variantes solo difieren en cómo se
    juntan las cajas. Si cambiara un valor por defecto de SAHI, no nos afecta."""
    variant = linea_base_sahi.SAHI_VARIANT_BY_NAME[variant_name]
    assert linea_base_sahi.build_slicing_arguments(variant) == {
        "slice_height": 512, "slice_width": 512,
        "overlap_height_ratio": 0.2, "overlap_width_ratio": 0.2,
        "perform_standard_pred": True,
        "postprocess_type": postprocess_type, "postprocess_match_metric": match_metric,
        "postprocess_match_threshold": 0.5, "postprocess_class_agnostic": False,
        "force_postprocess_type": True, "verbose": 0,
    }


def test_sah01_variantes():
    """SAH-01c: la principal es nms, con la confianza de la línea base (0,001); la de
    GREEDYNMM usa la confianza del experimento 2 (0,25). Cada una escribe en su carpeta."""
    nms_variant = linea_base_sahi.SAHI_VARIANT_BY_NAME["nms"]
    greedynmm_variant = linea_base_sahi.SAHI_VARIANT_BY_NAME["greedynmm"]
    assert linea_base_sahi.MAIN_SAHI_VARIANT == "nms"
    assert nms_variant.confidence_threshold == linea_base_yolo.CONFIDENCE_THRESHOLD
    assert greedynmm_variant.confidence_threshold == experimento2_hibrido.MIN_CONFIDENCE
    assert nms_variant.output_dir == Path("runs/linea_base_sahi")
    assert greedynmm_variant.output_dir == Path("runs/linea_base_sahi_greedynmm")


def test_sah01_mismos_valores_que_la_linea_base():
    """SAH-01b: confianza, NMS, máximo de cajas, dispositivo y rutas son los de la línea
    base; la unión de SAHI usa el mismo IoU que su NMS; imgsz es el de Ultralytics (640)."""
    assert linea_base_sahi.CONFIDENCE_THRESHOLD == linea_base_yolo.CONFIDENCE_THRESHOLD == 0.001
    assert linea_base_sahi.NMS_IOU_THRESHOLD == linea_base_yolo.NMS_IOU_THRESHOLD
    assert linea_base_sahi.POSTPROCESS_MATCH_THRESHOLD == linea_base_yolo.NMS_IOU_THRESHOLD
    assert linea_base_sahi.MAX_DETECTIONS_PER_IMAGE == linea_base_yolo.MAX_DETECTIONS_PER_IMAGE
    assert linea_base_sahi.DEVICE == linea_base_yolo.DEVICE
    assert linea_base_sahi.GROUND_TRUTH_PATH == linea_base_yolo.GROUND_TRUTH_PATH
    assert linea_base_sahi.IMAGES_DIR == linea_base_yolo.IMAGES_DIR
    assert linea_base_sahi.SLICE_IMGSZ == linea_base_yolo.DEFAULT_IMGSZ == 640


def test_sah02_configure_ultralytics_overrides():
    """SAH-02: escribe clase, IoU de la NMS y máximo de cajas; conserva lo que ya había."""
    yolo_model = SimpleNamespace(overrides={"imgsz": 640, "task": "detect"})
    linea_base_sahi.configure_ultralytics_overrides(yolo_model, BOAT_CLASS_INDEX, 0.5, 300)
    assert yolo_model.overrides == {"imgsz": 640, "task": "detect", "classes": [BOAT_CLASS_INDEX],
                                    "iou": 0.5, "max_det": 300}


def test_sah03_sin_pesos_se_detiene_antes_de_cargar_nada(tmp_path, monkeypatch):
    """SAH-03: si el fichero de pesos no existe, se para con el error de
    require_model_file antes de importar Ultralytics o SAHI (así nada se descarga).
    Las dos importaciones se bloquean: si se intentaran antes de la comprobación,
    saldría ImportError en lugar de FileNotFoundError."""
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setitem(sys.modules, "sahi.models.ultralytics", None)
    with pytest.raises(FileNotFoundError, match="no lo descarga solo"):
        linea_base_sahi.load_sahi_model(tmp_path / "no_existe.pt", "cpu", 0.001)


# --- Predicciones de SAHI (SAH-04, SAH-05) ---


def test_sah04_convert_sahi_predictions():
    """SAH-04: cajas xyxy y confianzas como números de Python, en el orden recibido."""
    boxes_xyxy, confidences = linea_base_sahi.convert_sahi_predictions(
        [make_fake_object_prediction([1, 2, 30, 40], 0.5),
         make_fake_object_prediction([5.5, 6, 7, 8], 0.25)], "boat")
    assert boxes_xyxy == [[1.0, 2.0, 30.0, 40.0], [5.5, 6.0, 7.0, 8.0]]
    assert confidences == [0.5, 0.25]
    assert all(type(confidence) is float for confidence in confidences)


def test_sah04_convert_sahi_predictions_rechaza_otra_clase():
    """SAH-04b: una predicción de otra clase (la configuración no se respetó) para el script."""
    with pytest.raises(ValueError, match="person"):
        linea_base_sahi.convert_sahi_predictions(
            [make_fake_object_prediction([1, 2, 3, 4], 0.9),
             make_fake_object_prediction([1, 2, 3, 4], 0.8, class_name="person")], "boat")


def test_sah04_convert_sahi_predictions_sin_cajas():
    """SAH-04c: sin predicciones, dos listas vacías."""
    assert linea_base_sahi.convert_sahi_predictions([], "boat") == ([], [])


def test_sah05_keep_top_detections():
    """SAH-05: con máximo 2 quedan las dos de más confianza, de mayor a menor."""
    boxes_xyxy = [[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3], [3, 3, 4, 4]]
    assert linea_base_sahi.keep_top_detections(boxes_xyxy, [0.1, 0.9, 0.3, 0.5], 2) == (
        [[1, 1, 2, 2], [3, 3, 4, 4]], [0.9, 0.5])


def test_sah05_keep_top_detections_empate_conserva_el_orden():
    """SAH-05b: con la misma confianza, la que llegó antes."""
    assert linea_base_sahi.keep_top_detections([["a"], ["b"], ["c"]], [0.5, 0.5, 0.5], 2) == (
        [["a"], ["b"]], [0.5, 0.5])


def test_sah05_keep_top_detections_con_menos_cajas_que_el_maximo():
    """SAH-05c: con tantas cajas como el máximo, o menos, no se quita ninguna."""
    assert linea_base_sahi.keep_top_detections([["a"], ["b"]], [0.2, 0.7], 2) == (
        [["b"], ["a"]], [0.7, 0.2])
    assert linea_base_sahi.keep_top_detections([], [], 2) == ([], [])


def test_sah05_keep_top_detections_longitudes_distintas():
    """SAH-05d: distinto número de cajas que de confianzas: ValueError."""
    with pytest.raises(ValueError):
        linea_base_sahi.keep_top_detections([["a"]], [0.2, 0.7], 2)


# --- run_sliced_inference (SAH-06) ---


def test_sah06_run_sliced_inference_usa_el_id_de_la_anotacion_y_una_llamada_por_imagen():
    """SAH-06: imágenes en orden b (id 20), a (id 10): cada caja va al id de su imagen,
    y se llama una vez por imagen con su ruta en images_dir."""
    images_dir = Path("val")
    predict_image = FakePredictImage({
        images_dir / "b.jpg": ([[0, 0, 5, 5]], [0.7], (100, 50)),
        images_dir / "a.jpg": ([[10, 20, 50, 40]], [0.9], (100, 50)),
    })
    result = linea_base_sahi.run_sliced_inference(
        predict_image, [make_image(20, "b.jpg"), make_image(10, "a.jpg")], images_dir, 300)
    assert predict_image.called_paths == [images_dir / "b.jpg", images_dir / "a.jpg"]
    assert [(prediction["image_id"], prediction["bbox"], prediction["score"])
            for prediction in result.predictions] == [
        (20, [0.0, 0.0, 5.0, 5.0], 0.7), (10, [10.0, 20.0, 40.0, 20.0], 0.9)]
    assert set(result.elapsed_s_by_image_id) == {10, 20}


def test_sah06_run_sliced_inference_aplica_el_maximo_por_imagen_y_cuenta_las_recortadas():
    """SAH-06b: con máximo 2, la imagen de 3 cajas se recorta (cuenta como recortada) y la
    de exactamente 2 no; una imagen sin cajas no aporta nada."""
    predict_image = FakePredictImage({
        Path("a.jpg"): ([[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]], [0.1, 0.9, 0.5], (100, 50)),
        Path("b.jpg"): ([[0, 0, 1, 1], [1, 1, 2, 2]], [0.3, 0.4], (100, 50)),
        Path("c.jpg"): ([], [], (100, 50)),
    })
    result = linea_base_sahi.run_sliced_inference(
        predict_image, [make_image(1, "a.jpg"), make_image(2, "b.jpg"), make_image(3, "c.jpg")],
        Path("."), 2)
    assert [(prediction["image_id"], prediction["score"]) for prediction in result.predictions] == [
        (1, 0.9), (1, 0.5), (2, 0.4), (2, 0.3)]
    assert result.n_capped_images == 1


def test_sah06_run_sliced_inference_rechaza_un_tamano_distinto_del_anotado():
    """SAH-06c: si SAHI lee la imagen girada (50 × 100 en vez de 100 × 50), las cajas no
    casarían con la verdad: ValueError."""
    predict_image = FakePredictImage({Path("a.jpg"): ([], [], (50, 100))})
    with pytest.raises(ValueError, match="a.jpg"):
        linea_base_sahi.run_sliced_inference(predict_image, [make_image(1, "a.jpg")], Path("."),
                                             300)


# --- Prueba corta y tiempos (SAH-07, SAH-08) ---


def test_sah07_select_pilot_images():
    """SAH-07: tamaños por frecuencia (4 de 30 × 20, 2 de 10 × 10, 2 de 20 × 10 y 1 de 5 × 5);
    con 2 tamaños y empate entre 10 × 10 y 20 × 10 gana el menor; de cada uno, las 2 de
    menor id; el resultado, ordenado por id."""
    images = ([make_image(image_id, f"{image_id}.jpg", 30, 20) for image_id in (9, 3, 7, 1)]
              + [make_image(image_id, f"{image_id}.jpg", 20, 10) for image_id in (2, 4)]
              + [make_image(image_id, f"{image_id}.jpg", 10, 10) for image_id in (8, 6)]
              + [make_image(5, "5.jpg", 5, 5)])
    pilot_images = linea_base_sahi.select_pilot_images(images, n_sizes=2, n_images_per_size=2)
    assert [image["id"] for image in pilot_images] == [1, 3, 6, 8]


def test_sah08_summarize_time_by_image_size():
    """SAH-08: media de los tiempos de cada tamaño de imagen, sin la primera imagen
    procesada (la 9, con la puesta en marcha: 60 s), aunque no sea la de menor id."""
    images = [make_image(9, "z.jpg", 100, 50), make_image(1, "a.jpg", 100, 50),
              make_image(2, "b.jpg", 100, 50), make_image(3, "c.jpg", 20, 10)]
    assert linea_base_sahi.summarize_time_by_image_size(
        images, {9: 60.0, 1: 1.0, 2: 3.0, 3: 0.5}) == {
        "100x50": {"n_images": 2, "mean_time_per_image_s": 2.0},
        "20x10": {"n_images": 1, "mean_time_per_image_s": 0.5},
    }
