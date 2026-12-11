# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Interfaz mínima (demo provisional): sube una imagen y detecta embarcaciones con YOLO.

Uso (desde la raíz del repo): uv run --no-sync streamlit run src/tfg_uas_ais/app/main.py
"""

import streamlit as st
from PIL import Image
from ultralytics import YOLO

from tfg_uas_ais.detection.coco_eval import find_class_index
from tfg_uas_ais.detection.model_file import MODEL_CLASS_NAME, MODEL_PATH, require_model_file

DEVICE = "mps"  # GPU del Mac (Apple Silicon)


@st.cache_resource
def load_model():
    """Carga YOLO una sola vez; Streamlit reutiliza el mismo objeto en cada reejecución del script."""
    return YOLO(str(MODEL_PATH))


st.title("Detector de embarcaciones (demo)")

# Antes de cargar los pesos, se comprueba que el fichero existe: si no,
# Ultralytics los descargaría de internet sin avisar. Si falta, el motivo se
# muestra en un recuadro rojo y la app se detiene aquí, sin dejar subir imágenes.
try:
    require_model_file(MODEL_PATH)
except FileNotFoundError as missing_file_error:
    st.error(str(missing_file_error))
    st.stop()

model = load_model()
# Número de la clase de barco en el modelo (model.names guarda número → nombre).
# Se busca por su nombre porque ese número cambia si se afina el modelo con otras clases.
class_index = find_class_index(model.names, MODEL_CLASS_NAME)

uploaded_file = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    # Solo la clase boat de COCO, en la GPU del Mac (MPS). El resto, con los valores por
    # defecto de Ultralytics para predecir: confianza mínima 0,25 e imgsz 640 (default.yaml).
    yolo_result = model.predict(image, classes=[class_index], device=DEVICE)[0]

    # plot() devuelve la imagen con las cajas dibujadas, con los colores en orden BGR (OpenCV).
    st.image(yolo_result.plot(), channels="BGR")
    st.write(f"Embarcaciones detectadas: {len(yolo_result.boxes)}")
    for confidence in yolo_result.boxes.conf.tolist():
        # Dos decimales: suficiente para leer la confianza.
        st.write(f"- confianza {confidence:.2f}")
