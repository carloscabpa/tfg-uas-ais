# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Interfaz mínima (demo provisional): sube una imagen y detecta embarcaciones con YOLO.

Uso (desde la raíz del repo): uv run --no-sync streamlit run src/tfg_uas_ais/app/main.py
"""

import streamlit as st
from PIL import Image
from ultralytics import YOLO


@st.cache_resource
def cargar_modelo():
    """Carga YOLO una sola vez; Streamlit reutiliza el mismo objeto en cada reejecución del script."""
    return YOLO("models/yolo26n.pt")


st.title("Detector de embarcaciones (demo)")
modelo = cargar_modelo()

archivo = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])

if archivo is not None:
    imagen = Image.open(archivo)
    # Solo la clase boat de COCO, en la GPU del Mac (MPS). El resto, con los valores por
    # defecto de Ultralytics para predecir: confianza mínima 0,25 e imgsz 640 (default.yaml).
    resultado = modelo.predict(imagen, classes=[8], device="mps")[0]

    # plot() devuelve la imagen con las cajas dibujadas, con los colores en orden BGR (OpenCV).
    st.image(resultado.plot(), channels="BGR")
    st.write(f"Embarcaciones detectadas: {len(resultado.boxes)}")
    for confianza in resultado.boxes.conf.tolist():
        st.write(f"- confianza {confianza:.2f}")
