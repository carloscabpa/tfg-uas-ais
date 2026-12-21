# tfg-uas-ais

Prototipo de apoyo a la vigilancia marítimo-portuaria. Detecta embarcaciones
en imágenes de dron, las georreferencia y contrasta sus posiciones con los
registros AIS, teniendo en cuenta la incertidumbre de posición y la antigüedad
de la información AIS. Cada caso se clasifica como asociación compatible,
situación ambigua, detección sin correspondencia AIS o AIS sin detección, para
que lo revise un operador.

Trabajo Fin de Grado en Ingeniería Informática (UNIR, curso 2026-2027).
Autor: Carlos A. Cabrera Padrón.

## Requisitos

- Python 3.11
- [uv](https://docs.astral.sh/uv/) para gestionar el entorno y las dependencias

## Instalación

```bash
git clone https://github.com/carloscabpa/tfg-uas-ais.git
cd tfg-uas-ais
uv sync
```

`uv sync` instala las versiones exactas fijadas en `uv.lock`.

## Pruebas

```bash
uv run pytest
uv run pytest --cov=tfg_uas_ais   # con cobertura
```

## Datos y modelo

Ni los datos ni los pesos del modelo se incluyen en el repositorio.

- **SeaDronesSee v2** (versión comprimida): se descarga desde su web oficial
  y se coloca en `data/SeaDronesSee_v2/Compressed Version/`, con las
  carpetas `images/` y `annotations/`.
- **Pesos de YOLO26n** (preentrenados con COCO): se descargan a mano de la
  versión [v8.4.0 de ultralytics/assets](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
  y se guardan en `models/yolo26n.pt`. El programa no los descarga solo: si
  falta el fichero, se detiene e indica de dónde obtenerlo.
- **Escenarios sintéticos**: los genera el propio código
  (`src/tfg_uas_ais/scenarios/`) a partir de semillas fijas, así que no hace
  falta descargarlos.

Las salidas de los experimentos se guardan en `runs/`.

## Interfaz

```bash
uv run streamlit run src/tfg_uas_ais/app/main.py
```

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/tfg_uas_ais/ingest` | Lectura de SeaDronesSee |
| `src/tfg_uas_ais/detection` | Detección de embarcaciones (YOLO y SAHI) |
| `src/tfg_uas_ais/georef` | Georreferenciación e incertidumbre (Monte Carlo) |
| `src/tfg_uas_ais/ais` | Estimación de las posiciones AIS en el instante de la imagen |
| `src/tfg_uas_ais/correlation` | Correlación y clasificación en las cuatro categorías |
| `src/tfg_uas_ais/scenarios` | Generador de escenarios sintéticos e híbridos |
| `src/tfg_uas_ais/evaluation` | Métricas de evaluación |
| `src/tfg_uas_ais/app` | Interfaz para el operador |
| `scripts/` | Experimentos, líneas base y figuras de la memoria |
| `configs/` | Parámetros elegidos en la calibración |
| `tests/` | Pruebas automatizadas |

## Reproducir los resultados de la memoria

Pendiente: se añadirá la relación entre cada script y la tabla o figura de la
memoria que genera, con la versión final de los experimentos.

## Licencia

GNU AGPL-3.0 (ver `LICENSE`), la misma que Ultralytics YOLO, del que depende.