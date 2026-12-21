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

> La numeración corresponde a la memoria de la tercera entrega (diciembre de
> 2026). Los experimentos se repetirán con los cambios del predepósito y esta
> sección se actualizará.

Cómo repetir las tablas de resultados de la memoria. Las órdenes se ejecutan
desde la raíz del repositorio; SeaDronesSee y los pesos de YOLO son los de la
sección [Datos y modelo](#datos-y-modelo). Las tablas 14 y 15 deben generarse
antes que la 18, que reutiliza las predicciones guardadas de YOLO y SAHI; las
tablas 17 y 19 son independientes. Los tiempos se midieron en un MacBook Pro
M3 Max.

### Tabla 14 · Línea base de detección

| Paso | Orden | Necesita |
|---|---|---|
| 1 | `uv run --no-sync python scripts/linea_base_yolo.py` | SeaDronesSee y pesos de YOLO |
| 2 | `uv run --no-sync python scripts/linea_base_yolo.py --imgsz 1280` | SeaDronesSee y pesos de YOLO |

Valores: `runs/linea_base_yolo/imgsz640/metricas.json` (columna 640 px) y
`runs/linea_base_yolo/imgsz1280/metricas.json` (columna 1.280 px).

### Tabla 15 · Comparación con la inferencia por porciones

Requiere haber generado antes la Tabla 14 (los dos tamaños).

| Paso | Orden | Necesita |
|---|---|---|
| 1 | `uv run --no-sync python scripts/linea_base_sahi.py` | SeaDronesSee y pesos de YOLO |
| 2 | `uv run --no-sync python scripts/linea_base_sahi.py --variant greedynmm` | SeaDronesSee y pesos de YOLO |
| 3 | `uv run --no-sync python scripts/comparar_detectores.py` | SeaDronesSee (anotaciones) y los pasos anteriores |
| 4 | `uv run --no-sync python scripts/analisis_falsos_positivos.py` | SeaDronesSee (anotaciones) y los pasos anteriores |

Los pasos 1 y 2 tardan unos 25 minutos cada uno.

Valores, en `runs/linea_base_sahi/`, apartado de todas las imágenes:

- `comparacion_detectores.md`: AP, precisión, embarcaciones pequeñas
  encontradas (*recall small* con confianza ≥ 0,25) y tiempo por imagen.
- `analisis_falsos_positivos.md`: falsos positivos y embarcaciones encontradas
  (columna «aciertos» dividida entre las 2.534 embarcaciones anotadas).

### Tabla 17 · Experimento 1 agrupado

| Paso | Orden | Necesita |
|---|---|---|
| 1 | `uv run --no-sync python scripts/experimento1_edad_ais.py` | Nada |
| 2 | `uv run --no-sync python scripts/tabla_tres_grupos_experimento1.py` | La salida del paso 1 |

Valores: `runs/experimento1_tres_grupos/tabla_cociente_de_sumas.csv`, columna
`ratio_of_sums_pct`.

El paso 2 no sobrescribe nada: si `runs/experimento1_tres_grupos/` ya contiene
una ejecución anterior, se detiene y hay que indicar otra carpeta con
`--output-dir <carpeta>`.

### Tabla 18 · Experimento 2 según el detector

Requiere haber generado antes las tablas 14 y 15.

| Paso | Orden | Necesita |
|---|---|---|
| 1 | `uv run --no-sync python scripts/experimento2_hibrido.py` | SeaDronesSee (anotaciones) y las predicciones guardadas de YOLO y SAHI |

Tarda unos 9 minutos.

Valores: `runs/experimento2_hibrido/resumen.csv`, columna `value_pct`, en las
filas con `ais_delay_s` = 0 y `variant` = `with_out_of_photo`, para cada
`site` y `detector`: `vessel_pair_right` (pareja correcta),
`detector_false_positive` (falsos positivos) y `silent_error` (error sin
aviso).

### Tabla 19 · Coste de reducir el error sin aviso

| Paso | Orden | Necesita |
|---|---|---|
| 1 (opcional) | `uv run --no-sync python scripts/curva_operacion.py --phase calibration` | Nada |
| 2 | `uv run --no-sync python scripts/curva_operacion.py --phase evaluation` | `configs/delta_elegido.json` |

Valores: `runs/curva_operacion/evaluacion/coste_marginal.csv`, columna
`reviews_per_error_point`, en las filas con `n_vessels` = 5, `ais_delay_s` = 0
y 30, y cada tramo de δ (`from_margin` → `to_margin`).

La calibración es opcional: la evaluación lee el δ elegido de
`configs/delta_elegido.json`, que está en el repositorio. Si se ejecuta,
reescribe ese fichero; `git diff configs/delta_elegido.json` permite comprobar
si ha cambiado.

## Licencia

GNU AGPL-3.0 (ver `LICENSE`), la misma que Ultralytics YOLO, del que depende.