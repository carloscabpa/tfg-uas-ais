# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Curva de operación en el híbrido (A9): comprobación con imágenes reales.

Pregunta: ¿la curva de δ del simulador (``curva_operacion.py``) se parece a la del
sistema completo, con las imágenes de SeaDronesSee, la georreferenciación real y
un detector real? Aquí no se elige nada: δ se lee de ``configs/delta_elegido.json``
(fijado en la calibración del simulador) y solo se marca.

Diseño (decisión del autor, 14/12):

- Mismo barrido que en el simulador (``curva_operacion.build_sweep_points``): δ de
  0 a 3 en pasos de 0,25, k_border {2; 2,5; 3}, k_gate {2,75; 3; 3,5}, uno cada
  vez, más el punto «sin ambigüedad».
- Todo lo demás, como el experimento 2 (``experimento2_hibrido.py``, que no se
  modifica: se reutilizan sus funciones): las 931 imágenes, los barcos con el
  error de georreferenciación sorteado, el AIS simulado, la variante **con**
  barcos de fuera de la foto y los retrasos de 0 y 30 s.
- Dos detectores: el perfecto (cajas anotadas) y SAHI-GREEDYNMM (predicciones
  guardadas). Se preparan los cuatro del experimento 2 porque el flujo aleatorio
  de georef de cada uno depende de su posición en la lista; si no, SAHI-GREEDYNMM
  tendría otras σ y los recuentos no serían los del experimento 2.
- 50 semillas nuevas, 200.000–200.049, con la misma forma de semilla que el
  experimento 2 (``[20261214, flujo, semilla, imagen]``); el experimento 2 usó
  0–99. Cada imagen y semilla se simula una vez y se correlaciona con todos los
  puntos (números aleatorios comunes).
- Métricas como en el simulador, por sitio (mar del Norte, lago y total), en % de
  las detecciones (cociente de sumas): a revisión; error sin aviso y sus partes
  (error peligroso, falsa alarma y falsos positivos del detector que el operador
  da por buenos). Intervalos bootstrap por imagen (las detecciones de una foto
  comparten telemetría), con los mismos remuestreos para todos los puntos.
- Coste marginal por tramos de δ y diferencia pareada k_border 2 − 2,5, como en el
  simulador.

Salidas (en ``runs/curva_operacion/hibrido/``, no versionada):
``recuentos_por_imagen.csv`` (sumados entre semillas, una fila por imagen,
detector, retraso y punto), ``resumen.csv``, ``coste_marginal.csv``,
``diferencias_pareadas.csv`` y ``parametros.json``.

Uso (desde la raíz del repo):
uv run --no-sync python scripts/curva_operacion_hibrido.py [--n-seeds 50] [--output-dir ...]
uv run --no-sync python scripts/curva_operacion_hibrido.py --from-counts
  (solo ``diferencias_pareadas.csv``, a partir del ``recuentos_por_imagen.csv`` que
  haya en ``--output-dir``, sin repetir el barrido)
"""

import argparse
import csv
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

# scripts/ está en las rutas de búsqueda al ejecutar desde la raíz (y en los
# tests, gracias a tests/conftest.py).
import curva_operacion as operating_curve
import experimento2_hibrido as experiment2
import georreferenciar_seadronessee as georef_script
from tfg_uas_ais.ais.estimation import estimate_positions
from tfg_uas_ais.correlation.correlate import CorrelationConfig, correlate
from tfg_uas_ais.datamodel import CorrelationResult
from tfg_uas_ais.detection.sources import load_stored_predictions
from tfg_uas_ais.evaluation.hybrid_outcomes import (
    FALSE_POSITIVE_CATEGORIES,
    HYBRID_OUTCOMES,
    OUTCOME_GROUPS,
)
from tfg_uas_ais.ingest.seadronessee import select_usable_images
from tfg_uas_ais.scenarios.generator import assign_ais_identities

# --- Parámetros ------------------------------------------------------------------------

# 50 semillas por imagen (decisión del autor, 14/12): la mitad que el experimento 2,
# porque aquí cada semilla se correlaciona con 20 puntos. Nuevas: el experimento 2
# usó 0–99.
SEEDS = tuple(range(200_000, 200_050))
# Detectores que se correlacionan (decisión del autor, 14/12): el techo (perfecto)
# y el mejor detector real del experimento 2 en el mar del Norte.
DETECTORS = ("perfecto", "sahi_greedynmm")
# Los cuatro detectores del experimento 2, en su orden (el perfecto primero).
EXPERIMENT2_DETECTORS = ("perfecto",) + tuple(experiment2.PREDICTIONS_PATH_BY_DETECTOR)
# s, retrasos de los mensajes AIS: los del experimento 2 (D19).
AIS_DELAYS_S = (0.0, 30.0)
OUTPUT_DIR = Path("runs/curva_operacion/hibrido")

# Columnas que se guardan de cada corrida: detecciones, los siete casos, la
# categoría de los falsos positivos del detector y los tres grupos del operador.
COUNT_COLUMNS = (("n_detections",) + HYBRID_OUTCOMES
                 + tuple(experiment2.FALSE_POSITIVE_COLUMN_BY_CATEGORY[category]
                         for category in FALSE_POSITIVE_CATEGORIES)
                 + OUTCOME_GROUPS)
# Métricas del resumen: columnas que suma el numerador (el denominador es siempre
# n_detections). El error sin aviso se separa en sus tres partes.
NUMERATOR_COLUMNS_BY_METRIC = {
    "review": ("review",),
    "silent_error": ("silent_error",),
    "dangerous_error": ("compatible_wrong",),  # error peligroso
    "false_alarm": ("no_ais_wrong",),  # falsa alarma
    # falsos positivos del detector que el operador da por buenos
    "false_positive_silent": ("false_positive_compatible", "false_positive_no_ais"),
    "resolved": ("resolved",),
}
SUMMARY_METRICS = tuple(NUMERATOR_COLUMNS_BY_METRIC)
# Códigos de las tablas en la semilla de los remuestreos (decisión nuestra), para
# que los del resumen y los del coste marginal no coincidan.
SUMMARY_TABLE_CODE = 2
MARGINAL_COST_TABLE_CODE = 3
PAIRED_DIFFERENCE_TABLE_CODE = 4


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


# --- Preparación ------------------------------------------------------------------------


def prepare_images(coco: dict, predictions_by_image_id_by_detector: dict[str, dict]
                   ) -> list[experiment2.PreparedImage]:
    """Imágenes utilizables, por id creciente, preparadas como en el experimento 2.

    Exige las predicciones de los tres detectores reales del experimento 2 en su
    orden: el flujo aleatorio de georef de cada detector depende de su posición.
    """
    _require(tuple(predictions_by_image_id_by_detector)
             == tuple(experiment2.PREDICTIONS_PATH_BY_DETECTOR),
             f"hacen falta las predicciones de {tuple(experiment2.PREDICTIONS_PATH_BY_DETECTOR)}"
             f" en ese orden (recibido: {tuple(predictions_by_image_id_by_detector)})")
    detectors = experiment2.build_detectors(predictions_by_image_id_by_detector)
    usable_images, _ = select_usable_images(coco["images"])
    usable_images = sorted(usable_images, key=lambda image: image["id"])
    return [experiment2.prepare_image(coco, image, detectors) for image in usable_images]


# --- Una imagen y una semilla --------------------------------------------------------------


def relabel_ambiguous_as_compatible(results: list[CorrelationResult]) -> list[CorrelationResult]:
    """Resultados del punto «sin ambigüedad»: cada ambigua pasa a compatible.

    La pareja no cambia; solo deja de avisarse al operador.
    """
    return [dataclasses.replace(result, category="compatible")
            if result.category == "ambigua" else result
            for result in results]


def run_image_seed_sweep(
    prepared: experiment2.PreparedImage, *, seed: int, first_vessel_id: int,
    out_of_photo_first_vessel_id: int, ais_class_by_vessel_id: dict[int, str],
    mmsi_by_vessel_id: dict[int, int], sweep_points, detectors=DETECTORS,
    ais_delays_s=AIS_DELAYS_S,
) -> list[dict]:
    """Una imagen con una semilla: barcos y mensajes una vez por retraso, y cada
    detector correlacionado con cada punto del barrido y con «sin ambigüedad».

    Barcos, mensajes y posiciones AIS se generan exactamente como
    ``experimento2_hibrido.run_image_seed`` con la variante con barcos de fuera.
    Devuelve una fila por (detector, retraso, punto) con ``COUNT_COLUMNS``.
    """
    inside_vessels, out_of_photo_vessels = experiment2.simulate_image_vessels(
        prepared, seed=seed, first_vessel_id=first_vessel_id,
        out_of_photo_first_vessel_id=out_of_photo_first_vessel_id,
        ais_class_by_vessel_id=ais_class_by_vessel_id, mmsi_by_vessel_id=mmsi_by_vessel_id,
        scenario_config=experiment2.SCENARIO_CONFIG, add_georef_error=True)
    vessels = inside_vessels + out_of_photo_vessels
    point_keys_and_configs = [((point.parameter, point.value), point.config)
                              for point in sweep_points]
    rows = []
    for ais_delay_s in ais_delays_s:
        inside_messages, out_of_photo_messages = experiment2.simulate_ais_messages(
            prepared, inside_vessels, out_of_photo_vessels, seed=seed, ais_delay_s=ais_delay_s,
            scenario_config=experiment2.SCENARIO_CONFIG)
        # Igual que la variante con barcos de fuera del experimento 2: todos los
        # mensajes juntos, ordenados por MMSI.
        messages = sorted(inside_messages + out_of_photo_messages,
                          key=lambda message: message.mmsi)
        ais_positions = estimate_positions(messages, prepared.frame.timestamp_utc,
                                           experiment2.AIS_CONFIG)
        for detector in detectors:
            detections = prepared.georeferenced_frame_by_detector[detector].detections
            # Los puntos que coinciden con la referencia (δ = 1, k_border = 2,5,
            # k_gate = 3) son la misma configuración: se correlaciona una vez.
            results_by_config: dict[CorrelationConfig, list] = {}

            def correlate_once(config: CorrelationConfig) -> list:
                """Correlaciona con ``config`` (o reutiliza el resultado si ya está)."""
                if config not in results_by_config:
                    results_by_config[config] = correlate(detections, ais_positions,
                                                          prepared.footprint, config)
                return results_by_config[config]

            results_by_point = [(point_key, correlate_once(config))
                                for point_key, config in point_keys_and_configs]
            results_by_point.append(((operating_curve.NO_AMBIGUITY, None),
                                     relabel_ambiguous_as_compatible(
                                         correlate_once(operating_curve.CORRELATION_CONFIG))))
            for (parameter, value), results in results_by_point:
                counts = experiment2.evaluate_run(results, prepared=prepared, detector=detector,
                                                  inside_vessels=inside_vessels, vessels=vessels)
                rows.append({"detector": detector, "ais_delay_s": ais_delay_s,
                             "parameter": parameter, "value": value,
                             **{column: counts[column] for column in COUNT_COLUMNS}})
    return rows


def run_sweep(prepared_images: list[experiment2.PreparedImage], seeds, sweep_points, *,
              detectors=DETECTORS, ais_delays_s=AIS_DELAYS_S) -> dict[tuple, dict[str, int]]:
    """Todas las semillas e imágenes. Devuelve los recuentos sumados entre semillas
    por (detector, retraso, parámetro, valor, imagen): es lo que necesita el
    bootstrap por imagen.

    Las identidades (AIS sí o no, clase, MMSI) se reparten entre los barcos de
    todas las fotos a la vez, como en el experimento 2.
    """
    first_vessel_id_by_image_id, n_observed_total = (
        experiment2.compute_first_vessel_id_by_image_id(prepared_images))
    summed_counts_by_key: dict[tuple, dict[str, int]] = {}
    for seed in seeds:
        ais_class_by_vessel_id, mmsi_by_vessel_id = assign_ais_identities(
            n_observed_total, experiment2.SCENARIO_CONFIG,
            experiment2.make_rng(experiment2.IDENTITY_STREAM, seed))
        for prepared in prepared_images:
            image_id = prepared.image["id"]
            for row in run_image_seed_sweep(
                    prepared, seed=seed, first_vessel_id=first_vessel_id_by_image_id[image_id],
                    out_of_photo_first_vessel_id=n_observed_total,
                    ais_class_by_vessel_id=ais_class_by_vessel_id,
                    mmsi_by_vessel_id=mmsi_by_vessel_id, sweep_points=sweep_points,
                    detectors=detectors, ais_delays_s=ais_delays_s):
                key = (row["detector"], row["ais_delay_s"], row["parameter"], row["value"],
                       image_id)
                summed_counts = summed_counts_by_key.setdefault(
                    key, {column: 0 for column in COUNT_COLUMNS})
                for column in COUNT_COLUMNS:
                    summed_counts[column] += row[column]
    return summed_counts_by_key


# --- Resúmenes ------------------------------------------------------------------------------


def collect_metric_counts(summed_counts_by_key: dict, arm: tuple, image_ids: list[int],
                          metric: str) -> tuple[list[int], list[int]]:
    """Numerador y detecciones de una métrica en cada imagen de un brazo
    (detector, retraso, parámetro, valor)."""
    counts_by_image = [summed_counts_by_key[(*arm, image_id)] for image_id in image_ids]
    numerators = [sum(counts[column] for column in NUMERATOR_COLUMNS_BY_METRIC[metric])
                  for counts in counts_by_image]
    return numerators, [counts["n_detections"] for counts in counts_by_image]


def make_bootstrap_rng(table_code: int, site: str, detector: str, ais_delay_s: float,
                       metric: str) -> np.random.Generator:
    """Generador de los remuestreos de una tabla, un sitio, un detector, un retraso y
    una métrica. No depende del punto: todos los puntos usan los mismos remuestreos."""
    return np.random.default_rng([
        operating_curve.BOOTSTRAP_SEED, table_code, experiment2.SITE_LABELS.index(site),
        EXPERIMENT2_DETECTORS.index(detector), int(round(ais_delay_s)),
        SUMMARY_METRICS.index(metric)])


def build_note_by_point() -> dict[tuple, str]:
    """Nota de cada punto del barrido (la misma que en el simulador)."""
    note_by_point = {(point.parameter, point.value): operating_curve.describe_sweep_point(point)
                     for point in operating_curve.build_sweep_points(
                         operating_curve.CORRELATION_CONFIG)}
    note_by_point[(operating_curve.NO_AMBIGUITY, None)] = operating_curve.NO_AMBIGUITY_NOTE
    return note_by_point


def summarize(summed_counts_by_key: dict, site_by_image_id: dict[int, str],
              image_ids: list[int], *, detectors, ais_delays_s, point_keys,
              n_resamples: int = operating_curve.N_BOOTSTRAP_RESAMPLES) -> list[dict]:
    """Una fila por (sitio, detector, retraso, punto): cada métrica en % de las
    detecciones (cociente de sumas) con su intervalo bootstrap por imagen
    (``experimento2_hibrido.summarize_ratio``)."""
    note_by_point = build_note_by_point()
    summary_rows = []
    for site in experiment2.SITE_LABELS:
        site_image_ids = experiment2.select_site_image_ids(image_ids, site_by_image_id, site)
        for detector in detectors:
            for ais_delay_s in ais_delays_s:
                for parameter, value in point_keys:
                    arm = (detector, ais_delay_s, parameter, value)
                    summary_row = {"site": site, "detector": detector,
                                   "ais_delay_s": ais_delay_s, "parameter": parameter,
                                   "value": value, "n_images": len(site_image_ids)}
                    for metric in SUMMARY_METRICS:
                        numerators, totals = collect_metric_counts(
                            summed_counts_by_key, arm, site_image_ids, metric)
                        ratio = experiment2.summarize_ratio(
                            numerators, totals, n_resamples=n_resamples,
                            rng=make_bootstrap_rng(SUMMARY_TABLE_CODE, site, detector,
                                                   ais_delay_s, metric))
                        summary_row["n_detections"] = ratio["denominator"]
                        summary_row[f"{metric}_pct"] = ratio["value_pct"]
                        summary_row[f"{metric}_ci_low_pct"] = ratio["ci_low_pct"]
                        summary_row[f"{metric}_ci_high_pct"] = ratio["ci_high_pct"]
                    summary_row["note"] = note_by_point.get((parameter, value), "")
                    summary_rows.append(summary_row)
    return summary_rows


def compute_marginal_costs(summed_counts_by_key: dict, site_by_image_id: dict[int, str],
                           image_ids: list[int], *, detectors, ais_delays_s,
                           segments=operating_curve.MARGINAL_COST_SEGMENTS,
                           n_resamples: int = operating_curve.N_BOOTSTRAP_RESAMPLES
                           ) -> list[dict]:
    """Coste marginal de cada tramo de δ por sitio, detector y retraso, como en el
    simulador: subida de la revisión y bajada del error sin aviso (en puntos de %,
    con intervalo bootstrap pareado por imagen, ``summarize_difference``) y
    revisiones por punto de error quitado."""
    cost_rows = []
    for site in experiment2.SITE_LABELS:
        site_image_ids = experiment2.select_site_image_ids(image_ids, site_by_image_id, site)
        for detector in detectors:
            for ais_delay_s in ais_delays_s:
                for from_margin, to_margin in segments:
                    from_arm = (detector, ais_delay_s, "ambiguity_margin", from_margin)
                    to_arm = (detector, ais_delay_s, "ambiguity_margin", to_margin)
                    review_increase = experiment2.summarize_difference(
                        *collect_metric_counts(summed_counts_by_key, to_arm, site_image_ids,
                                               "review"),
                        *collect_metric_counts(summed_counts_by_key, from_arm, site_image_ids,
                                               "review"),
                        n_resamples=n_resamples,
                        rng=make_bootstrap_rng(MARGINAL_COST_TABLE_CODE, site, detector,
                                               ais_delay_s, "review"))
                    silent_error_decrease = experiment2.summarize_difference(
                        *collect_metric_counts(summed_counts_by_key, from_arm, site_image_ids,
                                               "silent_error"),
                        *collect_metric_counts(summed_counts_by_key, to_arm, site_image_ids,
                                               "silent_error"),
                        n_resamples=n_resamples,
                        rng=make_bootstrap_rng(MARGINAL_COST_TABLE_CODE, site, detector,
                                               ais_delay_s, "silent_error"))
                    cost_rows.append({
                        "site": site, "detector": detector, "ais_delay_s": ais_delay_s,
                        "from_margin": from_margin, "to_margin": to_margin,
                        "review_from_pct": review_increase["value_b_pct"],
                        "review_to_pct": review_increase["value_a_pct"],
                        "review_increase_pp": review_increase["difference_pp"],
                        "review_increase_ci_low_pp": review_increase["ci_low_pp"],
                        "review_increase_ci_high_pp": review_increase["ci_high_pp"],
                        "silent_error_from_pct": silent_error_decrease["value_a_pct"],
                        "silent_error_to_pct": silent_error_decrease["value_b_pct"],
                        "silent_error_decrease_pp": silent_error_decrease["difference_pp"],
                        "silent_error_decrease_ci_low_pp": silent_error_decrease["ci_low_pp"],
                        "silent_error_decrease_ci_high_pp":
                            silent_error_decrease["ci_high_pp"],
                        "reviews_per_error_point": operating_curve.compute_reviews_per_error_point(
                            review_increase["difference_pp"],
                            silent_error_decrease["difference_pp"]),
                    })
    return cost_rows


def compute_paired_differences(summed_counts_by_key: dict, site_by_image_id: dict[int, str],
                               image_ids: list[int], *, detectors, ais_delays_s,
                               comparisons=operating_curve.PAIRED_COMPARISONS,
                               n_resamples: int = operating_curve.N_BOOTSTRAP_RESAMPLES
                               ) -> list[dict]:
    """Diferencia pareada A − B (en puntos de %) de la revisión y del error sin aviso
    entre dos puntos del barrido, por sitio, detector y retraso, con su intervalo
    bootstrap pareado por imagen (``experimento2_hibrido.summarize_difference``).

    Las comparaciones son las del simulador (``curva_operacion.PAIRED_COMPARISONS``:
    k_border = 2 frente a 2,5). Como las dos configuraciones se corrieron con las
    mismas semillas e imágenes, se comparan imagen a imagen.
    """
    difference_rows = []
    for site in experiment2.SITE_LABELS:
        site_image_ids = experiment2.select_site_image_ids(image_ids, site_by_image_id, site)
        for detector in detectors:
            for ais_delay_s in ais_delays_s:
                for point_a, point_b in comparisons:
                    for metric in operating_curve.PAIRED_METRICS:
                        difference = experiment2.summarize_difference(
                            *collect_metric_counts(summed_counts_by_key,
                                                   (detector, ais_delay_s, *point_a),
                                                   site_image_ids, metric),
                            *collect_metric_counts(summed_counts_by_key,
                                                   (detector, ais_delay_s, *point_b),
                                                   site_image_ids, metric),
                            n_resamples=n_resamples,
                            rng=make_bootstrap_rng(PAIRED_DIFFERENCE_TABLE_CODE, site,
                                                   detector, ais_delay_s, metric))
                        difference_rows.append({
                            "site": site, "detector": detector, "ais_delay_s": ais_delay_s,
                            "point_a": operating_curve.format_point(*point_a),
                            "point_b": operating_curve.format_point(*point_b),
                            "metric": metric,
                            "value_a_pct": difference["value_a_pct"],
                            "value_b_pct": difference["value_b_pct"],
                            "difference_pp": difference["difference_pp"],
                            "ci_low_pp": difference["ci_low_pp"],
                            "ci_high_pp": difference["ci_high_pp"],
                            "is_significant": difference["is_significant"],
                        })
    return difference_rows


# --- Ejecución -------------------------------------------------------------------------------


def write_counts_csv(path: Path, summed_counts_by_key: dict,
                     site_by_image_id: dict[int, str]) -> None:
    """Recuentos sumados entre semillas: una fila por imagen, detector, retraso y punto."""
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(("image_id", "site", "detector", "ais_delay_s", "parameter",
                             "value") + COUNT_COLUMNS)
        for (detector, ais_delay_s, parameter, value, image_id), counts \
                in summed_counts_by_key.items():
            csv_writer.writerow([image_id, site_by_image_id[image_id], detector, ais_delay_s,
                                 parameter, value] + [counts[column] for column in COUNT_COLUMNS])


def read_counts_csv(path: Path) -> tuple[dict, dict[int, str], list[int]]:
    """Lee lo que escribe ``write_counts_csv``: los recuentos por (detector, retraso,
    parámetro, valor, imagen), el sitio de cada imagen y las imágenes en el orden en
    que aparecen (el de la ejecución; el bootstrap remuestrea por posición).

    Sirve para recalcular tablas sin repetir el barrido. El punto «sin ambigüedad»
    no tiene valor (se escribe vacío y se lee como None).
    """
    summed_counts_by_key: dict[tuple, dict[str, int]] = {}
    site_by_image_id: dict[int, str] = {}
    with open(path, newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            image_id = int(row["image_id"])
            site_by_image_id.setdefault(image_id, row["site"])
            value = (None if row["parameter"] == operating_curve.NO_AMBIGUITY
                     else float(row["value"]))
            key = (row["detector"], float(row["ais_delay_s"]), row["parameter"], value,
                   image_id)
            _require(key not in summed_counts_by_key, f"fila repetida en {path}: {key}")
            summed_counts_by_key[key] = {column: int(row[column]) for column in COUNT_COLUMNS}
    # Los diccionarios de Python guardan el orden de inserción: el de la primera fila
    # de cada imagen.
    return summed_counts_by_key, site_by_image_id, list(site_by_image_id)


def write_paired_differences_from_counts(
        counts_path: Path, output_path: Path, *, detectors=DETECTORS,
        ais_delays_s=AIS_DELAYS_S,
        n_resamples: int = operating_curve.N_BOOTSTRAP_RESAMPLES) -> list[dict]:
    """Calcula ``diferencias_pareadas.csv`` a partir de los recuentos guardados, sin
    repetir el barrido (decisión del autor, 14/12), y la escribe en ``output_path``."""
    summed_counts_by_key, site_by_image_id, image_ids = read_counts_csv(counts_path)
    difference_rows = compute_paired_differences(
        summed_counts_by_key, site_by_image_id, image_ids, detectors=detectors,
        ais_delays_s=ais_delays_s, n_resamples=n_resamples)
    operating_curve.write_csv(output_path, difference_rows)
    return difference_rows


def run_hybrid_curve(coco: dict, predictions_by_image_id_by_detector: dict[str, dict],
                     output_dir: Path, seeds, chosen_margin_path: Path, *,
                     calibration_seeds=operating_curve.CALIBRATION_SEEDS,
                     detectors=DETECTORS, ais_delays_s=AIS_DELAYS_S,
                     n_resamples: int = operating_curve.N_BOOTSTRAP_RESAMPLES) -> dict:
    """Ejecuta la comprobación en el híbrido y escribe las salidas en ``output_dir``.

    Lee δ de ``chosen_margin_path`` (se para si no existe) y se para si alguna
    semilla es del experimento 2. Devuelve ``path_by_output``, ``chosen_margin``,
    ``summary_rows``, ``marginal_cost_rows`` y ``timing_s``.
    """
    chosen_margin = operating_curve.load_chosen_margin(chosen_margin_path, calibration_seeds)
    shared_seeds = sorted(set(seeds) & set(experiment2.SEEDS))
    _require(not shared_seeds,
             f"semillas que ya usó el experimento 2: {shared_seeds[:5]}")
    start_s = time.perf_counter()
    prepared_images = prepare_images(coco, predictions_by_image_id_by_detector)
    preparation_end_s = time.perf_counter()

    sweep_points = operating_curve.build_sweep_points(operating_curve.CORRELATION_CONFIG)
    summed_counts_by_key = run_sweep(prepared_images, seeds, sweep_points, detectors=detectors,
                                     ais_delays_s=ais_delays_s)
    sweep_end_s = time.perf_counter()

    image_ids = [prepared.image["id"] for prepared in prepared_images]
    site_by_image_id = {prepared.image["id"]: prepared.frame.site for prepared in prepared_images}
    point_keys = ([(point.parameter, point.value) for point in sweep_points]
                  + [(operating_curve.NO_AMBIGUITY, None)])
    summary_rows = summarize(summed_counts_by_key, site_by_image_id, image_ids,
                             detectors=detectors, ais_delays_s=ais_delays_s,
                             point_keys=point_keys, n_resamples=n_resamples)
    marginal_cost_rows = compute_marginal_costs(
        summed_counts_by_key, site_by_image_id, image_ids, detectors=detectors,
        ais_delays_s=ais_delays_s, n_resamples=n_resamples)
    paired_difference_rows = compute_paired_differences(
        summed_counts_by_key, site_by_image_id, image_ids, detectors=detectors,
        ais_delays_s=ais_delays_s, n_resamples=n_resamples)
    summary_end_s = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    path_by_output = {"recuentos": output_dir / "recuentos_por_imagen.csv",
                      "resumen": output_dir / "resumen.csv",
                      "coste_marginal": output_dir / "coste_marginal.csv",
                      "diferencias_pareadas": output_dir / "diferencias_pareadas.csv",
                      "parametros": output_dir / "parametros.json"}
    write_counts_csv(path_by_output["recuentos"], summed_counts_by_key, site_by_image_id)
    operating_curve.write_csv(path_by_output["resumen"], summary_rows)
    operating_curve.write_csv(path_by_output["coste_marginal"], marginal_cost_rows)
    operating_curve.write_csv(path_by_output["diferencias_pareadas"], paired_difference_rows)
    n_image_seeds = len(prepared_images) * len(seeds)
    timing_s = {
        "preparation": preparation_end_s - start_s,
        "sweep": sweep_end_s - preparation_end_s,
        "sweep_per_image_seed_ms": (1000 * (sweep_end_s - preparation_end_s) / n_image_seeds
                                    if n_image_seeds else None),
        "summaries": summary_end_s - sweep_end_s,
    }
    parameters = {
        "seeds": operating_curve.describe_seed_range(seeds),
        "experiment_seed": experiment2.EXPERIMENT_SEED,
        "detectors": list(detectors),
        "ais_delays_s": list(ais_delays_s),
        "variant": experiment2.MAIN_VARIANT,
        "chosen_margin": chosen_margin,
        "chosen_margin_path": str(chosen_margin_path),
        "n_images_by_site": {site: sum(1 for image_site in site_by_image_id.values()
                                       if image_site == site)
                             for site in sorted(set(site_by_image_id.values()))},
        "sweep": {"ambiguity_margin": list(operating_curve.AMBIGUITY_MARGINS),
                  "borderline_pair_cost": list(operating_curve.BORDERLINE_PAIR_COSTS),
                  "max_pair_cost": list(operating_curve.MAX_PAIR_COSTS)},
        "symbol_by_parameter": operating_curve.SYMBOL_BY_PARAMETER,
        "marginal_cost_segments": [list(segment)
                                   for segment in operating_curve.MARGINAL_COST_SEGMENTS],
        "paired_comparisons": [[operating_curve.format_point(*point_a),
                                operating_curve.format_point(*point_b)]
                               for point_a, point_b in operating_curve.PAIRED_COMPARISONS],
        "n_bootstrap_resamples": n_resamples,
        "bootstrap_seed": operating_curve.BOOTSTRAP_SEED,
        "timing_s": timing_s,
    }
    path_by_output["parametros"].write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"path_by_output": path_by_output, "chosen_margin": chosen_margin,
            "summary_rows": summary_rows, "marginal_cost_rows": marginal_cost_rows,
            "timing_s": timing_s}


def format_cell(value: float | None, n_decimals: int = 1) -> str:
    """Número con ancho fijo para las tablas de la consola, o «—» si no hay dato."""
    return f"{'—':>5}" if value is None else f"{value:5.{n_decimals}f}"


def print_tables(summary_rows: list[dict], marginal_cost_rows: list[dict]) -> None:
    """Imprime la curva de δ y el coste marginal de cada sitio, detector y retraso."""
    for site in (experiment2.NORTH_SEA_SITE, experiment2.LAKE_CONSTANCE_SITE):
        for detector in DETECTORS:
            for ais_delay_s in AIS_DELAYS_S:
                print(f"\n{experiment2.SITE_TITLE[site]}, {detector}, "
                      f"retraso {operating_curve.format_number(ais_delay_s)} s")
                print("   δ      revisión % [IC 95 %]    error sin aviso % [IC 95 %]  "
                      "peligroso  falsa al.  FP sin aviso")
                for row in summary_rows:
                    if (row["site"], row["detector"], row["ais_delay_s"]) != (
                            site, detector, ais_delay_s):
                        continue
                    if row["parameter"] not in ("ambiguity_margin",
                                                operating_curve.NO_AMBIGUITY):
                        continue
                    label = ("sin amb." if row["parameter"] == operating_curve.NO_AMBIGUITY
                             else f"{row['value']:.2f}")
                    print(f"{label:>8}  {format_cell(row['review_pct'])} "
                          f"[{format_cell(row['review_ci_low_pct'])};"
                          f" {format_cell(row['review_ci_high_pct'])}]   "
                          f"{format_cell(row['silent_error_pct'])} "
                          f"[{format_cell(row['silent_error_ci_low_pct'])};"
                          f" {format_cell(row['silent_error_ci_high_pct'])}]     "
                          f"{format_cell(row['dangerous_error_pct'])}      "
                          f"{format_cell(row['false_alarm_pct'])}      "
                          f"{format_cell(row['false_positive_silent_pct'])}")
                print("  tramo δ    revisiones por punto de error quitado")
                for row in marginal_cost_rows:
                    if (row["site"], row["detector"], row["ais_delay_s"]) == (
                            site, detector, ais_delay_s):
                        print(f"  {row['from_margin']:.1f} → {row['to_margin']:.1f}    "
                              f"{format_cell(row['reviews_per_error_point'])}")


def main() -> None:
    """Ejecuta la comprobación con los parámetros del principio (o los de la línea de
    órdenes) e imprime las tablas."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--n-seeds", type=int, default=len(SEEDS))
    argument_parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    argument_parser.add_argument(
        "--from-counts", action="store_true",
        help="solo diferencias_pareadas.csv, desde los recuentos guardados")
    arguments = argument_parser.parse_args()

    if arguments.from_counts:
        output_path = arguments.output_dir / "diferencias_pareadas.csv"
        difference_rows = write_paired_differences_from_counts(
            arguments.output_dir / "recuentos_por_imagen.csv", output_path)
        for row in difference_rows:
            print(f"{row['site']:>15} {row['detector']:>15} {row['ais_delay_s']:4.0f} s  "
                  f"{row['point_a']} − {row['point_b']}  {row['metric']:>12}: "
                  f"{format_cell(row['value_a_pct'])} − {format_cell(row['value_b_pct'])} = "
                  f"{format_cell(row['difference_pp'])} pp "
                  f"[{format_cell(row['ci_low_pp'])}; {format_cell(row['ci_high_pp'])}]")
        print(f"Escrito: {output_path}")
        return

    predictions_by_image_id_by_detector = {
        detector_name: load_stored_predictions(predictions_path)
        for detector_name, predictions_path in experiment2.PREDICTIONS_PATH_BY_DETECTOR.items()}
    result = run_hybrid_curve(georef_script.load_annotations(georef_script.ANNOTATIONS_PATH),
                              predictions_by_image_id_by_detector, arguments.output_dir,
                              SEEDS[:arguments.n_seeds], operating_curve.CHOSEN_MARGIN_PATH)
    print_tables(result["summary_rows"], result["marginal_cost_rows"])
    print(f"\nδ fijado en la calibración del simulador: "
          f"{operating_curve.format_number(result['chosen_margin'])}")
    print(f"Tiempos (s): {result['timing_s']}")
    for path in result["path_by_output"].values():
        print(f"Escrito: {path}")


if __name__ == "__main__":
    main()
