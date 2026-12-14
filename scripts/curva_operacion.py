# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Curva de operación de la correlación (A9), en el simulador del experimento 1.

Pregunta: ¿cuánto trabajo del operador (detecciones que van a revisión) cuesta
cada punto de error sin aviso que se quita? ¿Es δ = 1 un buen punto de trabajo
o un valor puesto a ojo?

Diseño:

- Se barren los tres umbrales de la correlación, **uno cada vez** y con los
  otros dos en sus valores actuales (k_gate = 3, k_border = 2,5, δ = 1):
  δ (``ambiguity_margin``) de 0 a 3 en pasos de 0,25; k_border
  (``borderline_pair_cost``) en {2; 2,5; 3}; k_gate (``max_pair_cost``) en
  {2,75; 3; 3,5}. Además, el punto «sin ambigüedad»: con la configuración de
  referencia, las ambiguas se cuentan como compatibles (nadie revisa nada).
- Cada escenario se genera **una vez** y se correlaciona con todos los puntos
  (números aleatorios comunes): las diferencias entre puntos se deben solo al
  umbral.
- Solo el modo normalizado (en el modo fijo el coste se mide en otra escala).
- Dos fases con semillas distintas, sin ninguna en común:
  ``--phase calibration`` (100.000–100.499) elige δ con la regla de abajo y lo
  escribe en ``configs/delta_elegido.json``, que el autor guarda en git **antes**
  de la evaluación; ``--phase evaluation`` (200.000–200.499) lee ese fichero y
  mide la curva con escenarios nuevos. La evaluación nunca cambia δ.
- **Regla de elección de δ (decisión del autor, 14/12):** δ = 1 se mantiene
  salvo que otro δ lo mejore en los dos ejes a la vez (menos % a revisión y
  menos % de error sin aviso), con intervalos al 95 % que no se solapen en
  ninguno de los dos ejes, con 5 barcos y en los retrasos de 0 y 30 s a la vez.
  Si hay varios candidatos, el más cercano a 1.

Métricas, en % de las detecciones (cociente de sumas: Σ casos / Σ detecciones
de todos los escenarios del grupo), con los grupos del operador de
``evaluation.hybrid_outcomes.count_outcome_groups``:

- **a revisión** = ambigua correcta + ambigua incorrecta;
- **error sin aviso** = error peligroso + falsa alarma, y cada parte por
  separado (δ y k_border solo mueven el error peligroso; la falsa alarma solo
  cambia con k_gate).

Intervalos: bootstrap por escenario (percentiles 2,5 y 97,5), con los mismos
remuestreos para todos los puntos de un grupo.

Salidas (en ``runs/curva_operacion/calibracion/`` o ``.../evaluacion/``, carpetas
no versionadas): ``resultados.csv`` (una fila por densidad, retraso, semilla y
punto), ``resumen.csv`` (una fila por densidad, retraso y punto),
``parametros.json`` y ``figura_curva_delta_n5`` / ``_n20`` (PNG y PDF).

Uso (desde la raíz del repo):
uv run --no-sync python scripts/curva_operacion.py --phase calibration
uv run --no-sync python scripts/curva_operacion.py --phase evaluation
"""

import argparse
import csv
import dataclasses
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
# Figure (y no pyplot): crea la figura sin ventana ni sistema gráfico; solo
# se guarda en ficheros.
from matplotlib.figure import Figure

from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.correlation.correlate import CorrelationConfig, correlate
from tfg_uas_ais.evaluation.georef_validation import (
    CONFIDENCE_LEVEL,
    compute_frame_bootstrap_interval,
)
from tfg_uas_ais.evaluation.hybrid_outcomes import (
    DETECTOR_FALSE_POSITIVE,
    FALSE_POSITIVE_CATEGORIES,
    OUTCOME_GROUPS,
    compute_paired_frame_bootstrap_difference,
    count_outcome_groups,
)
from tfg_uas_ais.evaluation.outcomes import (
    OUTCOMES,
    build_true_mmsi_by_detection,
    count_detection_outcomes,
)
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

# --- Parámetros del experimento ------------------------------------------------

# Barcos en la zona: las dos densidades de los experimentos según el caso de uso
# (D18): 5 barcos, el caso representativo, y 20, la prueba de estrés.
VESSEL_COUNTS = (5, 20)
# s, retraso fijo que se suma a la edad de todos los mensajes AIS (D19). Se para
# en 45 s porque desde 60 s (la edad máxima, AISConfig.stale_after_s) casi todos
# los mensajes son obsoletos y salen «ambigua» sea cual sea δ: la curva se
# aplanaría sin decir nada. Pasos de 15 s, los del experimento 1.
AIS_DELAYS_S = (0.0, 15.0, 30.0, 45.0)

# Semillas de cada fase (una semilla = un escenario por densidad y retraso). 500
# por fase porque cada escenario cuesta milisegundos (decisión nuestra). Empiezan
# en 100.000 y 200.000 para no coincidir con las ya usadas: 0–99 en el
# experimento 1 y 0–49 en su diagnóstico (el experimento 2 usa otra forma de
# semilla, con la lista [20261214, flujo, semilla, imagen]).
CALIBRATION_SEEDS = tuple(range(100_000, 100_500))
EVALUATION_SEEDS = tuple(range(200_000, 200_500))

# Valores barridos de cada umbral (decisión del autor, 14/12).
# δ de 0 a 3 en pasos de 0,25: por encima de 3 nada cambia, porque una
# alternativa dentro de la barrera cuesta como mucho k_gate = 3 y la pareja
# cuesta 0 o más, así que su diferencia nunca pasa de 3.
AMBIGUITY_MARGINS = tuple(0.25 * step for step in range(13))
# k_border: 2 marca como dudosas unas 12 de cada 100 parejas correctas (si el
# error de posición es normal), 2,5 (el actual) unas 3 y 3 ninguna (criterio
# apagado, porque coincide con la barrera).
BORDERLINE_PAIR_COSTS = (2.0, 2.5, 3.0)
# k_gate: con error normal se pierden unas 3 de cada 100 parejas correctas con
# 2,75, 1 de cada 100 con 3 (el actual) y 2 de cada 1.000 con 3,5. No se baja
# a 2,5 porque coincidiría con k_border y apagaría a la vez el criterio del borde.
MAX_PAIR_COSTS = (2.75, 3.0, 3.5)

# Regla de elección de δ (decisión del autor, 14/12): densidad y retrasos en los
# que tiene que darse la mejora.
RULE_VESSEL_COUNT = 5
RULE_AIS_DELAYS_S = (0.0, 30.0)
RULE_DESCRIPTION = (
    "δ = 1 se mantiene salvo que otro δ lo mejore en los dos ejes a la vez (menos % a "
    "revisión y menos % de error sin aviso), con intervalos bootstrap al 95 % que no se "
    "solapen en ninguno de los dos ejes (que se toquen cuenta como solapar), con 5 barcos "
    "y en los retrasos de 0 y 30 s a la vez. Si hay varios candidatos, el más cercano a 1; "
    "si dos están a la misma distancia, el menor.")

# Remuestreos de cada intervalo bootstrap: los mismos que en la validación de la
# georreferenciación (A7) y el experimento 2; con 2.000, los extremos del
# intervalo del 95 % apenas cambian de una semilla a otra (decisión nuestra).
N_BOOTSTRAP_RESAMPLES = 2000
# Primer número de la semilla de los remuestreos: un número fijo cualquiera
# (supuesto nuestro); solo decide qué remuestreos salen, no los escenarios.
BOOTSTRAP_SEED = 1412

OUTPUT_DIR_BY_PHASE = {"calibration": Path("runs/curva_operacion/calibracion"),
                       "evaluation": Path("runs/curva_operacion/evaluacion")}
# Fichero versionado con el δ elegido en la calibración.
CHOSEN_MARGIN_PATH = Path("configs/delta_elegido.json")

# El resto de parámetros, por defecto (los mismos que el experimento 1).
SCENARIO_CONFIG = ScenarioConfig()
AIS_CONFIG = AISConfig()
CORRELATION_CONFIG = CorrelationConfig()  # la referencia: k_gate 3, k_border 2,5, δ 1

# Símbolo de cada parámetro en la memoria, para las etiquetas de las salidas
# (CSV, parametros.json y figuras). En el código siguen los nombres de los campos
# de CorrelationConfig (decisión del autor, 14/12: k_border, no k_borde).
SYMBOL_BY_PARAMETER = {"ambiguity_margin": "δ",
                       "borderline_pair_cost": "k_border",
                       "max_pair_cost": "k_gate"}

# Nombre del punto «sin ambigüedad» (no es un valor de δ: no tiene valor).
NO_AMBIGUITY = "no_ambiguity"
NO_AMBIGUITY_NOTE = ("las ambiguas se cuentan como compatibles: nada va a revisión "
                     "(referencia, no es un valor de δ)")

# Métricas del resumen: columna del numerador en las filas de los escenarios. El
# denominador es siempre ``n_detections``.
NUMERATOR_COLUMN_BY_METRIC = {
    "review": "review",
    "silent_error": "silent_error",
    "dangerous_error": "compatible_wrong",  # error peligroso
    "false_alarm": "no_ais_wrong",  # falsa alarma
    "resolved": "resolved",
}
SUMMARY_METRICS = tuple(NUMERATOR_COLUMN_BY_METRIC)

# Comparaciones pareadas (mismos escenarios y mismos remuestreos en los dos
# brazos), solo para informar: no eligen nada (petición del autor, 14/12). Cada
# una es (punto A, punto B) y se calcula A − B.
PAIRED_COMPARISONS = ((("borderline_pair_cost", 2.0), ("borderline_pair_cost", 2.5)),)
PAIRED_METRICS = ("review", "silent_error")
# Tramos de δ del coste marginal (revisiones por punto de error quitado): de 0,5
# en 0,5, de 0 a 3. Con tramos de 0,25 el error baja a veces una fracción de punto
# y el cociente se dispara por puro ruido (decisión nuestra).
MARGINAL_COST_SEGMENTS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5),
                          (2.5, 3.0))
# Código de los remuestreos de las diferencias pareadas en la semilla del
# bootstrap, para que no coincidan con los del resumen (decisión nuestra).
PAIRED_BOOTSTRAP_CODE = 1

# Colores de la paleta Okabe-Ito (Okabe e Ito, 2008), que distinguen también las
# personas con daltonismo, y un marcador por retraso, por si se imprime en blanco
# y negro.
DELAY_STYLE = {
    0.0: {"color": "#0072B2", "marker": "o"},
    15.0: {"color": "#009E73", "marker": "^"},
    30.0: {"color": "#D55E00", "marker": "s"},
    45.0: {"color": "#CC79A7", "marker": "D"},
}
# Grises elegidos por nosotros (los del experimento 1) para que los datos destaquen.
TEXT_COLOR = "#0b0b0b"
SECONDARY_TEXT_COLOR = "#52514e"
AXIS_COLOR = "#c3c2b7"
GRID_COLOR = "#e1e0d9"
# Valores de δ que se rotulan en la figura (los demás quedan como puntos).
LABELED_MARGINS = (0.0, 1.0, 2.0, 3.0)
# Puntos por pulgada de la imagen PNG; la memoria usa el PDF.
PNG_DPI = 200


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def format_number(value: float) -> str:
    """Número con coma decimal y sin ceros sobrantes: 2.75 → «2,75», 3.0 → «3»."""
    return f"{value:g}".replace(".", ",")


# --- Puntos del barrido ------------------------------------------------------------


@dataclass(frozen=True)
class SweepPoint:
    """Un punto del barrido: qué parámetro cambia, a qué valor y la configuración
    completa de la correlación que resulta."""

    parameter: str  # nombre del campo de CorrelationConfig que cambia
    value: float
    config: CorrelationConfig


def build_sweep_points(reference_config: CorrelationConfig) -> list[SweepPoint]:
    """Todos los puntos del barrido: δ, después k_border y después k_gate.

    Cada punto cambia un solo parámetro de ``reference_config``. Los puntos que
    coinciden con la referencia (δ = 1, k_border = 2,5, k_gate = 3) se repiten en
    cada familia para que cada curva esté completa.
    """
    values_by_parameter = {"ambiguity_margin": AMBIGUITY_MARGINS,
                           "borderline_pair_cost": BORDERLINE_PAIR_COSTS,
                           "max_pair_cost": MAX_PAIR_COSTS}
    return [SweepPoint(parameter, value, replace(reference_config, **{parameter: value}))
            for parameter, values in values_by_parameter.items() for value in values]


def describe_sweep_point(point: SweepPoint) -> str:
    """Nota para la salida cuando el punto cambia cómo actúa el criterio del borde."""
    borderline_pair_cost = point.config.borderline_pair_cost
    max_pair_cost = point.config.max_pair_cost
    if borderline_pair_cost == max_pair_cost:
        return (f"criterio del borde apagado ({SYMBOL_BY_PARAMETER['borderline_pair_cost']} = "
                f"{SYMBOL_BY_PARAMETER['max_pair_cost']} = {format_number(max_pair_cost)})")
    if point.parameter == "max_pair_cost":
        return (f"con k_gate = {format_number(max_pair_cost)}, el criterio del borde solo "
                f"actúa entre {format_number(borderline_pair_cost)} y "
                f"{format_number(max_pair_cost)}")
    return ""


# --- Escenarios ----------------------------------------------------------------------


def merge_ambiguous_into_compatible(outcome_counts: dict[str, int]) -> dict[str, int]:
    """Recuentos del punto «sin ambigüedad»: cada ambigua cuenta como compatible.

    La pareja no cambia; solo deja de avisarse al operador. Por eso la ambigua
    correcta pasa a acierto y la ambigua incorrecta a error peligroso.
    """
    merged_counts = dict(outcome_counts)
    merged_counts["compatible_right"] += merged_counts["ambiguous_right"]
    merged_counts["compatible_wrong"] += merged_counts["ambiguous_wrong"]
    merged_counts["ambiguous_right"] = 0
    merged_counts["ambiguous_wrong"] = 0
    return merged_counts


def compute_group_counts(outcome_counts: dict[str, int]) -> dict[str, int]:
    """Los tres grupos del operador (resuelto, revisión, error sin aviso).

    Usa ``count_outcome_groups`` del experimento 2 para que las definiciones sean
    las mismas; en el simulador no hay falsos positivos del detector, así que se
    pasan con recuento 0.
    """
    return count_outcome_groups(
        {**outcome_counts, DETECTOR_FALSE_POSITIVE: 0},
        {category: 0 for category in FALSE_POSITIVE_CATEGORIES})


def build_scenario_row(scenario_config: ScenarioConfig, seed: int, parameter: str,
                       value: float | None, outcome_counts: dict[str, int],
                       n_detections: int) -> dict:
    """Fila de ``resultados.csv``: claves, casos y grupos de un punto en un escenario."""
    return {"n_vessels": scenario_config.n_vessels,
            "ais_delay_s": scenario_config.ais_delay_s,
            "seed": seed, "parameter": parameter, "value": value,
            "n_detections": n_detections, **outcome_counts,
            **compute_group_counts(outcome_counts)}


def run_scenario(scenario_config: ScenarioConfig, ais_config: AISConfig, seed: int,
                 sweep_points: list[SweepPoint]) -> list[dict]:
    """Genera **un** escenario y lo correlaciona con cada punto del barrido.

    Devuelve una fila por punto y, al final, la del punto «sin ambigüedad»
    (calculada con la configuración de referencia, ``CORRELATION_CONFIG``).
    """
    scenario = generate_scenario(scenario_config, seed)
    ais_positions = estimate_positions(scenario.ais_messages,
                                       scenario_config.image_timestamp_utc, ais_config)
    true_mmsi_by_detection = build_true_mmsi_by_detection(scenario)

    def count_outcomes(correlation_config: CorrelationConfig) -> tuple[dict[str, int], int]:
        """Correlaciona el escenario con una configuración y cuenta los seis casos."""
        results = correlate(scenario.detections, ais_positions, scenario.footprint,
                            correlation_config)
        return count_detection_outcomes(results, true_mmsi_by_detection)

    rows = []
    for point in sweep_points:
        outcome_counts, n_detections = count_outcomes(point.config)
        rows.append(build_scenario_row(scenario_config, seed, point.parameter, point.value,
                                       outcome_counts, n_detections))
    reference_counts, n_detections = count_outcomes(CORRELATION_CONFIG)
    rows.append(build_scenario_row(scenario_config, seed, NO_AMBIGUITY, None,
                                   merge_ambiguous_into_compatible(reference_counts),
                                   n_detections))
    return rows


def run_sweep(vessel_counts, ais_delays_s, seeds, sweep_points: list[SweepPoint]) -> list[dict]:
    """Recorre densidades × retrasos × semillas (en ese orden) con todos los puntos."""
    rows = []
    for n_vessels in vessel_counts:
        for ais_delay_s in ais_delays_s:
            scenario_config = replace(SCENARIO_CONFIG, n_vessels=n_vessels,
                                      ais_delay_s=ais_delay_s)
            for seed in seeds:
                rows.extend(run_scenario(scenario_config, AIS_CONFIG, seed, sweep_points))
    return rows


# --- Resumen ---------------------------------------------------------------------------


def make_bootstrap_rng(n_vessels: int, ais_delay_s: float, metric: str) -> np.random.Generator:
    """Generador de los remuestreos de un grupo y una métrica.

    No depende del punto del barrido: con los mismos escenarios, todos los puntos
    de un grupo usan los mismos remuestreos (números aleatorios comunes).
    """
    return np.random.default_rng([BOOTSTRAP_SEED, n_vessels, int(round(ais_delay_s)),
                                  SUMMARY_METRICS.index(metric)])


def group_scenario_rows(rows: list[dict]) -> dict[tuple, dict[tuple, dict[int, dict]]]:
    """Ordena las filas de los escenarios así: (densidad, retraso) → (parámetro,
    valor) → semilla → fila, conservando el orden de primera aparición.

    Lanza ValueError si los puntos de un grupo no tienen los mismos escenarios
    (sin eso no se podrían comparar ni remuestrear juntos).
    """
    row_by_seed_by_point_by_group: dict[tuple, dict[tuple, dict[int, dict]]] = {}
    for row in rows:
        group_key = (row["n_vessels"], row["ais_delay_s"])
        point_key = (row["parameter"], row["value"])
        row_by_seed_by_point_by_group.setdefault(group_key, {}).setdefault(
            point_key, {})[row["seed"]] = row
    for (n_vessels, ais_delay_s), row_by_seed_by_point in row_by_seed_by_point_by_group.items():
        seeds = sorted(next(iter(row_by_seed_by_point.values())))
        for (parameter, value), row_by_seed in row_by_seed_by_point.items():
            _require(sorted(row_by_seed) == seeds,
                     f"el punto ({parameter}, {value}) con {n_vessels} barcos y "
                     f"{ais_delay_s} s no tiene los mismos escenarios que los demás")
    return row_by_seed_by_point_by_group


def summarize(rows: list[dict], *, n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> list[dict]:
    """Una fila por (densidad, retraso, punto), en el orden de primera aparición.

    Para cada métrica de ``SUMMARY_METRICS``: el % como cociente de sumas
    (Σ numerador / Σ detecciones de todos los escenarios) y su intervalo
    bootstrap al 95 % remuestreando escenarios. Lanza ValueError si los puntos
    de un grupo no tienen los mismos escenarios.
    """
    note_by_point = {(point.parameter, point.value): describe_sweep_point(point)
                     for point in build_sweep_points(CORRELATION_CONFIG)}
    note_by_point[(NO_AMBIGUITY, None)] = NO_AMBIGUITY_NOTE

    summary_rows = []
    for (n_vessels, ais_delay_s), row_by_seed_by_point in group_scenario_rows(rows).items():
        for (parameter, value), row_by_seed in row_by_seed_by_point.items():
            scenario_rows = [row_by_seed[seed] for seed in sorted(row_by_seed)]
            totals = [row["n_detections"] for row in scenario_rows]
            summary_row = {"n_vessels": n_vessels, "ais_delay_s": ais_delay_s,
                           "parameter": parameter, "value": value,
                           "n_scenarios": len(scenario_rows), "n_detections": sum(totals)}
            for metric, numerator_column in NUMERATOR_COLUMN_BY_METRIC.items():
                numerators = [row[numerator_column] for row in scenario_rows]
                ci_low, ci_high = compute_frame_bootstrap_interval(
                    numerators, totals, n_resamples=n_resamples,
                    rng=make_bootstrap_rng(n_vessels, ais_delay_s, metric))
                summary_row[f"{metric}_pct"] = 100 * sum(numerators) / sum(totals)
                summary_row[f"{metric}_ci_low_pct"] = 100 * ci_low
                summary_row[f"{metric}_ci_high_pct"] = 100 * ci_high
            summary_row["note"] = note_by_point.get((parameter, value), "")
            summary_rows.append(summary_row)
    return summary_rows


# --- Comparaciones pareadas --------------------------------------------------------------------


def format_point(parameter: str, value: float) -> str:
    """Nombre corto de un punto del barrido, con el símbolo de la memoria:
    ``("borderline_pair_cost", 2.5)`` → «k_border=2,5»."""
    return f"{SYMBOL_BY_PARAMETER[parameter]}={format_number(value)}"


def make_paired_bootstrap_rng(n_vessels: int, ais_delay_s: float,
                              metric: str) -> np.random.Generator:
    """Generador de los remuestreos pareados de un grupo y una métrica. Es el mismo
    en todas las comparaciones y tramos del grupo: todas usan los mismos remuestreos."""
    return np.random.default_rng([BOOTSTRAP_SEED, PAIRED_BOOTSTRAP_CODE, n_vessels,
                                  int(round(ais_delay_s)), SUMMARY_METRICS.index(metric)])


def compute_paired_difference(row_by_seed_a: dict[int, dict], row_by_seed_b: dict[int, dict],
                              metric: str, *, rng: np.random.Generator,
                              n_resamples: int) -> dict:
    """Diferencia A − B de una métrica, en puntos de %, con su intervalo bootstrap
    **pareado**: cada remuestreo elige escenarios y se lleva los dos brazos de cada
    uno, así que lo que tienen en común los dos brazos no cuenta como diferencia.

    Cada brazo es el cociente de sumas (Σ casos / Σ detecciones). Devuelve los dos
    valores, la diferencia, el intervalo y si es significativa (el intervalo no
    incluye el 0).
    """
    seeds = sorted(row_by_seed_a)
    _require(sorted(row_by_seed_b) == seeds, "los dos brazos deben tener los mismos escenarios")
    numerator_column = NUMERATOR_COLUMN_BY_METRIC[metric]
    numerators_a = [row_by_seed_a[seed][numerator_column] for seed in seeds]
    totals_a = [row_by_seed_a[seed]["n_detections"] for seed in seeds]
    numerators_b = [row_by_seed_b[seed][numerator_column] for seed in seeds]
    totals_b = [row_by_seed_b[seed]["n_detections"] for seed in seeds]
    value_a_pct = 100 * sum(numerators_a) / sum(totals_a)
    value_b_pct = 100 * sum(numerators_b) / sum(totals_b)
    ci_low, ci_high = compute_paired_frame_bootstrap_difference(
        numerators_a, totals_a, numerators_b, totals_b, rng=rng, n_resamples=n_resamples)
    return {"value_a_pct": value_a_pct, "value_b_pct": value_b_pct,
            "difference_pp": value_a_pct - value_b_pct,
            "ci_low_pp": 100 * ci_low, "ci_high_pp": 100 * ci_high,
            # El intervalo no incluye el 0 si está entero por encima o por debajo.
            "is_significant": ci_low > 0 or ci_high < 0}


def compute_paired_differences(rows: list[dict], comparisons=PAIRED_COMPARISONS, *,
                               n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> list[dict]:
    """Para cada (densidad, retraso), cada comparación (A, B) y cada métrica de
    ``PAIRED_METRICS``, la diferencia pareada A − B (``compute_paired_difference``)."""
    difference_rows = []
    for (n_vessels, ais_delay_s), row_by_seed_by_point in group_scenario_rows(rows).items():
        for point_a, point_b in comparisons:
            _require(point_a in row_by_seed_by_point and point_b in row_by_seed_by_point,
                     f"faltan los puntos {point_a} o {point_b} con {n_vessels} barcos y "
                     f"{ais_delay_s} s")
            for metric in PAIRED_METRICS:
                difference_rows.append({
                    "n_vessels": n_vessels, "ais_delay_s": ais_delay_s,
                    "point_a": format_point(*point_a), "point_b": format_point(*point_b),
                    "metric": metric,
                    **compute_paired_difference(
                        row_by_seed_by_point[point_a], row_by_seed_by_point[point_b], metric,
                        rng=make_paired_bootstrap_rng(n_vessels, ais_delay_s, metric),
                        n_resamples=n_resamples)})
    return difference_rows


def compute_reviews_per_error_point(review_increase_pp: float | None,
                                    silent_error_decrease_pp: float | None) -> float | None:
    """Revisiones de más por cada punto de error sin aviso quitado: subida / bajada.

    None si falta algún dato o si el error no baja (bajada 0 o negativa): entonces
    no se compra nada con la revisión de más y el cociente no tiene sentido.
    """
    if review_increase_pp is None or silent_error_decrease_pp is None:
        return None
    if silent_error_decrease_pp <= 0:
        return None
    return review_increase_pp / silent_error_decrease_pp


def compute_marginal_costs(rows: list[dict], segments=MARGINAL_COST_SEGMENTS, *,
                           n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> list[dict]:
    """Coste marginal de cada tramo de δ: cuántas revisiones más cuesta cada punto
    de error sin aviso que se quita al pasar de ``from_margin`` a ``to_margin``.

    Para cada (densidad, retraso) y tramo: la subida de la revisión (hasta − desde)
    y la bajada del error sin aviso (desde − hasta), en puntos de %, cada una con su
    intervalo pareado; y ``reviews_per_error_point`` = subida / bajada, o None si el
    error no baja (no hay nada que comprar). El cociente no lleva intervalo.
    """
    cost_rows = []
    for (n_vessels, ais_delay_s), row_by_seed_by_point in group_scenario_rows(rows).items():
        for from_margin, to_margin in segments:
            from_point = ("ambiguity_margin", from_margin)
            to_point = ("ambiguity_margin", to_margin)
            _require(from_point in row_by_seed_by_point and to_point in row_by_seed_by_point,
                     f"falta δ = {from_margin} o δ = {to_margin} con {n_vessels} barcos y "
                     f"{ais_delay_s} s")
            review_increase = compute_paired_difference(
                row_by_seed_by_point[to_point], row_by_seed_by_point[from_point], "review",
                rng=make_paired_bootstrap_rng(n_vessels, ais_delay_s, "review"),
                n_resamples=n_resamples)
            silent_error_decrease = compute_paired_difference(
                row_by_seed_by_point[from_point], row_by_seed_by_point[to_point],
                "silent_error",
                rng=make_paired_bootstrap_rng(n_vessels, ais_delay_s, "silent_error"),
                n_resamples=n_resamples)
            decrease_pp = silent_error_decrease["difference_pp"]
            cost_rows.append({
                "n_vessels": n_vessels, "ais_delay_s": ais_delay_s,
                "from_margin": from_margin, "to_margin": to_margin,
                "review_from_pct": review_increase["value_b_pct"],
                "review_to_pct": review_increase["value_a_pct"],
                "review_increase_pp": review_increase["difference_pp"],
                "review_increase_ci_low_pp": review_increase["ci_low_pp"],
                "review_increase_ci_high_pp": review_increase["ci_high_pp"],
                "silent_error_from_pct": silent_error_decrease["value_a_pct"],
                "silent_error_to_pct": silent_error_decrease["value_b_pct"],
                "silent_error_decrease_pp": decrease_pp,
                "silent_error_decrease_ci_low_pp": silent_error_decrease["ci_low_pp"],
                "silent_error_decrease_ci_high_pp": silent_error_decrease["ci_high_pp"],
                "reviews_per_error_point": compute_reviews_per_error_point(
                    review_increase["difference_pp"], decrease_pp),
            })
    return cost_rows


# --- Regla de elección de δ ---------------------------------------------------------------


def improves_on_reference(candidate_row: dict, reference_row: dict) -> bool:
    """True si el candidato es mejor en los dos ejes **sin que los intervalos se
    solapen**: su extremo superior queda por debajo del extremo inferior de la
    referencia, en la revisión y en el error sin aviso. Si los extremos son
    iguales, los intervalos se tocan y no cuenta como mejora."""
    return all(candidate_row[f"{axis}_ci_high_pct"] < reference_row[f"{axis}_ci_low_pct"]
               for axis in ("review", "silent_error"))


def choose_ambiguity_margin(summary_rows: list[dict], *, reference_margin: float,
                            vessel_count: int, ais_delays_s) -> dict:
    """Aplica la regla de elección de δ (``RULE_DESCRIPTION``) al resumen.

    Solo mira las filas de δ con ``vessel_count`` barcos y los retrasos
    ``ais_delays_s``. Un candidato tiene que mejorar a la referencia en **todos**
    esos retrasos. Devuelve ``chosen_margin``, ``reference_kept``,
    ``improving_candidates`` (ordenados) y ``reference_intervals`` (los intervalos
    de la referencia en cada retraso, para el fichero del δ elegido).

    Lanza ValueError si falta la referencia o si un candidato no tiene fila en
    alguno de los retrasos.
    """
    row_by_margin_by_delay: dict[float, dict[float, dict]] = {
        ais_delay_s: {} for ais_delay_s in ais_delays_s}
    for row in summary_rows:
        if (row["parameter"] == "ambiguity_margin" and row["n_vessels"] == vessel_count
                and row["ais_delay_s"] in row_by_margin_by_delay):
            row_by_margin_by_delay[row["ais_delay_s"]][row["value"]] = row

    candidate_margins = set()
    for ais_delay_s, row_by_margin in row_by_margin_by_delay.items():
        _require(reference_margin in row_by_margin,
                 f"falta la referencia (δ = {reference_margin}) con {vessel_count} barcos "
                 f"y {ais_delay_s} s")
        candidate_margins |= set(row_by_margin) - {reference_margin}

    improving_candidates = []
    for margin in sorted(candidate_margins):
        improves_in_every_delay = True
        for ais_delay_s, row_by_margin in row_by_margin_by_delay.items():
            _require(margin in row_by_margin,
                     f"δ = {margin} no tiene fila con el retraso de {ais_delay_s} s")
            if not improves_on_reference(row_by_margin[margin], row_by_margin[reference_margin]):
                improves_in_every_delay = False
        if improves_in_every_delay:
            improving_candidates.append(margin)

    if improving_candidates:
        # El más cercano a la referencia; si dos empatan en distancia, el menor.
        chosen_margin = min(improving_candidates,
                            key=lambda margin: (abs(margin - reference_margin), margin))
    else:
        chosen_margin = reference_margin
    reference_intervals = [
        {"ais_delay_s": ais_delay_s,
         **{f"{axis}_ci_pct": [row_by_margin[reference_margin][f"{axis}_ci_low_pct"],
                               row_by_margin[reference_margin][f"{axis}_ci_high_pct"]]
            for axis in ("review", "silent_error")}}
        for ais_delay_s, row_by_margin in row_by_margin_by_delay.items()]
    return {"chosen_margin": chosen_margin,
            "reference_kept": chosen_margin == reference_margin,
            "improving_candidates": improving_candidates,
            "reference_intervals": reference_intervals}


# --- Fichero del δ elegido ------------------------------------------------------------------


def describe_seed_range(seeds) -> dict:
    """Primera, última y número de semillas; exige que sean consecutivas."""
    seeds = tuple(seeds)
    _require(len(seeds) >= 1 and seeds == tuple(range(seeds[0], seeds[0] + len(seeds))),
             "las semillas de una fase deben ser consecutivas y crecientes")
    return {"first": seeds[0], "last": seeds[-1], "count": len(seeds)}


def write_chosen_margin(path: Path, decision: dict, calibration_seeds, *,
                        n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> None:
    """Escribe el δ elegido, la regla y las semillas de calibración en ``path``."""
    record = {
        "ambiguity_margin": decision["chosen_margin"],
        "reference_ambiguity_margin": CORRELATION_CONFIG.ambiguity_margin,
        "reference_kept": decision["reference_kept"],
        "improving_candidates": decision["improving_candidates"],
        "rule": RULE_DESCRIPTION,
        "rule_vessel_count": RULE_VESSEL_COUNT,
        "rule_ais_delays_s": list(RULE_AIS_DELAYS_S),
        "reference_intervals": decision["reference_intervals"],
        "confidence_level": CONFIDENCE_LEVEL,
        "n_bootstrap_resamples": n_resamples,
        "calibration_seeds": describe_seed_range(calibration_seeds),
        "evaluation_seeds_reserved": describe_seed_range(EVALUATION_SEEDS),
        "written_by": "scripts/curva_operacion.py --phase calibration",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_chosen_margin(path: Path, calibration_seeds) -> float:
    """Lee el δ elegido. Se para si no hay fichero (falta la calibración) o si se
    eligió con otras semillas de calibración."""
    if not path.exists():
        raise FileNotFoundError(f"no existe {path}: ejecuta antes la fase de calibración "
                                "(--phase calibration) y guarda el fichero en git")
    record = json.loads(path.read_text(encoding="utf-8"))
    _require(record["calibration_seeds"] == describe_seed_range(calibration_seeds),
             f"{path} se eligió con otras semillas de calibración: "
             f"{record['calibration_seeds']}")
    return float(record["ambiguity_margin"])


# --- Salida ----------------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict]) -> None:
    """Escribe las filas en un CSV; las columnas son las claves de la primera fila."""
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_operating_curve(summary_rows: list[dict], *, n_vessels: int, chosen_margin: float,
                         title: str, path_without_suffix: Path) -> list[Path]:
    """Curva de δ de una densidad: % a revisión (eje X) frente a % de error sin
    aviso (eje Y), una línea por retraso con los intervalos en los dos ejes.

    δ = 1 se marca con un punto grande; el δ elegido, si es otro, con una
    estrella; el punto «sin ambigüedad», hueco. Devuelve las rutas escritas.
    """
    # Tamaños, grosores, tamaños de letra y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien; no afectan a los datos.
    figure = Figure(figsize=(7.5, 5.5))  # pulgadas
    panel = figure.subplots()
    density_rows = [row for row in summary_rows if row["n_vessels"] == n_vessels]
    ais_delays_s = sorted({row["ais_delay_s"] for row in density_rows})
    for ais_delay_s in ais_delays_s:
        style = DELAY_STYLE.get(ais_delay_s, {"color": TEXT_COLOR, "marker": "o"})
        margin_rows = sorted((row for row in density_rows
                              if row["ais_delay_s"] == ais_delay_s
                              and row["parameter"] == "ambiguity_margin"),
                             key=lambda row: row["value"])
        review_values = [row["review_pct"] for row in margin_rows]
        silent_values = [row["silent_error_pct"] for row in margin_rows]
        panel.errorbar(
            review_values, silent_values,
            xerr=[[row["review_pct"] - row["review_ci_low_pct"] for row in margin_rows],
                  [row["review_ci_high_pct"] - row["review_pct"] for row in margin_rows]],
            yerr=[[row["silent_error_pct"] - row["silent_error_ci_low_pct"]
                   for row in margin_rows],
                  [row["silent_error_ci_high_pct"] - row["silent_error_pct"]
                   for row in margin_rows]],
            color=style["color"], marker=style["marker"], markersize=4, linewidth=1.5,
            elinewidth=0.8, capsize=2, label=f"retraso {format_number(ais_delay_s)} s")
        for row in margin_rows:
            if row["value"] == CORRELATION_CONFIG.ambiguity_margin:
                panel.plot(row["review_pct"], row["silent_error_pct"], marker="o",
                           markersize=11, markerfacecolor="none",
                           markeredgecolor=TEXT_COLOR, markeredgewidth=1.5)
            if row["value"] == chosen_margin != CORRELATION_CONFIG.ambiguity_margin:
                panel.plot(row["review_pct"], row["silent_error_pct"], marker="*",
                           markersize=14, color=TEXT_COLOR)
            if row["value"] in LABELED_MARGINS:
                panel.annotate(f"δ = {format_number(row['value'])}",
                               (row["review_pct"], row["silent_error_pct"]),
                               textcoords="offset points", xytext=(6, 4), fontsize=8,
                               color=style["color"])
        for row in density_rows:
            if row["ais_delay_s"] == ais_delay_s and row["parameter"] == NO_AMBIGUITY:
                panel.plot(row["review_pct"], row["silent_error_pct"],
                           marker=style["marker"], markersize=7, markerfacecolor="none",
                           markeredgecolor=style["color"], linestyle="none")

    panel.set_xlabel("% de detecciones que van a revisión", color=SECONDARY_TEXT_COLOR)
    panel.set_ylabel("% de detecciones con error sin aviso", color=SECONDARY_TEXT_COLOR)
    panel.set_xlim(left=0)
    panel.set_ylim(bottom=0)
    panel.grid(color=GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(AXIS_COLOR)
    panel.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=9)
    panel.legend(frameon=False, fontsize=9, labelcolor=TEXT_COLOR)
    panel.set_title(title, fontsize=11, color=TEXT_COLOR, loc="left")
    figure.text(0.01, 0.01,
                "Círculo grande: δ = 1 (valor actual). Marcador hueco: sin ambigüedad "
                "(las ambiguas cuentan como compatibles).\nBarras: intervalo bootstrap "
                "del 95 % por escenario.", fontsize=7.5, color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.06, 1, 1))

    paths = [path_without_suffix.with_suffix(".png"), path_without_suffix.with_suffix(".pdf")]
    figure.savefig(paths[0], dpi=PNG_DPI)
    figure.savefig(paths[1])
    return paths


def run_phase(phase: str, seeds, output_dir: Path, *, chosen_margin: float | None,
              vessel_counts, ais_delays_s, n_resamples: int) -> tuple[dict, dict]:
    """Parte común de las dos fases: barrido, resumen, diferencias pareadas, coste
    marginal, CSV y figuras.

    ``chosen_margin`` es el δ que se marca en la figura (None en la calibración,
    antes de elegirlo: entonces solo se marca δ = 1). Devuelve las rutas escritas
    y las filas de cada tabla (``summary``, ``paired_differences``,
    ``marginal_costs``).
    """
    start_s = time.perf_counter()
    sweep_points = build_sweep_points(CORRELATION_CONFIG)
    rows = run_sweep(vessel_counts, ais_delays_s, seeds, sweep_points)
    sweep_end_s = time.perf_counter()
    summary_rows = summarize(rows, n_resamples=n_resamples)
    table_rows_by_name = {
        "summary": summary_rows,
        "paired_differences": compute_paired_differences(rows, n_resamples=n_resamples),
        "marginal_costs": compute_marginal_costs(rows, n_resamples=n_resamples),
    }
    summary_end_s = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    path_by_output = {"resultados": output_dir / "resultados.csv",
                      "resumen": output_dir / "resumen.csv",
                      "diferencias_pareadas": output_dir / "diferencias_pareadas.csv",
                      "coste_marginal": output_dir / "coste_marginal.csv",
                      "parametros": output_dir / "parametros.json"}
    write_csv(path_by_output["resultados"], rows)
    write_csv(path_by_output["resumen"], summary_rows)
    write_csv(path_by_output["diferencias_pareadas"], table_rows_by_name["paired_differences"])
    write_csv(path_by_output["coste_marginal"], table_rows_by_name["marginal_costs"])
    phase_label = {"calibration": "Calibración", "evaluation": "Evaluación"}[phase]
    for n_vessels in vessel_counts:
        png_path, pdf_path = draw_operating_curve(
            summary_rows, n_vessels=n_vessels,
            chosen_margin=CORRELATION_CONFIG.ambiguity_margin if chosen_margin is None
            else chosen_margin,
            title=f"{phase_label}: curva de δ con {n_vessels} barcos "
                  f"({len(seeds)} escenarios por retraso)",
            path_without_suffix=output_dir / f"figura_curva_delta_n{n_vessels}")
        path_by_output[f"figura_n{n_vessels}_png"] = png_path
        path_by_output[f"figura_n{n_vessels}_pdf"] = pdf_path

    parameters = {
        "phase": phase,
        "seeds": describe_seed_range(seeds),
        "vessel_counts": list(vessel_counts),
        "ais_delays_s": list(ais_delays_s),
        "sweep": {"ambiguity_margin": list(AMBIGUITY_MARGINS),
                  "borderline_pair_cost": list(BORDERLINE_PAIR_COSTS),
                  "max_pair_cost": list(MAX_PAIR_COSTS)},
        "symbol_by_parameter": SYMBOL_BY_PARAMETER,
        "sweep_notes": {format_point(point.parameter, point.value): describe_sweep_point(point)
                        for point in sweep_points if describe_sweep_point(point)},
        "chosen_margin": chosen_margin,
        "paired_comparisons": [[format_point(*point_a), format_point(*point_b)]
                               for point_a, point_b in PAIRED_COMPARISONS],
        "marginal_cost_segments": [list(segment) for segment in MARGINAL_COST_SEGMENTS],
        "n_bootstrap_resamples": n_resamples,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "scenario_config": {name: str(value) if not isinstance(value, (int, float)) else value
                            for name, value in dataclasses.asdict(SCENARIO_CONFIG).items()},
        "ais_config": dataclasses.asdict(AIS_CONFIG),
        "reference_correlation_config": dataclasses.asdict(CORRELATION_CONFIG),
        "timing_s": {"sweep": sweep_end_s - start_s, "summary": summary_end_s - sweep_end_s},
    }
    path_by_output["parametros"].write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path_by_output, table_rows_by_name


def run_calibration(seeds, output_dir: Path, chosen_margin_path: Path, *,
                    vessel_counts=VESSEL_COUNTS, ais_delays_s=AIS_DELAYS_S,
                    n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> dict:
    """Fase de calibración: curva, regla de elección y fichero del δ elegido.

    Devuelve ``path_by_output`` (rutas escritas en ``output_dir``), ``decision``
    (resultado de la regla) y ``table_rows_by_name`` (las filas de cada tabla).
    """
    describe_seed_range(seeds)  # se para antes de trabajar si no son consecutivas
    path_by_output, table_rows_by_name = run_phase(
        "calibration", seeds, output_dir, chosen_margin=None, vessel_counts=vessel_counts,
        ais_delays_s=ais_delays_s, n_resamples=n_resamples)
    decision = choose_ambiguity_margin(
        table_rows_by_name["summary"], reference_margin=CORRELATION_CONFIG.ambiguity_margin,
        vessel_count=RULE_VESSEL_COUNT, ais_delays_s=RULE_AIS_DELAYS_S)
    write_chosen_margin(chosen_margin_path, decision, seeds, n_resamples=n_resamples)
    return {"path_by_output": path_by_output, "decision": decision,
            "table_rows_by_name": table_rows_by_name}


def run_evaluation(seeds, output_dir: Path, chosen_margin_path: Path, *,
                   calibration_seeds=CALIBRATION_SEEDS, vessel_counts=VESSEL_COUNTS,
                   ais_delays_s=AIS_DELAYS_S,
                   n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> dict:
    """Fase de evaluación: la curva con escenarios nuevos y el δ ya fijado.

    Lee el δ de ``chosen_margin_path`` (no lo modifica) y se para si alguna
    semilla de evaluación es también de calibración. Devuelve ``path_by_output``,
    ``chosen_margin`` y ``table_rows_by_name``.
    """
    chosen_margin = load_chosen_margin(chosen_margin_path, calibration_seeds)
    shared_seeds = sorted(set(seeds) & set(calibration_seeds))
    _require(not shared_seeds,
             f"semillas de evaluación que también son de calibración: {shared_seeds[:5]}")
    path_by_output, table_rows_by_name = run_phase(
        "evaluation", seeds, output_dir, chosen_margin=chosen_margin,
        vessel_counts=vessel_counts, ais_delays_s=ais_delays_s, n_resamples=n_resamples)
    return {"path_by_output": path_by_output, "chosen_margin": chosen_margin,
            "table_rows_by_name": table_rows_by_name}


def print_rule_table(summary_rows: list[dict]) -> None:
    """Imprime la curva de δ de la regla (5 barcos, 0 y 30 s) y las dos partes del error."""
    for ais_delay_s in RULE_AIS_DELAYS_S:
        print(f"\n{RULE_VESSEL_COUNT} barcos, retraso {format_number(ais_delay_s)} s")
        print("   δ    revisión % [IC 95 %]      error sin aviso % [IC 95 %]   "
              "peligroso %  falsa alarma %")
        for row in summary_rows:
            if (row["n_vessels"] == RULE_VESSEL_COUNT and row["ais_delay_s"] == ais_delay_s
                    and row["parameter"] in ("ambiguity_margin", NO_AMBIGUITY)):
                label = ("sin amb." if row["parameter"] == NO_AMBIGUITY
                         else f"{row['value']:.2f}")
                print(f"{label:>8}  {row['review_pct']:5.1f} [{row['review_ci_low_pct']:5.1f};"
                      f" {row['review_ci_high_pct']:5.1f}]     {row['silent_error_pct']:5.1f} "
                      f"[{row['silent_error_ci_low_pct']:5.1f}; "
                      f"{row['silent_error_ci_high_pct']:5.1f}]        "
                      f"{row['dangerous_error_pct']:5.1f}        {row['false_alarm_pct']:5.1f}")


def print_paired_differences(difference_rows: list[dict]) -> None:
    """Imprime las diferencias pareadas con 5 barcos y los retrasos de la regla."""
    print(f"\nDiferencias pareadas (A − B, puntos de %), {RULE_VESSEL_COUNT} barcos")
    for row in difference_rows:
        if row["n_vessels"] == RULE_VESSEL_COUNT and row["ais_delay_s"] in RULE_AIS_DELAYS_S:
            print(f"  {format_number(row['ais_delay_s']):>2} s  {row['point_a']} − "
                  f"{row['point_b']}  {row['metric']:<12}  {row['difference_pp']:+5.2f} "
                  f"[{row['ci_low_pp']:+5.2f}; {row['ci_high_pp']:+5.2f}]"
                  f"{'  significativa' if row['is_significant'] else ''}")


def print_marginal_costs(cost_rows: list[dict]) -> None:
    """Imprime el coste marginal por tramos con 5 barcos y los retrasos de la regla."""
    for ais_delay_s in RULE_AIS_DELAYS_S:
        print(f"\nCoste marginal, {RULE_VESSEL_COUNT} barcos, retraso "
              f"{format_number(ais_delay_s)} s")
        print("  tramo δ     sube revisión (pp) [IC]    baja error (pp) [IC]    "
              "revisiones por punto")
        for row in cost_rows:
            if row["n_vessels"] == RULE_VESSEL_COUNT and row["ais_delay_s"] == ais_delay_s:
                ratio = row["reviews_per_error_point"]
                print(f"  {row['from_margin']:.1f} → {row['to_margin']:.1f}   "
                      f"{row['review_increase_pp']:5.1f} [{row['review_increase_ci_low_pp']:5.1f};"
                      f" {row['review_increase_ci_high_pp']:5.1f}]     "
                      f"{row['silent_error_decrease_pp']:5.2f} "
                      f"[{row['silent_error_decrease_ci_low_pp']:5.2f}; "
                      f"{row['silent_error_decrease_ci_high_pp']:5.2f}]     "
                      f"{'—' if ratio is None else f'{ratio:6.1f}'}")


def main() -> None:
    """Ejecuta la fase pedida con los parámetros del principio del fichero."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--phase", choices=("calibration", "evaluation"),
                                 required=True)
    arguments = argument_parser.parse_args()
    output_dir = OUTPUT_DIR_BY_PHASE[arguments.phase]
    if arguments.phase == "calibration":
        result = run_calibration(CALIBRATION_SEEDS, output_dir, CHOSEN_MARGIN_PATH)
    else:
        result = run_evaluation(EVALUATION_SEEDS, output_dir, CHOSEN_MARGIN_PATH)
    table_rows_by_name = result["table_rows_by_name"]
    print_rule_table(table_rows_by_name["summary"])
    print_paired_differences(table_rows_by_name["paired_differences"])
    print_marginal_costs(table_rows_by_name["marginal_costs"])
    path_by_output = result["path_by_output"]
    if arguments.phase == "calibration":
        decision = result["decision"]
        print(f"\nδ elegido: {format_number(decision['chosen_margin'])} "
              f"(se mantiene δ = 1: {decision['reference_kept']}; candidatos que mejoran: "
              f"{decision['improving_candidates']})")
        path_by_output = path_by_output | {"delta_elegido": CHOSEN_MARGIN_PATH}
    else:
        print(f"\nδ fijado en la calibración: {format_number(result['chosen_margin'])} "
              f"(leído de {CHOSEN_MARGIN_PATH})")
    for path in path_by_output.values():
        print(f"Escrito: {path}")


if __name__ == "__main__":
    main()
