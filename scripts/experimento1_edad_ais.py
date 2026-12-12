# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Experimento 1: sensibilidad de la correlación a la edad de los mensajes AIS.

Compara la barrera **normalizada** (coste d / √(σ_det² + σ_ais²), la σ del AIS
crece con su edad) con una barrera **fija** en metros, igual para todos los AIS.

Diseño:

- Se barre un retraso fijo de todos los mensajes AIS (``ais_delay_s``): la
  edad de cada mensaje es ``retraso + U[0, intervalo de su clase]``.
- Dos densidades de barcos en la zona (``n_vessels``). Contexto de uso: el
  sistema vigila buques que entran y salen de una zona en vuelos puntuales,
  así que lo normal son pocos barcos por foto (escenario «representativo»,
  5 barcos); una foto en un muelle con mucha densidad es un caso secundario
  (prueba de «estrés», 20 barcos).
- Para cada densidad, retraso y semilla se genera **un** escenario y se
  correlaciona en los dos modos (números aleatorios comunes). Como el retraso
  no extrae números aleatorios, con la misma semilla y densidad los barcos y
  las detecciones son idénticos en todos los retrasos: solo cambia la edad.
- Escala del modo fijo: ``√(sigma_geo_m² + sigma_gps_m²)``, la duda combinada
  de un mensaje de edad 0. Con edad 0 los dos costes coinciden; la diferencia
  que aparece al envejecer los mensajes se debe solo a la edad.
- Cada detección se clasifica frente a la verdad de identidades
  (``evaluation.outcomes``). Los ``ais_sin_deteccion`` no se evalúan aquí.

Salidas (en ``runs/experimento1/``, carpeta no versionada):

- ``resultados.csv``: una fila por (densidad, retraso, semilla, modo).
- ``resumen.csv``: por (densidad, retraso, modo), media, desviación típica e
  intervalo de confianza del 95 % de cada caso, en % de las detecciones.
- ``diferencias_pareadas.csv``: por (densidad, retraso) y métrica, diferencia
  normalizado − fijo escenario a escenario (en puntos de %), con su IC 95 % y
  si es significativa (el IC no incluye el 0).
- ``figura_edad_ais_n5`` y ``figura_edad_ais_n20`` (PNG y PDF): una figura de
  2 × 2 paneles por densidad, para la memoria.

Uso (desde la raíz del repo): uv run --no-sync python scripts/experimento1_edad_ais.py
"""

import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
# Figure (y no pyplot): crea la figura sin ventana ni sistema gráfico; solo
# se guarda en ficheros.
from matplotlib.figure import Figure

from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.correlation.correlate import CorrelationConfig, correlate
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
DENSITY_LABEL = {5: "representativo", 20: "estrés"}
# s, retraso fijo que se suma a la edad de todos los mensajes AIS. De 0 a 120 s:
# hasta el doble del umbral de obsoleto (60 s, AISConfig.stale_after_s), para ver
# qué pasa antes y después de que los mensajes caduquen. Pasos de 15 s hasta 60 s,
# donde se espera el cambio, y de 30 s después (decisión nuestra).
AIS_DELAYS_S = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 120.0)
# 100 escenarios por configuración (una semilla = un escenario por densidad y
# retraso): con ellos, el intervalo de confianza del 95 % de las diferencias
# queda en ±8,3 puntos como mucho con 5 barcos y en ±4,2 con 20. Para reducirlo
# a la mitad harían falta 400, porque el intervalo solo se estrecha con la raíz
# del número de escenarios (decisión nuestra).
SEEDS = tuple(range(100))
MODES = ("normalized", "fixed")
OUTPUT_DIR = Path("runs/experimento1")

# El resto de parámetros, por defecto.
SCENARIO_CONFIG = ScenarioConfig()
AIS_CONFIG = AISConfig()
CORRELATION_CONFIG = CorrelationConfig()

# Intervalo de confianza del 95 % de la media: media ± Z_SCORE_95 · s / √n, con
# la aproximación normal (adecuada con n ≈ 100 escenarios por grupo).
Z_SCORE_95 = 1.96

# Agrupaciones de casos para la figura. Se resumen a partir de la suma por
# escenario (la desviación típica de una suma no es la suma de desviaciones).
OUTCOME_GROUPS = {
    "pair_right": ("compatible_right", "ambiguous_right"),
    "pair_wrong": ("compatible_wrong", "ambiguous_wrong"),
}
# Qué casos suma cada métrica del resumen: cada caso por separado y los grupos.
METRIC_COMPONENTS = {outcome: (outcome,) for outcome in OUTCOMES} | OUTCOME_GROUPS

# Comparación pareada: métricas en las que se calcula, escenario a escenario,
# la diferencia normalizado − fijo (en puntos porcentuales).
PAIRED_METRICS = ("pair_right", "no_ais_wrong", "no_ais_right",
                  "compatible_wrong", "pair_wrong")

# Paneles de la figura: (métrica del resumen, título).
FIGURE_PANELS = (
    ("compatible_right", "(A) Acierto"),
    ("pair_right", "(B) Pareja correcta\n(acierto + ambigua correcta)"),
    ("no_ais_wrong", "(C) Falsa alarma"),
    ("pair_wrong", "(D) Pareja equivocada\n(error peligroso + ambigua incorrecta)"),
)

# Colores de la paleta Okabe-Ito (Okabe e Ito, 2008), diseñada para que la
# distingan también las personas con daltonismo: azul #0072B2 para el modo
# normalizado y bermellón #D55E00 para el fijo. Además, cada modo tiene su propio
# marcador, por si la figura se imprime en blanco y negro.
MODE_STYLE = {
    "normalized": {"color": "#0072B2", "marker": "o"},
    "fixed": {"color": "#D55E00", "marker": "s"},
}
# Grises elegidos por nosotros para que los datos destaquen.
TEXT_COLOR = "#0b0b0b"
SECONDARY_TEXT_COLOR = "#52514e"
AXIS_COLOR = "#c3c2b7"
GRID_COLOR = "#e1e0d9"
STALE_THRESHOLD_LINE_COLOR = "#898781"
# Desplazamiento horizontal de cada modo para que sus barras de error no se
# tapen cuando coinciden (−1 s y +1 s): es solo visual, no cambia los datos.
HORIZONTAL_OFFSET_S = {"normalized": -1.0, "fixed": 1.0}
# Puntos por pulgada de la imagen PNG: nitidez suficiente en pantalla; la
# memoria usa el PDF.
PNG_DPI = 200


# --- Cálculo -----------------------------------------------------------------------


def compute_fixed_scale_m(scenario_config: ScenarioConfig, ais_config: AISConfig) -> float:
    """Escala del modo fijo: duda combinada de un mensaje de edad 0, en metros.

    Con edad 0, σ_det = ``sigma_geo_m`` (la σ de las detecciones simuladas) y
    σ_ais = ``sigma_gps_m`` (la que usa la estimación AIS). ``math.hypot``
    calcula √(a² + b²).
    """
    return math.hypot(scenario_config.sigma_geo_m, ais_config.sigma_gps_m)


def build_correlation_config_by_mode(
    scenario_config: ScenarioConfig, ais_config: AISConfig
) -> dict[str, CorrelationConfig]:
    """Configuración de la correlación de cada modo; solo cambia ``fixed_scale_m``."""
    return {
        "normalized": CORRELATION_CONFIG,
        "fixed": replace(CORRELATION_CONFIG,
                         fixed_scale_m=compute_fixed_scale_m(scenario_config, ais_config)),
    }


def run_scenario(
    scenario_config: ScenarioConfig, ais_config: AISConfig, seed: int
) -> list[dict]:
    """Genera un escenario y lo evalúa en los dos modos.

    Devuelve una fila por modo con la densidad (``n_vessels``), el retraso, la
    semilla, el modo, el número de detecciones y los recuentos de los seis
    casos. Recibe las configuraciones como parámetro para que el script de
    diagnóstico pueda reutilizarla con otros valores.
    """
    scenario = generate_scenario(scenario_config, seed)
    ais_positions = estimate_positions(scenario.ais_messages,
                                       scenario_config.image_timestamp_utc, ais_config)
    true_mmsi_by_detection = build_true_mmsi_by_detection(scenario)

    rows = []
    correlation_config_by_mode = build_correlation_config_by_mode(scenario_config, ais_config)
    for mode, correlation_config in correlation_config_by_mode.items():
        results = correlate(scenario.detections, ais_positions, scenario.footprint,
                            correlation_config)
        outcome_counts, n_detections = count_detection_outcomes(results,
                                                                true_mmsi_by_detection)
        rows.append({"n_vessels": scenario_config.n_vessels,
                     "ais_delay_s": scenario_config.ais_delay_s,
                     "seed": seed, "mode": mode,
                     "n_detections": n_detections, **outcome_counts})
    return rows


def compute_percentage(row: dict, metric: str) -> float:
    """Porcentaje de las detecciones del escenario que caen en la métrica."""
    metric_count = sum(row[outcome] for outcome in METRIC_COMPONENTS[metric])
    return 100.0 * metric_count / row["n_detections"]


def summarize(rows: list[dict]) -> list[dict]:
    """Resume cada métrica, en %, por (densidad, retraso, modo).

    - El porcentaje se calcula por escenario y después se promedia entre
      semillas: cada escenario pesa lo mismo, tenga más o menos detecciones.
    - Desviación típica muestral (``ddof=1``): se divide entre n − 1 y no
      entre n, como se hace con una muestra. Intervalo de confianza del 95 %
      de la media: ``Z_SCORE_95 · dt / √n``, con n = ``n_scenarios``.
    - Los escenarios sin detecciones no tienen porcentaje y se excluyen de
      las métricas; ``n_scenarios_without_detections`` dice cuántos son. Las
      detecciones no dependen del retraso ni del modo, así que se excluyen las
      mismas semillas en todos los grupos de una densidad.
    - ``mean_detections_per_image`` se calcula con **todos** los escenarios
      del grupo, también los que no tienen detecciones.

    El orden de salida es el de primera aparición en ``rows``.
    """
    rows_by_group: dict[tuple[int, float, str], list[dict]] = {}
    for row in rows:
        group_key = (row["n_vessels"], row["ais_delay_s"], row["mode"])
        rows_by_group.setdefault(group_key, []).append(row)

    summary_rows = []
    for (n_vessels, ais_delay_s, mode), group_rows in rows_by_group.items():
        rows_with_detections = [row for row in group_rows if row["n_detections"] > 0]
        n_scenarios = len(rows_with_detections)
        summary_row = {
            "n_vessels": n_vessels,
            "ais_delay_s": ais_delay_s,
            "mode": mode,
            "n_scenarios": n_scenarios,
            "n_scenarios_without_detections": len(group_rows) - n_scenarios,
            "mean_detections_per_image":
                float(np.mean([row["n_detections"] for row in group_rows])),
        }
        for metric in METRIC_COMPONENTS:
            percentages = [compute_percentage(row, metric) for row in rows_with_detections]
            standard_deviation_pct = float(np.std(percentages, ddof=1))
            summary_row[f"{metric}_mean_pct"] = float(np.mean(percentages))
            summary_row[f"{metric}_sd_pct"] = standard_deviation_pct
            summary_row[f"{metric}_ci95_pct"] = (Z_SCORE_95 * standard_deviation_pct
                                                 / math.sqrt(n_scenarios))
        summary_rows.append(summary_row)
    return summary_rows


def compute_paired_differences(rows: list[dict]) -> list[dict]:
    """Diferencia normalizado − fijo, escenario a escenario, por (densidad, retraso).

    Los dos modos se aplican al **mismo** escenario (misma densidad, retraso y
    semilla), así que se pueden restar sus porcentajes escenario a escenario
    (comparación pareada). Al restar, la variabilidad propia de cada escenario
    (cuántos barcos hay, lo cerca que están) se cancela en buena parte, y el
    intervalo de la diferencia suele ser más estrecho que si se comparasen las
    dos medias por separado.

    Para cada (densidad, retraso) y cada métrica de ``PAIRED_METRICS``
    devuelve una fila con:

    - ``mean_difference_pp``: media de las diferencias, en puntos de % (pp);
      positiva = el modo normalizado da un porcentaje mayor;
    - ``ci95_pp``: semiancho del IC 95 % de esa media, ``Z_SCORE_95 · s / √n``,
      y sus extremos ``ci95_lower_pp`` e ``ci95_upper_pp``;
    - ``is_significant``: True si el intervalo no incluye el 0.

    Los escenarios sin detecciones se excluyen (no tienen porcentaje).
    Lanza ValueError si un escenario no tiene exactamente los dos modos.
    """
    # 1. Emparejar: (densidad, retraso, semilla) → par {modo: fila}.
    pair_by_scenario: dict[tuple[int, float, int], dict[str, dict]] = {}
    for row in rows:
        scenario_key = (row["n_vessels"], row["ais_delay_s"], row["seed"])
        pair_by_scenario.setdefault(scenario_key, {})[row["mode"]] = row

    # 2. Agrupar los pares por (densidad, retraso), sin escenarios vacíos.
    pairs_by_group: dict[tuple[int, float], list[dict[str, dict]]] = {}
    for (n_vessels, ais_delay_s, seed), pair in pair_by_scenario.items():
        if set(pair) != {"normalized", "fixed"}:
            raise ValueError(f"el escenario (n_vessels={n_vessels}, ais_delay_s={ais_delay_s}, "
                             f"seed={seed}) no tiene los dos modos: {sorted(pair)}")
        if pair["normalized"]["n_detections"] > 0:
            pairs_by_group.setdefault((n_vessels, ais_delay_s), []).append(pair)

    # 3. Diferencias escenario a escenario, su media y su IC 95 %.
    difference_rows = []
    for (n_vessels, ais_delay_s), pairs in pairs_by_group.items():
        n_scenarios = len(pairs)
        for metric in PAIRED_METRICS:
            differences_pp = [compute_percentage(pair["normalized"], metric)
                              - compute_percentage(pair["fixed"], metric)
                              for pair in pairs]
            mean_difference_pp = float(np.mean(differences_pp))
            ci95_half_width_pp = (Z_SCORE_95 * float(np.std(differences_pp, ddof=1))
                                  / math.sqrt(n_scenarios))
            difference_rows.append({
                "n_vessels": n_vessels,
                "ais_delay_s": ais_delay_s,
                "metric": metric,
                "n_scenarios": n_scenarios,
                "mean_difference_pp": mean_difference_pp,
                "ci95_pp": ci95_half_width_pp,
                "ci95_lower_pp": mean_difference_pp - ci95_half_width_pp,
                "ci95_upper_pp": mean_difference_pp + ci95_half_width_pp,
                # El IC no incluye el 0 si está entero por encima o por debajo.
                "is_significant": (mean_difference_pp - ci95_half_width_pp > 0
                                   or mean_difference_pp + ci95_half_width_pp < 0),
            })
    return difference_rows


# --- Salida ------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict]) -> None:
    """Escribe las filas en un CSV; las columnas son las claves de la primera fila."""
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_decimal_comma(value: float, n_decimals: int = 1) -> str:
    """Formatea un número con coma decimal, como se escribe en español."""
    return f"{value:.{n_decimals}f}".replace(".", ",")


def draw_figure(summary_rows: list[dict], path_without_suffix: Path) -> None:
    """Dibuja los cuatro paneles de **una** densidad y los guarda en PNG y PDF.

    ``summary_rows`` contiene solo las líneas de esa densidad. Eje horizontal:
    retraso (s); vertical: % de detecciones. Una línea por modo con barras del
    intervalo de confianza del 95 % de la media y una línea vertical en el
    umbral de obsoleto (``stale_after_s``): desde ese retraso son obsoletos
    todos los mensajes; con retrasos menores, ya lo son algunos. El título
    indica la densidad y la media de detecciones por foto.
    """
    # Tamaños, grosores, tamaños de letra y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien en la memoria; no afectan a los datos.
    n_vessels = summary_rows[0]["n_vessels"]
    mean_detections_per_image = summary_rows[0]["mean_detections_per_image"]
    n_scenarios = summary_rows[0]["n_scenarios"]

    fixed_max_distance_m = (CORRELATION_CONFIG.max_pair_cost
                            * compute_fixed_scale_m(SCENARIO_CONFIG, AIS_CONFIG))
    label_by_mode = {
        "normalized": "Barrera normalizada (crece con la edad)",
        "fixed": f"Barrera fija ({fixed_max_distance_m:.0f} m)",
    }
    stale_threshold_label = (f"Edad máxima ({AIS_CONFIG.stale_after_s:.0f} s): "
                             "AIS obsoleto a partir de aquí")
    ais_delays_s = sorted({row["ais_delay_s"] for row in summary_rows})
    # Elementos de la leyenda: se guardan al dibujar (son iguales en todos los
    # paneles) para fijar su orden: primero los modos, después la línea.
    legend_handle_by_mode = {}
    stale_threshold_line = None

    figure = Figure(figsize=(9.0, 7.0))  # pulgadas
    panels = figure.subplots(2, 2, sharex=True)
    for panel, (metric, title) in zip(panels.flat, FIGURE_PANELS):
        for mode in MODES:
            mode_rows = [row for row in summary_rows if row["mode"] == mode]
            legend_handle_by_mode[mode] = panel.errorbar(
                [row["ais_delay_s"] + HORIZONTAL_OFFSET_S[mode] for row in mode_rows],
                [row[f"{metric}_mean_pct"] for row in mode_rows],
                yerr=[row[f"{metric}_ci95_pct"] for row in mode_rows],
                color=MODE_STYLE[mode]["color"],
                marker=MODE_STYLE[mode]["marker"],
                markersize=5, linewidth=2, elinewidth=1, capsize=3,
            )
        stale_threshold_line = panel.axvline(AIS_CONFIG.stale_after_s,
                                             color=STALE_THRESHOLD_LINE_COLOR,
                                             linestyle="--", linewidth=1)

        panel.set_title(title, fontsize=10, color=TEXT_COLOR, loc="left")
        panel.set_xticks(ais_delays_s)
        panel.set_ylim(bottom=0)
        panel.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        panel.set_axisbelow(True)  # la rejilla, por detrás de los datos
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            panel.spines[side].set_color(AXIS_COLOR)
        panel.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=9)

    for panel in panels[1]:
        panel.set_xlabel("Retraso de los mensajes AIS (s)", color=SECONDARY_TEXT_COLOR)
    for panel in panels[:, 0]:
        panel.set_ylabel("% de detecciones", color=SECONDARY_TEXT_COLOR)

    # Título con la densidad, leyenda común debajo y nota de las barras al pie.
    figure.suptitle(
        f"Densidad «{DENSITY_LABEL.get(n_vessels, '')}»: {n_vessels} barcos en la zona "
        f"(media de {format_decimal_comma(mean_detections_per_image)} detecciones por foto)",
        fontsize=12, color=TEXT_COLOR, y=0.985,
    )
    figure.legend(
        [legend_handle_by_mode[mode] for mode in MODES] + [stale_threshold_line],
        [label_by_mode[mode] for mode in MODES] + [stale_threshold_label],
        loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=False,
        fontsize=9, labelcolor=TEXT_COLOR,
    )
    figure.text(
        0.01, 0.01,
        f"Barras de error: intervalo de confianza del 95 % de la media "
        f"({format_decimal_comma(Z_SCORE_95, 2)} · s / √n, "
        f"n = {n_scenarios} escenarios con detecciones).\n"
        f"Las series se desplazan ±{HORIZONTAL_OFFSET_S['fixed']:.0f} s en horizontal "
        f"para que no se solapen.",
        fontsize=8, color=SECONDARY_TEXT_COLOR,
    )
    # rect = (izquierda, abajo, derecha, arriba): deja sitio para título,
    # leyenda y nota al pie (dos líneas).
    figure.tight_layout(rect=(0, 0.045, 1, 0.935))

    figure.savefig(path_without_suffix.with_suffix(".png"), dpi=PNG_DPI)
    figure.savefig(path_without_suffix.with_suffix(".pdf"))


def run_experiment(vessel_counts, ais_delays_s, seeds, output_dir: Path) -> dict[str, Path]:
    """Ejecuta el experimento completo y escribe CSV y figuras en ``output_dir``.

    Recorre densidades × retrasos × semillas (en ese orden) y evalúa cada
    escenario en los dos modos. Dibuja una figura por densidad. Devuelve las
    rutas de los ficheros creados.
    """
    rows = []
    for n_vessels in vessel_counts:
        for ais_delay_s in ais_delays_s:
            scenario_config = replace(SCENARIO_CONFIG, n_vessels=n_vessels,
                                      ais_delay_s=ais_delay_s)
            for seed in seeds:
                rows.extend(run_scenario(scenario_config, AIS_CONFIG, seed))
    summary_rows = summarize(rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    path_by_output = {
        "resultados": output_dir / "resultados.csv",
        "resumen": output_dir / "resumen.csv",
        "diferencias": output_dir / "diferencias_pareadas.csv",
    }
    write_csv(path_by_output["resultados"], rows)
    write_csv(path_by_output["resumen"], summary_rows)
    write_csv(path_by_output["diferencias"], compute_paired_differences(rows))

    for n_vessels in vessel_counts:
        figure_path_without_suffix = output_dir / f"figura_edad_ais_n{n_vessels}"
        draw_figure([row for row in summary_rows if row["n_vessels"] == n_vessels],
                    figure_path_without_suffix)
        path_by_output[f"figura_n{n_vessels}_png"] = figure_path_without_suffix.with_suffix(".png")
        path_by_output[f"figura_n{n_vessels}_pdf"] = figure_path_without_suffix.with_suffix(".pdf")
    return path_by_output


def main() -> None:
    """Ejecuta el experimento con los parámetros del principio del fichero."""
    path_by_output = run_experiment(VESSEL_COUNTS, AIS_DELAYS_S, SEEDS, OUTPUT_DIR)
    for path in path_by_output.values():
        print(f"Escrito: {path}")


if __name__ == "__main__":
    main()
