# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Borradores de las figuras sencillas de la memoria (decisión del autor, 13/12):
una sola idea por figura, con un título que dice la conclusión y los números
escritos sobre las barras o junto a los puntos marcados.

No calcula resultados nuevos: lee los resúmenes que ya escribieron los demás
scripts y los dibuja.

- **a)** Validación de la georreferenciación (A7, la comprobación de que la σ de
  Monte Carlo cubre el error real): % de errores fuera de 3σ por escenario (S0
  sin error, S1 los errores supuestos, S2 errores dobles, S3a pitch +1,5° fijo,
  S3b altura +4 m fija), en verde si cumple el límite del 1,1 % y en rojo si no.
  Lee ``runs/validacion_georef/resumen_escenarios.csv``.
- **b)** Experimento 2 (fotos reales de SeaDronesSee con AIS simulado): de cada
  100 barcos con AIS, cuántos da por buenos con su AIS (verde), cuántos con su
  AIS pero mandados a revisión (amarillo) y cuántos no consigue (gris), con los
  cuatro detectores y AIS sin retraso. Lee ``runs/experimento2_hibrido/resumen.csv``.
- **c)** Experimento 2: % de barcos sin AIS que se señalan como «detección sin
  AIS», con AIS de 0 s frente a 30 s. Mismo fichero.
- **d)** Curva de operación del simulador (A9: cuánta revisión cuesta cada punto
  de error sin aviso según δ), 5 barcos, 0 y 30 s, con el codo marcado. Lee
  ``runs/curva_operacion/evaluacion/resumen.csv``.
- **e)** Curva de operación en el híbrido. La sencilla: un solo panel, mar del
  Norte, AIS de 0 s, detector perfecto frente a SAHI con GREEDYNMM. La de apoyo:
  2 × 2 (los dos detectores en los dos sitios, 0 y 30 s). Lee
  ``runs/curva_operacion/hibrido/resumen.csv``.

Cada título se construye con los datos y comprueba lo que afirma: si los datos
no lo sostienen, el script se para en lugar de dibujar un título falso. Junto a
cada figura se escribe un CSV con los números dibujados. Las figuras completas
(intervalos, todas las variantes) son las que ya escriben los otros scripts.

Uso: ``uv run --no-sync python scripts/figuras_memoria.py`` (escribe en
``runs/figuras_memoria/borrador/``, unos segundos).
"""

import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import curva_operacion as operating_curve
import curva_operacion_hibrido as hybrid_curve
import experimento2_hibrido as experiment2
from tfg_uas_ais.evaluation.georef_validation import MAX_OUTSIDE_THREE_SIGMA_FRACTION

# --- Ficheros ------------------------------------------------------------------------------

GEOREF_SUMMARY_PATH = Path("runs/validacion_georef/resumen_escenarios.csv")
EXPERIMENT2_SUMMARY_PATH = experiment2.OUTPUT_DIR / "resumen.csv"
SIMULATOR_CURVE_SUMMARY_PATH = operating_curve.OUTPUT_DIR_BY_PHASE["evaluation"] / "resumen.csv"
HYBRID_CURVE_SUMMARY_PATH = hybrid_curve.OUTPUT_DIR / "resumen.csv"
OUTPUT_DIR = Path("runs/figuras_memoria/borrador")

# --- Qué entra en cada figura ----------------------------------------------------------------

# Partes de la validación (A7): A, rejilla de alturas, pitch y píxeles; B, las
# cajas reales de SeaDronesSee. Escenarios en el orden en que aumentan los errores.
GEOREF_PARTS = ("A", "B")
GEOREF_PART_TITLE = {"A": "Parte A · rejilla de geometrías",
                     "B": "Parte B · geometrías de las fotos reales"}
# Cómo se nombra cada parte en el título cuando un escenario solo falla en ella.
GEOREF_PART_PHRASE = {"A": "con la rejilla de geometrías",
                      "B": "con las geometrías de las fotos reales"}
GEOREF_SCENARIOS = ("S0", "S1", "S2", "S3a", "S3b")
# Escenarios que tienen que cumplir para que el título sea cierto: sin error y
# con los errores que supone Monte Carlo (D24: S1 solo comprueba la coherencia).
GEOREF_SCENARIOS_THAT_MUST_PASS = ("S0", "S1")
# Límite del criterio de A7 en %: 1,1 % (D24, decisión del autor del 13/12).
GEOREF_LIMIT_PCT = 100 * MAX_OUTSIDE_THREE_SIGMA_FRACTION

SITES = (experiment2.NORTH_SEA_SITE, experiment2.LAKE_CONSTANCE_SITE)
EXPERIMENT2_DETECTORS = ("perfecto", "yolo", "sahi", "sahi_greedynmm")
REAL_DETECTORS = ("yolo", "sahi", "sahi_greedynmm")
# Retraso del AIS de la figura b: 0 s, el caso más favorable; el efecto de la
# edad lo cuenta la figura c (decisión nuestra, para que b tenga una sola idea).
VESSEL_SHARE_DELAY_S = 0.0
NO_AIS_DELAYS_S = (0.0, 30.0)

# Curvas: 5 barcos, la densidad representativa (D18); retrasos de 0 y 30 s, los
# de la regla de elección de δ.
CURVE_VESSEL_COUNT = operating_curve.RULE_VESSEL_COUNT
CURVE_DELAYS_S = operating_curve.RULE_AIS_DELAYS_S
HYBRID_CURVE_DETECTORS = hybrid_curve.DETECTORS
# Curva sencilla del híbrido (petición del autor, 14/12): el sitio con más
# imágenes (689 de 931) y el AIS reciente, el caso más favorable.
SIMPLE_HYBRID_SITE = experiment2.NORTH_SEA_SITE
SIMPLE_HYBRID_DELAY_S = 0.0

# --- Estilo -----------------------------------------------------------------------------------

# Colores pedidos por el autor (14/12): verde cumple o acierta, rojo no cumple,
# amarillo a revisión y gris no conseguido. Verde y rojo (bermellón) son de la
# paleta Okabe-Ito, que distinguen también las personas con daltonismo; el
# amarillo es más oscuro que el de Okabe-Ito para que se vea sobre fondo blanco.
# Como el amarillo y el gris tienen poco contraste con el fondo, cada tramo lleva
# su número escrito y la leyenda dice qué es cada color.
PASS_COLOR = "#009E73"
FAIL_COLOR = "#D55E00"
RIGHT_COLOR = "#009E73"
REVIEW_COLOR = "#E6C229"
MISSED_COLOR = "#B9B9B9"
# Un color y un marcador por retraso, los mismos de la figura de la curva completa.
DELAY_STYLE = operating_curve.DELAY_STYLE
TEXT_COLOR = operating_curve.TEXT_COLOR
SECONDARY_TEXT_COLOR = operating_curve.SECONDARY_TEXT_COLOR
AXIS_COLOR = operating_curve.AXIS_COLOR
GRID_COLOR = operating_curve.GRID_COLOR
SITE_TITLE = experiment2.SITE_TITLE
# Cómo se nombra cada sitio dentro de una frase (en minúscula, salvo el nombre propio).
SITE_PHRASE = {experiment2.NORTH_SEA_SITE: "mar del Norte",
               experiment2.LAKE_CONSTANCE_SITE: "lago de Constanza"}
# Nombre de cada detector en las figuras de la memoria (decisión del autor, 14/12).
DETECTOR_LABEL = {"perfecto": "perfecto", "yolo": "YOLO", "sahi": "SAHI (NMS)",
                  "sahi_greedynmm": "SAHI (GREEDYNMM)"}
# Color y marcador de cada detector en la curva sencilla del híbrido (decisión del
# autor, 14/12). En las demás curvas, azul con círculos es «AIS de hace 0 s» y
# naranja con cuadrados «AIS de hace 30 s», así que los detectores no los usan:
# gris oscuro con rombos para el perfecto y el morado de Okabe-Ito con triángulos
# para SAHI (GREEDYNMM). En escala de grises, el gris es mucho más oscuro que el
# morado, y además cada uno tiene su propio marcador.
DETECTOR_CURVE_STYLE = {"perfecto": {"color": "#4D4D4D", "marker": "D"},
                        "sahi_greedynmm": {"color": "#CC79A7", "marker": "^"}}
PNG_DPI = operating_curve.PNG_DPI
# Altura máxima del eje de la figura a: las barras de S2 (≈ 18 %) aplastarían a
# las demás, que están en torno al 1 %; se cortan y llevan su número encima.
GEOREF_AXIS_MAX_PCT = 5.0


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def format_pct(value: float, n_decimals: int = 1) -> str:
    """Porcentaje con coma decimal: 4.94 → «4,9 %»."""
    return f"{value:.{n_decimals}f} %".replace(".", ",")


def read_csv_rows(path: Path) -> list[dict]:
    """Filas de un CSV como diccionarios de texto."""
    with open(path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def row_matches(row: dict, criteria: dict) -> bool:
    """True si la fila tiene los valores pedidos. Los textos se comparan tal cual
    y los números como números («0.0» es 0)."""
    for column, expected in criteria.items():
        if isinstance(expected, str):
            if row[column] != expected:
                return False
        elif float(row[column]) != float(expected):
            return False
    return True


def select_one_row(rows: list[dict], criteria: dict) -> dict:
    """La única fila con esos valores; se para si no hay ninguna o hay varias."""
    matching_rows = [row for row in rows if row_matches(row, criteria)]
    _require(len(matching_rows) == 1,
             f"se esperaba una fila con {criteria} y hay {len(matching_rows)}")
    return matching_rows[0]


# --- a) Validación de la georreferenciación (A7) ---------------------------------------------


def build_georef_bars(scenario_rows: list[dict]) -> list[dict]:
    """Una barra por parte y escenario: % de errores fuera de 3σ (círculo) y si
    cumple el límite del 1,1 %.

    El «cumple» es el que calculó la validación; aquí se comprueba que cuadra con
    el porcentaje, para que el color de la barra no contradiga su número.
    """
    bars = []
    for part in GEOREF_PARTS:
        for scenario in GEOREF_SCENARIOS:
            matching_rows = [row for row in scenario_rows
                             if row["part"] == part and row["scenario"] == scenario]
            if not matching_rows:
                continue
            _require(len(matching_rows) == 1, f"parte {part}, {scenario}: filas repetidas")
            row = matching_rows[0]
            outside_fraction = 1 - float(row["circle_within_3sigma"])
            meets_criterion = row["meets_three_sigma_criterion"] == "True"
            # Pequeña tolerancia por el redondeo de la resta 1 − fracción dentro.
            _require(meets_criterion == (outside_fraction <= MAX_OUTSIDE_THREE_SIGMA_FRACTION
                                         + 1e-12),
                     f"parte {part}, {scenario}: el criterio no cuadra con el porcentaje")
            bars.append({"part": part, "scenario": scenario,
                         "outside_three_sigma_pct": 100 * outside_fraction,
                         "meets_criterion": meets_criterion})
    return bars


def join_with_and(items: list[str]) -> str:
    """Une en una lista en español: «S2», «S2 y S3a», «S2, S3a y S3b»."""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " y " + items[-1]


def build_georef_title(bars: list[dict]) -> str:
    """Título de la figura a; comprueba que S0 y S1 cumplen en todas las partes.

    Mira cada parte por separado: un escenario que no cumple en todas las partes
    se nombra entre los que superan el límite; uno que solo falla en alguna, con
    la parte en la que falla («S3b solo con las geometrías de las fotos reales»).
    Así el título no puede decir que un escenario no cumple cuando en una parte sí.
    """
    for bar in bars:
        if bar["scenario"] in GEOREF_SCENARIOS_THAT_MUST_PASS:
            _require(bar["meets_criterion"],
                     f"{bar['scenario']} no cumple en la parte {bar['part']}: el título "
                     "sería falso")
    scenarios_failing_everywhere = []
    failing_parts_by_partial_scenario = {}
    for scenario in GEOREF_SCENARIOS:
        scenario_bars = [bar for bar in bars if bar["scenario"] == scenario]
        failing_parts = [bar["part"] for bar in scenario_bars if not bar["meets_criterion"]]
        if not failing_parts:
            continue
        if len(failing_parts) == len(scenario_bars):
            scenarios_failing_everywhere.append(scenario)
        else:
            failing_parts_by_partial_scenario[scenario] = failing_parts

    clauses = []
    if scenarios_failing_everywhere:
        verb = "superan" if len(scenarios_failing_everywhere) > 1 else "supera"
        clauses.append(f"lo {verb} {join_with_and(scenarios_failing_everywhere)}")
    for scenario, failing_parts in failing_parts_by_partial_scenario.items():
        clause = (f"{scenario} solo "
                  f"{join_with_and([GEOREF_PART_PHRASE[part] for part in failing_parts])}")
        clauses.append(clause if clauses else "lo supera " + clause)
    title = ("Con los errores de telemetría supuestos, la σ de Monte Carlo cubre el error: "
             "S0 y S1 cumplen el límite del 1,1 %")
    if clauses:
        title += ";\ncon errores mayores o sesgos " + ", y ".join(clauses)
    return title


# --- b) y c) Experimento 2 ---------------------------------------------------------------------


def select_experiment2_row(summary_rows: list[dict], site: str, detector: str,
                           ais_delay_s: float, metric: str) -> dict:
    """La fila de una métrica del resumen del experimento 2, variante principal
    (con barcos de fuera de la foto)."""
    return select_one_row(summary_rows, {"site": site, "detector": detector,
                                         "ais_delay_s": ais_delay_s, "metric": metric,
                                         "variant": experiment2.MAIN_VARIANT})


def build_vessel_shares(summary_rows: list[dict], *, ais_delay_s: float, sites,
                        detectors) -> list[dict]:
    """De cada 100 barcos con AIS: acierto (verde), pareja correcta mandada a
    revisión (amarillo) y el resto (gris: otro AIS, sin pareja o no detectado).

    Verde = ``vessel_compatible_right``; amarillo = ``vessel_pair_right`` menos
    ``vessel_compatible_right`` (pareja con su AIS pero «ambigua»); gris, lo que
    falta hasta 100. Se usan los recuentos, no los porcentajes redondeados.
    """
    shares = []
    for site in sites:
        for detector in detectors:
            right_row = select_experiment2_row(summary_rows, site, detector, ais_delay_s,
                                               "vessel_compatible_right")
            pair_row = select_experiment2_row(summary_rows, site, detector, ais_delay_s,
                                              "vessel_pair_right")
            n_with_ais = int(right_row["denominator"])
            _require(int(pair_row["denominator"]) == n_with_ais,
                     f"{site}, {detector}: los dos recuentos no son de los mismos barcos")
            n_right = int(right_row["numerator"])
            n_review = int(pair_row["numerator"]) - n_right
            _require(n_review >= 0, f"{site}, {detector}: más aciertos que parejas correctas")
            right_pct = 100 * n_right / n_with_ais
            review_pct = 100 * n_review / n_with_ais
            shares.append({"site": site, "detector": detector, "ais_delay_s": ais_delay_s,
                           "n_with_ais": n_with_ais, "right_pct": right_pct,
                           "review_pct": review_pct,
                           "missed_pct": 100 - right_pct - review_pct})
    return shares


def build_vessel_share_title(shares: list[dict]) -> str:
    """Título de la figura b: cuántos barcos acaban con su AIS (verde + amarillo)
    con el detector perfecto y con los reales."""

    def describe_range(detectors) -> str:
        values = [share["right_pct"] + share["review_pct"] for share in shares
                  if share["detector"] in detectors]
        return f"{min(values):.0f}–{max(values):.0f}"

    return (f"De cada 100 barcos con AIS, el sistema propone su AIS para "
            f"{describe_range(('perfecto',))} con el detector perfecto\ny para "
            f"{describe_range(REAL_DETECTORS)} con los detectores reales; "
            f"parte de ellos van a revisión (AIS sin retraso)")


def build_no_ais_flagged(summary_rows: list[dict], *, ais_delays_s, sites,
                         detectors) -> list[dict]:
    """% de barcos sin AIS que salen como «detección sin AIS» (``vessel_no_ais_right``)."""
    flagged = []
    for site in sites:
        for detector in detectors:
            for ais_delay_s in ais_delays_s:
                row = select_experiment2_row(summary_rows, site, detector, ais_delay_s,
                                             "vessel_no_ais_right")
                n_without_ais = int(row["denominator"])
                flagged.append({"site": site, "detector": detector,
                                "ais_delay_s": float(ais_delay_s),
                                "n_without_ais": n_without_ais,
                                "flagged_pct": 100 * int(row["numerator"]) / n_without_ais})
    return flagged


def build_no_ais_title(flagged: list[dict]) -> str:
    """Título de la figura c; comprueba que con 30 s se señalan menos barcos sin
    AIS que con 0 s en cada sitio y con cada detector."""
    flagged_pct_by_key = {(item["site"], item["detector"], item["ais_delay_s"]):
                          item["flagged_pct"] for item in flagged}
    for (site, detector, ais_delay_s), flagged_pct in flagged_pct_by_key.items():
        if ais_delay_s == 30.0:
            _require(flagged_pct < flagged_pct_by_key[(site, detector, 0.0)],
                     f"{site}, {detector}: con 30 s no se señalan menos: el título sería falso")
    return ("Con un AIS de hace 30 s se señalan menos barcos sin AIS que con 0 s,\n"
            "con todos los detectores y en los dos sitios")


# --- d) y e) Curvas de operación ---------------------------------------------------------------


def build_margin_curve(summary_rows: list[dict], criteria: dict, *,
                       chosen_margin: float) -> dict:
    """Puntos de la curva de δ de un grupo (densidad y retraso en el simulador;
    sitio, detector y retraso en el híbrido), ordenados por δ, más el δ elegido y
    el punto «sin ambigüedad».

    En el híbrido guarda también el % de detecciones que son cajas falsas del
    detector dadas por buenas (``false_positive_silent_pct``); en el simulador no
    hay detector y queda None.
    """
    group_rows = [row for row in summary_rows if row_matches(row, criteria)]
    margin_rows = sorted((row for row in group_rows if row["parameter"] == "ambiguity_margin"),
                         key=lambda row: float(row["value"]))
    margins = [float(row["value"]) for row in margin_rows]
    _require(len(set(margins)) == len(margins), f"{criteria}: valores de δ repetidos")
    chosen_row = select_one_row(margin_rows, {"value": chosen_margin})
    no_ambiguity_row = select_one_row(group_rows, {"parameter": operating_curve.NO_AMBIGUITY})
    has_false_positives = "false_positive_silent_pct" in chosen_row
    return {
        "margins": margins,
        "review_pct": [float(row["review_pct"]) for row in margin_rows],
        "silent_error_pct": [float(row["silent_error_pct"]) for row in margin_rows],
        "false_positive_silent_pct": ([float(row["false_positive_silent_pct"])
                                       for row in margin_rows]
                                      if has_false_positives else None),
        "chosen": {"margin": chosen_margin, "review_pct": float(chosen_row["review_pct"]),
                   "silent_error_pct": float(chosen_row["silent_error_pct"]),
                   "false_positive_silent_pct": (float(chosen_row["false_positive_silent_pct"])
                                                 if has_false_positives else None)},
        "no_ambiguity": {"review_pct": float(no_ambiguity_row["review_pct"]),
                         "silent_error_pct": float(no_ambiguity_row["silent_error_pct"])},
    }


def _require_error_goes_down(curve: dict, description: str) -> None:
    """Comprueba que con el δ elegido hay menos error sin aviso que sin ambigüedad."""
    _require(curve["chosen"]["silent_error_pct"] < curve["no_ambiguity"]["silent_error_pct"],
             f"{description}: con el δ elegido no baja el error sin aviso: el título sería falso")


def describe_delay(ais_delay_s: float) -> str:
    """Cómo se nombra la edad del AIS en los títulos: «AIS reciente» o «AIS de hace 30 s»."""
    if ais_delay_s == 0:
        return "AIS reciente"
    return f"AIS de hace {operating_curve.format_number(ais_delay_s)} s"


def describe_chosen_margin(curves) -> str:
    """«δ = 1», con el δ elegido que llevan las curvas (todas el mismo)."""
    chosen_margins = {curve["chosen"]["margin"] for curve in curves}
    _require(len(chosen_margins) == 1, "las curvas no tienen el mismo δ elegido")
    return f"δ = {operating_curve.format_number(chosen_margins.pop())}"


def build_simulator_curve_title(curve_by_delay: dict, *, chosen_margin: float) -> str:
    """Título de la figura d, con los números de cada retraso en orden (porcentajes
    redondeados a enteros); comprueba que el error baja con todos."""
    for ais_delay_s, curve in curve_by_delay.items():
        _require_error_goes_down(curve, f"retraso {ais_delay_s} s")
    clauses = []
    for ais_delay_s in sorted(curve_by_delay):
        curve = curve_by_delay[ais_delay_s]
        clauses.append(f"del {format_pct(curve['no_ambiguity']['silent_error_pct'], 0)} al "
                       f"{format_pct(curve['chosen']['silent_error_pct'], 0)} revisando el "
                       f"{format_pct(curve['chosen']['review_pct'], 0)} "
                       f"({describe_delay(ais_delay_s)})")
    return (f"Con δ = {operating_curve.format_number(chosen_margin)}, el error sin aviso baja "
            + ",\ny ".join(clauses))


def build_hybrid_curve_title(curve_by_key: dict) -> str:
    """Título de la figura de apoyo del híbrido (2 × 2; texto del autor, 14/12).

    Comprueba lo que dice: que con el δ elegido el error baja en todos los paneles
    («sigue funcionando») y que con el δ más alto del barrido al detector real le
    quedan cajas falsas dadas por buenas («queda un error que δ no puede quitar»).
    """
    for key, curve in curve_by_key.items():
        _require_error_goes_down(curve, str(key))
        site, detector, ais_delay_s = key
        if detector != "perfecto":
            _require(curve["false_positive_silent_pct"][-1] > 0,
                     f"{key}: con el δ más alto no quedan cajas falsas sin aviso: el título "
                     "sería falso")
    return (f"Con el detector real, {describe_chosen_margin(curve_by_key.values())} sigue "
            "funcionando, pero queda un error que δ no puede quitar:\nlas cajas falsas del "
            "detector")


def build_simple_hybrid_curve_title(curve_by_detector: dict) -> str:
    """Título de la curva sencilla del híbrido (mar del Norte, AIS reciente):
    error sin aviso con el δ elegido para el detector perfecto y el real, y cuánto
    de ese error son cajas falsas del real. Comprueba que el real tiene más error."""
    perfect_chosen = curve_by_detector["perfecto"]["chosen"]
    [real_detector] = [detector for detector in curve_by_detector if detector != "perfecto"]
    real_chosen = curve_by_detector[real_detector]["chosen"]
    _require(real_chosen["silent_error_pct"] > perfect_chosen["silent_error_pct"],
             "el detector real no tiene más error sin aviso que el perfecto: el título "
             "sería falso")
    _require(real_chosen["false_positive_silent_pct"] > 0,
             "el detector real no tiene cajas falsas sin aviso: el título sería falso")
    return (f"Con {describe_chosen_margin(curve_by_detector.values())}, el error sin aviso "
            f"queda en el {format_pct(perfect_chosen['silent_error_pct'], 0)} con el detector "
            f"perfecto\ny en el {format_pct(real_chosen['silent_error_pct'], 0)} con "
            f"{DETECTOR_LABEL[real_detector]}, de los que "
            f"{real_chosen['false_positive_silent_pct']:.0f} puntos son cajas falsas del "
            f"detector\n({SITE_PHRASE[SIMPLE_HYBRID_SITE]}, "
            f"{describe_delay(SIMPLE_HYBRID_DELAY_S)})")


# --- Dibujo ----------------------------------------------------------------------------------


def style_panel(panel) -> None:
    """Ejes y rejilla discretos, como en las demás figuras del TFG."""
    panel.grid(color=GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(AXIS_COLOR)
    panel.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=9)


def save_figure(figure: Figure, path_without_suffix: Path) -> list[Path]:
    """Guarda la figura en PNG y PDF (la memoria usa el PDF)."""
    paths = [path_without_suffix.with_suffix(".png"), path_without_suffix.with_suffix(".pdf")]
    figure.savefig(paths[0], dpi=PNG_DPI)
    figure.savefig(paths[1])
    return paths


def draw_georef_figure(bars: list[dict], title: str, path_without_suffix: Path) -> list[Path]:
    """Figura a: barras del % fuera de 3σ por escenario, una gráfica por parte."""
    # Tamaños, grosores, tamaños de letra y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien; no afectan a los datos.
    figure = Figure(figsize=(9, 4.4))  # pulgadas
    panels = figure.subplots(1, len(GEOREF_PARTS), sharey=True)
    for panel, part in zip(panels, GEOREF_PARTS):
        part_bars = [bar for bar in bars if bar["part"] == part]
        positions = list(range(len(part_bars)))
        values = [bar["outside_three_sigma_pct"] for bar in part_bars]
        drawn_values = [min(value, GEOREF_AXIS_MAX_PCT) for value in values]
        colors = [PASS_COLOR if bar["meets_criterion"] else FAIL_COLOR for bar in part_bars]
        bar_container = panel.bar(positions, drawn_values, width=0.6, color=colors)
        labels = [format_pct(value, 2) + (" ↑" if value > GEOREF_AXIS_MAX_PCT else "")
                  for value in values]
        panel.bar_label(bar_container, labels=labels, padding=2, fontsize=8.5, color=TEXT_COLOR)
        panel.axhline(GEOREF_LIMIT_PCT, color=TEXT_COLOR, linestyle="--", linewidth=1)
        panel.text(-0.45, GEOREF_LIMIT_PCT + 0.08, f"límite {format_pct(GEOREF_LIMIT_PCT)}",
                   ha="left", va="bottom", fontsize=8, color=TEXT_COLOR)
        panel.set_xticks(positions, [bar["scenario"] for bar in part_bars])
        panel.set_ylim(0, GEOREF_AXIS_MAX_PCT * 1.12)
        panel.set_title(GEOREF_PART_TITLE[part], fontsize=9.5, color=TEXT_COLOR, loc="left")
        style_panel(panel)
        panel.grid(axis="x", visible=False)
    panels[0].set_ylabel("% de errores fuera de 3σ", color=SECONDARY_TEXT_COLOR)
    panels[-1].legend(handles=[Patch(color=PASS_COLOR, label="cumple"),
                               Patch(color=FAIL_COLOR, label="no cumple")],
                      frameon=False, fontsize=8.5, loc="upper left")
    figure.suptitle(title, fontsize=10.5, color=TEXT_COLOR, x=0.01, ha="left")
    figure.text(0.01, 0.01,
                "S0 sin error · S1 errores supuestos por Monte Carlo · S2 errores ×2 y 3 px · "
                "S3a pitch +1,5° fijo · S3b altura +4 m fija.\nLas barras con ↑ se cortan en "
                f"el {format_pct(GEOREF_AXIS_MAX_PCT, 0)}; su número es el valor real.",
                fontsize=7.5, color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    return save_figure(figure, path_without_suffix)


def draw_vessel_share_figure(shares: list[dict], title: str,
                             path_without_suffix: Path) -> list[Path]:
    """Figura b: barras apiladas de 100 barcos con AIS, una gráfica por sitio, las
    dos juntas (comparten los nombres de los detectores) y una sola leyenda abajo."""
    # Tamaños, grosores, tamaños de letra y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien; no afectan a los datos. Los
    # números de tramos de menos de 4 puntos no caben y se omiten.
    figure = Figure(figsize=(9, 4.4))  # pulgadas
    panels = figure.subplots(1, len(SITES), sharex=True, sharey=True)
    segments = (("right_pct", RIGHT_COLOR, "da por bueno su AIS"),
                ("review_pct", REVIEW_COLOR, "propone su AIS y manda a revisar"),
                ("missed_pct", MISSED_COLOR, "no lo consigue"))
    for panel, site in zip(panels, SITES):
        site_shares = [share for share in shares if share["site"] == site]
        positions = list(range(len(site_shares)))[::-1]  # el primer detector, arriba
        left_values = [0.0] * len(site_shares)
        for column, color, label in segments:
            widths = [share[column] for share in site_shares]
            bar_container = panel.barh(positions, widths, left=left_values, height=0.62,
                                       color=color, edgecolor="white", linewidth=1.5,
                                       label=label)
            panel.bar_label(bar_container, label_type="center", fontsize=8.5,
                            color=TEXT_COLOR,
                            labels=[f"{width:.0f}" if width >= 4 else "" for width in widths])
            left_values = [left + width for left, width in zip(left_values, widths)]
        panel.set_yticks(positions, [DETECTOR_LABEL[share["detector"]] for share in site_shares])
        panel.set_xlim(0, 100)
        panel.set_title(SITE_TITLE[site], fontsize=9.5, color=TEXT_COLOR, loc="left")
        panel.set_xlabel("barcos de cada 100 con AIS", color=SECONDARY_TEXT_COLOR)
        style_panel(panel)
        panel.grid(visible=False)
    # Leyenda de la figura, no de un panel: colgada de un panel, el ajuste
    # automático separaba los dos paneles para hacerle sitio.
    legend_handles, legend_labels = panels[0].get_legend_handles_labels()
    figure.legend(legend_handles, legend_labels, frameon=False, fontsize=8.5, ncols=3,
                  loc="lower center", bbox_to_anchor=(0.5, 0.06))
    figure.suptitle(title, fontsize=10.5, color=TEXT_COLOR, x=0.01, ha="left")
    figure.text(0.01, 0.01, "Las filas pueden no sumar 100 por redondeo.", fontsize=7.5,
                color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.5)
    return save_figure(figure, path_without_suffix)


def draw_no_ais_figure(flagged: list[dict], title: str, path_without_suffix: Path) -> list[Path]:
    """Figura c: barras agrupadas por detector, 0 s frente a 30 s, una por sitio."""
    # Tamaños, grosores, tamaños de letra y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien; no afectan a los datos.
    figure = Figure(figsize=(9, 4.2))  # pulgadas
    panels = figure.subplots(1, len(SITES), sharey=True)
    bar_width = 0.38
    for panel, site in zip(panels, SITES):
        for delay_index, ais_delay_s in enumerate(NO_AIS_DELAYS_S):
            delay_items = [item for item in flagged
                           if item["site"] == site and item["ais_delay_s"] == ais_delay_s]
            positions = [detector_index + (delay_index - 0.5) * bar_width
                         for detector_index in range(len(delay_items))]
            values = [item["flagged_pct"] for item in delay_items]
            bar_container = panel.bar(positions, values, width=bar_width,
                                      color=DELAY_STYLE[ais_delay_s]["color"],
                                      edgecolor="white", linewidth=1,
                                      label=f"AIS de hace "
                                            f"{operating_curve.format_number(ais_delay_s)} s")
            panel.bar_label(bar_container, labels=[f"{value:.0f}" for value in values],
                            padding=2, fontsize=8.5, color=TEXT_COLOR)
        site_detectors = [item["detector"] for item in flagged
                          if item["site"] == site and item["ais_delay_s"] == NO_AIS_DELAYS_S[0]]
        # El nombre en dos líneas («SAHI» y «(GREEDYNMM)») para que no se pisen.
        panel.set_xticks(range(len(site_detectors)),
                         [DETECTOR_LABEL[detector].replace(" (", "\n(")
                          for detector in site_detectors])
        panel.set_ylim(0, 100)
        panel.set_title(SITE_TITLE[site], fontsize=9.5, color=TEXT_COLOR, loc="left")
        style_panel(panel)
        panel.grid(axis="x", visible=False)
    panels[0].set_ylabel("% de barcos sin AIS señalados", color=SECONDARY_TEXT_COLOR)
    panels[-1].legend(frameon=False, fontsize=8.5, loc="upper right")
    figure.suptitle(title, fontsize=10.5, color=TEXT_COLOR, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 1))
    return save_figure(figure, path_without_suffix)


def build_delay_lines(curve_by_delay: dict) -> list[dict]:
    """Líneas de una gráfica de curvas con una curva por retraso del AIS."""
    return [{"curve": curve, "color": DELAY_STYLE[ais_delay_s]["color"],
             "marker": DELAY_STYLE[ais_delay_s]["marker"],
             "legend_label": f"AIS de hace {operating_curve.format_number(ais_delay_s)} s",
             "box_label": f"{operating_curve.format_number(ais_delay_s)} s"}
            for ais_delay_s, curve in curve_by_delay.items()]


def build_detector_lines(curve_by_detector: dict) -> list[dict]:
    """Líneas de una gráfica de curvas con una curva por detector."""
    return [{"curve": curve, "color": DETECTOR_CURVE_STYLE[detector]["color"],
             "marker": DETECTOR_CURVE_STYLE[detector]["marker"],
             "legend_label": f"detector {DETECTOR_LABEL[detector]}",
             "box_label": DETECTOR_LABEL[detector]}
            for detector, curve in curve_by_detector.items()]


def draw_curve_panel(panel, lines: list[dict]) -> None:
    """Una gráfica de curvas de δ: una línea por curva (retraso o detector), el δ
    elegido con un círculo grande y el punto «sin ambigüedad» hueco con su
    número. Los números del δ elegido van en un recuadro en la esquina, porque
    junto a los puntos se pisaban cuando las curvas pasan cerca.

    No fija el límite del eje vertical: con gráficas que comparten eje, quien
    llama lo fija después de dibujarlas todas (si no, el de la primera recortaría
    los puntos de las demás).
    """
    # Tamaños, grosores, tamaños de letra y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien; no afectan a los datos.
    chosen_lines = []
    for line in lines:
        curve = line["curve"]
        panel.plot(curve["review_pct"], curve["silent_error_pct"], color=line["color"],
                   marker=line["marker"], markersize=4, linewidth=2,
                   label=line["legend_label"])
        chosen = curve["chosen"]
        panel.plot(chosen["review_pct"], chosen["silent_error_pct"], marker="o", markersize=11,
                   markerfacecolor="none", markeredgecolor=TEXT_COLOR, markeredgewidth=1.5)
        chosen_lines.append(f"{line['box_label']}: {format_pct(chosen['review_pct'], 0)} a "
                            f"revisión, {format_pct(chosen['silent_error_pct'])} de error")
        no_ambiguity = curve["no_ambiguity"]
        panel.plot(no_ambiguity["review_pct"], no_ambiguity["silent_error_pct"],
                   marker=line["marker"], markersize=8, markerfacecolor="white",
                   markeredgecolor=line["color"], markeredgewidth=1.5, linestyle="none")
        panel.annotate(f"sin ambigüedad: {format_pct(no_ambiguity['silent_error_pct'])}",
                       (no_ambiguity["review_pct"], no_ambiguity["silent_error_pct"]),
                       textcoords="offset points", xytext=(8, -3), fontsize=7.5,
                       color=TEXT_COLOR)
    panel.text(0.98, 0.97,
               f"{describe_chosen_margin([line['curve'] for line in lines])} (círculo)\n"
               + "\n".join(chosen_lines),
               transform=panel.transAxes, ha="right", va="top", fontsize=8, color=TEXT_COLOR,
               bbox={"facecolor": "white", "edgecolor": AXIS_COLOR, "boxstyle": "round"})
    panel.set_xlim(-2, 100)
    style_panel(panel)


def draw_simulator_curve_figure(curve_by_delay: dict, title: str,
                                path_without_suffix: Path) -> list[Path]:
    """Figura d: curva de δ del simulador, con una flecha «codo» en el δ elegido
    de la curva de 0 s (petición del autor, 14/12)."""
    # Tamaños y posiciones elegidos a ojo (decisión nuestra); no afectan a los datos.
    figure = Figure(figsize=(7.5, 5.2))  # pulgadas
    panel = figure.subplots()
    draw_curve_panel(panel, build_delay_lines(curve_by_delay))
    elbow_point = curve_by_delay[min(curve_by_delay)]["chosen"]
    panel.annotate("codo", (elbow_point["review_pct"], elbow_point["silent_error_pct"]),
                   textcoords="offset points", xytext=(28, -38), fontsize=8.5,
                   color=SECONDARY_TEXT_COLOR,
                   arrowprops={"arrowstyle": "->", "color": SECONDARY_TEXT_COLOR,
                               "linewidth": 1, "shrinkB": 7})
    panel.set_ylim(bottom=0)
    panel.set_xlabel("% de detecciones que van a revisión", color=SECONDARY_TEXT_COLOR)
    panel.set_ylabel("% de detecciones con error sin aviso", color=SECONDARY_TEXT_COLOR)
    panel.legend(frameon=False, fontsize=8.5, loc="lower left")
    figure.suptitle(title, fontsize=10, color=TEXT_COLOR, x=0.01, ha="left")
    figure.text(0.01, 0.01, "Cada punto de una línea es un valor de δ (de 0 a 3, de 0,25 en "
                "0,25). Círculo grande: δ elegido en la calibración.\nMarcador hueco: sin "
                "ambigüedad (las ambiguas se cuentan como compatibles).",
                fontsize=7.5, color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    return save_figure(figure, path_without_suffix)


def draw_simple_hybrid_curve_figure(curve_by_detector: dict, title: str,
                                    path_without_suffix: Path) -> list[Path]:
    """Figura e sencilla: un solo panel (mar del Norte, AIS reciente), una curva
    por detector."""
    # Tamaños y posiciones elegidos a ojo (decisión nuestra); no afectan a los datos.
    figure = Figure(figsize=(7.5, 5.2))  # pulgadas
    panel = figure.subplots()
    draw_curve_panel(panel, build_detector_lines(curve_by_detector))
    panel.set_ylim(bottom=0)
    panel.set_xlabel("% de detecciones que van a revisión", color=SECONDARY_TEXT_COLOR)
    panel.set_ylabel("% de detecciones con error sin aviso", color=SECONDARY_TEXT_COLOR)
    panel.legend(frameon=False, fontsize=8.5, loc="lower left")
    figure.suptitle(title, fontsize=10, color=TEXT_COLOR, x=0.01, ha="left")
    figure.text(0.01, 0.01, "Cada punto de una línea es un valor de δ (de 0 a 3, de 0,25 en "
                "0,25). Círculo grande: δ elegido en la calibración del simulador.\nMarcador "
                "hueco: sin ambigüedad. Fotos reales del mar del Norte con AIS simulado "
                "(experimento 2).", fontsize=7.5, color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    return save_figure(figure, path_without_suffix)


def draw_hybrid_curve_figure(curve_by_key: dict, title: str,
                             path_without_suffix: Path) -> list[Path]:
    """Figura e de apoyo: curvas de δ del híbrido; filas, detectores; columnas, sitios."""
    # Tamaños y posiciones elegidos a ojo (decisión nuestra); no afectan a los datos.
    figure = Figure(figsize=(10, 7.6))  # pulgadas
    panels = figure.subplots(len(HYBRID_CURVE_DETECTORS), len(SITES), sharex=True, sharey=True)
    for row_index, detector in enumerate(HYBRID_CURVE_DETECTORS):
        for column_index, site in enumerate(SITES):
            panel = panels[row_index][column_index]
            draw_curve_panel(panel, build_delay_lines(
                {ais_delay_s: curve_by_key[(site, detector, ais_delay_s)]
                 for ais_delay_s in CURVE_DELAYS_S}))
            panel.set_title(f"{SITE_TITLE[site]} · detector {DETECTOR_LABEL[detector]}",
                            fontsize=9.5, color=TEXT_COLOR, loc="left")
            if row_index == len(HYBRID_CURVE_DETECTORS) - 1:
                panel.set_xlabel("% de detecciones que van a revisión",
                                 color=SECONDARY_TEXT_COLOR)
            if column_index == 0:
                panel.set_ylabel("% con error sin aviso", color=SECONDARY_TEXT_COLOR)
    panels[0][0].set_ylim(bottom=0)  # comparten eje: se fija una vez, con todo dibujado
    panels[0][0].legend(handles=[Line2D([], [], color=DELAY_STYLE[ais_delay_s]["color"],
                                        marker=DELAY_STYLE[ais_delay_s]["marker"],
                                        linewidth=2, label=f"AIS de hace "
                                        f"{operating_curve.format_number(ais_delay_s)} s")
                                 for ais_delay_s in CURVE_DELAYS_S],
                        frameon=False, fontsize=8.5, loc="lower left")
    figure.suptitle(title, fontsize=10.5, color=TEXT_COLOR, x=0.01, ha="left")
    figure.text(0.01, 0.01, "Cada punto de una línea es un valor de δ (de 0 a 3, de 0,25 en "
                "0,25). Círculo grande: δ elegido en la calibración del simulador. Marcador "
                "hueco: sin ambigüedad.", fontsize=7.5, color=SECONDARY_TEXT_COLOR)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    return save_figure(figure, path_without_suffix)


# --- Ejecución -----------------------------------------------------------------------------------


def flatten_curves(curve_by_key: dict, key_columns: tuple) -> list[dict]:
    """Filas del CSV de datos de una figura de curvas: una por punto dibujado."""
    rows = []
    for key, curve in curve_by_key.items():
        key_by_column = dict(zip(key_columns, key if isinstance(key, tuple) else (key,)))
        # Cajas falsas sin aviso por punto (solo en el híbrido; en el simulador, vacío).
        false_positive_values = (curve["false_positive_silent_pct"]
                                 or [None] * len(curve["margins"]))
        for margin, review_pct, silent_error_pct, false_positive_pct in zip(
                curve["margins"], curve["review_pct"], curve["silent_error_pct"],
                false_positive_values):
            rows.append(key_by_column | {"point": f"δ={operating_curve.format_number(margin)}",
                                         "review_pct": review_pct,
                                         "silent_error_pct": silent_error_pct,
                                         "false_positive_silent_pct": false_positive_pct,
                                         "is_chosen": margin == curve["chosen"]["margin"]})
        rows.append(key_by_column | {"point": operating_curve.NO_AMBIGUITY,
                                     "review_pct": curve["no_ambiguity"]["review_pct"],
                                     "silent_error_pct": curve["no_ambiguity"]["silent_error_pct"],
                                     "false_positive_silent_pct": None,
                                     "is_chosen": False})
    return rows


def generate_figures(output_dir: Path) -> list[Path]:
    """Lee los resúmenes, construye los datos y los títulos y dibuja las seis
    figuras (las cinco sencillas y la de apoyo del híbrido), cada una con su CSV
    de datos. Devuelve las rutas escritas."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chosen_margin = operating_curve.load_chosen_margin(operating_curve.CHOSEN_MARGIN_PATH,
                                                       operating_curve.CALIBRATION_SEEDS)
    written_paths = []

    def write_figure_data(name: str, rows: list[dict]) -> None:
        data_path = output_dir / f"datos_{name}.csv"
        operating_curve.write_csv(data_path, rows)
        written_paths.append(data_path)

    georef_bars = build_georef_bars(read_csv_rows(GEOREF_SUMMARY_PATH))
    written_paths += draw_georef_figure(georef_bars, build_georef_title(georef_bars),
                                        output_dir / "figura_a7_fuera_3sigma")
    write_figure_data("figura_a7_fuera_3sigma", georef_bars)

    experiment2_rows = read_csv_rows(EXPERIMENT2_SUMMARY_PATH)
    shares = build_vessel_shares(experiment2_rows, ais_delay_s=VESSEL_SHARE_DELAY_S,
                                 sites=SITES, detectors=EXPERIMENT2_DETECTORS)
    written_paths += draw_vessel_share_figure(shares, build_vessel_share_title(shares),
                                              output_dir / "figura_exp2_barcos_con_ais")
    write_figure_data("figura_exp2_barcos_con_ais", shares)

    flagged = build_no_ais_flagged(experiment2_rows, ais_delays_s=NO_AIS_DELAYS_S, sites=SITES,
                                   detectors=EXPERIMENT2_DETECTORS)
    written_paths += draw_no_ais_figure(flagged, build_no_ais_title(flagged),
                                        output_dir / "figura_exp2_barcos_sin_ais")
    write_figure_data("figura_exp2_barcos_sin_ais", flagged)

    simulator_rows = read_csv_rows(SIMULATOR_CURVE_SUMMARY_PATH)
    simulator_curve_by_delay = {
        ais_delay_s: build_margin_curve(simulator_rows, {"n_vessels": CURVE_VESSEL_COUNT,
                                                         "ais_delay_s": ais_delay_s},
                                        chosen_margin=chosen_margin)
        for ais_delay_s in CURVE_DELAYS_S}
    written_paths += draw_simulator_curve_figure(
        simulator_curve_by_delay,
        build_simulator_curve_title(simulator_curve_by_delay, chosen_margin=chosen_margin),
        output_dir / f"figura_curva_simulador_n{CURVE_VESSEL_COUNT}")
    write_figure_data(f"figura_curva_simulador_n{CURVE_VESSEL_COUNT}",
                      flatten_curves(simulator_curve_by_delay, ("ais_delay_s",)))

    hybrid_rows = read_csv_rows(HYBRID_CURVE_SUMMARY_PATH)
    hybrid_curve_by_key = {
        (site, detector, ais_delay_s): build_margin_curve(
            hybrid_rows, {"site": site, "detector": detector, "ais_delay_s": ais_delay_s},
            chosen_margin=chosen_margin)
        for site in SITES for detector in HYBRID_CURVE_DETECTORS for ais_delay_s in CURVE_DELAYS_S}
    simple_curve_by_detector = {
        detector: hybrid_curve_by_key[(SIMPLE_HYBRID_SITE, detector, SIMPLE_HYBRID_DELAY_S)]
        for detector in HYBRID_CURVE_DETECTORS}
    written_paths += draw_simple_hybrid_curve_figure(
        simple_curve_by_detector, build_simple_hybrid_curve_title(simple_curve_by_detector),
        output_dir / "figura_curva_hibrido")
    write_figure_data("figura_curva_hibrido",
                      flatten_curves(simple_curve_by_detector, ("detector",)))
    written_paths += draw_hybrid_curve_figure(
        hybrid_curve_by_key, build_hybrid_curve_title(hybrid_curve_by_key),
        output_dir / "figura_curva_hibrido_apoyo")
    write_figure_data("figura_curva_hibrido_apoyo",
                      flatten_curves(hybrid_curve_by_key, ("site", "detector", "ais_delay_s")))
    return written_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="carpeta de salida (por defecto, runs/figuras_memoria/borrador)")
    arguments = parser.parse_args()
    for path in generate_figures(arguments.output_dir):
        print("Escrito:", path)


if __name__ == "__main__":
    main()
