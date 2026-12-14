# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tabla 10 de la memoria (``tab:tres-grupos``): el experimento 1 en tres grupos,
recalculada con cociente de sumas.

Pregunta: ¿cambia la Tabla 10 si se calcula como las tablas nuevas (curva de
operación y experimento 2), es decir, sumando las detecciones de todos los
escenarios, en lugar de promediar el porcentaje de cada escenario?

- **Antes (promedio por escenario):** el porcentaje de cada escenario y después
  la media entre escenarios. Cada escenario pesa lo mismo, tenga 1 detección o 9.
- **Ahora (cociente de sumas):** Σ detecciones del grupo / Σ detecciones, sobre
  los escenarios de la fila. Cada detección pesa lo mismo; es lo que se usa en la
  curva de operación (A9) y en el experimento 2.

No repite el experimento: lee los recuentos guardados por escenario
(``runs/experimento1/resultados.csv``). Grupos del operador, los de la Tabla 8
de la memoria (``evaluation.hybrid_outcomes.GROUP_BY_OUTCOME``): resuelto
(acierto y discrepancia correcta), revisión (las dos ambiguas) y error sin aviso
(error peligroso y falsa alarma).

Intervalo del 95 % del cociente de sumas: bootstrap por escenario (las
detecciones de un mismo escenario no son independientes), como en el
experimento 2.

Salidas (en ``runs/experimento1_tres_grupos/``; el script no sobrescribe nada):
``tabla_cociente_de_sumas.csv`` y ``comparacion_promedio_por_escenario.csv``.

Uso (desde la raíz del repo):
uv run --no-sync python scripts/tabla_tres_grupos_experimento1.py [--output-dir ...]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from tfg_uas_ais.evaluation.georef_validation import compute_frame_bootstrap_interval
from tfg_uas_ais.evaluation.hybrid_outcomes import GROUP_BY_OUTCOME, OUTCOME_GROUPS
from tfg_uas_ais.evaluation.outcomes import OUTCOMES

# --- Parámetros ------------------------------------------------------------------------

RESULTS_PATH = Path("runs/experimento1/resultados.csv")
OUTPUT_DIR = Path("runs/experimento1_tres_grupos")
# Filas de la Tabla 10 de la memoria: las dos densidades (D18: 5 barcos, caso
# representativo; 20, estrés), tres retrasos (s) y los dos modos de barrera.
TABLE_VESSEL_COUNTS = (5, 20)
TABLE_AIS_DELAYS_S = (0.0, 30.0, 120.0)
TABLE_MODES = ("normalized", "fixed")
# Remuestreos del bootstrap: los mismos que en la curva de operación (2.000).
N_BOOTSTRAP_RESAMPLES = 2000
# Primer número de la semilla de los remuestreos: un número fijo cualquiera
# (supuesto nuestro); solo decide qué remuestreos salen, no los escenarios.
BOOTSTRAP_SEED = 1012
# Nombres de los grupos y de los modos en la consola (los de la memoria).
GROUP_TITLE = {"resolved": "Resuelto", "review": "Revisión", "silent_error": "Error sin aviso"}
MODE_TITLE = {"normalized": "Normalizada", "fixed": "Fija"}


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


# --- Cálculo -----------------------------------------------------------------------


def read_results_csv(path: Path) -> list[dict]:
    """Lee ``resultados.csv`` del experimento 1 con los números ya convertidos: una
    fila por (densidad, retraso, semilla, modo)."""
    with open(path, newline="", encoding="utf-8") as csv_file:
        return [{"n_vessels": int(row["n_vessels"]), "ais_delay_s": float(row["ais_delay_s"]),
                 "seed": int(row["seed"]), "mode": row["mode"],
                 "n_detections": int(row["n_detections"]),
                 **{outcome: int(row[outcome]) for outcome in OUTCOMES}}
                for row in csv.DictReader(csv_file)]


def count_groups(row: dict) -> dict[str, int]:
    """Detecciones de un escenario en cada grupo del operador. Se para si los seis
    casos no suman las detecciones (en el experimento 1 no hay falsos positivos del
    detector, así que deben sumarlas)."""
    group_counts = {group: 0 for group in OUTCOME_GROUPS}
    for outcome, group in GROUP_BY_OUTCOME.items():
        group_counts[group] += row[outcome]
    _require(sum(group_counts.values()) == row["n_detections"],
             f"los casos del escenario {row['seed']} no suman sus "
             f"{row['n_detections']} detecciones")
    return group_counts


def make_bootstrap_rng(n_vessels: int, ais_delay_s: float, mode: str,
                       group: str) -> np.random.Generator:
    """Generador de los remuestreos de una fila de la tabla (uno por fila, para que
    no dependan del orden en que se calculan)."""
    return np.random.default_rng([BOOTSTRAP_SEED, n_vessels, int(round(ais_delay_s)),
                                  TABLE_MODES.index(mode), OUTCOME_GROUPS.index(group)])


def compute_group_table(rows: list[dict], *, vessel_counts=TABLE_VESSEL_COUNTS,
                        ais_delays_s=TABLE_AIS_DELAYS_S, modes=TABLE_MODES,
                        n_resamples: int = N_BOOTSTRAP_RESAMPLES) -> list[dict]:
    """Una fila por (densidad, retraso, modo, grupo) con las dos formas de calcular:

    - ``mean_of_scenarios_pct``: media de los porcentajes de cada escenario (la de
      la memoria hasta ahora; ``experimento1_edad_ais.summarize``).
    - ``ratio_of_sums_pct``: Σ del grupo / Σ detecciones, con su intervalo
      bootstrap por escenario (``ci_low_pct`` y ``ci_high_pct``).
    - ``difference_pp``: cociente de sumas − promedio, en puntos de %.

    Los escenarios sin detecciones no cuentan en ninguna de las dos (no tienen
    porcentaje y no suman nada); ``n_scenarios_without_detections`` dice cuántos son.
    """
    table_rows = []
    for n_vessels in vessel_counts:
        for ais_delay_s in ais_delays_s:
            for mode in modes:
                arm_rows = [row for row in rows if (row["n_vessels"], row["ais_delay_s"],
                                                    row["mode"]) == (n_vessels, ais_delay_s, mode)]
                rows_with_detections = [row for row in arm_rows if row["n_detections"] > 0]
                _require(len(rows_with_detections) >= 2,
                         f"hacen falta al menos 2 escenarios con detecciones en "
                         f"({n_vessels}, {ais_delay_s}, {mode})")
                group_counts_by_scenario = [count_groups(row) for row in rows_with_detections]
                detections_by_scenario = [row["n_detections"] for row in rows_with_detections]
                for group in OUTCOME_GROUPS:
                    group_count_by_scenario = [group_counts[group]
                                               for group_counts in group_counts_by_scenario]
                    mean_of_scenarios_pct = 100 * float(np.mean(
                        [group_count / n_detections for group_count, n_detections
                         in zip(group_count_by_scenario, detections_by_scenario)]))
                    ratio_of_sums_pct = (100 * sum(group_count_by_scenario)
                                         / sum(detections_by_scenario))
                    ci_low, ci_high = compute_frame_bootstrap_interval(
                        group_count_by_scenario, detections_by_scenario,
                        rng=make_bootstrap_rng(n_vessels, ais_delay_s, mode, group),
                        n_resamples=n_resamples)
                    table_rows.append({
                        "n_vessels": n_vessels, "ais_delay_s": ais_delay_s, "mode": mode,
                        "group": group, "n_scenarios": len(rows_with_detections),
                        "n_scenarios_without_detections":
                            len(arm_rows) - len(rows_with_detections),
                        "n_detections": sum(detections_by_scenario),
                        "mean_of_scenarios_pct": mean_of_scenarios_pct,
                        "ratio_of_sums_pct": ratio_of_sums_pct,
                        "ci_low_pct": 100 * ci_low, "ci_high_pct": 100 * ci_high,
                        "difference_pp": ratio_of_sums_pct - mean_of_scenarios_pct,
                    })
    return table_rows


# --- Salidas -------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    """Escribe las columnas indicadas de las filas en un CSV."""
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(table_rows: list[dict], output_dir: Path) -> dict[str, Path]:
    """Escribe la tabla nueva y la comparación con la antigua. Lanza
    FileExistsError si alguno de los dos ficheros ya existe: no sobrescribe nada."""
    path_by_output = {"tabla": output_dir / "tabla_cociente_de_sumas.csv",
                      "comparacion": output_dir / "comparacion_promedio_por_escenario.csv"}
    for path in path_by_output.values():
        if path.exists():
            raise FileExistsError(f"{path} ya existe: usa otro --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    key_columns = ("n_vessels", "ais_delay_s", "mode", "group")
    write_csv(path_by_output["tabla"], table_rows,
              key_columns + ("n_scenarios", "n_scenarios_without_detections", "n_detections",
                             "ratio_of_sums_pct", "ci_low_pct", "ci_high_pct"))
    write_csv(path_by_output["comparacion"], table_rows,
              key_columns + ("mean_of_scenarios_pct", "ratio_of_sums_pct", "difference_pp"))
    return path_by_output


def format_pct(value: float) -> str:
    """Número con una cifra decimal y coma decimal, como en la memoria."""
    return f"{value:.1f}".replace(".", ",")


def print_table(table_rows: list[dict]) -> None:
    """Imprime la tabla con la forma de la de la memoria: cada grupo con el valor
    nuevo y, entre paréntesis, el antiguo."""
    print("Barcos  Retraso  Barrera      " + "  ".join(
        f"{GROUP_TITLE[group]:>24}" for group in OUTCOME_GROUPS))
    print(" " * 29 + "  ".join(f"{'nuevo [IC 95 %] (antes)':>24}" for _ in OUTCOME_GROUPS))
    row_by_key = {(row["n_vessels"], row["ais_delay_s"], row["mode"], row["group"]): row
                  for row in table_rows}
    for n_vessels, ais_delay_s, mode in dict.fromkeys(
            (row["n_vessels"], row["ais_delay_s"], row["mode"]) for row in table_rows):
        cells = []
        for group in OUTCOME_GROUPS:
            row = row_by_key[(n_vessels, ais_delay_s, mode, group)]
            cells.append(f"{format_pct(row['ratio_of_sums_pct']):>5} "
                         f"[{format_pct(row['ci_low_pct'])}–{format_pct(row['ci_high_pct'])}]"
                         f" ({format_pct(row['mean_of_scenarios_pct'])})")
        print(f"{n_vessels:>6}  {ais_delay_s:5.0f} s  {MODE_TITLE[mode]:<11}  "
              + "  ".join(f"{cell:>24}" for cell in cells))


def main() -> None:
    """Recalcula la tabla desde los recuentos guardados, la escribe y la imprime."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--results-path", type=Path, default=RESULTS_PATH)
    argument_parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    arguments = argument_parser.parse_args()
    table_rows = compute_group_table(read_results_csv(arguments.results_path))
    path_by_output = write_outputs(table_rows, arguments.output_dir)
    print_table(table_rows)
    for path in path_by_output.values():
        print(f"Escrito: {path}")


if __name__ == "__main__":
    main()
