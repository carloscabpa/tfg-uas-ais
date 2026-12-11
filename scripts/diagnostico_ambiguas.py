# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Diagnóstico de las ambiguas del experimento 1: ¿por qué salen ambiguas?

Reproduce el núcleo simulado del experimento 1 (``experimento1_edad_ais.run_scenario``,
mismas configuraciones y semillas) con retrasos de 0, 30 y 60 s, pero conserva los
``CorrelationResult`` para analizar cada ambigua: motivos (A = alternativa
cercana, B = cerca de la barrera, O = AIS obsoleto), tipo de alternativa,
si es correcta, si el barco lleva AIS, y clase y edad del AIS propuesto.

Antes de las tablas comprueba que los totales coinciden con
``runs/experimento1/resultados.csv`` y ``resumen.csv`` (hay que haber
ejecutado antes el experimento 1). Los porcentajes de las tablas son sobre el
total de ambiguas de todas las semillas.

Salidas en ``runs/experimento1_diagnostico/`` (carpeta no versionada).
Uso (desde la raíz del repo): uv run --no-sync python scripts/diagnostico_ambiguas.py
"""

import csv
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path

# Script hermano en scripts/: Python añade la carpeta del script ejecutado a
# las rutas de búsqueda, así que se importa directamente.
import experimento1_edad_ais as experiment1

from tfg_uas_ais.ais.estimation import estimate_positions
from tfg_uas_ais.correlation.correlate import (
    NOTE_CLOSE_ALTERNATIVE, NOTE_NEAR_GATE, NOTE_SEPARATOR, NOTE_STALE_AIS, correlate)
from tfg_uas_ais.evaluation.outcomes import (
    build_true_mmsi_by_detection, count_detection_outcomes)
from tfg_uas_ais.scenarios.generator import generate_scenario

# Tres momentos del experimento 1: mensajes recientes (0 s), a mitad de camino
# (30 s) y el umbral de obsoleto (60 s). Con 0 y 30 s ningún mensaje es obsoleto;
# con 60 s, en la práctica, lo son todos (decisión nuestra).
AIS_DELAYS_S = (0.0, 30.0, 60.0)
OUTPUT_DIR = Path("runs/experimento1_diagnostico")
REASON_LETTER_BY_NOTE = {NOTE_CLOSE_ALTERNATIVE: "A", NOTE_NEAR_GATE: "B", NOTE_STALE_AIS: "O"}
REASON_COMBINATIONS = ("A", "B", "O", "A+B", "A+O", "B+O", "A+B+O")
AMBIGUITY_MARGIN = experiment1.CORRELATION_CONFIG.ambiguity_margin  # δ de la memoria


def round_percentage(count, total):
    """Porcentaje de ``count`` sobre ``total``, redondeado a 1 decimal; NaN si ``total`` es 0.

    Redondeos para que las tablas se lean; los cálculos usan el valor sin redondear.
    """
    return round(100.0 * count / total, 1) if total else float("nan")


def read_csv_rows(path):
    """Lee un CSV y devuelve sus filas como diccionarios (columna → texto)."""
    with open(path, encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def print_table(title, rows):
    """Imprime una tabla con columnas separadas por tabuladores y la cabecera primero."""
    print(f"\n=== {title} ===")
    columns = list(rows[0])
    print("\t".join(columns))
    for row in rows:
        print("\t".join(str(row[column]) for column in columns))


# --- 1. Ejecución y detalle por ambigua -------------------------------------------
def run_ambiguous_details(vessel_counts, ais_delays_s, seeds):
    """Repite el experimento 1 y devuelve el detalle de cada ambigua y los recuentos por escenario.

    Para cada densidad, retraso y semilla genera el escenario, estima las
    posiciones AIS y correlaciona en los dos modos, con las mismas
    configuraciones que ``experimento1_edad_ais.run_scenario``.

    Devuelve dos listas de filas:
    - ``ambiguous_detail_rows``: una fila por cada resultado «ambigua» (motivos,
      tipo de alternativa, si es correcta, clase y edad del AIS…);
    - ``scenario_rows``: el número de detecciones y los seis casos de cada
      (densidad, retraso, semilla, modo), para comprobarlos con el experimento 1.
    """
    ambiguous_detail_rows = []  # una fila por ambigua
    scenario_rows = []          # recuentos por (densidad, retraso, semilla, modo) para verificar
    for n_vessels in vessel_counts:
        for ais_delay_s in ais_delays_s:
            scenario_config = replace(experiment1.SCENARIO_CONFIG, n_vessels=n_vessels,
                                      ais_delay_s=ais_delay_s)
            for seed in seeds:
                scenario = generate_scenario(scenario_config, seed)
                ais_positions = estimate_positions(scenario.ais_messages,
                                                   scenario_config.image_timestamp_utc,
                                                   experiment1.AIS_CONFIG)
                true_mmsi_by_detection = build_true_mmsi_by_detection(scenario)
                correlation_config_by_mode = experiment1.build_correlation_config_by_mode(
                    scenario_config, experiment1.AIS_CONFIG)
                for mode, correlation_config in correlation_config_by_mode.items():
                    results = correlate(scenario.detections, ais_positions, scenario.footprint,
                                        correlation_config)
                    outcome_counts, n_detections = count_detection_outcomes(
                        results, true_mmsi_by_detection)
                    scenario_rows.append({"n_vessels": n_vessels, "ais_delay_s": ais_delay_s,
                                          "seed": seed, "mode": mode,
                                          "n_detections": n_detections, **outcome_counts})
                    for result in results:
                        if result.category != "ambigua":
                            continue
                        notes = result.note.split(NOTE_SEPARATOR)
                        reason_letters = "+".join(sorted(REASON_LETTER_BY_NOTE[note]
                                                         for note in notes))
                        pair_cost = result.normalized_cost  # c₁ de la memoria
                        # Alternativas cercanas a partir de candidates (ya filtrados por
                        # max_pair_cost).
                        close_alternative_ais = [
                            candidate for candidate in result.candidates
                            if candidate.ais is not None
                            and candidate.normalized_cost - pair_cost < AMBIGUITY_MARGIN]
                        close_alternative_detections = [
                            candidate for candidate in result.candidates
                            if candidate.detection is not None
                            and candidate.normalized_cost - pair_cost < AMBIGUITY_MARGIN]
                        has_close_alternative = bool(close_alternative_ais
                                                     or close_alternative_detections)
                        # Si fallara, el script estaría contando las alternativas de
                        # otra manera que la correlación.
                        assert has_close_alternative == (NOTE_CLOSE_ALTERNATIVE in notes), (
                            "alternativa no cuadra")
                        if close_alternative_ais and close_alternative_detections:
                            alternative_type = "both"
                        elif close_alternative_ais:
                            alternative_type = "other_ais"
                        elif close_alternative_detections:
                            alternative_type = "other_detection"
                        else:
                            alternative_type = ""
                        min_alternative_cost = min(
                            (candidate.normalized_cost for candidate
                             in close_alternative_ais + close_alternative_detections),
                            default=None)
                        true_mmsi = true_mmsi_by_detection[result.detection.detection_id]
                        # Redondeos para que las tablas se lean (costes con 4 decimales y
                        # edad con 3, milisegundos); los cálculos usan el valor sin
                        # redondear, salvo las edades de las tablas, que parten de esta
                        # edad redondeada al milisegundo.
                        ambiguous_detail_rows.append({
                            "n_vessels": n_vessels, "ais_delay_s": ais_delay_s, "seed": seed,
                            "mode": mode, "detection_id": result.detection.detection_id,
                            "chosen_mmsi": result.ais.mmsi,
                            "reasons": reason_letters, "alternative_type": alternative_type,
                            "pair_cost": round(pair_cost, 4),
                            "min_alternative_cost": (None if min_alternative_cost is None
                                                     else round(min_alternative_cost, 4)),
                            "alternative_cheaper": (min_alternative_cost is not None
                                                    and min_alternative_cost < pair_cost),
                            "is_correct": result.ais.mmsi == true_mmsi,
                            "vessel_has_ais": true_mmsi is not None,
                            "true_mmsi_among_alternatives": (
                                true_mmsi is not None
                                and any(candidate.ais.mmsi == true_mmsi
                                        for candidate in close_alternative_ais)),
                            "ais_class": result.ais.ais_class,
                            "age_s": round(result.ais.age_s, 3),
                            "is_stale": result.ais.is_stale,
                        })
    return ambiguous_detail_rows, scenario_rows


# --- 2. Verificación frente a resultados.csv y resumen.csv --------------------------
def verify_against_experiment1(ambiguous_detail_rows, scenario_rows, group_keys):
    """Comprueba que el diagnóstico cuenta lo mismo que el experimento 1.

    Lee ``runs/experimento1/resultados.csv`` y ``resumen.csv`` (hay que haber
    ejecutado antes el experimento 1) y, para cada (densidad, modo, retraso),
    compara el total de ambiguas, los seis casos semilla a semilla y la media
    por escenario. Devuelve una fila por grupo; la columna ``all_match`` resume
    si todo cuadra.
    """
    results_csv_rows = read_csv_rows("runs/experimento1/resultados.csv")
    summary_csv_rows = read_csv_rows("runs/experimento1/resumen.csv")
    verification_rows = []
    for n_vessels, ais_delay_s, mode in group_keys:
        group_key = (n_vessels, ais_delay_s, mode)
        rerun_rows = [row for row in scenario_rows
                      if (row["n_vessels"], row["ais_delay_s"], row["mode"]) == group_key]
        reference_rows = [row for row in results_csv_rows
                          if (int(row["n_vessels"]), float(row["ais_delay_s"]), row["mode"])
                          == group_key]
        rerun_ambiguous_total = sum(row["ambiguous_right"] + row["ambiguous_wrong"]
                                    for row in rerun_rows)
        reference_ambiguous_total = sum(
            int(row["ambiguous_right"]) + int(row["ambiguous_wrong"])
            for row in reference_rows)
        # Coincidencia semilla a semilla de los seis casos.
        reference_row_by_seed = {int(row["seed"]): row for row in reference_rows}
        outcomes_match_by_seed = all(
            all(row[column] == int(reference_row_by_seed[row["seed"]][column])
                for column in experiment1.OUTCOMES + ("n_detections",))
            for row in rerun_rows)
        n_ambiguous_in_detail = sum(
            1 for detail_row in ambiguous_detail_rows
            if (detail_row["n_vessels"], detail_row["ais_delay_s"], detail_row["mode"])
            == group_key)
        # Media por escenario (como resumen.csv): ambigua = correcta + incorrecta.
        rerun_rows_with_detections = [row for row in rerun_rows if row["n_detections"] > 0]
        mean_pct_rerun = statistics.mean(
            100 * (row["ambiguous_right"] + row["ambiguous_wrong"]) / row["n_detections"]
            for row in rerun_rows_with_detections)
        reference_summary_row = next(
            row for row in summary_csv_rows
            if (int(row["n_vessels"]), float(row["ais_delay_s"]), row["mode"]) == group_key)
        mean_pct_reference = (float(reference_summary_row["ambiguous_right_mean_pct"])
                              + float(reference_summary_row["ambiguous_wrong_mean_pct"]))
        # Redondeos para que las tablas se lean (medias con 4 decimales); los cálculos
        # usan el valor sin redondear. 1e-9: tolerancia para comparar dos medias
        # calculadas por caminos distintos: solo absorbe errores de redondeo de la
        # coma flotante.
        verification_rows.append({
            "n_vessels": n_vessels, "mode": mode, "ais_delay_s": ais_delay_s,
            "rerun_ambiguous_total": rerun_ambiguous_total,
            "results_csv_ambiguous_total": reference_ambiguous_total,
            "detail_ambiguous_total": n_ambiguous_in_detail,
            "outcomes_match_by_seed": outcomes_match_by_seed,
            "rerun_mean_pct": round(mean_pct_rerun, 4),
            "summary_csv_mean_pct": round(mean_pct_reference, 4),
            "all_match": (rerun_ambiguous_total == reference_ambiguous_total
                          == n_ambiguous_in_detail
                          and outcomes_match_by_seed
                          and abs(mean_pct_rerun - mean_pct_reference) < 1e-9),
        })
    return verification_rows


# --- 3. Tablas ----------------------------------------------------------------------
def build_tables(ambiguous_detail_rows, scenario_rows, group_keys):
    """Construye las tres tablas del diagnóstico a partir del detalle de las ambiguas.

    Devuelve ``(reason_table, breakdown_table, cross_table)``: el porcentaje de
    cada combinación de motivos, el desglose por tipo de alternativa, acierto,
    AIS, clase y edad, y el cruce por combinación de motivos.
    """
    reason_table, breakdown_table, cross_table = [], [], []
    for n_vessels, ais_delay_s, mode in group_keys:
        group_key = (n_vessels, ais_delay_s, mode)
        group_scenario_rows = [row for row in scenario_rows
                               if (row["n_vessels"], row["ais_delay_s"], row["mode"]) == group_key]
        group_ambiguous_rows = [row for row in ambiguous_detail_rows
                                if (row["n_vessels"], row["ais_delay_s"], row["mode"])
                                == group_key]
        n_detections = sum(row["n_detections"] for row in group_scenario_rows)
        n_ambiguous = len(group_ambiguous_rows)
        count_by_reasons = Counter(row["reasons"] for row in group_ambiguous_rows)
        common_columns = {"n_vessels": n_vessels, "mode": mode, "ais_delay_s": ais_delay_s,
                          "n_detections": n_detections, "n_ambiguous": n_ambiguous,
                          "ambiguous_of_detections_pct": round_percentage(n_ambiguous,
                                                                          n_detections)}

        reason_row = dict(common_columns)
        for combination in REASON_COMBINATIONS:
            reason_row[f"only_{combination}_pct"] = round_percentage(
                count_by_reasons[combination], n_ambiguous)
        for letter in "ABO":
            reason_row[f"at_least_{letter}_pct"] = round_percentage(
                sum(1 for row in group_ambiguous_rows if letter in row["reasons"]), n_ambiguous)
        reason_table.append(reason_row)

        rows_with_alternative = [row for row in group_ambiguous_rows if row["alternative_type"]]
        n_with_alternative = len(rows_with_alternative)
        ages_s = [row["age_s"] for row in group_ambiguous_rows]
        breakdown_row = dict(common_columns)
        # Redondeos para que las tablas se lean (edades con 1 decimal).
        breakdown_row.update({
            "n_with_alternative": n_with_alternative,
            "alternative_other_ais_pct": round_percentage(
                sum(row["alternative_type"] == "other_ais" for row in rows_with_alternative),
                n_with_alternative),
            "alternative_other_detection_pct": round_percentage(
                sum(row["alternative_type"] == "other_detection"
                    for row in rows_with_alternative),
                n_with_alternative),
            "alternative_both_pct": round_percentage(
                sum(row["alternative_type"] == "both" for row in rows_with_alternative),
                n_with_alternative),
            "alternative_cheaper_pct": round_percentage(
                sum(row["alternative_cheaper"] for row in rows_with_alternative),
                n_with_alternative),
            "correct_pct": round_percentage(
                sum(row["is_correct"] for row in group_ambiguous_rows), n_ambiguous),
            "incorrect_pct": round_percentage(
                sum(not row["is_correct"] for row in group_ambiguous_rows), n_ambiguous),
            "vessel_with_ais_pct": round_percentage(
                sum(row["vessel_has_ais"] for row in group_ambiguous_rows), n_ambiguous),
            "vessel_without_ais_pct": round_percentage(
                sum(not row["vessel_has_ais"] for row in group_ambiguous_rows), n_ambiguous),
            "class_A_pct": round_percentage(
                sum(row["ais_class"] == "A" for row in group_ambiguous_rows), n_ambiguous),
            "class_B_pct": round_percentage(
                sum(row["ais_class"] == "B" for row in group_ambiguous_rows), n_ambiguous),
            "median_age_s": round(statistics.median(ages_s), 1) if ages_s else None,
            "min_age_s": round(min(ages_s), 1) if ages_s else None,
            "max_age_s": round(max(ages_s), 1) if ages_s else None,
        })
        breakdown_table.append(breakdown_row)

        # Cruce: por combinación de motivos, cuántas, % correctas, % barco sin AIS,
        # % con clase B y edad mediana (con 1 decimal, como en el desglose).
        for combination in REASON_COMBINATIONS:
            combination_rows = [row for row in group_ambiguous_rows
                                if row["reasons"] == combination]
            if not combination_rows:
                continue
            n_combination = len(combination_rows)
            cross_table.append({
                "n_vessels": n_vessels, "mode": mode, "ais_delay_s": ais_delay_s,
                "reasons": combination, "n_ambiguous": n_combination,
                "share_of_ambiguous_pct": round_percentage(n_combination, n_ambiguous),
                "correct_pct": round_percentage(
                    sum(row["is_correct"] for row in combination_rows), n_combination),
                "vessel_without_ais_pct": round_percentage(
                    sum(not row["vessel_has_ais"] for row in combination_rows), n_combination),
                "true_mmsi_among_alternatives_of_wrong_with_ais_pct": round_percentage(
                    sum(row["true_mmsi_among_alternatives"] for row in combination_rows
                        if not row["is_correct"] and row["vessel_has_ais"]),
                    sum(1 for row in combination_rows
                        if not row["is_correct"] and row["vessel_has_ais"])),
                "class_B_pct": round_percentage(
                    sum(row["ais_class"] == "B" for row in combination_rows), n_combination),
                "median_age_s": round(
                    statistics.median(row["age_s"] for row in combination_rows), 1),
            })
    return reason_table, breakdown_table, cross_table


def write_outputs(verification_rows, reason_table, breakdown_table, cross_table,
                  ambiguous_detail_rows):
    """Escribe los cinco CSV en ``OUTPUT_DIR`` y avisa de cada uno."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_by_file_name = {"verificacion_totales.csv": verification_rows,
                         "tabla_motivos.csv": reason_table,
                         "tabla_desglose.csv": breakdown_table,
                         "tabla_motivo_cruzado.csv": cross_table,
                         "detalle_ambiguas.csv": ambiguous_detail_rows}
    for file_name, rows in rows_by_file_name.items():
        experiment1.write_csv(OUTPUT_DIR / file_name, rows)
        print(f"Escrito: {OUTPUT_DIR / file_name}")


def main():
    """Ejecuta el diagnóstico completo: detalle, verificación, tablas, ficheros e impresión."""
    ambiguous_detail_rows, scenario_rows = run_ambiguous_details(
        experiment1.VESSEL_COUNTS, AIS_DELAYS_S, experiment1.SEEDS)
    group_keys = [(n_vessels, ais_delay_s, mode)
                  for n_vessels in experiment1.VESSEL_COUNTS
                  for mode in experiment1.MODES
                  for ais_delay_s in AIS_DELAYS_S]
    verification_rows = verify_against_experiment1(ambiguous_detail_rows, scenario_rows,
                                                   group_keys)
    reason_table, breakdown_table, cross_table = build_tables(ambiguous_detail_rows,
                                                              scenario_rows, group_keys)
    write_outputs(verification_rows, reason_table, breakdown_table, cross_table,
                  ambiguous_detail_rows)
    print_table("verificación", verification_rows)
    print_table("motivos (% de las ambiguas)", reason_table)
    print_table("desglose", breakdown_table)
    print_table("cruce por motivo", cross_table)


if __name__ == "__main__":
    main()
