# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script del experimento 1 (edad del AIS, barrera fija frente a normalizada)."""

import csv
import math

import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import experimento1_edad_ais as experiment1
from tfg_uas_ais.evaluation.outcomes import OUTCOMES


def read_csv_rows(path):
    """Lee un CSV como lista de diccionarios (todos los valores son texto)."""
    with open(path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_escala_fija_por_defecto():
    """Con los valores por defecto, la escala fija es √(10² + 10²) ≈ 14,14 m."""
    fixed_scale_m = experiment1.compute_fixed_scale_m(experiment1.SCENARIO_CONFIG,
                                                      experiment1.AIS_CONFIG)
    assert fixed_scale_m == pytest.approx(math.sqrt(200.0))


def test_format_decimal_comma_usa_coma_decimal():
    """Los números de la figura se escriben con coma decimal."""
    assert experiment1.format_decimal_comma(1.84) == "1,8"
    assert experiment1.format_decimal_comma(1.96, 2) == "1,96"


def test_summarize_media_dt_ic_y_exclusion():
    """Media, desviación típica e IC 95 % en %, excluyendo escenarios sin detecciones."""
    zero_counts = {outcome: 0 for outcome in OUTCOMES}
    common_columns = {"n_vessels": 5, "ais_delay_s": 0.0, "mode": "fixed"}
    rows = [
        # acierto 50 %, pareja correcta 100 %
        {**common_columns, "seed": 0, "n_detections": 2,
         **zero_counts, "compatible_right": 1, "ambiguous_right": 1},
        # acierto 75 %, pareja correcta 75 %
        {**common_columns, "seed": 1, "n_detections": 4,
         **zero_counts, "compatible_right": 3, "no_ais_wrong": 1},
        # sin detecciones: se excluye de los porcentajes
        {**common_columns, "seed": 2, "n_detections": 0,
         **zero_counts},
    ]
    (summary_row,) = experiment1.summarize(rows)
    assert summary_row["n_scenarios"] == 2
    assert summary_row["n_scenarios_without_detections"] == 1
    # La media de detecciones por foto cuenta también la foto sin detecciones.
    assert summary_row["mean_detections_per_image"] == pytest.approx((2 + 4 + 0) / 3)
    standard_deviation_pct = math.sqrt(2 * 12.5**2)  # ddof=1: (12,5² + 12,5²) / (2 − 1)
    assert summary_row["compatible_right_mean_pct"] == pytest.approx(62.5)
    assert summary_row["compatible_right_sd_pct"] == pytest.approx(standard_deviation_pct)
    assert summary_row["compatible_right_ci95_pct"] == pytest.approx(
        1.96 * standard_deviation_pct / math.sqrt(2))
    assert summary_row["pair_right_mean_pct"] == pytest.approx(87.5)
    assert summary_row["no_ais_wrong_mean_pct"] == pytest.approx(12.5)


def test_summarize_separa_densidades():
    """Filas de distinta densidad con el mismo retraso y modo van a grupos distintos."""
    zero_counts = {outcome: 0 for outcome in OUTCOMES}
    rows = [
        {"n_vessels": n_vessels, "ais_delay_s": 0.0, "mode": "fixed", "seed": seed,
         "n_detections": 1, **zero_counts, "compatible_right": 1}
        for n_vessels in (5, 20) for seed in (0, 1)
    ]
    summary_rows = experiment1.summarize(rows)
    assert [summary_row["n_vessels"] for summary_row in summary_rows] == [5, 20]
    assert all(summary_row["n_scenarios"] == 2 for summary_row in summary_rows)


def make_result_row(seed, mode, n_detections, **outcome_counts):
    """Fila de resultados a mano (densidad 5, retraso 0); los casos no dados valen 0."""
    return {"n_vessels": 5, "ais_delay_s": 0.0, "seed": seed, "mode": mode,
            "n_detections": n_detections, **{outcome: 0 for outcome in OUTCOMES},
            **outcome_counts}


def test_compute_paired_differences_a_mano():
    """Diferencias normalizado − fijo por escenario, su media, IC 95 % y significación.

    Escenario 0 (2 detecciones):
      normalizado: 2 aciertos                     → pareja correcta 100 %, falsa alarma 0 %
      fijo: 1 acierto y 1 falsa alarma            → pareja correcta  50 %, falsa alarma 50 %
    Escenario 1 (4 detecciones):
      normalizado: 2 aciertos, 1 error peligroso, 1 discrepancia correcta
                                                  → pareja correcta 50 %, error peligroso 25 %
      fijo: 2 aciertos, 1 falsa alarma, 1 discrepancia correcta
                                                  → pareja correcta 50 %, falsa alarma 25 %
    Escenario 2: sin detecciones, se excluye.
    """
    rows = [
        make_result_row(0, "normalized", 2, compatible_right=2),
        make_result_row(0, "fixed", 2, compatible_right=1, no_ais_wrong=1),
        make_result_row(1, "normalized", 4, compatible_right=2, compatible_wrong=1,
                        no_ais_right=1),
        make_result_row(1, "fixed", 4, compatible_right=2, no_ais_wrong=1, no_ais_right=1),
        make_result_row(2, "normalized", 0),
        make_result_row(2, "fixed", 0),
    ]
    difference_rows = experiment1.compute_paired_differences(rows)
    difference_row_by_metric = {row["metric"]: row for row in difference_rows}
    assert list(difference_row_by_metric) == list(experiment1.PAIRED_METRICS)
    assert all(row["n_scenarios"] == 2 for row in difference_row_by_metric.values())

    # Falsa alarma: diferencias −50 y −25 → media −37,5; s = √(2 · 12,5²);
    # IC = 1,96 · s / √2 = 1,96 · 12,5 = 24,5 → [−62, −13]: no incluye el 0.
    false_alarm_row = difference_row_by_metric["no_ais_wrong"]
    assert false_alarm_row["mean_difference_pp"] == pytest.approx(-37.5)
    assert false_alarm_row["ci95_pp"] == pytest.approx(24.5)
    assert false_alarm_row["ci95_upper_pp"] == pytest.approx(-13.0)
    assert false_alarm_row["is_significant"] is True

    # Pareja correcta: diferencias +50 y 0 → media 25; IC = 1,96 · 25 = 49 →
    # [−24, 74]: incluye el 0 aunque la media no sea 0.
    correct_pair_row = difference_row_by_metric["pair_right"]
    assert correct_pair_row["mean_difference_pp"] == pytest.approx(25.0)
    assert correct_pair_row["ci95_pp"] == pytest.approx(49.0)
    assert correct_pair_row["is_significant"] is False

    # Error peligroso (y pareja equivocada, que lo incluye): diferencias 0 y +25.
    for metric in ("compatible_wrong", "pair_wrong"):
        assert difference_row_by_metric[metric]["mean_difference_pp"] == pytest.approx(12.5)
        assert difference_row_by_metric[metric]["is_significant"] is False

    # Discrepancia correcta: 0 y 0 → diferencia nula, IC de ancho 0.
    correct_discrepancy_row = difference_row_by_metric["no_ais_right"]
    assert correct_discrepancy_row["mean_difference_pp"] == 0.0
    assert correct_discrepancy_row["ci95_pp"] == 0.0
    assert correct_discrepancy_row["is_significant"] is False


def test_compute_paired_differences_falta_un_modo():
    """Si un escenario no tiene los dos modos, no se puede emparejar: ValueError."""
    with pytest.raises(ValueError, match="no tiene los dos modos"):
        experiment1.compute_paired_differences(
            [make_result_row(0, "normalized", 2, compatible_right=2)])


def test_run_experiment_pequeno(tmp_path):
    """Con 2 densidades, 2 retrasos y 2 semillas se crean los ficheros y los recuentos cuadran."""
    vessel_counts, ais_delays_s, seeds = (5, 20), (0.0, 60.0), (0, 1)
    path_by_output = experiment1.run_experiment(vessel_counts, ais_delays_s, seeds, tmp_path)

    # Tres CSV y una figura (PNG y PDF) por densidad.
    assert len(path_by_output) == 3 + 2 * len(vessel_counts)
    assert path_by_output["figura_n5_png"].name == "figura_edad_ais_n5.png"
    assert path_by_output["figura_n20_pdf"].name == "figura_edad_ais_n20.pdf"
    for path in path_by_output.values():
        assert path.is_file() and path.stat().st_size > 0

    result_rows = read_csv_rows(path_by_output["resultados"])
    assert len(result_rows) == (len(vessel_counts) * len(ais_delays_s) * len(seeds)
                                * len(experiment1.MODES))
    assert {int(row["n_vessels"]) for row in result_rows} == set(vessel_counts)
    for row in result_rows:
        assert sum(int(row[outcome]) for outcome in OUTCOMES) == int(row["n_detections"])

    # Números aleatorios comunes: misma densidad y semilla → mismas detecciones
    # en todos los retrasos y modos.
    for n_vessels in vessel_counts:
        for seed in seeds:
            n_detections_values = {row["n_detections"] for row in result_rows
                                   if int(row["n_vessels"]) == n_vessels
                                   and int(row["seed"]) == seed}
            assert len(n_detections_values) == 1

    summary_rows = read_csv_rows(path_by_output["resumen"])
    assert len(summary_rows) == len(vessel_counts) * len(ais_delays_s) * len(experiment1.MODES)
    for column in ("n_vessels", "n_scenarios", "mean_detections_per_image",
                   "no_ais_right_mean_pct", "compatible_right_ci95_pct"):
        assert column in summary_rows[0]

    # Diferencias pareadas: una fila por densidad, retraso y métrica.
    difference_rows = read_csv_rows(path_by_output["diferencias"])
    assert len(difference_rows) == (len(vessel_counts) * len(ais_delays_s)
                                    * len(experiment1.PAIRED_METRICS))
