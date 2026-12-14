# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de la curva de operación de la correlación (A9)."""

import csv
import json
import math
import re
from dataclasses import replace

import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import curva_operacion as operating_curve
import diagnostico_experimento1
import experimento1_edad_ais as experiment1
from tfg_uas_ais.correlation.correlate import CorrelationConfig
from tfg_uas_ais.evaluation.outcomes import OUTCOMES

REFERENCE_CONFIG = CorrelationConfig()


def read_csv_rows(path):
    """Lee un CSV como lista de diccionarios (todos los valores son texto)."""
    with open(path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


# --- Semillas -------------------------------------------------------------------------


def test_semillas_de_calibracion_y_evaluacion_no_se_solapan():
    """500 semillas en cada fase, sin ninguna en común entre ellas ni con las del
    experimento 1 (0–99) y su diagnóstico (0–49)."""
    calibration_seeds = set(operating_curve.CALIBRATION_SEEDS)
    evaluation_seeds = set(operating_curve.EVALUATION_SEEDS)
    assert len(calibration_seeds) == len(operating_curve.CALIBRATION_SEEDS) == 500
    assert len(evaluation_seeds) == len(operating_curve.EVALUATION_SEEDS) == 500
    assert not calibration_seeds & evaluation_seeds
    used_seeds = set(experiment1.SEEDS) | set(diagnostico_experimento1.SEEDS)
    assert not calibration_seeds & used_seeds
    assert not evaluation_seeds & used_seeds


# --- Puntos del barrido -----------------------------------------------------------------


def test_build_sweep_points_valores_del_barrido():
    """δ de 0 a 3 en pasos de 0,25; k_border {2; 2,5; 3}; k_gate {2,75; 3; 3,5}."""
    sweep_points = operating_curve.build_sweep_points(REFERENCE_CONFIG)
    values_by_parameter = {}
    for point in sweep_points:
        values_by_parameter.setdefault(point.parameter, []).append(point.value)
    assert values_by_parameter == {
        "ambiguity_margin": [0.25 * step for step in range(13)],
        "borderline_pair_cost": [2.0, 2.5, 3.0],
        "max_pair_cost": [2.75, 3.0, 3.5],
    }


def test_build_sweep_points_cambia_un_parametro_cada_vez():
    """Cada punto cambia solo su parámetro; los otros dos quedan en la referencia."""
    for point in operating_curve.build_sweep_points(REFERENCE_CONFIG):
        assert point.config == replace(REFERENCE_CONFIG, **{point.parameter: point.value})


def test_describe_sweep_point_borde_estrecho_con_k_gate_2_75():
    """Con k_gate = 2,75 la nota dice que el borde solo actúa entre 2,5 y 2,75."""
    point = operating_curve.SweepPoint(
        "max_pair_cost", 2.75, replace(REFERENCE_CONFIG, max_pair_cost=2.75))
    note = operating_curve.describe_sweep_point(point)
    assert "entre 2,5 y 2,75" in note


def test_describe_sweep_point_borde_apagado_con_k_border_igual_a_k_gate():
    point = operating_curve.SweepPoint(
        "borderline_pair_cost", 3.0, replace(REFERENCE_CONFIG, borderline_pair_cost=3.0))
    note = operating_curve.describe_sweep_point(point)
    assert "apagado" in note
    assert "(k_border = k_gate = 3)" in note  # símbolo de la memoria (decisión del autor, 14/12)


def test_symbol_by_parameter_son_los_simbolos_de_la_memoria():
    assert operating_curve.SYMBOL_BY_PARAMETER == {"ambiguity_margin": "δ",
                                                   "borderline_pair_cost": "k_border",
                                                   "max_pair_cost": "k_gate"}


@pytest.mark.parametrize("parameter, value, expected_label", [
    ("ambiguity_margin", 0.5, "δ=0,5"),
    ("borderline_pair_cost", 2.0, "k_border=2"),
    ("max_pair_cost", 2.75, "k_gate=2,75"),
])
def test_format_point_usa_el_simbolo(parameter, value, expected_label):
    assert operating_curve.format_point(parameter, value) == expected_label


def contains_old_border_symbol(text):
    """True si el texto contiene el símbolo antiguo «k_borde» (y no «k_border»)."""
    return re.search(r"k_borde(?!r)", text) is not None


def test_contains_old_border_symbol_distingue_los_dos_simbolos():
    """El ayudante de los tests puede fallar: reconoce el antiguo y no el nuevo."""
    assert contains_old_border_symbol("(k_borde = k_gate = 3)")
    assert not contains_old_border_symbol("(k_border = k_gate = 3)")


def test_describe_sweep_point_sin_nota_para_delta():
    point = operating_curve.SweepPoint(
        "ambiguity_margin", 0.5, replace(REFERENCE_CONFIG, ambiguity_margin=0.5))
    assert operating_curve.describe_sweep_point(point) == ""


# --- Recuentos por escenario --------------------------------------------------------------


def make_outcome_counts(**outcome_counts):
    """Los seis casos, a 0 salvo los que se pasan."""
    return {outcome: outcome_counts.get(outcome, 0) for outcome in OUTCOMES}


def test_merge_ambiguous_into_compatible_a_mano():
    """Ambigua correcta pasa a acierto y ambigua incorrecta a error peligroso."""
    outcome_counts = make_outcome_counts(compatible_right=3, ambiguous_right=2,
                                         ambiguous_wrong=1, compatible_wrong=4,
                                         no_ais_wrong=5, no_ais_right=6)
    assert operating_curve.merge_ambiguous_into_compatible(outcome_counts) == \
        make_outcome_counts(compatible_right=5, compatible_wrong=5,
                            no_ais_wrong=5, no_ais_right=6)


def test_compute_group_counts_a_mano():
    """Revisión = las dos ambiguas; error sin aviso = error peligroso + falsa
    alarma; resuelto = acierto + discrepancia correcta."""
    outcome_counts = make_outcome_counts(compatible_right=1, ambiguous_right=2,
                                         ambiguous_wrong=4, compatible_wrong=8,
                                         no_ais_wrong=16, no_ais_right=32)
    assert operating_curve.compute_group_counts(outcome_counts) == {
        "resolved": 33, "review": 6, "silent_error": 24}


def run_points_by_scenario(n_vessels, ais_delay_s, seeds):
    """Filas de ``run_scenario`` agrupadas por semilla y por (parámetro, valor)."""
    scenario_config = replace(operating_curve.SCENARIO_CONFIG, n_vessels=n_vessels,
                              ais_delay_s=ais_delay_s)
    sweep_points = operating_curve.build_sweep_points(REFERENCE_CONFIG)
    row_by_point_by_seed = {}
    for seed in seeds:
        rows = operating_curve.run_scenario(scenario_config, operating_curve.AIS_CONFIG, seed,
                                            sweep_points)
        row_by_point_by_seed[seed] = {(row["parameter"], row["value"]): row for row in rows}
    return row_by_point_by_seed


def test_run_scenario_una_fila_por_punto_y_la_de_sin_ambiguedad():
    row_by_point = run_points_by_scenario(5, 0.0, [100_000])[100_000]
    assert len(row_by_point) == 13 + 3 + 3 + 1
    no_ambiguity_row = row_by_point[("no_ambiguity", None)]
    reference_row = row_by_point[("ambiguity_margin", 1.0)]
    assert no_ambiguity_row["review"] == 0
    for outcome in OUTCOMES:
        assert no_ambiguity_row[outcome] == \
            operating_curve.merge_ambiguous_into_compatible(
                {name: reference_row[name] for name in OUTCOMES})[outcome]


def test_run_scenario_delta_solo_mueve_parejas_entre_compatible_y_ambigua():
    """Propiedad de la correlación: δ no cambia el reparto. Al subir δ, la revisión
    nunca baja, el error sin aviso nunca sube y la falsa alarma no cambia.

    La última comprobación asegura que el test puede fallar: en estos escenarios δ
    sí cambia algo (si no, la monotonía se cumpliría sin decir nada)."""
    margins = [0.25 * step for step in range(13)]
    total_review_change = 0
    for row_by_point in run_points_by_scenario(20, 30.0, range(100_000, 100_030)).values():
        rows = [row_by_point[("ambiguity_margin", margin)] for margin in margins]
        for smaller_margin_row, larger_margin_row in zip(rows, rows[1:]):
            assert larger_margin_row["review"] >= smaller_margin_row["review"]
            assert larger_margin_row["silent_error"] <= smaller_margin_row["silent_error"]
            assert larger_margin_row["no_ais_wrong"] == smaller_margin_row["no_ais_wrong"]
            assert larger_margin_row["no_ais_right"] == smaller_margin_row["no_ais_right"]
        total_review_change += rows[-1]["review"] - rows[0]["review"]
    assert total_review_change > 0


def test_run_scenario_los_puntos_iguales_a_la_referencia_dan_lo_mismo():
    """δ = 1, k_border = 2,5 y k_gate = 3 son la misma configuración: mismos recuentos."""
    for row_by_point in run_points_by_scenario(20, 0.0, range(100_000, 100_005)).values():
        reference_row = row_by_point[("ambiguity_margin", 1.0)]
        for key in (("borderline_pair_cost", 2.5), ("max_pair_cost", 3.0)):
            assert {outcome: row_by_point[key][outcome] for outcome in OUTCOMES} == \
                {outcome: reference_row[outcome] for outcome in OUTCOMES}


# --- Resumen ----------------------------------------------------------------------------


def make_scenario_row(seed, parameter, value, n_detections, *, n_vessels=5, ais_delay_s=0.0,
                      **outcome_counts):
    """Fila de un escenario como las de ``run_scenario``, con sus grupos."""
    counts = make_outcome_counts(**outcome_counts)
    return {"n_vessels": n_vessels, "ais_delay_s": ais_delay_s, "seed": seed,
            "parameter": parameter, "value": value, "n_detections": n_detections,
            **counts, **operating_curve.compute_group_counts(counts)}


def test_summarize_cociente_de_sumas_a_mano():
    """El % es Σ casos / Σ detecciones (no la media de los % de cada escenario)."""
    rows = [make_scenario_row(100_000, "ambiguity_margin", 1.0, 4,
                              compatible_right=1, ambiguous_right=3),
            make_scenario_row(100_001, "ambiguity_margin", 1.0, 6,
                              compatible_right=4, compatible_wrong=1, no_ais_wrong=1),
            make_scenario_row(100_002, "ambiguity_margin", 1.0, 10, compatible_right=10)]
    [summary_row] = operating_curve.summarize(rows, n_resamples=200)
    assert summary_row["n_scenarios"] == 3
    assert summary_row["n_detections"] == 20
    assert summary_row["review_pct"] == pytest.approx(100 * 3 / 20)  # media de %: 25
    assert summary_row["silent_error_pct"] == pytest.approx(100 * 2 / 20)
    assert summary_row["dangerous_error_pct"] == pytest.approx(100 * 1 / 20)
    assert summary_row["false_alarm_pct"] == pytest.approx(100 * 1 / 20)
    for metric in operating_curve.SUMMARY_METRICS:
        assert summary_row[f"{metric}_ci_low_pct"] <= summary_row[f"{metric}_pct"] \
            <= summary_row[f"{metric}_ci_high_pct"]


def test_summarize_puntos_identicos_dan_intervalos_identicos():
    """Los remuestreos del bootstrap son los mismos en todos los puntos de un grupo
    (números aleatorios comunes): dos puntos con los mismos recuentos dan el mismo
    intervalo."""
    rows = []
    for seed, (review, total) in enumerate([(1, 5), (0, 4), (2, 6), (3, 3), (0, 7)]):
        for parameter, value in (("ambiguity_margin", 1.0), ("borderline_pair_cost", 2.5)):
            rows.append(make_scenario_row(100_000 + seed, parameter, value, total,
                                          ambiguous_right=review,
                                          compatible_right=total - review))
    first_row, second_row = operating_curve.summarize(rows, n_resamples=200)
    assert first_row["review_ci_low_pct"] == second_row["review_ci_low_pct"]
    assert first_row["review_ci_high_pct"] == second_row["review_ci_high_pct"]


def test_summarize_separa_grupos_y_anota_los_puntos():
    rows = [make_scenario_row(100_000, "max_pair_cost", 2.75, 2, compatible_right=2),
            make_scenario_row(100_001, "max_pair_cost", 2.75, 2, compatible_right=2),
            make_scenario_row(100_000, "max_pair_cost", 2.75, 2, compatible_right=2,
                              n_vessels=20),
            make_scenario_row(100_001, "max_pair_cost", 2.75, 2, compatible_right=2,
                              n_vessels=20)]
    summary_rows = operating_curve.summarize(rows, n_resamples=200)
    assert [row["n_vessels"] for row in summary_rows] == [5, 20]
    assert all("entre 2,5 y 2,75" in row["note"] for row in summary_rows)


# --- Diferencias pareadas y coste marginal ----------------------------------------------------


def make_point_rows(parameter, value, counts_by_seed):
    """Filas de un punto en varios escenarios: ``counts_by_seed`` da, por semilla,
    (detecciones, a revisión, error peligroso)."""
    return [make_scenario_row(seed, parameter, value, n_detections,
                              ambiguous_right=review, compatible_wrong=dangerous,
                              compatible_right=n_detections - review - dangerous)
            for seed, (n_detections, review, dangerous) in counts_by_seed.items()]


def test_compute_paired_difference_a_mano():
    """Diferencia A − B en puntos de %, con cociente de sumas en cada brazo."""
    rows = (make_point_rows("borderline_pair_cost", 2.0,
                            {1: (4, 2, 0), 2: (6, 3, 1), 3: (10, 5, 0)})
            + make_point_rows("borderline_pair_cost", 2.5,
                              {1: (4, 1, 1), 2: (6, 2, 1), 3: (10, 4, 1)}))
    [review_row, silent_row] = operating_curve.compute_paired_differences(
        rows, ((("borderline_pair_cost", 2.0), ("borderline_pair_cost", 2.5)),),
        n_resamples=200)
    assert review_row["metric"] == "review"
    assert review_row["point_a"] == "k_border=2"
    assert review_row["point_b"] == "k_border=2,5"
    assert review_row["value_a_pct"] == pytest.approx(100 * 10 / 20)
    assert review_row["value_b_pct"] == pytest.approx(100 * 7 / 20)
    assert review_row["difference_pp"] == pytest.approx(100 * 3 / 20)
    assert silent_row["difference_pp"] == pytest.approx(100 * (1 - 3) / 20)
    for row in (review_row, silent_row):
        assert row["ci_low_pp"] <= row["difference_pp"] <= row["ci_high_pp"]


def test_compute_paired_difference_brazos_iguales_da_intervalo_cero():
    """Pareada de verdad: si los dos brazos tienen los mismos recuentos en cada
    escenario, cada remuestreo da diferencia 0 y el intervalo es exactamente [0; 0]
    (sin emparejar, los remuestreos de cada brazo serían distintos y no lo sería)."""
    counts_by_seed = {1: (4, 2, 0), 2: (6, 1, 1), 3: (10, 7, 2), 4: (3, 0, 0)}
    rows = (make_point_rows("borderline_pair_cost", 2.0, counts_by_seed)
            + make_point_rows("borderline_pair_cost", 2.5, counts_by_seed))
    for row in operating_curve.compute_paired_differences(
            rows, ((("borderline_pair_cost", 2.0), ("borderline_pair_cost", 2.5)),),
            n_resamples=200):
        assert row["ci_low_pp"] == row["ci_high_pp"] == 0.0
        assert row["is_significant"] is False


def test_marginal_cost_segments_cubren_la_rejilla_en_tramos_de_0_5():
    segments = operating_curve.MARGINAL_COST_SEGMENTS
    assert segments[0][0] == 0.0 and segments[-1][1] == 3.0
    for (_, previous_end), (start, end) in zip(segments, segments[1:]):
        assert start == previous_end
    for start, end in segments:
        assert end - start == 0.5
        assert start in operating_curve.AMBIGUITY_MARGINS
        assert end in operating_curve.AMBIGUITY_MARGINS


def test_compute_reviews_per_error_point_a_mano():
    assert operating_curve.compute_reviews_per_error_point(12.0, 4.0) == pytest.approx(3.0)


def test_compute_reviews_per_error_point_frontera():
    """Bajada 0 (o sin dato): no hay cociente; una bajada mínima ya lo da."""
    assert operating_curve.compute_reviews_per_error_point(5.0, 0.0) is None
    assert operating_curve.compute_reviews_per_error_point(5.0, -0.1) is None
    assert operating_curve.compute_reviews_per_error_point(5.0, None) is None
    assert operating_curve.compute_reviews_per_error_point(None, 1.0) is None
    assert operating_curve.compute_reviews_per_error_point(1.0, 1e-9) == pytest.approx(1e9)


def test_compute_marginal_costs_a_mano():
    """Tramo 0 → 0,5: la revisión sube 30 puntos y el error baja 10: 3 revisiones
    por punto de error quitado."""
    rows = (make_point_rows("ambiguity_margin", 0.0, {1: (10, 1, 2), 2: (10, 1, 2)})
            + make_point_rows("ambiguity_margin", 0.5, {1: (10, 4, 1), 2: (10, 4, 1)}))
    [cost_row] = operating_curve.compute_marginal_costs(rows, ((0.0, 0.5),), n_resamples=200)
    assert cost_row["from_margin"] == 0.0 and cost_row["to_margin"] == 0.5
    assert cost_row["review_from_pct"] == pytest.approx(10.0)
    assert cost_row["review_to_pct"] == pytest.approx(40.0)
    assert cost_row["silent_error_from_pct"] == pytest.approx(20.0)
    assert cost_row["silent_error_to_pct"] == pytest.approx(10.0)
    assert cost_row["review_increase_pp"] == pytest.approx(30.0)
    assert cost_row["silent_error_decrease_pp"] == pytest.approx(10.0)
    assert cost_row["reviews_per_error_point"] == pytest.approx(3.0)


def test_compute_marginal_costs_sin_bajada_de_error_no_da_cociente():
    """Frontera: si el error no baja (bajada 0), no hay coste por punto (None)."""
    rows = (make_point_rows("ambiguity_margin", 2.5, {1: (10, 5, 1), 2: (10, 5, 1)})
            + make_point_rows("ambiguity_margin", 3.0, {1: (10, 6, 1), 2: (10, 6, 1)}))
    [cost_row] = operating_curve.compute_marginal_costs(rows, ((2.5, 3.0),), n_resamples=200)
    assert cost_row["silent_error_decrease_pp"] == 0.0
    assert cost_row["reviews_per_error_point"] is None


def test_compute_marginal_costs_bajada_minima_si_da_cociente():
    """Justo después de la frontera: con una bajada mínima ya hay cociente."""
    rows = (make_point_rows("ambiguity_margin", 2.5, {1: (100, 5, 1), 2: (100, 5, 0)})
            + make_point_rows("ambiguity_margin", 3.0, {1: (100, 6, 0), 2: (100, 6, 0)}))
    [cost_row] = operating_curve.compute_marginal_costs(rows, ((2.5, 3.0),), n_resamples=200)
    assert cost_row["silent_error_decrease_pp"] == pytest.approx(0.5)
    assert cost_row["reviews_per_error_point"] == pytest.approx(1.0 / 0.5)


# --- Regla de elección de δ -----------------------------------------------------------------


def make_summary_row(value, review_interval, silent_error_interval, *, ais_delay_s=0.0,
                     n_vessels=5, parameter="ambiguity_margin"):
    """Fila del resumen inventada: solo importan los extremos de los intervalos."""
    review_low, review_high = review_interval
    silent_low, silent_high = silent_error_interval
    return {"n_vessels": n_vessels, "ais_delay_s": ais_delay_s, "parameter": parameter,
            "value": value,
            "review_pct": (review_low + review_high) / 2,
            "review_ci_low_pct": review_low, "review_ci_high_pct": review_high,
            "silent_error_pct": (silent_low + silent_high) / 2,
            "silent_error_ci_low_pct": silent_low, "silent_error_ci_high_pct": silent_high}


# Referencia (δ = 1) de las curvas inventadas: revisión [20; 24] y error [5; 7].
REFERENCE_REVIEW = (20.0, 24.0)
REFERENCE_SILENT_ERROR = (5.0, 7.0)
# Un candidato que mejora claramente en los dos ejes.
BETTER_REVIEW = (15.0, 18.0)
BETTER_SILENT_ERROR = (2.0, 4.0)


def make_curve(candidate_rows_by_delay):
    """Curva inventada: la referencia en 0 y 30 s más los candidatos de cada retraso."""
    rows = []
    for ais_delay_s in (0.0, 30.0):
        rows.append(make_summary_row(1.0, REFERENCE_REVIEW, REFERENCE_SILENT_ERROR,
                                     ais_delay_s=ais_delay_s))
        for value, review_interval, silent_interval in candidate_rows_by_delay.get(
                ais_delay_s, []):
            rows.append(make_summary_row(value, review_interval, silent_interval,
                                         ais_delay_s=ais_delay_s))
    return rows


def choose_from_curve(rows):
    return operating_curve.choose_ambiguity_margin(
        rows, reference_margin=1.0, vessel_count=5, ais_delays_s=(0.0, 30.0))


def test_improves_on_reference_mejora_en_los_dos_ejes():
    reference_row = make_summary_row(1.0, REFERENCE_REVIEW, REFERENCE_SILENT_ERROR)
    candidate_row = make_summary_row(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR)
    assert operating_curve.improves_on_reference(candidate_row, reference_row)


@pytest.mark.parametrize("axis", ["review", "silent_error"])
def test_improves_on_reference_extremos_iguales_no_mejora(axis):
    """Frontera exacta: si el extremo superior del candidato es igual al inferior
    de la referencia, los intervalos se tocan (se solapan): no mejora."""
    reference_row = make_summary_row(1.0, REFERENCE_REVIEW, REFERENCE_SILENT_ERROR)
    candidate_row = make_summary_row(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR)
    candidate_row[f"{axis}_ci_high_pct"] = reference_row[f"{axis}_ci_low_pct"]
    assert not operating_curve.improves_on_reference(candidate_row, reference_row)


@pytest.mark.parametrize("axis", ["review", "silent_error"])
def test_improves_on_reference_justo_por_debajo_mejora(axis):
    """Justo después de la frontera: el extremo superior, una fracción por debajo."""
    reference_row = make_summary_row(1.0, REFERENCE_REVIEW, REFERENCE_SILENT_ERROR)
    candidate_row = make_summary_row(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR)
    candidate_row[f"{axis}_ci_high_pct"] = math.nextafter(
        reference_row[f"{axis}_ci_low_pct"], -math.inf)
    assert operating_curve.improves_on_reference(candidate_row, reference_row)


@pytest.mark.parametrize("candidate_review, candidate_silent_error", [
    (BETTER_REVIEW, REFERENCE_SILENT_ERROR),  # solo mejora la revisión
    (REFERENCE_REVIEW, BETTER_SILENT_ERROR),  # solo mejora el error sin aviso
    (BETTER_REVIEW, (8.0, 9.0)),  # mejora la revisión y empeora el error
])
def test_improves_on_reference_exige_los_dos_ejes(candidate_review, candidate_silent_error):
    reference_row = make_summary_row(1.0, REFERENCE_REVIEW, REFERENCE_SILENT_ERROR)
    candidate_row = make_summary_row(0.5, candidate_review, candidate_silent_error)
    assert not operating_curve.improves_on_reference(candidate_row, reference_row)


def test_choose_mantiene_la_referencia_si_ninguno_mejora():
    """Curva típica: bajar δ quita revisión pero sube el error; subirlo, al revés."""
    rows = make_curve({ais_delay_s: [(0.5, BETTER_REVIEW, (8.0, 9.0)),
                                     (2.0, (26.0, 30.0), BETTER_SILENT_ERROR)]
                       for ais_delay_s in (0.0, 30.0)})
    decision = choose_from_curve(rows)
    assert decision["chosen_margin"] == 1.0
    assert decision["reference_kept"] is True
    assert decision["improving_candidates"] == []


def test_choose_cambia_si_un_candidato_mejora_en_los_dos_retrasos():
    rows = make_curve({ais_delay_s: [(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR)]
                       for ais_delay_s in (0.0, 30.0)})
    decision = choose_from_curve(rows)
    assert decision["chosen_margin"] == 0.5
    assert decision["reference_kept"] is False
    assert decision["improving_candidates"] == [0.5]


def test_choose_exige_la_mejora_en_los_dos_retrasos():
    rows = make_curve({0.0: [(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR)],
                       30.0: [(0.5, BETTER_REVIEW, REFERENCE_SILENT_ERROR)]})
    assert choose_from_curve(rows)["chosen_margin"] == 1.0


def test_choose_varios_candidatos_el_mas_cercano_a_la_referencia():
    candidates = [(0.25, BETTER_REVIEW, BETTER_SILENT_ERROR),
                  (1.5, BETTER_REVIEW, BETTER_SILENT_ERROR),
                  (2.5, BETTER_REVIEW, BETTER_SILENT_ERROR)]
    rows = make_curve({ais_delay_s: candidates for ais_delay_s in (0.0, 30.0)})
    decision = choose_from_curve(rows)
    assert decision["chosen_margin"] == 1.5
    assert decision["improving_candidates"] == [0.25, 1.5, 2.5]


def test_choose_empate_a_la_misma_distancia_elige_el_menor():
    candidates = [(1.25, BETTER_REVIEW, BETTER_SILENT_ERROR),
                  (0.75, BETTER_REVIEW, BETTER_SILENT_ERROR)]
    rows = make_curve({ais_delay_s: candidates for ais_delay_s in (0.0, 30.0)})
    assert choose_from_curve(rows)["chosen_margin"] == 0.75


def test_choose_ignora_otras_densidades_otros_retrasos_y_otros_parametros():
    """Solo cuentan las filas de δ con 5 barcos y 0 y 30 s."""
    rows = make_curve({})
    rows.append(make_summary_row(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR, n_vessels=20))
    rows.append(make_summary_row(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR, ais_delay_s=15.0))
    rows.append(make_summary_row(2.0, BETTER_REVIEW, BETTER_SILENT_ERROR,
                                 parameter="borderline_pair_cost"))
    assert choose_from_curve(rows)["chosen_margin"] == 1.0


def test_choose_sin_la_referencia_da_error():
    rows = [make_summary_row(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR, ais_delay_s=ais_delay_s)
            for ais_delay_s in (0.0, 30.0)]
    with pytest.raises(ValueError, match="referencia"):
        choose_from_curve(rows)


def test_choose_candidato_sin_uno_de_los_retrasos_da_error():
    rows = make_curve({0.0: [(0.5, BETTER_REVIEW, BETTER_SILENT_ERROR)]})
    with pytest.raises(ValueError, match="retraso"):
        choose_from_curve(rows)


# --- Fichero del δ elegido -----------------------------------------------------------------


def make_decision():
    return {"chosen_margin": 1.0, "reference_kept": True, "improving_candidates": [],
            "reference_intervals": []}


def test_chosen_margin_ida_y_vuelta(tmp_path):
    path = tmp_path / "delta_elegido.json"
    seeds = tuple(range(100_000, 100_003))
    operating_curve.write_chosen_margin(path, make_decision(), seeds)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["ambiguity_margin"] == 1.0
    assert record["reference_kept"] is True
    assert record["calibration_seeds"] == {"first": 100_000, "last": 100_002, "count": 3}
    assert record["rule_vessel_count"] == 5
    assert record["rule_ais_delays_s"] == [0.0, 30.0]
    assert "no se solapen" in record["rule"]
    assert operating_curve.load_chosen_margin(path, seeds) == 1.0


def test_write_chosen_margin_exige_semillas_consecutivas(tmp_path):
    with pytest.raises(ValueError, match="consecutivas"):
        operating_curve.write_chosen_margin(tmp_path / "delta.json", make_decision(),
                                            (100_000, 100_002))


def test_load_chosen_margin_sin_fichero_da_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="calibración"):
        operating_curve.load_chosen_margin(tmp_path / "no_existe.json", (100_000,))


def test_load_chosen_margin_con_otras_semillas_da_error(tmp_path):
    path = tmp_path / "delta_elegido.json"
    operating_curve.write_chosen_margin(path, make_decision(), tuple(range(100_000, 100_003)))
    with pytest.raises(ValueError, match="semillas"):
        operating_curve.load_chosen_margin(path, tuple(range(100_000, 100_004)))


# --- Ejecución completa, pequeña ------------------------------------------------------------


SMALL_RUN = {"vessel_counts": (5,), "ais_delays_s": (0.0, 30.0), "n_resamples": 50}


def test_run_calibration_pequena(tmp_path):
    seeds = tuple(range(100_000, 100_004))
    chosen_margin_path = tmp_path / "delta_elegido.json"
    result = operating_curve.run_calibration(seeds, tmp_path / "calibracion",
                                             chosen_margin_path, **SMALL_RUN)
    result_rows = read_csv_rows(result["path_by_output"]["resultados"])
    assert len(result_rows) == 1 * 2 * 4 * (13 + 3 + 3 + 1)
    summary_rows = read_csv_rows(result["path_by_output"]["resumen"])
    assert len(summary_rows) == 1 * 2 * (13 + 3 + 3 + 1)
    for path in result["path_by_output"].values():
        assert path.exists()
    assert chosen_margin_path.exists()
    assert result["decision"]["chosen_margin"] == 1.0  # δ solo no puede mejorar los dos ejes
    # Etiquetas con los símbolos de la memoria: ningún fichero de texto escrito
    # lleva el símbolo antiguo, y parametros.json da la correspondencia.
    for path in list(result["path_by_output"].values()) + [chosen_margin_path]:
        if path.suffix in (".csv", ".json"):
            assert not contains_old_border_symbol(path.read_text(encoding="utf-8")), path
    parameters = json.loads(result["path_by_output"]["parametros"].read_text(encoding="utf-8"))
    assert parameters["symbol_by_parameter"] == operating_curve.SYMBOL_BY_PARAMETER
    assert "k_border=3" in parameters["sweep_notes"]
    assert "k_gate=2,75" in parameters["sweep_notes"]


def test_run_evaluation_sin_fichero_da_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        operating_curve.run_evaluation(tuple(range(200_000, 200_002)), tmp_path / "evaluacion",
                                       tmp_path / "no_existe.json",
                                       calibration_seeds=(100_000,), **SMALL_RUN)


def test_run_evaluation_rechaza_semillas_de_calibracion(tmp_path):
    calibration_seeds = tuple(range(100_000, 100_003))
    chosen_margin_path = tmp_path / "delta_elegido.json"
    operating_curve.write_chosen_margin(chosen_margin_path, make_decision(), calibration_seeds)
    with pytest.raises(ValueError, match="calibración"):
        operating_curve.run_evaluation((100_002, 200_000), tmp_path / "evaluacion",
                                       chosen_margin_path, calibration_seeds=calibration_seeds,
                                       **SMALL_RUN)


def test_run_evaluation_pequena(tmp_path):
    calibration_seeds = tuple(range(100_000, 100_003))
    chosen_margin_path = tmp_path / "delta_elegido.json"
    operating_curve.write_chosen_margin(chosen_margin_path, make_decision(), calibration_seeds)
    before = chosen_margin_path.read_text(encoding="utf-8")
    result = operating_curve.run_evaluation(
        tuple(range(200_000, 200_003)), tmp_path / "evaluacion", chosen_margin_path,
        calibration_seeds=calibration_seeds, **SMALL_RUN)
    assert result["chosen_margin"] == 1.0
    path_by_output = result["path_by_output"]
    for path in path_by_output.values():
        assert path.exists()
    assert chosen_margin_path.read_text(encoding="utf-8") == before  # la evaluación no lo toca
    # 1 densidad × 2 retrasos × (1 comparación × 2 métricas) y × 6 tramos.
    assert len(read_csv_rows(path_by_output["diferencias_pareadas"])) == 2 * 2
    assert len(read_csv_rows(path_by_output["coste_marginal"])) == 2 * 6
