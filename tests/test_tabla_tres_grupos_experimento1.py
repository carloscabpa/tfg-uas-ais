# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la Tabla 10 del experimento 1 (tres grupos) con cociente de sumas."""

import csv

import pytest

import tabla_tres_grupos_experimento1 as group_table

N_RESAMPLES = 200  # pocos remuestreos: los tests no miran la anchura de los intervalos


def make_result_row(seed, n_detections=0, *, n_vessels=5, ais_delay_s=0.0, mode="normalized",
                    **outcome_counts):
    """Fila de ``resultados.csv`` (ya convertida a números) con los casos indicados."""
    row = {"n_vessels": n_vessels, "ais_delay_s": ais_delay_s, "seed": seed, "mode": mode,
           "n_detections": n_detections}
    row |= {outcome: outcome_counts.get(outcome, 0) for outcome in group_table.OUTCOMES}
    return row


def test_count_groups_reparte_los_seis_casos():
    row = make_result_row(0, 21, compatible_right=1, no_ais_right=2, ambiguous_right=3,
                          ambiguous_wrong=4, compatible_wrong=5, no_ais_wrong=6)
    assert group_table.count_groups(row) == {"resolved": 3, "review": 7, "silent_error": 11}


def test_count_groups_se_para_si_no_suman_las_detecciones():
    with pytest.raises(ValueError, match="no suman"):
        group_table.count_groups(make_result_row(0, 5, compatible_right=1))


def test_compute_group_table_cociente_de_sumas_frente_a_promedio_a_mano():
    """Escenario 0: 1 detección, resuelta. Escenario 1: 9 detecciones, todas a
    revisión. Escenario 2: sin detecciones (no cuenta en ninguno de los dos).

    - Promedio por escenario: resuelto (100 + 0) / 2 = 50 %; revisión (0 + 100) / 2 = 50 %.
    - Cociente de sumas: resuelto 1 / 10 = 10 %; revisión 9 / 10 = 90 %.
    """
    rows = [make_result_row(0, 1, compatible_right=1),
            make_result_row(1, 9, ambiguous_right=4, ambiguous_wrong=5),
            make_result_row(2, 0)]
    table_rows = group_table.compute_group_table(
        rows, vessel_counts=(5,), ais_delays_s=(0.0,), modes=("normalized",),
        n_resamples=N_RESAMPLES)
    row_by_group = {row["group"]: row for row in table_rows}
    assert list(row_by_group) == list(group_table.OUTCOME_GROUPS)
    resolved_row = row_by_group["resolved"]
    assert resolved_row["n_scenarios"] == 2
    assert resolved_row["n_scenarios_without_detections"] == 1
    assert resolved_row["n_detections"] == 10
    assert resolved_row["mean_of_scenarios_pct"] == pytest.approx(50.0)
    assert resolved_row["ratio_of_sums_pct"] == pytest.approx(10.0)
    assert resolved_row["difference_pp"] == pytest.approx(10.0 - 50.0)
    assert row_by_group["review"]["mean_of_scenarios_pct"] == pytest.approx(50.0)
    assert row_by_group["review"]["ratio_of_sums_pct"] == pytest.approx(90.0)
    assert row_by_group["silent_error"]["ratio_of_sums_pct"] == pytest.approx(0.0)


def test_compute_group_table_solo_mezcla_escenarios_de_su_grupo():
    """Cada fila usa solo los escenarios de su densidad, retraso y modo; los tres
    grupos suman 100 con las dos formas de calcular."""
    rows = [make_result_row(seed, 4, compatible_right=seed % 3, ambiguous_right=4 - seed % 3,
                            mode=mode, ais_delay_s=ais_delay_s)
            for seed in range(6) for mode in ("normalized", "fixed")
            for ais_delay_s in (0.0, 30.0)]
    # Una fila de otro retraso que no se pide: no debe entrar en ninguna cuenta.
    rows.append(make_result_row(0, 100, compatible_wrong=100, ais_delay_s=60.0))
    table_rows = group_table.compute_group_table(
        rows, vessel_counts=(5,), ais_delays_s=(0.0, 30.0), modes=("normalized", "fixed"),
        n_resamples=N_RESAMPLES)
    assert len(table_rows) == 2 * 2 * 3
    for row in table_rows:
        assert row["n_detections"] == 6 * 4
    for key in {(row["ais_delay_s"], row["mode"]) for row in table_rows}:
        key_rows = [row for row in table_rows if (row["ais_delay_s"], row["mode"]) == key]
        assert sum(row["ratio_of_sums_pct"] for row in key_rows) == pytest.approx(100.0)
        assert sum(row["mean_of_scenarios_pct"] for row in key_rows) == pytest.approx(100.0)
        assert [row for row in key_rows if row["group"] == "silent_error"][0][
            "ratio_of_sums_pct"] == pytest.approx(0.0)


def test_compute_group_table_intervalo_alrededor_del_valor():
    rows = [make_result_row(seed, 1 + seed % 4, compatible_right=1, ambiguous_right=seed % 4)
            for seed in range(40)]
    table_rows = group_table.compute_group_table(
        rows, vessel_counts=(5,), ais_delays_s=(0.0,), modes=("normalized",),
        n_resamples=N_RESAMPLES)
    for row in table_rows:
        assert row["ci_low_pct"] <= row["ratio_of_sums_pct"] <= row["ci_high_pct"]
    review_row = [row for row in table_rows if row["group"] == "review"][0]
    assert review_row["ci_low_pct"] < review_row["ci_high_pct"]


def test_read_results_csv_convierte_los_numeros(tmp_path):
    path = tmp_path / "resultados.csv"
    row = make_result_row(7, 3, compatible_right=2, no_ais_right=1, ais_delay_s=30.0)
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    assert group_table.read_results_csv(path) == [row]


def test_write_outputs_no_sobrescribe(tmp_path):
    table_rows = group_table.compute_group_table(
        [make_result_row(0, 1, compatible_right=1), make_result_row(1, 1, no_ais_right=1)],
        vessel_counts=(5,), ais_delays_s=(0.0,), modes=("normalized",),
        n_resamples=N_RESAMPLES)
    path_by_output = group_table.write_outputs(table_rows, tmp_path)
    for path in path_by_output.values():
        assert path.exists()
    with pytest.raises(FileExistsError):
        group_table.write_outputs(table_rows, tmp_path)


def test_parametros_son_los_de_la_tabla_de_la_memoria():
    assert group_table.TABLE_VESSEL_COUNTS == (5, 20)
    assert group_table.TABLE_AIS_DELAYS_S == (0.0, 30.0, 120.0)
    assert group_table.TABLE_MODES == ("normalized", "fixed")
